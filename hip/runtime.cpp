#include "hip/runtime.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <gufo/ext/cancellable_gate.hpp>
#include <gufo/ext/memory_need.hpp>
#include "audio.hpp"
#include "config.hpp"
#include "export.hpp"
#include "grammar.hpp"
#include "hip/blas.hpp"
#include "hip/kernels.hpp"
#include "hip/mel.hpp"
#include "hip/weights.hpp"
#include "notation.hpp"
#include "safetensors.hpp"
#include "tokenizer.hpp"

namespace gufo::models::sheetsage2::hip {
namespace {

using Clock = std::chrono::steady_clock;

double Milliseconds(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}

void RequireHip(hipError_t status, std::string_view operation) {
  if (status != hipSuccess) {
    throw std::runtime_error("SheetSage2 " + std::string(operation) + ": " +
                             hipGetErrorString(status));
  }
}

// The windowing constants of the reference: a window of the model length
// steps forward by the overlap and accepts up to the lookahead.
constexpr double kOverlapSeconds = 200.0;
constexpr double kLookaheadSeconds = 100.0;

}  // namespace

class SheetSage2Runtime::Impl {
 public:
  RuntimeOptions options;

  [[nodiscard]] std::size_t MaxOutputTokens() const {
    return head.max_output_tokens;
  }

  bool EncodeForVerification(const std::vector<float>& mel,
                             std::vector<float>* out, std::string* error) {
    try {
      if (mel.size() != t_mel * mert.mel_bins) {
        throw std::invalid_argument(
            "SheetSage2 mel features must fill one window");
      }
      Encode(mel, {});
      RequireHip(hipStreamSynchronize(stream), "encoder sync");
      out->resize(t_frames * head.hidden);
      RequireHip(hipMemcpy(out->data(), memory,
                           out->size() * sizeof(float), hipMemcpyDeviceToHost),
                 "hipMemcpy memory");
      return true;
    } catch (const std::exception& exception) {
      *error = exception.what();
      return false;
    }
  }

  ~Impl() {
    if (cast_buf != nullptr) {
      (void)hipFree(cast_buf);
    }
    for (float* buffer : {mel_dev, w1, w2, w3, q_buf, k_buf, v_buf, attn_out,
                          mixed, state, scores, memory, inv_freq, grn_mag,
                          grn_mean, dec_h, dec_q, dec_k, dec_v, dec_att,
                          dec_tmp, dec_tmp2, dec_scores, logits}) {
      if (buffer != nullptr) {
        (void)hipFree(buffer);
      }
    }
    for (int l = 0; l < 6; l++) {
      if (mem_k[l] != nullptr) {
        (void)hipFree(mem_k[l]);
      }
      if (mem_v[l] != nullptr) {
        (void)hipFree(mem_v[l]);
      }
      if (self_k[l] != nullptr) {
        (void)hipFree(self_k[l]);
      }
      if (self_v[l] != nullptr) {
        (void)hipFree(self_v[l]);
      }
    }
    if (stream != nullptr) {
      (void)hipStreamDestroy(stream);
    }
  }

  bool Create(const std::string& model_root, const std::string& mert_root,
              std::string* error) {
    const auto paths = ResolveSheetSage2Paths(model_root, mert_root, error);
    if (!paths) {
      return false;
    }
    if (!LoadSheetSage2Config(paths->model, &head, &mert, error)) {
      return false;
    }
    // The released window: every segment is padded to the full model length,
    // so the frame counts are fixed.
    window_samples =
        static_cast<std::size_t>(std::lround(head.window_seconds *
                                             static_cast<double>(
                                                 head.sample_rate)));
    t_mel = window_samples / mert.hop;
    t_frames = t_mel / 4;
    max_out = head.max_output_tokens;

    auto head_file =
        SafetensorsFile::Open(paths->model / "model.safetensors", error);
    if (!head_file) {
      return false;
    }
    auto mert_file =
        SafetensorsFile::Open(paths->mert / "model.safetensors", error);
    if (!mert_file) {
      return false;
    }
    store.Reserve(StagedFloats(*mert_file, *head_file));
    if (!LoadMert(*mert_file, *head_file, mert, head.lora_scale,
                  head.lora_rank, &store, &mel, error, options.bf16)) {
      return false;
    }
    if (!LoadHead(*head_file, head, mert, &store, error)) {
      return false;
    }
    // The sibling convention: report the device need before the first
    // allocation. Every shape is fixed by the released config, so the count
    // is exact; no request adds device memory beyond these.
    ext::AnnounceNeed({.weight_bytes = store.Bytes(),
                       .buffer_bytes = BufferFloats() * sizeof(float)});
    std::string upload_error;
    store.Upload(&upload_error);
    if (!upload_error.empty()) {
      if (error != nullptr) {
        *error = upload_error;
      }
      return false;
    }
    mert_w = BindMert(store, mert);
    head_w = BindHead(store);

    RequireHip(hipStreamCreate(&stream), "hipStreamCreate");
    blas.CreateAndBind(stream);

    // The rotary inverse frequencies, head_dim / 2 of them, NeoX style.
    std::vector<float> inv_freq_host(mert.hidden / mert.heads / 2);
    const std::size_t head_dim = mert.hidden / mert.heads;
    for (std::size_t i = 0; i < inv_freq_host.size(); i++) {
      inv_freq_host[i] = std::pow(
          mert.rope_base,
          -static_cast<double>(2 * i) / static_cast<double>(head_dim));
    }
    inv_freq = Allocate<float>(inv_freq_host.size());
    RequireHip(hipMemcpy(inv_freq, inv_freq_host.data(),
                         inv_freq_host.size() * sizeof(float),
                         hipMemcpyHostToDevice),
               "hipMemcpy inv_freq");

    // The layer-mix logits, softmaxed once on the host.
    std::vector<float> layer_weight_host(mert.layers + 1);
    RequireHip(hipMemcpy(layer_weight_host.data(), head_w.layer_weight,
                         layer_weight_host.size() * sizeof(float),
                         hipMemcpyDeviceToHost),
               "hipMemcpy layer_weight");
    float mix_sum = 0.0F;
    for (float logit : layer_weight_host) {
      mix_sum += std::exp(logit);
    }
    mix_weights.assign(layer_weight_host.begin(), layer_weight_host.end());
    for (float& weight : mix_weights) {
      weight = std::exp(weight) / mix_sum;
    }

    ActivateBuffers();

    hipDeviceProp_t properties {};
    if (hipGetDeviceProperties(&properties, 0) == hipSuccess) {
      device_name = properties.name;
    }
    return true;
  }

  bool Transcribe(const ext::TranscriptionRequest& request,
                  const ext::CancellationCheck& is_cancelled,
                  ext::TranscriptionResult* result, std::string* error) {
    *result = {};
    const Clock::time_point total_begin = Clock::now();
    const Clock::time_point lock_begin = Clock::now();
    // One request at a time; a queued one can be cancelled while it waits.
    const auto lease = gate.Acquire(is_cancelled, error);
    result->timings.queue_ms = Milliseconds(lock_begin, Clock::now());
    if (!lease) {
      result->timings.total_ms = Milliseconds(total_begin, Clock::now());
      return false;
    }

    bool invalid_audio = false;
    try {
      if (request.wav.empty() == request.pcm16k.empty()) {
        throw std::invalid_argument(
            "SheetSage2 requires exactly one audio source");
      }
      if (!request.pcm16k.empty()) {
        // The runner declares 24 kHz, so PCM only ever arrives at 16 kHz,
        // which this model cannot read.
        throw std::invalid_argument(
            "SheetSage2 reads 24 kHz audio; pass the file as WAV");
      }
      if (request.max_new_tokens == 0U) {
        throw std::invalid_argument(
            "SheetSage2 max_new_tokens must be positive");
      }
      CheckCancellation(is_cancelled);

      const Clock::time_point decode_begin = Clock::now();
      std::vector<float> audio;
      std::string phase_error;
      if (!LoadModelAudio(request.wav, &audio, &phase_error)) {
        invalid_audio = true;
        throw std::invalid_argument(phase_error);
      }
      result->timings.decode_audio_ms =
          Milliseconds(decode_begin, Clock::now());
      const std::size_t n_samples = audio.size();
      if (n_samples < mert.minimum_input_samples) {
        invalid_audio = true;
        throw std::invalid_argument("Audio must contain at least " +
                                    std::to_string(
                                        mert.minimum_input_samples) +
                                    " samples at 24 kHz");
      }
      result->audio_samples = n_samples;
      const double duration =
          static_cast<double>(n_samples) / static_cast<double>(kSampleRate);

      const double length = head.window_seconds;
      std::vector<std::uint32_t> task_prefix = TaskPrefix();
      std::vector<NotEvent> stitched;
      // What the result lacks, for the client.
      std::string missing;
      const auto note = [&missing](const std::string& reason) {
        missing += (missing.empty() ? "" : "; ") + reason;
      };
      double start = 0.0, accepted = 0.0;
      for (std::size_t index = 0;; index++) {
        CheckCancellation(is_cancelled);
        const bool last = start + length >= duration - 1e-6;
        const double accept_end =
            last ? duration : start + length - kLookaheadSeconds;
        const double stop_time =
            last ? std::min(duration - start, length)
                 : length - kLookaheadSeconds;

        // The segment padded with silence to the window.
        std::vector<float> segment(window_samples, 0.0F);
        const long long offset =
            static_cast<long long>(std::lround(start * kSampleRate));
        const std::size_t avail =
            std::min<std::size_t>(window_samples, n_samples - offset);
        std::memcpy(segment.data(), audio.data() + offset,
                    avail * sizeof(float));

        const Clock::time_point mel_begin = Clock::now();
        std::vector<float> mel_features;
        ComputeMel(mel, mert.hop, segment.data(), window_samples,
                   &mel_features);
        result->timings.feature_extraction_ms +=
            Milliseconds(mel_begin, Clock::now());

        const Clock::time_point encode_begin = Clock::now();
        Encode(mel_features, is_cancelled);
        PrepareDecoder();
        // The encoder launches are asynchronous; drain them here so the
        // encoder phase carries its GPU time and the decoder is not charged
        // for the encoder tail at its first synchronous copy.
        RequireHip(hipStreamSynchronize(stream), "encoder sync");
        result->timings.audio_encoder_ms +=
            Milliseconds(encode_begin, Clock::now());

        std::vector<std::uint32_t> prefix = task_prefix;
        int base = 0;
        if (index > 0) {
          std::vector<std::uint32_t> overlap_prefix = OverlapPrefix(
              task_prefix, stitched, start, accepted, &base);
          if (!overlap_prefix.empty()) {
            if (overlap_prefix.size() >= max_out - 128U) {
              throw std::length_error("Overlap prefix fills the context");
            }
            prefix = std::move(overlap_prefix);
          } else {
            base = 0;
          }
        }

        const Clock::time_point generate_begin = Clock::now();
        std::vector<std::uint32_t> tokens, generated;
        if (!Generate(prefix, stop_time, request.max_new_tokens, is_cancelled,
                      &tokens, &generated)) {
          note("window " + std::to_string(index + 1) +
               " reached the token limit; the rest of its music is missing");
        }
        result->timings.text_decoder_ms +=
            Milliseconds(generate_begin, Clock::now());
        result->prompt_tokens += prefix.size();
        result->audio_tokens += t_frames;
        result->mel_frames += t_mel;
        result->chunks = index + 1;
        result->generated_ids.insert(result->generated_ids.end(),
                                     generated.begin(), generated.end());

        std::vector<NotEvent> events;
        std::string event_error;
        if (!DecodeEvents(head, tokens, start, accepted, accept_end, duration,
                          base, &events, &event_error)) {
          throw std::runtime_error(event_error);
        }
        stitched.insert(stitched.end(), events.begin(), events.end());
        std::stable_sort(stitched.begin(), stitched.end(),
                         [](const NotEvent& a, const NotEvent& b) {
                           return std::tie(a.time, a.global_subbeat) <
                                  std::tie(b.time, b.global_subbeat);
                         });
        if (last) {
          break;
        }
        accepted = accept_end;
        start = std::min(start + (length - kOverlapSeconds),
                         duration - length);
      }

      result->generated_token_count = result->generated_ids.size();
      std::string abc, render_error;
      if (!RenderAbc(stitched, duration, options.melody_only, &abc,
                     &render_error)) {
        // The events are still good without a score, as in the reference. The
        // reason goes out as an ABC comment, so plain text shows it too.
        abc = "% No ABC score: " + render_error + "\n";
        note("no ABC score: " + render_error);
      }
      result->text = std::move(abc);
      result->decoded = EventsTsv(stitched);
      result->report_raw_model_text = true;
      for (SongSection& section : SongSections(stitched, duration)) {
        result->segments.push_back(
            {section.start, section.end, std::move(section.label), std::nullopt});
      }
      if (!result->segments.empty()) {
        result->segment_timestamp_source =
            ext::TranscriptionTimestampSource::kNative;
      }
      if (!missing.empty()) {
        result->incomplete = true;
        result->timestamp_failure_reason = std::move(missing);
      }
      result->sample_rate = kSampleRate;
      result->timings.total_ms = Milliseconds(total_begin, Clock::now());
      ext::TranscriptionDeviceProof proof;
      proof.backend = "native-hip";
      proof.device_type = "gpu";
      proof.device_name = device_name;
      proof.execution_verified = true;
      proof.cpu_fallback = false;
      result->inference_provenance = ext::TranscriptionInferenceProvenance{
          .source = "hip", .audio_encoder = proof, .text_decoder = proof};
      return true;
    } catch (const std::exception& exception) {
      result->invalid_audio = invalid_audio;
      result->timings.total_ms = Milliseconds(total_begin, Clock::now());
      if (error != nullptr) {
        *error = exception.what();
      }
      return false;
    }
  }

 private:
  static void CheckCancellation(const ext::CancellationCheck& is_cancelled) {
    if (is_cancelled && is_cancelled()) {
      throw std::runtime_error("SheetSage2 transcription cancelled");
    }
  }

  template <typename T>
  T* Allocate(std::size_t count) {
    T* pointer = nullptr;
    RequireHip(hipMalloc(reinterpret_cast<void**>(&pointer),
                         count * sizeof(T)),
               "hipMalloc");
    return pointer;
  }

  /// The device floats the load holds: every activated buffer, plus the
  /// rotary frequencies. All shapes are fixed by the released config.
  std::size_t BufferFloats() const {
    const std::size_t head_dim = head.hidden / head.heads;
    return t_mel * mert.mel_bins + 3 * t_mel * mert.hidden +
           6 * t_frames * mert.hidden + t_frames * t_frames +
           t_frames * head.hidden + mert.intermediate + 1 +
           6 * (2 * t_frames * head.hidden +
                2 * head.heads * max_out * head_dim) +
           6 * head.hidden + head.intermediate +
           head.heads * std::max(max_out, t_frames) + head.vocabulary +
           mert.hidden / mert.heads / 2 +
           (options.bf16 ? t_mel * mert.hidden / 2 : 0);
  }

  void ActivateBuffers() {
    const std::size_t head_dim = head.hidden / head.heads;
    if (options.bf16) {
      // The widest projection input, the first ConvNeXt expansion.
      cast_buf = Allocate<std::uint16_t>(t_mel * mert.hidden);
    }
    mel_dev = Allocate<float>(t_mel * mert.mel_bins);
    w1 = Allocate<float>(t_mel * mert.hidden);
    w2 = Allocate<float>(t_mel * mert.hidden);
    w3 = Allocate<float>(t_mel * mert.hidden);
    q_buf = Allocate<float>(t_frames * mert.hidden);
    k_buf = Allocate<float>(t_frames * mert.hidden);
    v_buf = Allocate<float>(t_frames * mert.hidden);
    attn_out = Allocate<float>(t_frames * mert.hidden);
    mixed = Allocate<float>(t_frames * mert.hidden);
    state = Allocate<float>(t_frames * mert.hidden);
    scores = Allocate<float>(t_frames * t_frames);
    memory = Allocate<float>(t_frames * head.hidden);
    grn_mag = Allocate<float>(mert.intermediate);
    grn_mean = Allocate<float>(1);
    for (int l = 0; l < 6; l++) {
      mem_k[l] = Allocate<float>(t_frames * head.hidden);
      mem_v[l] = Allocate<float>(t_frames * head.hidden);
      self_k[l] = Allocate<float>(head.heads * max_out * head_dim);
      self_v[l] = Allocate<float>(head.heads * max_out * head_dim);
    }
    dec_h = Allocate<float>(head.hidden);
    dec_q = Allocate<float>(head.hidden);
    dec_k = Allocate<float>(head.hidden);
    dec_v = Allocate<float>(head.hidden);
    dec_att = Allocate<float>(head.hidden);
    dec_tmp = Allocate<float>(head.intermediate);
    dec_tmp2 = Allocate<float>(head.hidden);
    dec_scores = Allocate<float>(head.heads * std::max(max_out, t_frames));
    logits = Allocate<float>(head.vocabulary);
  }

  // Y[rows][out] = X[rows][in] W^T + bias, the derived row-major pattern:
  // gemm(T, N, out, rows, in, W lda=in, X ldb=in, Y ldc=out). A single row
  // goes through the row-dot kernel instead: rocBLAS on gfx1151 has no
  // loadable FP32 kernel for a one-column result. That kernel adds the bias
  // itself, which saves the decoder a launch per projection.
  void Linear(std::size_t rows, std::size_t out, std::size_t in,
              const float* x, const float* w, const float* bias, float* y) {
    if (rows == 1) {
      LaunchRowDot(w, 0, in, 0, x, 0, in, y, 0, out, 1, 1.0F, stream, bias);
      return;
    }
    blas.Gemm(HIPBLAS_OP_T, HIPBLAS_OP_N, out, rows, in, 1.0F, w, in, x, in,
              0.0F, y, out);
    if (bias != nullptr) {
      LaunchAddBias(y, bias, y, rows, out, stream);
    }
  }

  // Linear for the encoder's own weights, which LoadMert stages in BF16 when
  // that is on: the input is rounded on the way in, the output stays FP32.
  void Project(std::size_t rows, std::size_t out, std::size_t in,
               const float* x, const float* w, const float* bias, float* y) {
    if (!options.bf16) {
      Linear(rows, out, in, x, w, bias, y);
      return;
    }
    LaunchCastBf16(x, cast_buf, rows * in, stream);
    blas.GemmBf16(HIPBLAS_OP_T, HIPBLAS_OP_N, out, rows, in,
                  reinterpret_cast<const std::uint16_t*>(w), in, cast_buf, in,
                  y, out);
    if (bias != nullptr) {
      LaunchAddBias(y, bias, y, rows, out, stream);
    }
  }

  // The launches are asynchronous, so cancellation is only useful once the GPU
  // has caught up: drain the stream every few layers and check there.
  static constexpr std::size_t kLayersPerCheck = 4;

  void Encode(const std::vector<float>& mel,
              const ext::CancellationCheck& is_cancelled) {
    RequireHip(hipMemcpy(mel_dev, mel.data(), mel.size() * sizeof(float),
                         hipMemcpyHostToDevice),
               "hipMemcpy mel");
    const std::size_t hidden = mert.hidden;
    const std::size_t inter = mert.intermediate;
    const float sub_eps = mert.subsampling_layer_norm_epsilon;
    const float eps = mert.layer_norm_epsilon;

    // The subsampling front: mel [t_mel][128] -> [t_frames][1024]. Every
    // ConvNeXt keeps its residual in `x`, the depthwise output and norm in
    // w1, the gated expansion in w2 or w3, and the projection back in q_buf.
    float* x = mel_dev;
    std::size_t rows = t_mel;
    std::size_t channels = mert.mel_bins;
    for (std::size_t block = 0; block < 3; block++) {
      const MertSubWeights& sub = mert_w.sub[block];
      if (block > 0) {
        const std::size_t in = channels;
        const std::size_t out = mert.subsampling_channels[block];
        LaunchLayerNorm(x, sub.rs_ln_w, sub.rs_ln_b, w1, rows, in, sub_eps,
                        stream);
        // The pair view: consecutive frame pairs become merged rows.
        Project(rows / 2, out, 2 * in, w1, sub.rs_w, sub.rs_b, w2);
        x = w2;
        rows /= 2;
        channels = out;
      }
      const std::size_t depth =
          static_cast<std::size_t>(mert.subsampling_depths[block]);
      for (std::size_t d = 0; d < depth; d++) {
        const MertConvNextWeights& layer = sub.layers[d];
        LaunchDepthwise(x, layer.dw_w, layer.dw_b, w1, rows, channels, 7,
                        stream);
        LaunchLayerNorm(w1, layer.ln_w, layer.ln_b, w1, rows, channels,
                        sub_eps, stream);
        float* wide = block == 0 ? w2 : w3;
        Project(rows, 4 * channels, channels, w1, layer.up_w, layer.up_b,
               wide);
        LaunchGeluErf(wide, rows * 4 * channels, stream);
        LaunchGrnMagnitudes(wide, grn_mag, rows, 4 * channels, stream);
        LaunchGrnMean(grn_mag, grn_mean, 4 * channels, stream);
        LaunchGrnApply(wide, grn_mag, grn_mean, layer.grn_w, layer.grn_b,
                       wide, rows, 4 * channels, stream);
        Project(rows, channels, 4 * channels, wide, layer.down_w, layer.down_b,
               q_buf);
        LaunchAddResidual(x, q_buf, rows * channels, stream);
      }
    }

    // The 24 conformer layers, mixed incrementally by the softmax weights:
    // the subsampled state first, then the state of every layer, folded into
    // `mixed` before the next layer overwrites it.
    RequireHip(hipMemsetAsync(mixed, 0, t_frames * hidden * sizeof(float),
                              stream),
               "hipMemsetAsync mixed");
    float* mix_x = x;  // the subsampled state, weight mix_weights[0]
    LaunchScaleAdd(mixed, mix_x, mix_weights[0], t_frames * hidden, stream);
    for (std::size_t l = 0; l < mert.layers; l++) {
      if (is_cancelled && l % kLayersPerCheck == 0) {
        RequireHip(hipStreamSynchronize(stream), "encoder sync");
        CheckCancellation(is_cancelled);
      }
      const MertLayerWeights& layer = mert_w.layers[l];
      // FFN 1 at half scale. The expansion lives in w3: w2 carries the layer
      // input state of the first conformer layer and must survive to its
      // residual additions.
      LaunchLayerNorm(mix_x, layer.ffn1_ln_w, layer.ffn1_ln_b, w1, t_frames,
                      hidden, eps, stream);
      Project(t_frames, inter, hidden, w1, layer.ffn1_w1, layer.ffn1_b1, w3);
      LaunchGeluErf(w3, t_frames * inter, stream);
      Project(t_frames, hidden, inter, w3, layer.ffn1_w2, layer.ffn1_b2, w1);
      LaunchScaleAdd(mix_x, w1, 0.5F, t_frames * hidden, stream);
      // Self attention with rotary positions over the whole window.
      LaunchLayerNorm(mix_x, layer.attn_ln_w, layer.attn_ln_b, w1, t_frames,
                      hidden, eps, stream);
      Project(t_frames, hidden, hidden, w1, layer.q_w, layer.q_b, q_buf);
      Project(t_frames, hidden, hidden, w1, layer.k_w, layer.k_b, k_buf);
      Project(t_frames, hidden, hidden, w1, layer.v_w, layer.v_b, v_buf);
      const std::size_t heads = mert.heads;
      const std::size_t head_dim = hidden / heads;
      LaunchRope(q_buf, t_frames, heads, head_dim, inv_freq, stream);
      LaunchRope(k_buf, t_frames, heads, head_dim, inv_freq, stream);
      const float scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
      for (std::size_t h = 0; h < heads; h++) {
        // Scores with the keys as rows, so the softmax rows are the keys.
        blas.Gemm(HIPBLAS_OP_T, HIPBLAS_OP_N, t_frames, t_frames, head_dim,
                  scale, k_buf + h * head_dim, hidden, q_buf + h * head_dim,
                  hidden, 0.0F, scores, t_frames);
        LaunchSoftmaxRows(scores, t_frames, t_frames, t_frames, stream);
        blas.Gemm(HIPBLAS_OP_N, HIPBLAS_OP_N, head_dim, t_frames, t_frames,
                  1.0F, v_buf + h * head_dim, hidden, scores, t_frames, 0.0F,
                  attn_out + h * head_dim, hidden);
      }
      Project(t_frames, hidden, hidden, attn_out, layer.o_w, layer.o_b, w1);
      LaunchAddResidual(mix_x, w1, t_frames * hidden, stream);
      // The conv module: gate, depthwise, norm, gelu, project.
      LaunchLayerNorm(mix_x, layer.conv_ln_w, layer.conv_ln_b, w1, t_frames,
                      hidden, eps, stream);
      Project(t_frames, 2 * hidden, hidden, w1, layer.conv_pw1, nullptr, w3);
      LaunchGlu(w3, q_buf, t_frames, hidden, stream);
      LaunchDepthwise(q_buf, layer.conv_dw, nullptr, k_buf, t_frames, hidden,
                      static_cast<int>(mert.depthwise_kernel), stream);
      LaunchLayerNorm(k_buf, layer.conv_dw_ln_w, layer.conv_dw_ln_b, k_buf,
                      t_frames, hidden, eps, stream);
      LaunchGeluErf(k_buf, t_frames * hidden, stream);
      Project(t_frames, hidden, hidden, k_buf, layer.conv_pw2, nullptr, w1);
      LaunchAddResidual(mix_x, w1, t_frames * hidden, stream);
      // FFN 2 at half scale, then the layer norm whose output is the state.
      LaunchLayerNorm(mix_x, layer.ffn2_ln_w, layer.ffn2_ln_b, w1, t_frames,
                      hidden, eps, stream);
      Project(t_frames, inter, hidden, w1, layer.ffn2_w1, layer.ffn2_b1, w3);
      LaunchGeluErf(w3, t_frames * inter, stream);
      Project(t_frames, hidden, inter, w3, layer.ffn2_w2, layer.ffn2_b2, w1);
      LaunchScaleAdd(mix_x, w1, 0.5F, t_frames * hidden, stream);
      LaunchLayerNorm(mix_x, layer.final_ln_w, layer.final_ln_b, state,
                      t_frames, hidden, eps, stream);
      LaunchScaleAdd(mixed, state, mix_weights[l + 1], t_frames * hidden,
                     stream);
      mix_x = state;
    }

    Linear(t_frames, head.hidden, hidden, mixed, head_w.proj_w,
           head_w.proj_b, memory);
  }

  void PrepareDecoder() {
    for (int l = 0; l < 6; l++) {
      const DecoderLayerWeights& layer = head_w.layers[l];
      Linear(t_frames, head.hidden, head.hidden, memory, layer.ca_k_w,
             layer.ca_k_b, mem_k[l]);
      Linear(t_frames, head.hidden, head.hidden, memory, layer.ca_v_w,
             layer.ca_v_b, mem_v[l]);
    }
  }

  // Prefixes at least this long are prefilled in one pass. The task prefix is
  // shorter, so a one-window song decodes exactly as the oracle checks it.
  static constexpr std::size_t kMinimumPrefill = 32;

  /// Fills the self-attention cache with tokens [0, count) in one pass over
  /// the decoder: DecodeStep for every position at once, without logits. It
  /// borrows encoder buffers, which are free once PrepareDecoder has run, and
  /// goes through GEMM where DecodeStep uses row dots, so the cache matches
  /// within float rounding. `count` must be at least two: rocBLAS has no
  /// single-column FP32 kernel on gfx1151.
  void Prefill(const std::vector<std::uint32_t>& tokens, std::size_t count) {
    if (count < 2 || count > max_out || count > t_frames) {
      throw std::runtime_error("SheetSage2 cannot prefill " +
                               std::to_string(count) + " tokens");
    }
    const std::size_t hidden = head.hidden;
    const std::size_t heads = head.heads;
    const std::size_t head_dim = hidden / heads;
    const float eps = mert.layer_norm_epsilon;
    const float scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
    float* h = w1;
    float* wide = w2;
    float* out = w3;
    for (std::size_t i = 0; i < count; i++) {
      LaunchEmbedAdd(head_w.embed, head_w.positions, h + i * hidden, tokens[i],
                     static_cast<std::uint32_t>(i + 2), hidden, stream);
    }
    LaunchLayerNorm(h, head_w.emb_ln_w, head_w.emb_ln_b, h, count, hidden, eps,
                    stream);
    // One head: scores with the keys contiguous per query, then the values.
    const auto attend = [&](const float* keys, const float* values,
                            std::size_t stride, std::size_t rows, bool causal,
                            std::size_t offset) {
      blas.Gemm(HIPBLAS_OP_T, HIPBLAS_OP_N, rows, count, head_dim, scale, keys,
                stride, q_buf + offset, hidden, 0.0F, scores, rows);
      if (causal) {
        LaunchCausalMask(scores, count, stream);
      }
      LaunchSoftmaxRows(scores, count, rows, rows, stream);
      blas.Gemm(HIPBLAS_OP_N, HIPBLAS_OP_N, head_dim, count, rows, 1.0F, values,
                stride, scores, rows, 0.0F, attn_out + offset, hidden);
    };
    for (int l = 0; l < 6; l++) {
      const DecoderLayerWeights& layer = head_w.layers[l];
      Linear(count, hidden, hidden, h, layer.sa_q_w, layer.sa_q_b, q_buf);
      Linear(count, hidden, hidden, h, layer.sa_k_w, layer.sa_k_b, k_buf);
      Linear(count, hidden, hidden, h, layer.sa_v_w, layer.sa_v_b, v_buf);
      LaunchWriteCacheRows(k_buf, self_k[l], 0, count, max_out, head_dim, heads,
                           stream);
      LaunchWriteCacheRows(v_buf, self_v[l], 0, count, max_out, head_dim, heads,
                           stream);
      for (std::size_t n = 0; n < heads; n++) {
        const std::size_t cache = n * max_out * head_dim;
        attend(self_k[l] + cache, self_v[l] + cache, head_dim, count, true,
               n * head_dim);
      }
      Linear(count, hidden, hidden, attn_out, layer.sa_o_w, layer.sa_o_b, out);
      LaunchAddResidual(h, out, count * hidden, stream);
      LaunchLayerNorm(h, layer.sa_ln_w, layer.sa_ln_b, h, count, hidden, eps,
                      stream);

      Linear(count, hidden, hidden, h, layer.ca_q_w, layer.ca_q_b, q_buf);
      for (std::size_t n = 0; n < heads; n++) {
        attend(mem_k[l] + n * head_dim, mem_v[l] + n * head_dim, hidden,
               t_frames, false, n * head_dim);
      }
      Linear(count, hidden, hidden, attn_out, layer.ca_o_w, layer.ca_o_b, out);
      LaunchAddResidual(h, out, count * hidden, stream);
      LaunchLayerNorm(h, layer.ca_ln_w, layer.ca_ln_b, h, count, hidden, eps,
                      stream);

      Linear(count, head.intermediate, hidden, h, layer.fc1_w, layer.fc1_b,
             wide);
      LaunchGeluErf(wide, count * head.intermediate, stream);
      Linear(count, hidden, head.intermediate, wide, layer.fc2_w, layer.fc2_b,
             out);
      LaunchAddResidual(h, out, count * hidden, stream);
      LaunchLayerNorm(h, layer.final_ln_w, layer.final_ln_b, h, count, hidden,
                      eps, stream);
    }
  }

  /// Decodes `token` at `pos` into the cache; the logits only when asked for,
  /// since those of a prefix token are never read.
  void DecodeStep(std::uint32_t token, std::size_t pos, bool want_logits) {
    if (pos >= max_out) {
      throw std::runtime_error("SheetSage2 decoder position " +
                               std::to_string(pos) + " exceeds " +
                               std::to_string(max_out));
    }
    const std::size_t hidden = head.hidden;
    const std::size_t heads = head.heads;
    const std::size_t head_dim = hidden / heads;
    // The head config carries no epsilon of its own; both released configs
    // pin it to 1e-5, so the decoder's layer norms reuse the encoder's.
    const float eps = mert.layer_norm_epsilon;
    const float scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
    const std::size_t n = pos + 1;
    // The cross-attention scores span the whole window, wider than the
    // per-window token budget, so every head row is score_stride wide.
    const std::size_t score_stride = std::max(max_out, t_frames);

    LaunchEmbedAdd(head_w.embed, head_w.positions, dec_h, token,
                   static_cast<std::uint32_t>(pos + 2), hidden, stream);
    LaunchLayerNorm(dec_h, head_w.emb_ln_w, head_w.emb_ln_b, dec_h, 1,
                    hidden, eps, stream);

    for (int l = 0; l < 6; l++) {
      const DecoderLayerWeights& layer = head_w.layers[l];
      // Self attention over the cache, the new row written first.
      Linear(1, hidden, hidden, dec_h, layer.sa_q_w, layer.sa_q_b, dec_q);
      Linear(1, hidden, hidden, dec_h, layer.sa_k_w, layer.sa_k_b, dec_k);
      Linear(1, hidden, hidden, dec_h, layer.sa_v_w, layer.sa_v_b, dec_v);
      LaunchWriteCacheRow(dec_k, self_k[l], pos, max_out, head_dim, heads,
                          stream);
      LaunchWriteCacheRow(dec_v, self_v[l], pos, max_out, head_dim, heads,
                          stream);
      LaunchRowDot(self_k[l], max_out * head_dim, head_dim, 0, dec_q,
                   head_dim, head_dim, dec_scores, score_stride, n, heads,
                   scale, stream);
      LaunchSoftmaxRows(dec_scores, heads, n, score_stride, stream);
      LaunchAttnReduce(self_v[l], max_out * head_dim, head_dim, 0, dec_scores,
                       score_stride, dec_att, head_dim, n, heads, head_dim,
                       stream);
      Linear(1, hidden, hidden, dec_att, layer.sa_o_w, layer.sa_o_b, dec_tmp);
      LaunchAddResidual(dec_h, dec_tmp, hidden, stream);
      LaunchLayerNorm(dec_h, layer.sa_ln_w, layer.sa_ln_b, dec_h, 1, hidden,
                      eps, stream);

      // Cross attention over the memory of the window.
      Linear(1, hidden, hidden, dec_h, layer.ca_q_w, layer.ca_q_b, dec_q);
      LaunchRowDot(mem_k[l], 0, hidden, head_dim, dec_q, head_dim, head_dim,
                   dec_scores, score_stride, t_frames, heads, scale, stream);
      LaunchSoftmaxRows(dec_scores, heads, t_frames, score_stride, stream);
      LaunchAttnReduce(mem_v[l], 0, hidden, head_dim, dec_scores, score_stride,
                       dec_att, head_dim, t_frames, heads, head_dim, stream);
      Linear(1, hidden, hidden, dec_att, layer.ca_o_w, layer.ca_o_b, dec_tmp);
      LaunchAddResidual(dec_h, dec_tmp, hidden, stream);
      LaunchLayerNorm(dec_h, layer.ca_ln_w, layer.ca_ln_b, dec_h, 1, hidden,
                      eps, stream);

      // The feed-forward at post-norm like BART.
      Linear(1, head.intermediate, hidden, dec_h, layer.fc1_w, layer.fc1_b,
             dec_tmp);
      LaunchGeluErf(dec_tmp, head.intermediate, stream);
      Linear(1, hidden, head.intermediate, dec_tmp, layer.fc2_w, layer.fc2_b,
             dec_tmp2);
      LaunchAddResidual(dec_h, dec_tmp2, hidden, stream);
      LaunchLayerNorm(dec_h, layer.final_ln_w, layer.final_ln_b, dec_h, 1,
                      hidden, eps, stream);
    }

    if (!want_logits) {
      return;
    }
    // The tied output projection: logits = embedding @ h.
    LaunchRowDot(head_w.embed, 0, hidden, 0, dec_h, 0, hidden, logits, 0,
                 head.vocabulary, 1, 1.0F, stream);
  }

  /// Returns false when the token budget ran out before the stream ended.
  bool Generate(const std::vector<std::uint32_t>& prefix, double stop_time,
                std::size_t max_new_tokens,
                const ext::CancellationCheck& is_cancelled,
                std::vector<std::uint32_t>* tokens,
                std::vector<std::uint32_t>* generated) {
    tokens->assign(prefix.begin(), prefix.end());
    // Everything but the last prefix token, whose logits start the stream.
    std::size_t pos = prefix.size() - 1;
    if (pos >= kMinimumPrefill) {
      Prefill(prefix, pos);
    } else {
      for (std::size_t i = 0; i < pos; i++) {
        DecodeStep(prefix[i], i, false);
      }
    }
    Grammar grammar;
    std::size_t out_index = 0;
    while (out_index < prefix.size() && prefix[out_index] != kOutToken) {
      out_index++;
    }
    for (std::size_t i = out_index + 1; i < prefix.size(); i++) {
      grammar.Update(prefix[i]);
    }
    std::uint32_t token = prefix.back();
    const std::size_t budget = std::min(max_out, prefix.size() + max_new_tokens);
    std::vector<float> logits_host(head.vocabulary);
    std::vector<char> allowed(head.vocabulary);
    while (tokens->size() < budget) {
      CheckCancellation(is_cancelled);
      DecodeStep(token, pos, true);
      pos++;
      RequireHip(hipMemcpy(logits_host.data(), logits,
                           logits_host.size() * sizeof(float),
                           hipMemcpyDeviceToHost),
                 "hipMemcpy logits");
      grammar.Allowed(&allowed);
      int best = -1;
      float score = -INFINITY;
      for (std::size_t i = 0; i < allowed.size(); i++) {
        if (allowed[i] && logits_host[i] > score) {
          score = logits_host[i];
          best = static_cast<int>(i);
        }
      }
      if (best < 0) {
        throw std::runtime_error("SheetSage2 grammar allowed no token");
      }
      token = static_cast<std::uint32_t>(best);
      tokens->push_back(token);
      generated->push_back(token);
      if (grammar.Update(token)) {
        break;
      }
      if (ClassifyToken(token) == TokenKind::kTime &&
          static_cast<double>(static_cast<std::int64_t>(token) -
                              static_cast<std::int64_t>(tables::Time().start)) /
                  static_cast<double>(head.time_hz) >= stop_time) {
        tokens->push_back(kEosToken);
        generated->push_back(kEosToken);
        break;
      }
    }
    if (tokens->back() == kEosToken) {
      return true;
    }
    tokens->push_back(kEosToken);
    generated->push_back(kEosToken);
    return false;
  }

  HeadConfig head;
  MertConfig mert;
  MelTables mel;
  WeightStore store;
  MertWeights mert_w;
  HeadWeights head_w;
  std::vector<float> mix_weights;
  std::string device_name;
  gufo::core::CancellableGate gate;

  hipStream_t stream{nullptr};
  Blas blas;

  std::size_t window_samples{0};
  std::size_t t_mel{0};
  std::size_t t_frames{0};
  std::size_t max_out{5120};

  std::uint16_t* cast_buf{nullptr};  ///< BF16 projection inputs; opt-in.
  float *mel_dev{nullptr}, *w1{nullptr}, *w2{nullptr}, *w3{nullptr};
  float *q_buf{nullptr}, *k_buf{nullptr}, *v_buf{nullptr}, *attn_out{nullptr};
  float *mixed{nullptr}, *state{nullptr}, *scores{nullptr}, *memory{nullptr};
  float *inv_freq{nullptr}, *grn_mag{nullptr}, *grn_mean{nullptr};
  float *mem_k[6]{}, *mem_v[6]{}, *self_k[6]{}, *self_v[6]{};
  float *dec_h{nullptr}, *dec_q{nullptr}, *dec_k{nullptr}, *dec_v{nullptr};
  float *dec_att{nullptr}, *dec_tmp{nullptr}, *dec_tmp2{nullptr};
  float *dec_scores{nullptr}, *logits{nullptr};
};

std::unique_ptr<SheetSage2Runtime> SheetSage2Runtime::Create(
    const std::string& model_root, const std::string& mert_root,
    std::string* error, const RuntimeOptions& options) {
  auto runtime = std::unique_ptr<SheetSage2Runtime>(new SheetSage2Runtime());
  runtime->impl_ = std::make_unique<Impl>();
  runtime->impl_->options = options;
  try {
    if (!runtime->impl_->Create(model_root, mert_root, error)) {
      return nullptr;
    }
  } catch (const std::exception& exception) {
    if (error != nullptr) {
      *error = exception.what();
    }
    return nullptr;
  }
  return runtime;
}

SheetSage2Runtime::~SheetSage2Runtime() = default;

bool SheetSage2Runtime::Transcribe(
    const ext::TranscriptionRequest& request,
    const ext::CancellationCheck& is_cancelled,
    ext::TranscriptionResult* result, std::string* error) {
  return impl_->Transcribe(request, is_cancelled, result, error);
}

std::size_t SheetSage2Runtime::DefaultNewTokens() const {
  return impl_->MaxOutputTokens();
}

std::size_t SheetSage2Runtime::MaximumNewTokens() const {
  return impl_->MaxOutputTokens();
}

std::uint64_t SheetSage2Runtime::MaximumAudioSeconds() const {
  return 3600;
}

std::uint32_t SheetSage2Runtime::InputSampleRate() const {
  return kSampleRate;
}

bool SheetSage2Runtime::EncodeForVerification(const std::vector<float>& mel,
                                              std::vector<float>* memory,
                                              std::string* error) {
  return impl_->EncodeForVerification(mel, memory, error);
}

}  // namespace gufo::models::sheetsage2::hip
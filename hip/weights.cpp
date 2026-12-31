#include "hip/weights.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "hip/bf16.hpp"

namespace gufo::models::sheetsage2::hip {
namespace {

std::vector<float> ReadHost(const SafetensorsFile& file,
                            std::string_view name,
                            std::initializer_list<std::uint64_t> shape) {
  return file.ReadFloat(file.Require(name, "F32", shape));
}

void Stage(const SafetensorsFile& file, WeightStore* store,
           std::string_view name,
           std::initializer_list<std::uint64_t> shape) {
  store->Stage(std::string(name), ReadHost(file, name, shape));
}

// Stages the weight of an encoder projection in the precision it runs in.
void StageMatrix(WeightStore* store, std::string name,
                 std::vector<float> values, bool bf16) {
  if (bf16) {
    store->StageBf16(std::move(name), values);
  } else {
    store->Stage(std::move(name), std::move(values));
  }
}

// W += scale * B @ A over the staged projection, threaded over the output
// rows: W [out][in], A [rank][in], B [out][rank].
void MergeLora(std::vector<float>& w, const std::vector<float>& a,
               const std::vector<float>& b, std::size_t out, std::size_t in,
               std::size_t rank, float scale) {
  unsigned threads = std::min<std::size_t>(
      std::max<std::size_t>(std::thread::hardware_concurrency(), 1), 16);
  threads = std::min<std::size_t>(threads, out);
  const std::size_t band = (out + threads - 1) / threads;
  std::vector<std::thread> workers;
  workers.reserve(threads);
  for (unsigned t = 0; t < threads; t++) {
    const std::size_t first = t * band;
    const std::size_t last = std::min(out, first + band);
    if (first >= last) {
      break;
    }
    workers.emplace_back([&w, &a, &b, first, last, in, rank, scale] {
      for (std::size_t i = first; i < last; i++) {
        float* row = w.data() + i * in;
        const float* brow = b.data() + i * rank;
        for (std::size_t r = 0; r < rank; r++) {
          const float factor = scale * brow[r];
          const float* arow = a.data() + r * in;
          for (std::size_t j = 0; j < in; j++) {
            row[j] += factor * arow[j];
          }
        }
      }
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }
}

// Stages one MERT attention projection with the SheetSage2 LoRA terms merged
// in: the adapter tensor names are the projection names under `adapter.`. The
// released adapter has them for every projection, so a missing one throws.
void StageProjection(const SafetensorsFile& mert, const SafetensorsFile& head,
                     WeightStore* store, std::string_view name,
                     std::size_t out, std::size_t in, std::size_t rank,
                     float scale, bool bf16) {
  const std::string weight = std::string(name) + ".weight";
  std::vector<float> w = ReadHost(mert, weight, {out, in});
  const std::string adapter = "adapter." + std::string(name);
  const std::vector<float> a =
      ReadHost(head, adapter + ".lora_A.weight", {rank, in});
  const std::vector<float> b =
      ReadHost(head, adapter + ".lora_B.weight", {out, rank});
  MergeLora(w, a, b, out, in, rank, scale);
  StageMatrix(store, weight, std::move(w), bf16);
  Stage(mert, store, std::string(name) + ".bias", {out});
}

const float* Require(const WeightStore& store, std::string_view name) {
  const float* value = store.Device(name);
  if (value == nullptr) {
    throw std::invalid_argument("SheetSage2 checkpoint is missing " +
                                std::string(name));
  }
  return value;
}

}  // namespace

WeightStore::~WeightStore() {
  if (device_ != nullptr) {
    (void)hipFree(device_);
  }
}

void WeightStore::Stage(std::string name, std::vector<float> values) {
  const std::size_t offset = blob_.size();
  blob_.insert(blob_.end(), values.begin(), values.end());
  entries_[std::move(name)] = Entry{offset, values.size()};
}

void WeightStore::StageBf16(std::string name, std::span<const float> values) {
  std::vector<float> packed((values.size() + 1) / 2);
  auto* bytes = reinterpret_cast<std::byte*>(packed.data());
  for (std::size_t i = 0; i < values.size(); i++) {
    const std::uint16_t bits = Bf16FromFloat(values[i]);
    std::memcpy(bytes + i * sizeof(bits), &bits, sizeof(bits));
  }
  Stage(std::move(name), std::move(packed));
}

std::span<const float> WeightStore::Host(std::string_view name) const {
  const auto found = entries_.find(name);
  if (found == entries_.end()) {
    return {};
  }
  return {blob_.data() + found->second.offset, found->second.count};
}

void WeightStore::Upload(std::string* error) {
  if (device_ != nullptr) {
    return;
  }
  const std::size_t bytes = blob_.size() * sizeof(float);
  if (bytes != 0) {
    if (hipMalloc(&device_, bytes) != hipSuccess) {
      if (error != nullptr) {
        *error = "SheetSage2 hipMalloc of the weights failed";
      }
      return;
    }
    if (hipMemcpy(device_, blob_.data(), bytes, hipMemcpyHostToDevice) !=
        hipSuccess) {
      if (error != nullptr) {
        *error = "SheetSage2 hipMemcpy of the weights failed";
      }
      return;
    }
  }
  std::vector<float>().swap(blob_);
}

const float* WeightStore::Device(std::string_view name) const {
  const auto found = entries_.find(name);
  if (found == entries_.end() || device_ == nullptr) {
    return nullptr;
  }
  return static_cast<const float*>(device_) + found->second.offset;
}

std::size_t StagedFloats(const SafetensorsFile& mert,
                         const SafetensorsFile& head) {
  std::size_t bytes = 0;
  for (const auto& [name, tensor] : mert.tensors()) {
    if (!name.starts_with("feature_extractor."))
      bytes += tensor.bytes;
  }
  for (const auto& [name, tensor] : head.tensors()) {
    if (!name.starts_with("adapter."))
      bytes += tensor.bytes;
  }
  return bytes / sizeof(float);
}

bool LoadMert(const SafetensorsFile& mert, const SafetensorsFile& head,
              const MertConfig& config, float lora_scale,
              std::size_t lora_rank, WeightStore* store,
              MelTables* mel_tables, std::string* error, bool bf16) {
  try {
    const auto stage_matrix =
        [&](const std::string& name,
            std::initializer_list<std::uint64_t> shape) {
          StageMatrix(store, name, ReadHost(mert, name, shape), bf16);
        };
    const std::size_t hidden = config.hidden;
    const std::size_t inter = config.intermediate;
    const std::size_t mel_bins = config.mel_bins;
    const std::size_t bins = config.n_fft / 2 + 1;

    mel_tables->window =
        ReadHost(mert, "feature_extractor.spectrogram.window", {config.win});
    mel_tables->fb = ReadHost(mert, "feature_extractor.mel_scale.fb",
                              {bins, mel_bins});
    mel_tables->mean =
        ReadHost(mert, "feature_extractor.mel_mean", {mel_bins});
    mel_tables->scale =
        ReadHost(mert, "feature_extractor.mel_std", {mel_bins});
    PrepareMelTables(mel_tables);

    for (std::size_t i = 0; i < 3; i++) {
      const std::string block = "subsampling_module." + std::to_string(i);
      const std::size_t in =
          i == 0 ? mel_bins : config.subsampling_channels[i - 1];
      const std::size_t out = config.subsampling_channels[i];
      if (i > 0) {
        Stage(mert, store, block + ".resampling_layer.0.weight", {in});
        Stage(mert, store, block + ".resampling_layer.0.bias", {in});
        Stage(mert, store, block + ".resampling_layer.2.bias", {out});
        // The kernel [out][in][2] becomes [out][2 * in] with the pair index
        // outer, the layout the frame-major pair view reads.
        const std::vector<float> kernel = ReadHost(
            mert, block + ".resampling_layer.2.weight", {out, in, 2});
        std::vector<float> permuted(out * 2 * in);
        for (std::size_t co = 0; co < out; co++) {
          for (std::size_t ci = 0; ci < in; ci++) {
            for (std::size_t p = 0; p < 2; p++) {
              permuted[co * 2 * in + p * in + ci] =
                  kernel[co * in * 2 + ci * 2 + p];
            }
          }
        }
        StageMatrix(store, block + ".resampling_layer.2.weight",
                    std::move(permuted), bf16);
      }
      for (std::size_t d = 0;
           d < static_cast<std::size_t>(config.subsampling_depths[i]); d++) {
        const std::string layer =
            block + ".convnext_layers." + std::to_string(d);
        const std::size_t wide = 4 * out;
        Stage(mert, store, layer + ".depthwise_block.1.weight",
              {out, 1, 7});
        Stage(mert, store, layer + ".depthwise_block.1.bias", {out});
        Stage(mert, store, layer + ".pointwise_block.0.weight", {out});
        Stage(mert, store, layer + ".pointwise_block.0.bias", {out});
        stage_matrix(layer + ".pointwise_block.1.weight", {wide, out});
        Stage(mert, store, layer + ".pointwise_block.1.bias", {wide});
        Stage(mert, store, layer + ".pointwise_block.3.weight", {1, 1, wide});
        Stage(mert, store, layer + ".pointwise_block.3.bias", {1, 1, wide});
        stage_matrix(layer + ".pointwise_block.4.weight", {out, wide});
        Stage(mert, store, layer + ".pointwise_block.4.bias", {out});
      }
    }

    for (std::size_t l = 0; l < 24; l++) {
      const std::string layer = "layers." + std::to_string(l);
      Stage(mert, store, layer + ".ffn1_layer_norm.weight", {hidden});
      Stage(mert, store, layer + ".ffn1_layer_norm.bias", {hidden});
      stage_matrix(layer + ".ffn1.w_1.weight", {inter, hidden});
      Stage(mert, store, layer + ".ffn1.w_1.bias", {inter});
      stage_matrix(layer + ".ffn1.w_2.weight", {hidden, inter});
      Stage(mert, store, layer + ".ffn1.w_2.bias", {hidden});
      Stage(mert, store, layer + ".attn_layer_norm.weight", {hidden});
      Stage(mert, store, layer + ".attn_layer_norm.bias", {hidden});
      for (const char* projection :
           {"query_proj", "key_proj", "value_proj", "out_proj"}) {
        StageProjection(mert, head, store, layer + ".attn." + projection,
                        hidden, hidden, lora_rank, lora_scale, bf16);
      }
      Stage(mert, store, layer + ".conv_module.layer_norm.weight",
            {hidden});
      Stage(mert, store, layer + ".conv_module.layer_norm.bias", {hidden});
      stage_matrix(layer + ".conv_module.conv_block.1.weight",
                   {2 * hidden, hidden, 1});
      Stage(mert, store, layer + ".conv_module.conv_block.3.weight",
            {hidden, 1, config.depthwise_kernel});
      Stage(mert, store, layer + ".conv_module.conv_block.4.1.weight",
            {hidden});
      Stage(mert, store, layer + ".conv_module.conv_block.4.1.bias",
            {hidden});
      stage_matrix(layer + ".conv_module.conv_block.6.weight",
                   {hidden, hidden, 1});
      Stage(mert, store, layer + ".ffn2_layer_norm.weight", {hidden});
      Stage(mert, store, layer + ".ffn2_layer_norm.bias", {hidden});
      stage_matrix(layer + ".ffn2.w_1.weight", {inter, hidden});
      Stage(mert, store, layer + ".ffn2.w_1.bias", {inter});
      stage_matrix(layer + ".ffn2.w_2.weight", {hidden, inter});
      Stage(mert, store, layer + ".ffn2.w_2.bias", {hidden});
      Stage(mert, store, layer + ".final_layer_norm.weight", {hidden});
      Stage(mert, store, layer + ".final_layer_norm.bias", {hidden});
    }
    return true;
  } catch (const std::exception& exception) {
    if (error != nullptr) {
      *error = exception.what();
    }
    return false;
  }
}

bool LoadHead(const SafetensorsFile& head, const HeadConfig& config,
              const MertConfig& encoder, WeightStore* store,
              std::string* error) {
  try {
    const std::size_t hidden = config.hidden;
    const std::size_t vocabulary = config.vocabulary;
    Stage(head, store, "token_embedding.weight", {vocabulary, hidden});
    Stage(head, store, "decoder.embed_positions.weight",
          {config.max_output_tokens + 2, hidden});
    Stage(head, store, "decoder.layernorm_embedding.weight", {hidden});
    Stage(head, store, "decoder.layernorm_embedding.bias", {hidden});
    for (std::size_t l = 0; l < 6; l++) {
      const std::string layer = "decoder.layers." + std::to_string(l);
      for (const char* attention : {"self_attn", "encoder_attn"}) {
        for (const char* projection : {"q_proj", "k_proj", "v_proj",
                                       "out_proj"}) {
          Stage(head, store,
                layer + "." + attention + "." + projection + ".weight",
                {hidden, hidden});
          Stage(head, store,
                layer + "." + attention + "." + projection + ".bias",
                {hidden});
        }
      }
      Stage(head, store, layer + ".self_attn_layer_norm.weight", {hidden});
      Stage(head, store, layer + ".self_attn_layer_norm.bias", {hidden});
      Stage(head, store, layer + ".encoder_attn_layer_norm.weight",
            {hidden});
      Stage(head, store, layer + ".encoder_attn_layer_norm.bias", {hidden});
      Stage(head, store, layer + ".fc1.weight", {config.intermediate,
                                                 hidden});
      Stage(head, store, layer + ".fc1.bias", {config.intermediate});
      Stage(head, store, layer + ".fc2.weight",
            {hidden, config.intermediate});
      Stage(head, store, layer + ".fc2.bias", {hidden});
      Stage(head, store, layer + ".final_layer_norm.weight", {hidden});
      Stage(head, store, layer + ".final_layer_norm.bias", {hidden});
    }
    Stage(head, store, "encoder_projection.weight",
          {hidden, encoder.hidden});
    Stage(head, store, "encoder_projection.bias", {hidden});
    Stage(head, store, "layer_weight", {25});
    return true;
  } catch (const std::exception& exception) {
    if (error != nullptr) {
      *error = exception.what();
    }
    return false;
  }
}

MertWeights BindMert(const WeightStore& store, const MertConfig& config) {
  MertWeights weights;
  for (std::size_t i = 0; i < 3; i++) {
    const std::string block = "subsampling_module." + std::to_string(i);
    if (i > 0) {
      weights.sub[i].rs_ln_w =
          Require(store, block + ".resampling_layer.0.weight");
      weights.sub[i].rs_ln_b =
          Require(store, block + ".resampling_layer.0.bias");
      weights.sub[i].rs_w =
          Require(store, block + ".resampling_layer.2.weight");
      weights.sub[i].rs_b =
          Require(store, block + ".resampling_layer.2.bias");
    }
    for (std::size_t d = 0;
         d < static_cast<std::size_t>(config.subsampling_depths[i]); d++) {
      const std::string layer =
          block + ".convnext_layers." + std::to_string(d);
      MertConvNextWeights& block_w = weights.sub[i].layers[d];
      block_w.dw_w = Require(store, layer + ".depthwise_block.1.weight");
      block_w.dw_b = Require(store, layer + ".depthwise_block.1.bias");
      block_w.ln_w = Require(store, layer + ".pointwise_block.0.weight");
      block_w.ln_b = Require(store, layer + ".pointwise_block.0.bias");
      block_w.up_w = Require(store, layer + ".pointwise_block.1.weight");
      block_w.up_b = Require(store, layer + ".pointwise_block.1.bias");
      block_w.grn_w = Require(store, layer + ".pointwise_block.3.weight");
      block_w.grn_b = Require(store, layer + ".pointwise_block.3.bias");
      block_w.down_w = Require(store, layer + ".pointwise_block.4.weight");
      block_w.down_b = Require(store, layer + ".pointwise_block.4.bias");
    }
  }
  for (std::size_t l = 0; l < 24; l++) {
    const std::string layer = "layers." + std::to_string(l);
    MertLayerWeights& weights_l = weights.layers[l];
    weights_l.ffn1_ln_w = Require(store, layer + ".ffn1_layer_norm.weight");
    weights_l.ffn1_ln_b = Require(store, layer + ".ffn1_layer_norm.bias");
    weights_l.ffn1_w1 = Require(store, layer + ".ffn1.w_1.weight");
    weights_l.ffn1_b1 = Require(store, layer + ".ffn1.w_1.bias");
    weights_l.ffn1_w2 = Require(store, layer + ".ffn1.w_2.weight");
    weights_l.ffn1_b2 = Require(store, layer + ".ffn1.w_2.bias");
    weights_l.attn_ln_w = Require(store, layer + ".attn_layer_norm.weight");
    weights_l.attn_ln_b = Require(store, layer + ".attn_layer_norm.bias");
    weights_l.q_w = Require(store, layer + ".attn.query_proj.weight");
    weights_l.q_b = Require(store, layer + ".attn.query_proj.bias");
    weights_l.k_w = Require(store, layer + ".attn.key_proj.weight");
    weights_l.k_b = Require(store, layer + ".attn.key_proj.bias");
    weights_l.v_w = Require(store, layer + ".attn.value_proj.weight");
    weights_l.v_b = Require(store, layer + ".attn.value_proj.bias");
    weights_l.o_w = Require(store, layer + ".attn.out_proj.weight");
    weights_l.o_b = Require(store, layer + ".attn.out_proj.bias");
    weights_l.conv_ln_w = Require(store, layer + ".conv_module.layer_norm.weight");
    weights_l.conv_ln_b = Require(store, layer + ".conv_module.layer_norm.bias");
    weights_l.conv_pw1 =
        Require(store, layer + ".conv_module.conv_block.1.weight");
    weights_l.conv_dw =
        Require(store, layer + ".conv_module.conv_block.3.weight");
    weights_l.conv_dw_ln_w =
        Require(store, layer + ".conv_module.conv_block.4.1.weight");
    weights_l.conv_dw_ln_b =
        Require(store, layer + ".conv_module.conv_block.4.1.bias");
    weights_l.conv_pw2 =
        Require(store, layer + ".conv_module.conv_block.6.weight");
    weights_l.ffn2_ln_w = Require(store, layer + ".ffn2_layer_norm.weight");
    weights_l.ffn2_ln_b = Require(store, layer + ".ffn2_layer_norm.bias");
    weights_l.ffn2_w1 = Require(store, layer + ".ffn2.w_1.weight");
    weights_l.ffn2_b1 = Require(store, layer + ".ffn2.w_1.bias");
    weights_l.ffn2_w2 = Require(store, layer + ".ffn2.w_2.weight");
    weights_l.ffn2_b2 = Require(store, layer + ".ffn2.w_2.bias");
    weights_l.final_ln_w = Require(store, layer + ".final_layer_norm.weight");
    weights_l.final_ln_b = Require(store, layer + ".final_layer_norm.bias");
  }
  return weights;
}

HeadWeights BindHead(const WeightStore& store) {
  HeadWeights weights;
  weights.embed = Require(store, "token_embedding.weight");
  weights.positions = Require(store, "decoder.embed_positions.weight");
  weights.emb_ln_w = Require(store, "decoder.layernorm_embedding.weight");
  weights.emb_ln_b = Require(store, "decoder.layernorm_embedding.bias");
  for (std::size_t l = 0; l < 6; l++) {
    const std::string layer = "decoder.layers." + std::to_string(l);
    DecoderLayerWeights& layer_w = weights.layers[l];
    const char* const names[2][4] = {
        {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
         "self_attn.out_proj"},
        {"encoder_attn.q_proj", "encoder_attn.k_proj", "encoder_attn.v_proj",
         "encoder_attn.out_proj"}};
    const float** target[2][4] = {
        {&layer_w.sa_q_w, &layer_w.sa_k_w, &layer_w.sa_v_w,
         &layer_w.sa_o_w},
        {&layer_w.ca_q_w, &layer_w.ca_k_w, &layer_w.ca_v_w,
         &layer_w.ca_o_w}};
    const float** bias_target[2][4] = {
        {&layer_w.sa_q_b, &layer_w.sa_k_b, &layer_w.sa_v_b,
         &layer_w.sa_o_b},
        {&layer_w.ca_q_b, &layer_w.ca_k_b, &layer_w.ca_v_b,
         &layer_w.ca_o_b}};
    for (int a = 0; a < 2; a++) {
      for (int p = 0; p < 4; p++) {
        *target[a][p] = Require(store, layer + "." + names[a][p] + ".weight");
        *bias_target[a][p] =
            Require(store, layer + "." + names[a][p] + ".bias");
      }
    }
    layer_w.sa_ln_w = Require(store, layer + ".self_attn_layer_norm.weight");
    layer_w.sa_ln_b = Require(store, layer + ".self_attn_layer_norm.bias");
    layer_w.ca_ln_w =
        Require(store, layer + ".encoder_attn_layer_norm.weight");
    layer_w.ca_ln_b =
        Require(store, layer + ".encoder_attn_layer_norm.bias");
    layer_w.fc1_w = Require(store, layer + ".fc1.weight");
    layer_w.fc1_b = Require(store, layer + ".fc1.bias");
    layer_w.fc2_w = Require(store, layer + ".fc2.weight");
    layer_w.fc2_b = Require(store, layer + ".fc2.bias");
    layer_w.final_ln_w = Require(store, layer + ".final_layer_norm.weight");
    layer_w.final_ln_b = Require(store, layer + ".final_layer_norm.bias");
  }
  weights.proj_w = Require(store, "encoder_projection.weight");
  weights.proj_b = Require(store, "encoder_projection.bias");
  weights.layer_weight = Require(store, "layer_weight");
  return weights;
}

}  // namespace gufo::models::sheetsage2::hip
#ifndef GUFO_MODELS_SHEETSAGE2_HIP_RUNTIME_HPP_
#define GUFO_MODELS_SHEETSAGE2_HIP_RUNTIME_HPP_

#include <gufo/ext/asr.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gufo::models::sheetsage2::hip {

/// Startup choices of the runtime.
struct RuntimeOptions {
  /// Leaves the chord symbols out of the score; both melodies stay.
  bool melody_only{false};
  /// Runs the encoder's weight projections in BF16 instead of FP32. Attention
  /// scores, norms and the decoder stay FP32.
  bool bf16{false};
};

/// The SheetSage2 transcription runtime: the bundled MERT-v2-FullSong encoder
/// and the notation head, FP32 end to end on HIP, mirroring the verified
/// reference graph and the official Python model. One instance owns the
/// weights, the activation arena and the stream; Transcribe runs whole songs
/// through it.
class SheetSage2Runtime {
 public:
  /// Loads both checkpoints, merges the LoRA terms into the encoder
  /// projections, uploads the arena and binds the stream. `mert_root` may be
  /// empty, in which case the encoder is resolved from the model directory.
  [[nodiscard]] static std::unique_ptr<SheetSage2Runtime> Create(
      const std::string& model_root, const std::string& mert_root,
      std::string* error, const RuntimeOptions& options = {});
  ~SheetSage2Runtime();

  SheetSage2Runtime(const SheetSage2Runtime&) = delete;
  SheetSage2Runtime& operator=(const SheetSage2Runtime&) = delete;

  /// One 24 kHz mono song becomes its ABC score. Windows of the model length
  /// with the overlap and lookahead of the reference, each window prefixed
  /// with the re-encoded events of the overlap, the accepted events stitched
  /// in time order. The result also carries the sections as segments and the
  /// events as raw model text. A song without a valid score or cut by the
  /// token limit succeeds with `incomplete` set and the reason.
  bool Transcribe(const ext::TranscriptionRequest& request,
                  const ext::CancellationCheck& is_cancelled,
                  ext::TranscriptionResult* result, std::string* error);

  /// The per-window token cap a request that names none gets: the released
  /// budget of one window.
  [[nodiscard]] std::size_t DefaultNewTokens() const;
  /// The largest per-window cap an HTTP request may ask for.
  [[nodiscard]] std::size_t MaximumNewTokens() const;
  /// The longest song the windowing models.
  [[nodiscard]] std::uint64_t MaximumAudioSeconds() const;
  /// The rate the whole pipeline reads.
  [[nodiscard]] std::uint32_t InputSampleRate() const;

  /// Verification seam for the oracle test: encodes one window from
  /// frame-major mel features [t_mel][mel_bins] and copies out the projected
  /// [t_frames][hidden] memory the decoder reads. Transcription never calls
  /// it; it exists so the encoder stage can be staged against the official
  /// Python path on its own.
  bool EncodeForVerification(const std::vector<float>& mel,
                             std::vector<float>* memory, std::string* error);

 private:
  SheetSage2Runtime() = default;
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::sheetsage2::hip

#endif  // GUFO_MODELS_SHEETSAGE2_HIP_RUNTIME_HPP_
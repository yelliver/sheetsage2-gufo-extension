#ifndef GUFO_MODELS_SHEETSAGE2_CONFIG_HPP_
#define GUFO_MODELS_SHEETSAGE2_CONFIG_HPP_

#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace gufo::models::sheetsage2 {

/// The released SheetSage2 notation head; anything else is rejected at load.
/// Every value here is checked against config.json, which pins the released
/// m-a-p/SheetSage2 adapter over the m-a-p/MERT-v2-FullSong encoder.
struct HeadConfig {
  std::size_t hidden{512};
  std::size_t decoder_layers{6};
  std::size_t heads{8};
  std::size_t intermediate{2048};
  std::size_t vocabulary{31678};
  std::size_t max_output_tokens{5120};
  /// Notation time grid: 100 steps per second.
  std::int32_t time_hz{100};
  /// One transcription window, in seconds of audio.
  double window_seconds{300.0};
  /// Audio sample rate of the whole pipeline.
  std::uint32_t sample_rate{24000};
  /// LoRA merge scale of the adapted encoder projections: alpha / rank.
  float lora_scale{2.0F};
  std::size_t lora_alpha{128};
  std::size_t lora_rank{64};
  /// The tokenizer sidecar the tables were extracted and verified against.
  std::string tokenizer_fingerprint{"5ba3325af0344c7f"};
  std::string tokenizer_schema{"v1"};
  std::uint32_t pad_token{0};
  std::uint32_t sos_token{1};
  std::uint32_t eos_token{2};
};

/// The bundled MERT-v2-FullSong encoder; its released shape only.
struct MertConfig {
  std::size_t hidden{1024};
  std::size_t layers{24};
  std::size_t heads{16};
  std::size_t intermediate{4096};
  std::size_t mel_bins{128};
  std::size_t n_fft{2048};
  std::size_t hop{240};
  std::size_t win{2048};
  std::size_t depthwise_kernel{31};
  std::array<int, 3> subsampling_depths{3, 4, 5};
  std::array<std::size_t, 3> subsampling_channels{128, 512, 1024};
  float rope_base{10000.0F};
  float layer_norm_epsilon{1e-5F};
  float subsampling_layer_norm_epsilon{1e-6F};
  /// Shortest input the encoder accepts, in samples.
  std::size_t minimum_input_samples{1025};
  /// Longest input the encoder models, in seconds.
  double context_seconds{360.0};
  /// Output frames per second and samples per frame.
  double frame_rate{25.0};
  std::size_t samples_per_frame{960};
  std::uint32_t sample_rate{24000};
};

/// The two directories a transcription loads from.
struct ModelPaths {
  std::filesystem::path model;
  std::filesystem::path mert;
};

/// True when `root` is a SheetSage2 checkpoint directory.
[[nodiscard]] bool IsSheetSage2Directory(const std::filesystem::path& root);
/// True when `root` is a MERT-v2-FullSong checkpoint directory.
[[nodiscard]] bool IsMertDirectory(const std::filesystem::path& root);

/// Resolves the model and encoder directories. `gufo model install` puts the
/// encoder in mert/; a Hugging Face download beside the model is a sibling
/// MERT-v2-FullSong. `mert_root` (--mert-model) wins over both.
[[nodiscard]] std::optional<ModelPaths> ResolveSheetSage2Paths(
    const std::filesystem::path& root,
    const std::filesystem::path& mert_root, std::string* error);

/// Parses and shape-checks config.json. Fails on anything but the released
/// SheetSage2 adapter over the released MERT-v2-FullSong encoder.
[[nodiscard]] bool LoadSheetSage2Config(const std::filesystem::path& model_root,
                                        HeadConfig* head, MertConfig* mert,
                                        std::string* error);

}  // namespace gufo::models::sheetsage2

#endif  // GUFO_MODELS_SHEETSAGE2_CONFIG_HPP_
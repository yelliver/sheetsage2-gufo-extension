#include "config.hpp"

#include <cmath>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <system_error>
#include <vector>

namespace gufo::models::sheetsage2 {
namespace {

std::optional<json::Value> ReadJson(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    return std::nullopt;
  const std::string text((std::istreambuf_iterator<char>(input)),
                         std::istreambuf_iterator<char>());
  try {
    json::Value value = json::parse(text);
    if (!value.is_object())
      return std::nullopt;
    return value;
  } catch (...) {
    return std::nullopt;
  }
}

bool IsFile(const std::filesystem::path& path) {
  std::error_code error;
  return std::filesystem::is_regular_file(path, error);
}

bool Fail(std::string* error, std::string message) {
  if (error != nullptr)
    *error = std::move(message);
  return false;
}

// The directory that holds `root`. A trailing separator or a dot names the
// same directory, but parent_path() alone would return `root` itself.
std::filesystem::path ParentDirectory(const std::filesystem::path& root) {
  std::error_code error;
  std::filesystem::path path = std::filesystem::absolute(root, error);
  if (error)
    path = root;
  path = path.lexically_normal();
  if (!path.has_filename())
    path = path.parent_path();
  return path.parent_path();
}

std::vector<std::size_t> Sizes(const json::Value* array) {
  std::vector<std::size_t> result;
  if (array != nullptr && array->is_array()) {
    for (const auto& item : array->items())
      result.push_back(static_cast<std::size_t>(item.as_size(0)));
  }
  return result;
}

}  // namespace

bool IsSheetSage2Directory(const std::filesystem::path& root) {
  const auto config = ReadJson(root / "config.json");
  return config && config->member_str("model_type") == "sheetsage2" &&
         IsFile(root / "model.safetensors");
}

bool IsMertDirectory(const std::filesystem::path& root) {
  const auto config = ReadJson(root / "config.json");
  return config && config->member_str("model_type") == "mert2" &&
         IsFile(root / "model.safetensors");
}

std::optional<ModelPaths> ResolveSheetSage2Paths(
    const std::filesystem::path& root, const std::filesystem::path& mert_root,
    std::string* error) {
  if (!IsSheetSage2Directory(root)) {
    Fail(error, "not a SheetSage2 model directory: " + root.string());
    return std::nullopt;
  }
  ModelPaths paths{root, {}};
  // `gufo model install` puts the encoder in mert/; a Hugging Face download
  // beside the model is a sibling MERT-v2-FullSong.
  paths.mert = IsMertDirectory(root / "mert") ? root / "mert"
                                              : ParentDirectory(root) / "MERT-v2-FullSong";
  if (!mert_root.empty())
    paths.mert = mert_root;
  if (!IsMertDirectory(paths.mert)) {
    Fail(error, "MERT-v2-FullSong encoder not found at " + paths.mert.string() +
                    "; pass --mert-model DIR");
    return std::nullopt;
  }
  return paths;
}

bool LoadSheetSage2Config(const std::filesystem::path& model_root,
                          HeadConfig* head, MertConfig* mert,
                          std::string* error) {
  const auto value = ReadJson(model_root / "config.json");
  if (!value || value->member_str("model_type") != "sheetsage2")
    return Fail(error, "invalid SheetSage2 config.json");

  HeadConfig released;
  const auto size = [&](const char* key) { return value->member_size(key, 0); };
  if (size("hidden_size") != released.hidden ||
      size("decoder_layers") != released.decoder_layers ||
      size("num_attention_heads") != released.heads ||
      size("intermediate_size") != released.intermediate ||
      size("vocab_size") != released.vocabulary ||
      size("max_output_seq_len") != released.max_output_tokens ||
      size("time_hz") != static_cast<std::size_t>(released.time_hz) ||
      value->member_double("input_audio_length", 0.0) != released.window_seconds ||
      size("sampling_rate") != released.sample_rate ||
      size("lora_alpha") != released.lora_alpha ||
      size("lora_rank") != released.lora_rank ||
      value->member_str("tokenizer_fingerprint") != released.tokenizer_fingerprint ||
      value->member_str("tokenizer_schema_version") != released.tokenizer_schema ||
      value->member_str("weights_format", "") != "adapter" ||
      size("pad_token_id") != released.pad_token ||
      size("bos_token_id") != released.sos_token ||
      size("eos_token_id") != released.eos_token)
    return Fail(error, "unsupported SheetSage2 head shape in config.json");
  *head = released;
  if (head->lora_rank == 0)
    return Fail(error, "invalid SheetSage2 lora_rank");
  head->lora_scale =
      static_cast<float>(head->lora_alpha) / static_cast<float>(head->lora_rank);

  const auto backbone = value->find("backbone_config");
  if (backbone == nullptr || !backbone->is_object() ||
      backbone->member_str("model_type") != "mert2")
    return Fail(error, "SheetSage2 config has no MERT-v2 backbone_config");
  MertConfig encoder;
  const auto back_size = [&](const char* key) {
    return backbone->member_size(key, 0);
  };
  if (back_size("hidden_size") != encoder.hidden ||
      back_size("num_hidden_layers") != encoder.layers ||
      back_size("num_attention_heads") != encoder.heads ||
      back_size("intermediate_size") != encoder.intermediate ||
      back_size("num_mel_bins") != encoder.mel_bins ||
      back_size("n_fft") != encoder.n_fft ||
      back_size("hop_length") != encoder.hop ||
      back_size("win_length") != encoder.win ||
      back_size("conv_depthwise_kernel_size") != encoder.depthwise_kernel ||
      back_size("minimum_input_samples") != encoder.minimum_input_samples ||
      back_size("inputs_to_logits_ratio") != encoder.samples_per_frame ||
      back_size("sampling_rate") != encoder.sample_rate ||
      backbone->member_double("context_seconds", 0.0) != encoder.context_seconds ||
      backbone->member_double("frame_rate", 0.0) != encoder.frame_rate)
    return Fail(error, "unsupported MERT-v2-FullSong shape in backbone_config");
  const auto depths = Sizes(backbone->find("subsampling_depths"));
  const auto channels = Sizes(backbone->find("subsampling_channels"));
  if (depths.size() != encoder.subsampling_depths.size() ||
      channels.size() != encoder.subsampling_channels.size())
    return Fail(error, "unsupported MERT-v2 subsampling layout");
  for (std::size_t i = 0; i < depths.size(); ++i) {
    if (depths[i] != static_cast<std::size_t>(encoder.subsampling_depths[i]))
      return Fail(error, "unsupported MERT-v2 subsampling depths");
    encoder.subsampling_channels[i] = channels[i];
  }
  encoder.rope_base = static_cast<float>(
      backbone->member_double("rotary_embedding_base", 10000.0));
  encoder.layer_norm_epsilon = static_cast<float>(
      backbone->member_double("layer_norm_eps", 1e-5));
  encoder.subsampling_layer_norm_epsilon = static_cast<float>(
      backbone->member_double("subsampling_layer_norm_eps", 1e-6));
  if (!std::isfinite(encoder.rope_base) || encoder.rope_base <= 0.0F ||
      !std::isfinite(encoder.layer_norm_epsilon) ||
      encoder.layer_norm_epsilon <= 0.0F ||
      !std::isfinite(encoder.subsampling_layer_norm_epsilon) ||
      encoder.subsampling_layer_norm_epsilon <= 0.0F)
    return Fail(error, "invalid MERT-v2 normalization constants");
  *mert = encoder;
  return true;
}

}  // namespace gufo::models::sheetsage2
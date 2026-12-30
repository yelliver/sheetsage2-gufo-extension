// Stage oracles against the pinned upstream path
// (reference/run_official.py): the task prefix, the mel frontend, the
// encoder memory and, end to end, the grammar-constrained token sequence and
// the ABC it renders. The released model decodes greedily, so the tokens and
// the score must match exactly; the float stages carry CPU/GPU rounding and
// gate on cosine similarity.
//
// SHEETSAGE2_ORACLE_DIR holds the oracle's .npy/.json outputs and input.wav;
// SHEETSAGE2_MODEL_DIR the SheetSage2 checkpoint; SHEETSAGE2_MERT_DIR the MERT
// encoder when it does not sit beside it. Without them the test skips (77).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <iterator>
#include <span>
#include <string>
#include <vector>

#include "audio.hpp"
#include "config.hpp"
#include "grammar.hpp"
#include "hip/mel.hpp"
#include "hip/runtime.hpp"
#include "hip/weights.hpp"
#include "safetensors.hpp"
#include "tokenizer.hpp"
#include "tests/support/model_path.hpp"

namespace fs = std::filesystem;
namespace sheetsage2 = gufo::models::sheetsage2;

namespace {

int failures = 0;

// Enough digits to compare runs, not only to pass the thresholds.
std::string Digits(double value) {
  char text[32];
  std::snprintf(text, sizeof(text), "%.7g", value);
  return text;
}

void Expect(bool condition, const std::string& message) {
  std::cout << (condition ? "ok   " : "FAIL ") << message << '\n';
  if (!condition)
    ++failures;
}

std::string ReadFile(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(input),
          std::istreambuf_iterator<char>()};
}

// Minimal .npy reader for little-endian <f4 and <i4 arrays.
template<typename T>
std::vector<T> ReadNpy(const fs::path& path, std::vector<std::size_t>* shape) {
  const std::string bytes = ReadFile(path);
  if (bytes.size() < 10 || bytes.compare(0, 6, "\x93NUMPY") != 0)
    throw std::runtime_error("not an npy file: " + path.string());
  const std::size_t header =
      static_cast<unsigned char>(bytes[8]) |
      (static_cast<std::size_t>(static_cast<unsigned char>(bytes[9])) << 8U);
  const std::string dict = bytes.substr(10, header);
  const std::string want =
      sizeof(T) == 4 && std::is_floating_point_v<T> ? "'<f4'" : "'<i4'";
  if (dict.find(want) == std::string::npos)
    throw std::runtime_error("unexpected npy dtype in " + path.string());
  shape->clear();
  const std::size_t open = dict.find('(');
  const std::size_t close = dict.find(')');
  std::size_t count = 1;
  for (std::size_t i = open + 1; i < close;) {
    while (i < close && (dict[i] < '0' || dict[i] > '9'))
      ++i;
    if (i >= close)
      break;
    std::size_t value = 0;
    while (i < close && dict[i] >= '0' && dict[i] <= '9')
      value = value * 10 + static_cast<std::size_t>(dict[i++] - '0');
    shape->push_back(value);
    count *= value;
  }
  std::vector<T> data(count);
  std::memcpy(data.data(), bytes.data() + 10 + header, count * sizeof(T));
  return data;
}

double Cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0, na = 0, nb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  return dot / std::sqrt(na * nb);
}

// The score comparison ignores trailing blanks and empty tail lines, the way
// a renderer's line endings vary; every other character must agree.
std::vector<std::string> ScoreLines(const std::string& text) {
  std::vector<std::string> lines;
  std::string line;
  for (const char c : text) {
    if (c == '\n') {
      while (!line.empty() && (line.back() == ' ' || line.back() == '\r'))
        line.pop_back();
      lines.push_back(line);
      line.clear();
    } else {
      line.push_back(c);
    }
  }
  if (!line.empty())
    lines.push_back(line);
  while (!lines.empty() && lines.back().empty())
    lines.pop_back();
  return lines;
}

}  // namespace

int main() {
  const char* oracle_env = std::getenv("SHEETSAGE2_ORACLE_DIR");
  const fs::path model =
      gufo::testing::ModelPath("sheetsage2", "SHEETSAGE2_MODEL_DIR");
  if (oracle_env == nullptr || model.empty()) {
    std::cout << "SKIP: set SHEETSAGE2_ORACLE_DIR, and GUFO_MODELS_DIR or "
                 "SHEETSAGE2_MODEL_DIR\n";
    return 77;
  }
  const fs::path oracle(oracle_env);
  const char* mert_env = std::getenv("SHEETSAGE2_MERT_DIR");
  const std::string mert_root = mert_env != nullptr ? mert_env : "";
  try {
    std::string error;
    auto meta = gufo::json::parse(ReadFile(oracle / "meta.json"));
    std::cout << "     oracle: torch " << meta.member_str("torch") << ", "
              << "transformers " << meta.member_str("transformers") << ", "
              << meta.member_double("duration_seconds") << "s audio\n";
    const std::size_t n_prefix = meta.member_size("n_prefix");

    // The audio both sides read: the oracle's own copy, decoded the way
    // Transcribe decodes it.
    const std::string wav = ReadFile(oracle / "input.wav");
    std::vector<float> audio;
    Expect(sheetsage2::LoadModelAudio(
               std::span<const std::byte>(
                   reinterpret_cast<const std::byte*>(wav.data()), wav.size()),
               &audio, &error),
           "the oracle audio decodes");
    if (failures != 0)
      return 1;

    // The task prefix against the official tokenizer's own ids.
    std::vector<std::size_t> shape;
    const std::vector<std::int32_t> prefix =
        ReadNpy<std::int32_t>(oracle / "prefix.npy", &shape);
    const std::vector<std::uint32_t> upstream_prefix(
        prefix.begin(), prefix.end());
    Expect(sheetsage2::TaskPrefix() == upstream_prefix,
           "the task prefix matches upstream");

    // The mel stage: the checkpoint's frontend tables through ComputeMel over
    // the one padded window, against the official mel frontend.
    const auto paths =
        sheetsage2::ResolveSheetSage2Paths(model, mert_root, &error);
    Expect(paths.has_value(), "the checkpoint paths resolve");
    if (!paths)
      return 1;
    sheetsage2::HeadConfig head;
    sheetsage2::MertConfig mert;
    Expect(sheetsage2::LoadSheetSage2Config(paths->model, &head, &mert, &error),
           "the config loads");
    auto head_file = sheetsage2::SafetensorsFile::Open(
        paths->model / "model.safetensors", &error);
    auto mert_file = sheetsage2::SafetensorsFile::Open(
        paths->mert / "model.safetensors", &error);
    Expect(head_file != nullptr && mert_file != nullptr,
           "both checkpoints open");
    if (!head_file || !mert_file)
      return 1;
    sheetsage2::hip::WeightStore store;
    sheetsage2::hip::MelTables mel_tables;
    Expect(sheetsage2::hip::LoadMert(*mert_file, *head_file, mert,
                                     head.lora_scale, head.lora_rank, &store,
                                     &mel_tables, &error),
           "the mel tables load");
    if (failures != 0)
      return 1;

    const std::size_t window = static_cast<std::size_t>(std::lround(
        head.window_seconds * static_cast<double>(head.sample_rate)));
    std::vector<float> padded(window, 0.0F);
    const std::size_t count = std::min(audio.size(), window);
    std::copy(audio.begin(), audio.begin() + static_cast<std::ptrdiff_t>(count),
              padded.begin());
    std::vector<float> mel;
    sheetsage2::hip::ComputeMel(mel_tables, mert.hop, padded.data(),
                                padded.size(), &mel);
    const std::vector<float> upstream_mel =
        ReadNpy<float>(oracle / "mel.npy", &shape);
    Expect(shape.size() == 2U && shape[1] == mert.mel_bins &&
               mel.size() == shape[0] * mert.mel_bins,
           "the mel shape agrees: " + std::to_string(mel.size()) + " vs " +
               std::to_string(upstream_mel.size()));
    if (shape.size() == 2U && shape[1] == mert.mel_bins &&
        mel.size() == upstream_mel.size()) {
      double worst = 0;
      std::size_t worst_row = 0;
      for (std::size_t row = 0; row < mel.size() / mert.mel_bins; ++row) {
        std::vector<float> a(mel.begin() + static_cast<std::ptrdiff_t>(row) *
                                            static_cast<std::ptrdiff_t>(mert.mel_bins),
                             mel.begin() +
                                 static_cast<std::ptrdiff_t>(row + 1) *
                                     static_cast<std::ptrdiff_t>(mert.mel_bins));
        std::vector<float> b(
            upstream_mel.begin() + static_cast<std::ptrdiff_t>(row) *
                                       static_cast<std::ptrdiff_t>(mert.mel_bins),
            upstream_mel.begin() +
                static_cast<std::ptrdiff_t>(row + 1) *
                    static_cast<std::ptrdiff_t>(mert.mel_bins));
        for (std::size_t i = 0; i < a.size(); ++i) {
          const double d = std::abs(static_cast<double>(a[i]) - b[i]);
          if (d > worst) {
            worst = d;
            worst_row = row;
          }
        }
      }
      std::cout << "     mel: worst abs diff " << Digits(worst) << " at frame "
                << worst_row << ", cosine "
                << Digits(Cosine(mel, upstream_mel)) << '\n';
      Expect(worst < 1e-2, "the mel frontend matches upstream");
    } else {
      ++failures;
    }

    // The encoder stage: the same mel through the GPU encoder, against the
    // official projected memory.
    auto runtime = sheetsage2::hip::SheetSage2Runtime::Create(
        paths->model.string(), paths->mert.string(), &error);
    Expect(runtime != nullptr, "the runtime loads");
    if (!runtime)
      return 1;
    std::vector<float> memory;
    const int pre_encode = failures;
    Expect(runtime->EncodeForVerification(mel, &memory, &error),
           "the encoder runs");
    if (failures != pre_encode)
      return 1;
    const std::vector<float> upstream_memory =
        ReadNpy<float>(oracle / "encoder.npy", &shape);
    Expect(shape.size() == 2U && memory.size() == upstream_memory.size(),
           "the encoder memory shape agrees");
    if (shape.size() == 2U && memory.size() == upstream_memory.size()) {
      double worst_cosine = 1.0, mean_cosine = 0.0;
      for (std::size_t row = 0; row < shape[0]; ++row) {
        const std::vector<float> a(
            memory.begin() + static_cast<std::ptrdiff_t>(row) *
                                 static_cast<std::ptrdiff_t>(shape[1]),
            memory.begin() +
                static_cast<std::ptrdiff_t>(row + 1) *
                    static_cast<std::ptrdiff_t>(shape[1]));
        const std::vector<float> b(
            upstream_memory.begin() + static_cast<std::ptrdiff_t>(row) *
                                          static_cast<std::ptrdiff_t>(shape[1]),
            upstream_memory.begin() +
                static_cast<std::ptrdiff_t>(row + 1) *
                    static_cast<std::ptrdiff_t>(shape[1]));
        const double cosine = Cosine(a, b);
        worst_cosine = std::min(worst_cosine, cosine);
        mean_cosine += cosine;
      }
      mean_cosine /= static_cast<double>(shape[0]);
      std::cout << "     encoder: worst row cosine " << Digits(worst_cosine)
                << ", mean " << Digits(mean_cosine) << '\n';
      Expect(worst_cosine > 0.999, "the encoder memory matches upstream");
    } else {
      ++failures;
    }

    // End to end: the token sequence and the ABC score, against the official
    // grammar-constrained greedy run over the same audio.
    gufo::ext::TranscriptionRequest request;
    request.wav = std::span<const std::byte>(
        reinterpret_cast<const std::byte*>(wav.data()), wav.size());
    request.max_new_tokens = runtime->DefaultNewTokens();
    gufo::ext::TranscriptionResult result;
    const int pre_transcribe = failures;
    Expect(runtime->Transcribe(request, [] { return false; }, &result, &error),
           "the transcription runs");
    if (failures != pre_transcribe)
      return 1;

    const auto records = gufo::json::parse(ReadFile(oracle / "tokens.json"));
    const bool one_window = records.items().size() == 1U;
    Expect(one_window, "the oracle holds one window");
    const auto* token_list =
        one_window ? records.items()[0].find("tokens") : nullptr;
    Expect(token_list != nullptr, "the oracle record carries its tokens");
    if (token_list != nullptr) {
      std::vector<std::uint32_t> upstream;
      for (const auto& id : token_list->items())
        upstream.push_back(static_cast<std::uint32_t>(id.as_size()));
      // The official sequence carries the task prefix; gufo reports only the
      // generated part.
      const std::vector<std::uint32_t> generated(
          upstream.begin() + static_cast<std::ptrdiff_t>(n_prefix),
          upstream.end());
      std::size_t first = generated.size();
      for (std::size_t i = 0;
           i < std::min(generated.size(), result.generated_ids.size()); ++i) {
        if (generated[i] != result.generated_ids[i]) {
          first = i;
          break;
        }
      }
      const bool same = first == generated.size() &&
                        generated.size() == result.generated_ids.size();
      std::cout << "     tokens: gufo " << result.generated_ids.size()
                << ", upstream " << generated.size();
      if (!same) {
        std::cout << ", first difference at " << first << " (gufo "
                  << (first < result.generated_ids.size()
                          ? std::to_string(result.generated_ids[first])
                          : std::string("end"))
                  << ", upstream "
                  << (first < generated.size()
                          ? std::to_string(generated[first])
                          : std::string("end"));
        if (first < std::min(generated.size(), result.generated_ids.size()) + 4U) {
          std::cout << ", context upstream";
          for (std::size_t i = first;
               i < std::min(generated.size(), first + 4U); ++i)
            std::cout << ' ' << generated[i];
          std::cout << ", gufo";
          for (std::size_t i = first;
               i < std::min(result.generated_ids.size(), first + 4U); ++i)
            std::cout << ' ' << result.generated_ids[i];
        }
      }
      std::cout << '\n';
      Expect(same, "the token sequence matches upstream exactly");

      const std::vector<std::string> upstream_score =
          ScoreLines(ReadFile(oracle / "score.abc"));
      const std::vector<std::string> gufo_score = ScoreLines(result.text);
      std::size_t line = 0;
      while (line < std::min(upstream_score.size(), gufo_score.size()) &&
             upstream_score[line] == gufo_score[line])
        ++line;
      const bool score_same =
          line == upstream_score.size() && line == gufo_score.size();
      if (!score_same) {
        std::cout << "     abc: first difference at line " << line << '\n';
        if (line < upstream_score.size())
          std::cout << "       upstream: " << upstream_score[line] << '\n';
        if (line < gufo_score.size())
          std::cout << "       gufo:     " << gufo_score[line] << '\n';
      }
      Expect(score_same, "the ABC score matches upstream exactly");
    }
  } catch (const std::exception& exception) {
    std::cout << "FAIL: " << exception.what() << '\n';
    ++failures;
  }
  if (failures != 0) {
    std::cout << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "sheetsage2 oracle ok\n";
  return 0;
}

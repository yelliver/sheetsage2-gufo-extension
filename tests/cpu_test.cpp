// CPU contracts of the SheetSage2 port: the task-prefix protocol against the
// verified tokenizer sidecar and the compiled-in table invariants the grammar
// and the ABC renderer share, the overlap prefix's timestamp rounding and the
// encoder directory lookup. The oracle test stages the same prefix against
// the official tokenizer's own ids.
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <system_error>
#include <vector>

#include "config.hpp"
#include "grammar.hpp"
#include "tokenizer.hpp"

namespace sheetsage2 = gufo::models::sheetsage2;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& message) {
  std::cout << (condition ? "ok   " : "FAIL ") << message << '\n';
  if (!condition)
    ++failures;
}

void TestTaskPrefix() {
  // The official prompt_prefix of FULL_TASK_PROMPTS: sos, the six task
  // tokens in order, then out.
  const std::vector<std::uint32_t> prefix = sheetsage2::TaskPrefix();
  Expect(prefix.size() == 8U, "the task prefix has eight ids");
  if (prefix.size() != 8U)
    return;
  Expect(prefix.front() == sheetsage2::kSosToken, "the prefix starts with sos");
  Expect(prefix.back() == sheetsage2::kOutToken, "the prefix ends with out");
  const sheetsage2::TokenBlock prompt = sheetsage2::tables::Prompt();
  const auto names = sheetsage2::tables::PromptNames();
  const char* const wanted[] = {"timestamp",  "downbeat_meter", "structure",
                                "key",         "chord_full",     "melody_full"};
  bool resolved = true;
  for (std::size_t i = 0; i < 6U; i++) {
    std::int64_t index = -1;
    for (std::size_t n = 0; n < names.size(); n++) {
      if (names[n] == wanted[i]) {
        index = static_cast<std::int64_t>(n);
        break;
      }
    }
    const bool found =
        index >= 0 && prompt.Contains(static_cast<std::uint32_t>(
                         prompt.start + static_cast<std::uint32_t>(index)));
    resolved &= found;
    if (!found)
      std::cout << "     missing prompt token: " << wanted[i] << '\n';
  }
  Expect(resolved, "every FULL_TASK_PROMPTS name resolves inside the prompt block");
}

void TestTables() {
  namespace tables = sheetsage2::tables;
  Expect(tables::NTokens() == 31678U, "the released vocabulary size");
  Expect(tables::TimeHz() == 100, "the notation grid runs at 100 Hz");
  Expect(tables::AudioLengthSeconds() == 300.0, "one window is 300 s");

  const sheetsage2::TokenBlock blocks[] = {
      tables::Prompt(),       tables::SubbeatShift(), tables::Time(),
      tables::Meter(),        tables::EighthPosition(), tables::Structure(),
      tables::Key(),          tables::MajminChord(),  tables::FullChord(),
      tables::Pitch(),        tables::Duration()};
  bool nonempty = true, away = true;
  for (const sheetsage2::TokenBlock& block : blocks) {
    nonempty &= block.start < block.end;
    // The four special tokens own [0, 4); no grammar block may reach them.
    away &= block.start >= 4U;
  }
  Expect(nonempty, "every grammar block is non-empty");
  Expect(away, "no grammar block overlaps the special tokens");

  const auto size_of = [](const sheetsage2::TokenBlock& block) {
    return block.end - block.start;
  };
  Expect(tables::NKeyTokens() == size_of(tables::Key()) &&
             tables::KeyLabels().size() == size_of(tables::Key()) &&
             tables::KeyAbc().size() == size_of(tables::Key()),
         "the key tables index by the key tokens");
  Expect(tables::StructureLabels().size() == size_of(tables::Structure()),
         "the structure labels index by the structure tokens");
  Expect(tables::MajminChordLabels().size() == size_of(tables::MajminChord()),
         "the maj/min labels index by the maj/min tokens");
  Expect(tables::FullChordLabels().size() == size_of(tables::FullChord()) &&
             tables::FullChordAbc().size() == size_of(tables::FullChord()),
         "the chord tables index by the full-chord tokens");
  Expect(tables::MeterPairs().size() == size_of(tables::Meter()),
         "the meter pairs index by the meter tokens");
  Expect(tables::DurationTemplates().size() == size_of(tables::Duration()),
         "the duration templates index by the duration tokens");
  Expect(tables::MaxSubbeatShift() > 0U && tables::NEighthPositions() > 0U,
         "the subbeat tables are populated");
}

// The timestamp id the overlap prefix gives one event at `time`, or -1.
std::int64_t PrefixTimeId(double time, double window_start) {
  const sheetsage2::TokenBlock block = sheetsage2::tables::Time();
  sheetsage2::NotEvent event;
  event.time = time;
  event.has_timestamp = true;
  event.field_tokens[static_cast<std::size_t>(sheetsage2::NotField::kTimestamp)] = {
      block.start};
  int base = 0;
  for (const std::uint32_t token : sheetsage2::OverlapPrefix(
           sheetsage2::TaskPrefix(), {event}, window_start, time + 1.0, &base)) {
    if (block.Contains(token))
      return block.ValueOf(token);
  }
  return -1;
}

void TestOverlapTimestampRounding() {
  // The wanted ids are Python's round((time - window_start) * 100).
  Expect(PrefixTimeId(1.125, 0.0) == 112, "a timestamp tie rounds down to even");
  Expect(PrefixTimeId(1.375, 0.0) == 138, "a timestamp tie rounds up to even");
  Expect(PrefixTimeId(301.87, 5.705) == 29617,
         "a timestamp scales by the grid rate in one step");
}

void TestEncoderLookup() {
  namespace fs = std::filesystem;
  const fs::path root =
      fs::temp_directory_path() /
      ("sheetsage2_cpu_test_" +
       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  const auto checkpoint = [](const fs::path& directory, const char* type) {
    fs::create_directories(directory);
    std::ofstream(directory / "config.json") << "{\"model_type\": \"" << type << "\"}";
    std::ofstream(directory / "model.safetensors") << "x";
  };
  const fs::path model = root / "SheetSage2";
  const fs::path mert = root / "MERT-v2-FullSong";
  checkpoint(model, "sheetsage2");
  checkpoint(mert, "mert2");
  const auto finds_sibling = [&](const fs::path& path) {
    std::string error;
    const auto paths = sheetsage2::ResolveSheetSage2Paths(path, {}, &error);
    std::error_code ignored;
    return paths && fs::equivalent(paths->mert, mert, ignored);
  };
  Expect(finds_sibling(model), "the sibling encoder resolves");
  Expect(finds_sibling(model / ""), "a trailing separator keeps the sibling encoder");
  const fs::path previous = fs::current_path();
  fs::current_path(model);
  Expect(finds_sibling("."), "the current directory keeps the sibling encoder");
  fs::current_path(previous);
  std::error_code ignored;
  fs::remove_all(root, ignored);
}

}  // namespace

int main() {
  TestTaskPrefix();
  TestTables();
  TestOverlapTimestampRounding();
  TestEncoderLookup();
  if (failures != 0) {
    std::cout << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "sheetsage2 cpu contracts ok\n";
  return 0;
}

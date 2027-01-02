// The host half of a transcription against the official Python code: window
// prefixes, stitching and the ABC score over fixed token streams, plus the
// grammar that constrains them. reference/generate_golden.py writes the
// fixture. Needs no weights and no GPU.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "config.hpp"
#include "grammar.hpp"
#include "notation.hpp"
#include "tokenizer.hpp"

namespace sheetsage2 = gufo::models::sheetsage2;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& message) {
  std::cout << (condition ? "ok   " : "FAIL ") << message << '\n';
  if (!condition)
    ++failures;
}

struct Window {
  std::vector<std::uint32_t> prefix, tokens;
};

struct Case {
  double duration{0.0};
  std::vector<Window> windows;
  std::string score;  ///< Empty when upstream builds none.
};

std::vector<std::uint32_t> ReadTokens(std::istream& input, const std::string& want) {
  std::string word;
  std::size_t count = 0;
  input >> word >> count;
  if (word != want)
    throw std::runtime_error("the golden fixture is malformed at '" + word + "'");
  std::vector<std::uint32_t> tokens(count);
  for (std::uint32_t& token : tokens)
    input >> token;
  return tokens;
}

std::vector<Case> ReadCases(const std::string& path) {
  std::ifstream input(path);
  std::vector<Case> cases;
  std::string word;
  while (input >> word) {
    Case item;
    std::size_t windows = 0, lines = 0;
    input >> item.duration >> windows;
    for (std::size_t i = 0; i < windows; i++) {
      Window window;
      window.prefix = ReadTokens(input, "prefix");
      window.tokens = ReadTokens(input, "tokens");
      item.windows.push_back(std::move(window));
    }
    input >> word >> lines;
    input.ignore();
    for (std::string line; lines > 0 && std::getline(input, line); lines--)
      item.score += line + "\n";
    cases.push_back(std::move(item));
  }
  return cases;
}

// The window loop of SheetSage2Runtime::Transcribe, with fixed tokens in place
// of the model.
void TestCase(const Case& item, const std::string& name) {
  const sheetsage2::HeadConfig head;
  std::vector<sheetsage2::NotEvent> stitched;
  double start = 0.0, accepted = 0.0;
  bool prefixes = true, grammatical = true;
  for (std::size_t index = 0; index < item.windows.size(); index++) {
    const Window& window = item.windows[index];
    const bool last = start + head.window_seconds >= item.duration - 1e-6;
    const double accept_end = last ? item.duration : start + 200.0;
    int base = 0;
    const std::vector<std::uint32_t> prefix =
        index == 0 ? sheetsage2::TaskPrefix()
                   : sheetsage2::OverlapPrefix(sheetsage2::TaskPrefix(), stitched, start,
                                               accepted, &base);
    prefixes = prefixes && prefix == window.prefix;

    sheetsage2::Grammar grammar;
    for (std::size_t i = sheetsage2::TaskPrefix().size(); i < prefix.size(); i++)
      grammar.Update(prefix[i]);
    std::vector<char> allowed(sheetsage2::tables::NTokens());
    for (std::size_t i = 0; i < window.tokens.size(); i++) {
      const std::uint32_t token = window.tokens[i];
      grammar.Allowed(&allowed);
      // A window that reaches its stop time is closed with an EOS.
      const bool forced = i + 1 == window.tokens.size() && token == sheetsage2::kEosToken;
      grammatical = grammatical && (allowed[token] != 0 || forced);
      grammar.Update(token);
    }

    std::vector<std::uint32_t> tokens = prefix;
    tokens.insert(tokens.end(), window.tokens.begin(), window.tokens.end());
    std::vector<sheetsage2::NotEvent> events;
    std::string error;
    if (!sheetsage2::DecodeEvents(head, tokens, start, accepted, accept_end, item.duration,
                                  base, &events, &error)) {
      Expect(false, name + ": the events decode: " + error);
      return;
    }
    stitched.insert(stitched.end(), events.begin(), events.end());
    std::stable_sort(stitched.begin(), stitched.end(), [](const auto& a, const auto& b) {
      return std::tie(a.time, a.global_subbeat) < std::tie(b.time, b.global_subbeat);
    });
    accepted = accept_end;
    start = std::min(start + 100.0, item.duration - head.window_seconds);
  }
  Expect(prefixes, name + ": the window prefixes match upstream");
  Expect(grammatical, name + ": the grammar allows every token");
  std::string abc, error;
  const bool rendered = sheetsage2::RenderAbc(stitched, item.duration, false, &abc, &error);
  if (item.score.empty())
    Expect(!rendered && !error.empty(), name + ": no score, like upstream");
  else
    Expect(rendered && abc == item.score, name + ": the score matches upstream " + error);
}

void TestGrammar() {
  namespace tables = sheetsage2::tables;
  std::vector<char> allowed(tables::NTokens());
  sheetsage2::Grammar grammar;
  grammar.Allowed(&allowed);
  Expect(allowed[sheetsage2::kEosToken] == 0, "an empty stream cannot end");
  Expect(allowed[tables::MajminChord().start] == 0, "the full task draws no maj/min chord");
  grammar.Update(tables::Meter().start);
  grammar.Allowed(&allowed);
  Expect(allowed[tables::EighthPosition().start] != 0 && allowed[tables::Key().start] == 0,
         "a meter wants its eighth position next");
  grammar.Update(tables::EighthPosition().start);
  grammar.Update(tables::Key().start);
  grammar.Allowed(&allowed);
  Expect(allowed[tables::Time().start] == 0 && allowed[tables::FullChord().start] != 0,
         "fields keep their order");
  for (int i = 0; i < 4; i++)
    grammar.Update(tables::SubbeatShift().start);
  grammar.Allowed(&allowed);
  Expect(allowed[tables::SubbeatShift().start] == 0, "at most four shifts in a row");
  Expect(grammar.Update(sheetsage2::kEosToken), "EOS ends the stream");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cout << "usage: sheetsage2_notation_test <notation_golden.txt>\n";
    return 1;
  }
  TestGrammar();
  const std::vector<Case> cases = ReadCases(argv[1]);
  Expect(cases.size() >= 6U, "the golden fixture loads");
  for (std::size_t i = 0; i < cases.size(); i++) {
    TestCase(cases[i], "case " + std::to_string(i + 1) + " (" +
                           std::to_string(cases[i].windows.size()) + " windows)");
  }
  return failures == 0 ? 0 : 1;
}

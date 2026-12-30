#ifndef GUFO_MODELS_SHEETSAGE2_TOKENIZER_HPP_
#define GUFO_MODELS_SHEETSAGE2_TOKENIZER_HPP_

#include <cstdint>
#include <span>
#include <string_view>

namespace gufo::models::sheetsage2 {

/// The special tokens of the notation vocabulary.
inline constexpr std::uint32_t kPadToken = 0;
inline constexpr std::uint32_t kSosToken = 1;
inline constexpr std::uint32_t kEosToken = 2;
inline constexpr std::uint32_t kOutToken = 3;

/// One contiguous vocabulary block the notation grammar owns; `end` is
/// exclusive. Every range and label below comes from the verified tokenizer
/// sidecar (reference/tokenizer_tables.json, extracted from the official
/// tokenizer of the pinned SheetSage2 revision) and is compiled in by
/// reference/generate_tables.py as tokenizer_tables.cpp.
struct TokenBlock {
  std::uint32_t start{0};
  std::uint32_t end{0};
  [[nodiscard]] bool Contains(std::uint32_t token) const {
    return token >= start && token < end;
  }
  /// The block-relative value of `token`, or -1 outside the block.
  [[nodiscard]] std::int64_t ValueOf(std::uint32_t token) const {
    return token >= start && token < end
               ? static_cast<std::int64_t>(token) -
                     static_cast<std::int64_t>(start)
               : -1;
  }
};

/// A (numerator, denominator) time signature.
struct MeterPair {
  std::int32_t numerator{0};
  std::int32_t denominator{0};
};

/// The compiled-in notation tables. Indexes into the label tables are
/// `token - block.start`; the grammar and the ABC renderer share them.
namespace tables {

[[nodiscard]] TokenBlock Prompt();
[[nodiscard]] TokenBlock SubbeatShift();
[[nodiscard]] TokenBlock Time();
[[nodiscard]] TokenBlock Meter();
[[nodiscard]] TokenBlock EighthPosition();
[[nodiscard]] TokenBlock Structure();
[[nodiscard]] TokenBlock Key();
[[nodiscard]] TokenBlock MajminChord();
[[nodiscard]] TokenBlock FullChord();
[[nodiscard]] TokenBlock Pitch();
[[nodiscard]] TokenBlock Duration();

/// The prompt field names, in block order; empty when unused.
[[nodiscard]] std::span<const std::string_view> PromptNames();
/// Section labels, indexed by Structure().ValueOf.
[[nodiscard]] std::span<const std::string_view> StructureLabels();
/// Key names as the official normalize_key_name spells them, and their ABC
/// key signatures, indexed by Key().ValueOf.
[[nodiscard]] std::span<const std::string_view> KeyLabels();
[[nodiscard]] std::span<const std::string_view> KeyAbc();
/// The bare maj/min chord names ("N" is none), indexed by
/// MajminChord().ValueOf.
[[nodiscard]] std::span<const std::string_view> MajminChordLabels();
/// The full chord names and their ABC chord symbols ("N"/"" are none),
/// indexed by FullChord().ValueOf.
[[nodiscard]] std::span<const std::string_view> FullChordLabels();
[[nodiscard]] std::span<const std::string_view> FullChordAbc();
/// The time signatures a meter token can name, indexed by Meter().ValueOf.
[[nodiscard]] std::span<const MeterPair> MeterPairs();
/// Note durations in time-grid steps, and the boundaries that bin a
/// measured duration, indexed by Duration().ValueOf.
[[nodiscard]] std::span<const std::int32_t> DurationTemplates();
[[nodiscard]] std::span<const float> DurationBoundaries();

/// Notation grid: time steps per second.
[[nodiscard]] std::int32_t TimeHz();
/// Largest subbeat advance one shift token contributes.
[[nodiscard]] std::uint32_t MaxSubbeatShift();
/// Number of eighth-note positions per beat.
[[nodiscard]] std::uint32_t NEighthPositions();
/// Number of key tokens (12 major + 12 minor).
[[nodiscard]] std::uint32_t NKeyTokens();
/// Total vocabulary size.
[[nodiscard]] std::uint32_t NTokens();
/// One transcription window, in seconds of audio.
[[nodiscard]] double AudioLengthSeconds();

}  // namespace tables

}  // namespace gufo::models::sheetsage2

#endif  // GUFO_MODELS_SHEETSAGE2_TOKENIZER_HPP_
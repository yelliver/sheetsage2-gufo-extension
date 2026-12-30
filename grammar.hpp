#ifndef GUFO_MODELS_SHEETSAGE2_GRAMMAR_HPP_
#define GUFO_MODELS_SHEETSAGE2_GRAMMAR_HPP_

#include <cstdint>
#include <span>
#include <vector>

#include "config.hpp"
#include "notation.hpp"

namespace gufo::models::sheetsage2 {

/// The vocabulary kind of a token: which block of the compiled-in tables it
/// belongs to, or kSpecial for the four special tokens.
enum class TokenKind : std::uint8_t {
  kSpecial,
  kPrompt,
  kShift,
  kTime,
  kMeter,
  kEighth,
  kStructure,
  kKey,
  kMajmin,
  kChord,
  kPitch,
  kDuration,
};

[[nodiscard]] TokenKind ClassifyToken(std::uint32_t token);

/// The prefix that opens every window: sos, the task prompt fields the
/// reference names (timestamp, downbeat_meter, structure, key, chord_full,
/// melody_full), then out.
[[nodiscard]] std::vector<std::uint32_t> TaskPrefix();

/// The grammar of the event stream, the state machine the reference decodes
/// under: an event opens with subbeat shifts, then its fields in a fixed
/// order, a meter wants its eighth position, a pitch wants its duration or
/// another pitch, and the stream may end once an event has a payload.
class Grammar {
 public:
  /// Marks in `allowed` (one char per vocabulary entry) the tokens the next
  /// step may draw.
  void Allowed(std::vector<char>* allowed) const;
  /// Feeds a drawn token; returns true when the stream ends. A token outside
  /// the grammar also ends it, so a bug truncates instead of corrupting.
  bool Update(std::uint32_t token);

 private:
  static constexpr int kNoField = -1;

  bool in_shift_{true};
  int shift_run_{0};
  int payload_count_{0};
  int last_field_{kNoField};
  enum class Incomplete { kNone, kRhythmAfterMeter, kMelodyAfterPitch } incomplete_{
      Incomplete::kNone};
};

/// A window's token stream becomes timed events: subbeat shifts accumulate
/// the step, the fields of an event follow in the order the grammar imposes,
/// the timestamps anchor a step to seconds on a map that places every event
/// and every note end, then the events are offset by the window start and
/// clipped to the song like the reference stitching does.
[[nodiscard]] bool DecodeEvents(
    const HeadConfig& head, std::span<const std::uint32_t> tokens,
    double window_start, double accept_start, double accept_end,
    double song_duration, int base_subbeat, std::vector<NotEvent>* events,
    std::string* error);

/// The prefix of a later window: the stitched events between the window
/// start and the accepted end, re-encoded with local timestamps and steps,
/// the first one completed with the structure, key, chord and meter in force
/// before it, so the decoder continues a stream it has already seen.
[[nodiscard]] std::vector<std::uint32_t> OverlapPrefix(
    const std::vector<std::uint32_t>& task_prefix,
    const std::vector<NotEvent>& stitched, double window_start,
    double prefix_end, int* base_subbeat);

}  // namespace gufo::models::sheetsage2

#endif  // GUFO_MODELS_SHEETSAGE2_GRAMMAR_HPP_
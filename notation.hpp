#ifndef GUFO_MODELS_SHEETSAGE2_NOTATION_HPP_
#define GUFO_MODELS_SHEETSAGE2_NOTATION_HPP_

#include <cstdint>
#include <string>
#include <vector>

namespace gufo::models::sheetsage2 {

/// The fields of one event, in the order the grammar imposes them.
enum class NotField : std::uint8_t {
  kTimestamp = 0,
  kRhythm,
  kStructure,
  kKey,
  kChord,
  kMelody,
  kCount,
};

/// One decoded note: a MIDI pitch, the voice track, the duration template in
/// subbeat steps, and the end time resolved on the window's time map.
struct NotNote {
  int pitch{0};
  int track{0};  ///< 0 vocal, 1 instrumental
  int duration_steps{0};
  double end_time{0.0};
};

/// One decoded event with its resolved time; fields are absent when the
/// token stream did not carry them. The mirror of the reference event: the
/// subbeat shifts accumulated the step, the fields followed in the order the
/// grammar imposes, and the timestamps anchored the step to seconds.
struct NotEvent {
  int subbeat{0};         ///< Step within its window.
  int global_subbeat{0};  ///< Step in the stitched song.
  double time{0.0};
  /// The tokens of each field; the overlap re-encoding reads them.
  std::vector<std::uint32_t> field_tokens[static_cast<std::size_t>(NotField::kCount)];
  bool has_timestamp{false};
  bool has_meter{false};
  int meter_num{0};
  int meter_den{0};
  int eighth{-1};
  std::string structure;  ///< Labels, empty when absent.
  std::string key;
  std::string chord;
  std::vector<NotNote> melody;
};

/// Events of a song become an ABC score, or the reason there is none.
///
/// The mirror of the reference export: notes and beats fall out of the
/// events, the beats extend to the end of the song at the last tempo, the
/// measures are inferred from the downbeats, a four subbeat grid spans every
/// beat, the notes, keys, chords and structure labels are quantized on that
/// grid, and the score is serialized voice by voice in groups of four
/// measures with the same conventions (key relative spelling, bar state
/// accidentals, ties across measures, rests compressed to Z). melody_only
/// writes both melody voices without chord symbols.
[[nodiscard]] bool RenderAbc(const std::vector<NotEvent>& events,
                             double duration, bool melody_only,
                             std::string* abc, std::string* error);

}  // namespace gufo::models::sheetsage2

#endif  // GUFO_MODELS_SHEETSAGE2_NOTATION_HPP_
// The local-key chord spelling here is a C++ port of
// chord_spelling_sheetsage2.py from the SheetSage2 snapshot
// (https://huggingface.co/m-a-p/SheetSage2), whose repository is tagged
// cc-by-nc-4.0; this repository carries the same license. See
// THIRD_PARTY_NOTICES.md.

#include "notation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <map>
#include <numeric>
#include <string>
#include <tuple>

namespace gufo::models::sheetsage2 {
namespace {

/// Subbeats per beat on the notation grid.
constexpr int kSubbeatDiv = 4;

struct Beat {
  double time{0.0};
  int beat_id{0};  ///< 1-based position in the measure.
  int num{0};
  int den{0};
};

struct Measure {
  int start_beat{0};
  int end_beat{0};
  int numerator{0};
  int denominator{0};
  int abc_numerator{0};
  int abc_denominator{0};
  bool pad_before{false};
};

struct Interval {
  double start{0.0};
  double end{0.0};
  std::string label;
};

struct Score {
  std::vector<Beat> beats;
  std::vector<Measure> measures;
  std::vector<double> subbeat_times;
  std::vector<double> subbeat_quarters;
  std::vector<int> subbeat_den;
  std::vector<std::string> key_arr;   ///< ABC key name per subbeat.
  std::vector<std::string> chord_arr; ///< Chord label per subbeat, "N" for none.
  std::map<std::string, std::string> chord_text;
  std::vector<std::pair<int, std::string>> structure_events;
  std::vector<std::vector<int>> voice{2};  ///< 0 rest, pitch*2+2 sustain, +1 onset.
};

bool Fail(std::string* error, const std::string& message) {
  if (error != nullptr)
    *error = message;
  return false;
}

// pretty_midi round trip of the reference: note times land on the nearest
// tick of a 960 PPQ file at 120 BPM.
double MidiRound(double t) { return std::round(t * 1920.0) / 1920.0; }

double Median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const std::size_t n = values.size();
  return n % 2 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

// searchsorted left on the midpoints between consecutive subbeat times.
int Quantize(double time, const std::vector<double>& subbeat_times) {
  int lo = 0;
  int hi = static_cast<int>(subbeat_times.size()) - 1;  // boundaries count n-1
  while (lo < hi) {
    const int mid = (lo + hi) / 2;
    const double b = 0.5 * (subbeat_times[mid] + subbeat_times[mid + 1]);
    if (b < time)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

int Clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Intervals of a field: from each event that carries it to the next such
// event or the end of the song.
std::vector<Interval> Intervals(const std::vector<NotEvent>& events,
                                NotField field, double duration) {
  std::vector<Interval> rows;
  for (const NotEvent& e : events) {
    const std::string& label =
        field == NotField::kChord    ? e.chord
        : field == NotField::kKey    ? e.key
        : field == NotField::kStructure ? e.structure
                                      : e.chord;
    if (!label.empty())
      rows.push_back({e.time, duration, label});
  }
  for (std::size_t i = 0; i + 1 < rows.size(); i++)
    rows[i].end = rows[i + 1].start;
  std::vector<Interval> kept;
  for (const Interval& r : rows) {
    if (r.end > r.start)
      kept.push_back(r);
  }
  return kept;
}

int ModeFirst(const std::vector<int>& values) {
  int best = values[0];
  int best_count = 0;
  for (int v : values) {
    int count = 0;
    for (int w : values)
      count += w == v;
    if (count > best_count) {
      best = v;
      best_count = count;
    }
  }
  return best;
}

// Measures from the downbeats: a pickup before the first, a partial after
// the last, every span between two downbeats a full measure; the numerator
// is the beat count of the span. A short final span whose beats agree on one
// meter keeps that declared meter and pads with a trailing rest; a first
// measure shorter than the one after it takes the following meter and pads
// with a leading rest. A span that disagrees with the meter its own beats
// declare keeps the span's own length as its notated meter — the beats say
// what the bar is, and the renderer writes the disagreement as a meter
// change (the reference export never re-cuts a score around a mislabelled
// downbeat).
bool Measures(const std::vector<Beat>& beats, std::vector<Measure>* measures,
              std::string* error) {
  std::vector<int> downbeats;
  for (std::size_t i = 0; i < beats.size(); i++) {
    if (beats[i].beat_id == 1)
      downbeats.push_back(static_cast<int>(i));
  }
  if (downbeats.empty())
    return Fail(error, "No downbeat (beat ID 1) exists in the beat lab");

  struct Span {
    int start;
    int end;
    bool pickup;
    bool partial;
  };

  std::vector<Span> spans;
  if (downbeats[0] > 0)
    spans.push_back({0, downbeats[0], true, false});
  for (std::size_t i = 0; i + 1 < downbeats.size(); i++)
    spans.push_back({downbeats[i], downbeats[i + 1], false, false});
  if (downbeats.back() < static_cast<int>(beats.size()) - 1)
    spans.push_back({downbeats.back(), static_cast<int>(beats.size()) - 1, false, true});
  if (spans.empty())
    return Fail(error, "No positive-length measure exists between downbeats");
  measures->clear();
  for (std::size_t mi = 0; mi < spans.size(); mi++) {
    const Span& sp = spans[mi];
    const int count = sp.end - sp.start;
    if (count < 1)
      return Fail(error, "Measure " + std::to_string(mi) + ": empty downbeat span");
    for (int i = sp.start + 1; i < sp.end; i++) {
      if (beats[i].beat_id != beats[sp.start].beat_id + (i - sp.start))
        return Fail(error, "Measure " + std::to_string(mi) + ": non-consecutive beat IDs");
    }
    if (!sp.pickup && beats[sp.start].beat_id != 1)
      return Fail(error, "Measure " + std::to_string(mi) +
                             ": full measure does not start at beat ID 1");
    std::vector<int> dens, nums;
    for (int i = sp.start; i < sp.end; i++) {
      dens.push_back(beats[i].den);
      nums.push_back(beats[i].num);
    }
    const int den = ModeFirst(dens);
    const int declared = ModeFirst(nums);
    const bool same_num =
        std::all_of(nums.begin(), nums.end(), [&](int v) { return v == nums[0]; });
    const bool den_conflict =
        std::any_of(dens.begin(), dens.end(), [&](int v) { return v != den; });
    const bool pad_final = sp.partial && same_num && !den_conflict && declared >= count;
    measures->push_back({sp.start, sp.end, count, den,
                         pad_final ? declared : count, den, false});
  }
  if (measures->size() >= 2) {
    Measure& first = (*measures)[0];
    const Measure& following = (*measures)[1];
    if (static_cast<double>(first.numerator) / first.denominator <
        static_cast<double>(following.abc_numerator) / following.abc_denominator) {
      first.abc_numerator = following.abc_numerator;
      first.abc_denominator = following.abc_denominator;
      first.pad_before = true;
    }
  }
  return true;
}

int StartT(const Measure& m) { return m.start_beat * kSubbeatDiv; }
int EndT(const Measure& m) { return m.end_beat * kSubbeatDiv; }

// The subbeat grid: four subbeats per beat interval, the quarter note
// position of each, the denominator ruling each interval.
bool Grid(Score* s, std::string* error) {
  const std::vector<Beat>& beats = s->beats;
  std::vector<int> interval_den(beats.size() - 1, 0);
  for (const Measure& m : s->measures) {
    for (int i = m.start_beat; i < m.end_beat; i++)
      interval_den[i] = m.denominator;
  }
  for (int d : interval_den) {
    if (d == 0)
      return Fail(error, "Downbeat spans do not cover every beat interval");
  }
  s->subbeat_times.clear();
  s->subbeat_den.clear();
  s->subbeat_quarters.assign(1, 0.0);
  double quarter = 0.0;
  for (std::size_t i = 0; i + 1 < beats.size(); i++) {
    const double start = beats[i].time;
    const double end = beats[i + 1].time;
    for (int k = 0; k < kSubbeatDiv; k++) {
      s->subbeat_times.push_back(start + (end - start) * k / kSubbeatDiv);
      s->subbeat_den.push_back(interval_den[i]);
      quarter += 4.0 / interval_den[i] / kSubbeatDiv;
      s->subbeat_quarters.push_back(quarter);
    }
  }
  s->subbeat_times.push_back(beats.back().time);
  s->subbeat_den.push_back(interval_den.back());
  return true;
}

bool Fill(const std::vector<Interval>& rows, const std::vector<double>& times,
          const std::string& fallback, std::vector<std::string>* out,
          std::string* error) {
  const int n = static_cast<int>(times.size());
  out->assign(n, fallback);
  for (const Interval& r : rows) {
    const int start_t = Clampi(Quantize(r.start, times), 0, n - 1);
    const int end_t = Clampi(Quantize(r.end, times), 0, n - 1);
    if (end_t <= start_t)
      return Fail(error, "Interval (" + r.label + ") is shorter than the ABC subbeat grid");
    for (int t = start_t; t < end_t; t++)
      (*out)[t] = r.label;
  }
  if (n > 1)
    (*out)[n - 1] = (*out)[n - 2];
  return true;
}

// Notes of one voice on the grid: onset marked, sustain filled, no overlap.
bool Voice(const std::vector<std::array<double, 2>>& spans,
           const std::vector<int>& pitches, const std::vector<double>& times,
           std::vector<int>* out, const char* voice_id, std::string* error) {
  const int n = static_cast<int>(times.size());
  out->assign(n, 0);
  for (std::size_t i = 0; i < spans.size(); i++) {
    const int start_t = Clampi(Quantize(spans[i][0], times), 0, n - 1);
    const int end_t = Clampi(Quantize(spans[i][1], times), 0, n - 1);
    if (end_t <= start_t)
      return Fail(error, std::string(voice_id) +
                             ": MIDI note cannot be represented on the decoded subbeat grid");
    for (int t = start_t; t < end_t; t++) {
      if ((*out)[t] != 0)
        return Fail(error, std::string(voice_id) + ": overlapping quantized melody notes");
    }
    const int sustain = pitches[i] * 2 + 2;
    for (int t = start_t; t < end_t; t++)
      (*out)[t] = sustain;
    (*out)[start_t] = sustain + 1;
  }
  return true;
}

// ABC key signature accidentals per letter, C D E F G A B.
constexpr const char* kLetters = "CDEFGAB";

bool KeyCount(const std::string& key, int* count, std::string* error) {
  static constexpr struct {
    const char* name;
    int count;
  } kTable[] = {
      {"C", 0},    {"G", 1},    {"D", 2},    {"A", 3},    {"E", 4},    {"B", 5},
      {"F#", 6},   {"C#", 7},   {"F", -1},   {"Bb", -2},  {"Eb", -3},  {"Ab", -4},
      {"Db", -5},  {"Gb", -6},  {"Cb", -7},  {"Am", 0},   {"Em", 1},   {"Bm", 2},
      {"F#m", 3},  {"C#m", 4},  {"G#m", 5},  {"D#m", 6},  {"A#m", 7},  {"Dm", -1},
      {"Gm", -2},  {"Cm", -3},  {"Fm", -4},  {"Bbm", -5}, {"Ebm", -6}, {"Abm", -7},
  };
  for (const auto& e : kTable) {
    if (key == e.name) {
      *count = e.count;
      return true;
    }
  }
  return Fail(error, "unsupported ABC key signature " + key);
}

bool KeyAccidentals(const std::string& key, int acc[7], std::string* error) {
  int count = 0;
  if (!KeyCount(key, &count, error))
    return false;
  for (int i = 0; i < 7; i++)
    acc[i] = 0;
  const char* order = count > 0 ? "FCGDAEB" : "BEADGCF";
  for (int i = 0; i < std::abs(count); i++)
    acc[strchr(kLetters, order[i]) - kLetters] = count > 0 ? 1 : -1;
  return true;
}

// Key relative spelling of the twelve pitch classes per accidental count.
constexpr const char* kPitchNames[15][12] = {
    {"C", "Db", "D", "Eb", "Fb", "F", "Gb", "G", "Ab", "Bbb", "Bb", "Cb"},   // -7
    {"C", "Db", "D", "Eb", "Fb", "F", "Gb", "G", "Ab", "A", "Bb", "Cb"},     // -6
    {"C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "Cb"},      // -5
    {"C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"},       // -4
    {"C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"},       // -3
    {"C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"},       // -2
    {"C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"},       // -1
    {"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "Bb", "B"},       // 0
    {"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"},       // 1
    {"C", "C#", "D", "D#", "E", "E#", "F#", "G", "G#", "A", "A#", "B"},      // 2
    {"B#", "C#", "D", "D#", "E", "E#", "F#", "G", "G#", "A", "A#", "B"},     // 3
    {"B#", "C#", "D", "D#", "E", "E#", "F#", "F##", "G#", "A", "A#", "B"},   // 4
    {"B#", "C#", "C##", "D#", "E", "E#", "F#", "F##", "G#", "A", "A#", "B"}, // 5
    {"B#", "C#", "C##", "D#", "E", "E#", "F#", "F##", "G#", "G##", "A#", "B"},  // 6
    {"B#", "C#", "C##", "D#", "D##", "E#", "F#", "F##", "G#", "G##", "A#", "B"},  // 7
};

// One note in ABC: the spelling of its key, an accidental written only when
// the bar state of the letter changes, the octave marks.
std::string NoteAbc(int note, const int key_acc[7], std::map<int, int>& measure_acc) {
  int count = 0;
  for (int i = 0; i < 7; i++)
    count += key_acc[i];
  const char* name = kPitchNames[count + 7][note % 12];
  const char letter = name[0];
  const std::string accidental = name + 1;
  const int number = accidental == ""
                        ? 0
                        : (accidental == "#" ? 1
                           : (accidental == "##" ? 2 : (accidental == "b" ? -1 : -2)));
  int octave = static_cast<int>(std::floor((note - 60) / 12.0));
  if (note % 12 == 11 && number == -1) {
    octave += 1;
  } else if (note % 12 == 0 && number == 1) {
    octave -= 1;
  }
  const int scale_index = strchr(kLetters, letter) - kLetters;
  const auto it = measure_acc.find(scale_index);
  const int current = it == measure_acc.end() ? key_acc[scale_index] : it->second;
  std::string text;
  if (current != number) {
    measure_acc[scale_index] = number;
    static constexpr const char* kMarks[] = {"__", "_", "=", "^", "^^"};
    text = kMarks[number + 2];
  }
  std::string out(1, letter);
  if (octave > 0) {
    out[0] = static_cast<char>(std::tolower(letter));
    for (int i = 1; i < octave; i++)
      out += "'";
  } else {
    for (int i = 0; i < -octave; i++)
      out += ",";
  }
  return text + out;
}

bool UnitDenominator(const Score& s, int* unit, std::string* error) {
  int lcm = 1;
  for (const Measure& m : s.measures) {
    lcm = std::lcm(lcm, m.denominator * kSubbeatDiv);
    lcm = std::lcm(lcm, m.abc_denominator * kSubbeatDiv);
  }
  if (lcm > 1024)
    return Fail(error, "Required ABC unit length is unreasonably small");
  *unit = lcm;
  return true;
}

int DurationUnits(const Score& s, int start_t, int end_t, int unit) {
  int units = 0;
  for (int t = start_t; t < end_t; t++)
    units += unit / (s.subbeat_den[t] * kSubbeatDiv);
  return units;
}

// Durations split into the values strict parsers accept.
std::vector<int> SplitDuration(int duration) {
  static constexpr int kSupported[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48};
  std::vector<int> result;
  int remaining = duration;
  while (remaining) {
    bool exact = false;
    for (int v : kSupported)
      exact = exact || v == remaining;
    if (exact) {
      result.push_back(remaining);
      break;
    }
    int chunk = 0;
    for (int v : kSupported) {
      if (v < remaining)
        chunk = v;
    }
    result.push_back(chunk);
    remaining -= chunk;
  }
  return result;
}

void RenderDuration(std::string& out, const std::string& prefix,
                    const std::string& note, int duration, bool tie_out) {
  const std::vector<int> chunks = SplitDuration(duration);
  for (std::size_t i = 0; i < chunks.size(); i++) {
    const bool continues = note != "z" && (i + 1 < chunks.size() || tie_out);
    out += (i == 0 ? prefix : "") + note +
           (chunks[i] == 1 ? "" : std::to_string(chunks[i])) + (continues ? "-" : "");
  }
}

bool Continues(int value, int next) {
  return value > 0 && next == (value / 2 - 1) * 2 + 2;
}

bool SameSegment(int value, int next) {
  return value == 0 ? next == 0 : next == (value / 2 - 1) * 2 + 2;
}

bool RenderMeasure(const Score& s, int voice_id, const Measure& m, int unit,
                   std::string* out, std::string* error) {
  const std::vector<int>& voice = s.voice[voice_id];
  const bool show_chords = voice_id == 0;
  std::map<int, int> measure_acc;
  std::string current_key = s.key_arr[StartT(m)];
  int key_acc[7];
  if (!KeyAccidentals(current_key, key_acc, error))
    return false;
  const int padding =
      m.abc_numerator * unit / m.abc_denominator - m.numerator * unit / m.denominator;
  if (padding < 0)
    return Fail(error, "Measure: notated meter is shorter than its decoded span");
  int leading = m.pad_before ? padding : 0;
  int trailing = m.pad_before ? 0 : padding;
  int t = StartT(m);
  const int end = EndT(m);
  out->clear();
  while (t < end) {
    int next_t = end;
    for (int probe = t + 1; probe < end; probe++) {
      if (!SameSegment(voice[t], voice[probe])) {
        next_t = std::min(next_t, probe);
        break;
      }
    }
    for (int probe = t + 1; probe < end; probe++) {
      if (s.key_arr[probe] != s.key_arr[probe - 1]) {
        next_t = std::min(next_t, probe);
        break;
      }
    }
    if (show_chords) {
      for (int probe = t + 1; probe < end; probe++) {
        if (s.chord_arr[probe] != s.chord_arr[probe - 1]) {
          next_t = std::min(next_t, probe);
          break;
        }
      }
    }
    std::string prefix;
    if (t > StartT(m) && s.key_arr[t] != current_key) {
      current_key = s.key_arr[t];
      if (!KeyAccidentals(current_key, key_acc, error))
        return false;
      measure_acc.clear();
      prefix += "[K:" + current_key + "]";
    }
    if (show_chords && (t == StartT(m) || s.chord_arr[t] != s.chord_arr[t - 1])) {
      const auto chord = s.chord_text.find(s.chord_arr[t]);
      if (chord != s.chord_text.end() && !chord->second.empty())
        prefix += "\"" + chord->second + "\"";
    }
    const int value = voice[t];
    const std::string note =
        value == 0 ? "z" : NoteAbc(value / 2 - 1, key_acc, measure_acc);
    int duration = DurationUnits(s, t, next_t, unit);
    if (t == StartT(m) && leading) {
      if (value == 0 && prefix.empty()) {
        duration += leading;
      } else {
        RenderDuration(*out, "", "z", leading, false);
      }
      leading = 0;
    }
    if (value == 0 && next_t == end && trailing) {
      duration += trailing;
      trailing = 0;
    }
    if (duration <= 0)
      return Fail(error, "Non-positive ABC duration");
    const bool tie_out =
        value > 0 && next_t < static_cast<int>(voice.size()) &&
        Continues(value, voice[next_t]);
    RenderDuration(*out, prefix, note, duration, tie_out);
    t = next_t;
  }
  if (trailing)
    RenderDuration(*out, "", "z", trailing, false);
  return true;
}

// A rendered measure is a whole rest when it is rests alone, no chord, no
// key change, no tie.
bool FullRest(const std::string& r) {
  std::size_t i = 0;
  bool saw = false;
  while (i < r.size()) {
    if (r[i] != 'z')
      return false;
    i++;
    while (i < r.size() && std::isdigit(static_cast<unsigned char>(r[i])))
      i++;
    if (i < r.size() && r[i] == '-')
      return false;
    saw = true;
  }
  return saw;
}

bool RenderGroup(const Score& s, int voice_id,
                 const std::vector<Measure>& measures, int unit,
                 std::string* out, std::string* error) {
  std::vector<std::string> rendered;
  for (const Measure& m : measures) {
    std::string r;
    if (!RenderMeasure(s, voice_id, m, unit, &r, error))
      return false;
    rendered.push_back(r);
  }
  out->clear();
  std::size_t i = 0;
  while (i < rendered.size()) {
    if (!FullRest(rendered[i])) {
      *out += rendered[i] + "|";
      i++;
      continue;
    }
    std::size_t end = i + 1;
    while (end < rendered.size() && FullRest(rendered[end]))
      end++;
    const std::size_t count = end - i;
    *out += "Z" + (count > 1 ? std::to_string(count) : "") + "|";
    i = end;
  }
  return true;
}

bool ScoreToAbc(const Score& s, std::string* abc, std::string* error) {
  int unit = 0;
  if (!UnitDenominator(s, &unit, error))
    return false;
  const Measure& first = s.measures[0];
  const double seconds = s.subbeat_times.back() - s.subbeat_times.front();
  const double quarters = s.subbeat_quarters.back() - s.subbeat_quarters.front();
  if (seconds <= 0 || quarters <= 0)
    return Fail(error, "Cannot estimate tempo from a zero-duration score");
  const int tempo = static_cast<int>(
      std::nearbyint(quarters / seconds * 60.0));
  *abc = "X:1\nT:\nM:" + std::to_string(first.abc_numerator) + "/" +
         std::to_string(first.abc_denominator) + "\nL:1/" + std::to_string(unit) +
         "\nQ:1/4=" + std::to_string(tempo) + "\n";
  *abc += "V: Vocal clef=treble name=\"Vocal Melody\" snm=\"Vocal\"\n";
  *abc += "V: Ins clef=treble name=\"Ins Melody\" snm=\"Inst.\"\n";
  *abc += "K:" + s.key_arr[StartT(first)] + "\n";

  // Groups of at most four measures, cut at a meter or key change or a
  // structure label.
  struct Group {
    std::vector<Measure> measures;
    std::vector<std::string> labels;
    bool meter_changed;
    bool key_changed;
  };

  std::vector<Group> groups;
  int active_num = first.abc_numerator;
  int active_den = first.abc_denominator;
  std::string active_key = s.key_arr[StartT(first)];
  std::string active_structure;
  for (const Measure& m : s.measures) {
    const bool meter_changed =
        m.abc_numerator != active_num || m.abc_denominator != active_den;
    const std::string key = s.key_arr[StartT(m)];
    const bool key_changed = key != active_key;
    std::vector<std::string> labels;
    for (const auto& ev : s.structure_events) {
      if (ev.first >= StartT(m) && ev.first < EndT(m) && !ev.second.empty() &&
          ev.second != active_structure) {
        labels.push_back(ev.second);
        active_structure = ev.second;
      }
    }
    if (groups.empty() || groups.back().measures.size() >= 4 || meter_changed ||
        key_changed || !labels.empty()) {
      groups.push_back({{m}, labels, meter_changed, key_changed});
    } else {
      groups.back().measures.push_back(m);
    }
    active_num = m.abc_numerator;
    active_den = m.abc_denominator;
    active_key = s.key_arr[EndT(m) - 1];
  }
  static constexpr const char* kVoices[2] = {"Vocal", "Ins"};
  for (const Group& g : groups) {
    for (const std::string& label : g.labels)
      *abc += "% " + label + "\n";
    for (int v = 0; v < 2; v++) {
      *abc += std::string("V: ") + kVoices[v] + "\n";
      if (g.meter_changed) {
        *abc += "M:" + std::to_string(g.measures[0].abc_numerator) + "/" +
                std::to_string(g.measures[0].abc_denominator) + "\n";
      }
      if (g.key_changed)
        *abc += "K:" + s.key_arr[StartT(g.measures[0])] + "\n";
      std::string line;
      if (!RenderGroup(s, v, g.measures, unit, &line, error))
        return false;
      *abc += line + "\n";
    }
  }
  return true;
}

// Key and chord spelling, after SheetSage2's chord_spelling_sheetsage2.py:
// a key is named by its canonical tonic, every chord root is spelled for the
// key it sounds in, and both are written to ABC from the corrected names.

constexpr const char* kSharpNames[12] = {"C", "C#", "D", "D#", "E", "F",
                                         "F#", "G", "G#", "A", "A#", "B"};
constexpr const char* kFlatNames[12] = {"C", "Db", "D", "Eb", "E", "F",
                                        "Gb", "G", "Ab", "A", "Bb", "B"};
constexpr const char* kMajorTonics[12] = {"C", "Db", "D", "Eb", "E", "F",
                                          "F#", "G", "Ab", "A", "Bb", "B"};
constexpr const char* kMinorTonics[12] = {"C", "C#", "D", "D#", "E", "F",
                                          "F#", "G", "G#", "A", "Bb", "B"};

int NaturalPc(char letter) {
  switch (letter) {
    case 'C': return 0;
    case 'D': return 2;
    case 'E': return 4;
    case 'F': return 5;
    case 'G': return 7;
    case 'A': return 9;
    default: return 11;
  }
}

int NaturalFifth(char letter) {
  switch (letter) {
    case 'F': return 0;
    case 'C': return 1;
    case 'G': return 2;
    case 'D': return 3;
    case 'A': return 4;
    case 'E': return 5;
    default: return 6;
  }
}

struct Root {
  int pc{0};
  char letter{'C'};
  int accidental{0};  ///< +2 .. -2
};

// A letter A-G and at most two sharps or two flats.
bool ParseRoot(const std::string& text, Root* out) {
  if (text.empty() || text[0] < 'A' || text[0] > 'G')
    return false;
  const std::string rest = text.substr(1);
  int acc = 0;
  if (rest == "#" || rest == "##") {
    acc = static_cast<int>(rest.size());
  } else if (rest == "b" || rest == "bb") {
    acc = -static_cast<int>(rest.size());
  } else if (!rest.empty()) {
    return false;
  }
  *out = {((NaturalPc(text[0]) + acc) % 12 + 12) % 12, text[0], acc};
  return true;
}

std::string Spell(char letter, int accidental) {
  return std::string(1, letter) + (accidental >= 0
                                     ? std::string(static_cast<std::size_t>(accidental), '#')
                                     : std::string(static_cast<std::size_t>(-accidental), 'b'));
}

struct Quality {
  const char* name;
  const char* abc;
  int count;
  int fifths[4];
};

constexpr Quality kQualities[] = {
    {"maj", "", 3, {0, 4, 1, 0}},
    {"min", "m", 3, {0, -3, 1, 0}},
    {"dim", "dim", 3, {0, -3, -6, 0}},
    {"aug", "aug", 3, {0, 4, 8, 0}},
    {"maj7", "maj7", 4, {0, 4, 1, 5}},
    {"min7", "m7", 4, {0, -3, 1, -2}},
    {"7", "7", 4, {0, 4, 1, -2}},
    {"hdim7", "m7b5", 4, {0, -3, -6, -2}},
    {"dim7", "dim7", 4, {0, -3, -6, -9}},
    {"minmaj7", "m(maj7)", 4, {0, -3, 1, 5}},
    {"sus2", "sus2", 3, {0, 2, 1, 0}},
    {"sus4", "sus4", 3, {0, -1, 1, 0}},
    {"sus4(b7)", "7sus4", 4, {0, -1, 1, -2}},
    {"maj6", "6", 4, {0, 4, 1, 3}},
    {"min6", "m6", 4, {0, -3, 1, 3}},
};

const Quality* FindQuality(const std::string& name) {
  for (const Quality& q : kQualities) {
    if (name == q.name)
      return &q;
  }
  return nullptr;
}

bool NoChord(const std::string& chord) {
  return chord == "N" || chord == "X" || chord == "?";
}

// "C#:major" -> "Db:major": the tonic the decoder's vocabulary names the
// key by.
bool NormalizeKey(const std::string& key, std::string* out, std::string* error) {
  const std::size_t colon = key.find(':');
  const std::string mode =
      colon == std::string::npos ? "" : key.substr(colon + 1);
  Root root{};
  if (colon == std::string::npos || !ParseRoot(key.substr(0, colon), &root))
    return Fail(error, "Invalid key " + key);
  if (mode != "major" && mode != "minor")
    return Fail(error, "Unsupported key mode " + mode + " in " + key);
  *out = std::string(mode == "major" ? kMajorTonics[root.pc] : kMinorTonics[root.pc]) +
         ":" + mode;
  return true;
}

// The root spelled nearest the key on the circle of fifths, over all of the
// chord's tones, the root counted twice; ties go to the first letter of
// CDEFGAB.
bool CorrectChord(const std::string& chord, const std::string& key,
                  std::string* out, std::string* error) {
  if (NoChord(chord)) {
    *out = chord;
    return true;
  }
  const std::size_t colon = chord.find(':');
  if (colon == std::string::npos)
    return Fail(error, "Chord " + chord + " is missing the ':' quality separator");
  const std::string descriptor = chord.substr(colon + 1);
  const Quality* quality = FindQuality(descriptor.substr(0, descriptor.find('/')));
  Root root{}, tonic{};
  if (quality == nullptr)
    return Fail(error, "Unsupported chord " + chord);
  if (!ParseRoot(chord.substr(0, colon), &root) ||
      !ParseRoot(key.substr(0, key.find(':')), &tonic))
    return Fail(error, "Invalid chord " + chord + " in " + key);
  const bool minor = key.substr(key.find(':') + 1) == "minor";
  Root major{};
  ParseRoot(kMajorTonics[((tonic.pc - (minor ? 9 : 0)) % 12 + 12) % 12], &major);
  const int key_position = NaturalFifth(major.letter) + 7 * major.accidental;
  int best = -1;
  std::string spelling;
  for (const char* letter = kLetters; *letter; letter++) {
    const int accidental = ((root.pc - NaturalPc(*letter) + 6) % 12 + 12) % 12 - 6;
    const int position = NaturalFifth(*letter) + accidental * 7;
    int score = 0;
    for (int i = 0; i < quality->count; i++) {
      const int distance =
          std::max(std::abs(position + quality->fifths[i] - (key_position + 2)) - 3, 0);
      score += i == 0 ? 2 * distance : distance;
    }
    if (best < 0 || score < best) {
      best = score;
      spelling = Spell(*letter, accidental);
    }
  }
  *out = spelling + ":" + descriptor;
  return true;
}

// A double sharp or flat is written as the plain pitch unless asked to keep
// it.
std::string PortablePitch(const std::string& text, const Root& root,
                          bool preserve_double) {
  if (preserve_double || std::abs(root.accidental) <= 1)
    return text;
  return root.accidental > 0 ? kSharpNames[root.pc] : kFlatNames[root.pc];
}

// "C:maj/3" -> the bass note E, by scale degree from the root.
bool BassPitch(const std::string& root_text, const std::string& degree_text,
               std::string* out, std::string* error) {
  Root bass{};
  if (ParseRoot(degree_text, &bass)) {
    *out = PortablePitch(degree_text, bass, true);
    return true;
  }
  const std::size_t digits = degree_text.find_first_of("0123456789");
  const std::string accidentals =
      digits == std::string::npos ? "" : degree_text.substr(0, digits);
  const int degree =
      digits == std::string::npos ? 0 : std::atoi(degree_text.c_str() + digits);
  const bool sharp = accidentals == "#" || accidentals == "##";
  const bool flat = accidentals == "b" || accidentals == "bb";
  if (digits == std::string::npos || degree < 1 || degree > 13 ||
      !(accidentals.empty() || sharp || flat) ||
      degree_text.find_first_not_of("0123456789", digits) != std::string::npos)
    return Fail(error, "Invalid chord bass degree " + degree_text);
  Root root{};
  ParseRoot(root_text, &root);
  static constexpr int kScale[7] = {0, 2, 4, 5, 7, 9, 11};
  const int interval =
      kScale[(degree - 1) % 7] + 12 * ((degree - 1) / 7) +
      (sharp ? static_cast<int>(accidentals.size()) : 0) -
      (flat ? static_cast<int>(accidentals.size()) : 0);
  const int target_pc = (root.pc + interval) % 12;
  const char target_letter =
      kLetters[(strchr(kLetters, root.letter) - kLetters + degree - 1) % 7];
  const int difference =
      ((target_pc - NaturalPc(target_letter) + 6) % 12 + 12) % 12 - 6;
  if (difference >= -2 && difference <= 2) {
    *out = Spell(target_letter, difference);
  } else {
    *out = (root.accidental > 0 || sharp) ? kSharpNames[target_pc]
                                          : kFlatNames[target_pc];
  }
  return true;
}

// "Db:min7/b3" -> "Dbm7/Fb"; "" for no chord.
bool ChordAbc(const std::string& chord, std::string* out, std::string* error) {
  if (NoChord(chord)) {
    out->clear();
    return true;
  }
  const std::size_t colon = chord.find(':');
  if (colon == std::string::npos)
    return Fail(error, "Chord " + chord + " is missing the ':' quality separator");
  const std::string root_text = chord.substr(0, colon);
  const std::string descriptor = chord.substr(colon + 1);
  const std::size_t slash = descriptor.find('/');
  const Quality* quality = FindQuality(descriptor.substr(0, slash));
  Root root{};
  if (quality == nullptr)
    return Fail(error, "Unsupported chord " + chord);
  if (!ParseRoot(root_text, &root))
    return Fail(error, "Invalid chord " + chord);
  *out = PortablePitch(root_text, root, true) + quality->abc;
  if (slash != std::string::npos) {
    std::string bass;
    if (!BassPitch(root_text, descriptor.substr(slash + 1), &bass, error))
      return false;
    *out += "/" + bass;
  }
  return true;
}

bool KeySignature(const std::string& name) {
  static constexpr const char* kNames[] = {
      "C",  "G",  "D",  "A",  "E",  "B",  "F#", "C#", "F",  "Bb", "Eb", "Ab",
      "Db", "Gb", "Cb", "Am", "Em", "Bm", "F#m", "C#m", "G#m", "D#m", "A#m",
      "Dm", "Gm", "Cm", "Fm", "Bbm", "Ebm", "Abm"};
  for (const char* n : kNames) {
    if (name == n)
      return true;
  }
  return false;
}

// "Db:major" -> "Db", "C#:minor" -> "C#m": a key signature ABC has.
bool KeyAbc(const std::string& key, std::string* out, std::string* error) {
  const std::size_t colon = key.find(':');
  std::string root_text = key.substr(0, colon);
  std::string suffix;
  if (colon != std::string::npos) {
    const std::string mode = key.substr(colon + 1);
    if (mode != "major" && mode != "minor")
      return Fail(error, "Unsupported key mode " + mode + " in " + key);
    suffix = mode == "minor" ? "m" : "";
  } else if (!key.empty() && key.back() == 'm') {
    root_text = key.substr(0, key.size() - 1);
    suffix = "m";
  }
  Root root{};
  if (!ParseRoot(root_text, &root))
    return Fail(error, "Invalid key " + key);
  std::string candidate = PortablePitch(root_text, root, false) + suffix;
  if (!KeySignature(candidate)) {
    const bool flats = root.accidental < 0;
    candidate = std::string(flats ? kFlatNames[root.pc] : kSharpNames[root.pc]) + suffix;
    if (!KeySignature(candidate))
      candidate = std::string(flats ? kSharpNames[root.pc] : kFlatNames[root.pc]) + suffix;
  }
  if (!KeySignature(candidate))
    return Fail(error, "Cannot encode portable ABC key for " + key);
  *out = candidate;
  return true;
}

}  // namespace

bool RenderAbc(const std::vector<NotEvent>& events, double duration,
               bool melody_only, std::string* abc, std::string* error) {
  // Notes, clipped to the song.
  struct Note {
    double start;
    double end;
    int pitch;
    int track;
  };

  std::vector<Note> notes;
  for (const NotEvent& e : events) {
    for (const NotNote& n : e.melody) {
      const double end = std::min(duration, n.end_time);
      if (end > e.time)
        notes.push_back({e.time, end, n.pitch, n.track});
    }
  }
  std::sort(notes.begin(), notes.end(), [](const Note& a, const Note& b) {
    return std::tie(a.start, a.end, a.pitch, a.track) <
           std::tie(b.start, b.end, b.pitch, b.track);
  });

  // Beats from the rhythm events: the meter carries over, an eighth position
  // on the beat grid of the meter gives the beat index.
  std::vector<Beat> beats;
  int meter_num = 0;
  int meter_den = 0;
  for (const NotEvent& e : events) {
    if (e.has_meter) {
      meter_num = e.meter_num;
      meter_den = e.meter_den;
    }
    if (e.eighth >= 0 && meter_num > 0) {
      const int steps = e.eighth * meter_den;
      if (steps % 8 != 0)
        return Fail(error, "Eighth position is off the beat grid");
      const int position = steps / 8;
      if (position < 0 || position >= meter_num)
        return Fail(error, "Eighth position is outside the meter");
      beats.push_back({e.time, position + 1, meter_num, meter_den});
    }
  }
  if (beats.size() < 2)
    return Fail(error, "At least two decoded beats are required for ABC");
  for (std::size_t i = 1; i < beats.size(); i++) {
    if (beats[i].time <= beats[i - 1].time)
      return Fail(error, "beat times must be strictly increasing");
  }

  // Continue the last tempo to the end of the song or the last note.
  std::vector<double> diffs;
  for (std::size_t i = beats.size() > 9 ? beats.size() - 9 : 0;
       i + 1 < beats.size(); i++)
    diffs.push_back(beats[i + 1].time - beats[i].time);
  const double period = Median(diffs);
  if (period <= 0)
    return Fail(error, "Decoded beats must increase in time");
  double end = duration;
  for (const Note& n : notes)
    end = std::max(end, n.end);
  while (beats.back().time < end - 1e-6) {
    const Beat& prev = beats.back();
    beats.push_back(
        {prev.time + period, prev.beat_id % prev.num + 1, prev.num, prev.den});
  }

  // Keys by their canonical tonic, chords spelled for the key at their
  // midpoint (a tie on a boundary takes the key on the left), then clipped
  // to the beat domain, the key in ABC spelling.
  std::vector<Interval> raw[3];
  raw[0] = Intervals(events, NotField::kChord, duration);
  raw[1] = Intervals(events, NotField::kKey, duration);
  raw[2] = Intervals(events, NotField::kStructure, duration);
  for (Interval& r : raw[1]) {
    if (!NormalizeKey(r.label, &r.label, error))
      return false;
  }
  if (!raw[1].empty()) {
    for (Interval& r : raw[0]) {
      const double mid = 0.5 * (r.start + r.end);
      std::size_t k = 0;
      while (k + 1 < raw[1].size() && raw[1][k].end < mid)
        k++;
      if (!CorrectChord(r.label, raw[1][k].label, &r.label, error))
        return false;
    }
  }
  std::vector<Interval> fields[3];
  for (int f = 0; f < 3; f++) {
    for (Interval r : raw[f]) {
      if (r.end > beats.front().time && r.start < beats.back().time) {
        r.start = std::max(beats.front().time, r.start);
        r.end = std::min(beats.back().time, r.end);
        fields[f].push_back(r);
      }
    }
  }
  if (Intervals(events, NotField::kKey, duration).empty())
    return Fail(error, "No key was decoded; cannot construct a keyed ABC score");
  if (fields[1].empty())
    return Fail(error, "at least one key interval is required");
  for (Interval& r : fields[1]) {
    if (!KeyAbc(r.label, &r.label, error))
      return false;
  }
  std::map<std::string, std::string> chord_text;
  for (const Interval& r : fields[0]) {
    std::string text;
    if (!ChordAbc(r.label, &text, error))
      return false;
    chord_text[r.label] = text;
  }

  // The monophonic notation view: per track, sorted by onset then pitch,
  // each note clipped to the next onset, then the pretty_midi tick grid.
  std::vector<Note> clean;
  for (int track = 0; track < 2; track++) {
    std::vector<Note> ordered;
    for (const Note& n : notes) {
      if (n.track == track)
        ordered.push_back(n);
    }
    std::sort(ordered.begin(), ordered.end(), [](const Note& a, const Note& b) {
      return std::tie(a.start, a.pitch, a.end) < std::tie(b.start, b.pitch, b.end);
    });
    for (std::size_t i = 0; i < ordered.size(); i++) {
      Note n = ordered[i];
      if (i + 1 < ordered.size() && n.end > ordered[i + 1].start + 1e-6)
        n.end = ordered[i + 1].start;
      if (n.end > n.start + 1e-6)
        clean.push_back(n);
    }
  }
  std::sort(clean.begin(), clean.end(), [](const Note& a, const Note& b) {
    return std::tie(a.start, a.end, a.pitch, a.track) <
           std::tie(b.start, b.end, b.pitch, b.track);
  });

  Score s;
  s.chord_text = chord_text;
  s.beats = beats;
  if (!Measures(s.beats, &s.measures, error) || !Grid(&s, error))
    return false;
  for (int track = 0; track < 2; track++) {
    std::vector<std::array<double, 2>> spans;
    std::vector<int> pitches;
    for (const Note& n : clean) {
      if (n.track == track) {
        const double a = MidiRound(n.start);
        const double b = MidiRound(n.end);
        if (b > a) {
          spans.push_back({a, b});
          pitches.push_back(n.pitch);
        }
      }
    }
    if (!Voice(spans, pitches, s.subbeat_times, &s.voice[track],
               track == 0 ? "Vocal" : "Ins", error))
      return false;
  }
  if (!Fill(fields[1], s.subbeat_times, fields[1][0].label, &s.key_arr, error))
    return false;
  if (melody_only) {
    s.chord_arr.assign(s.subbeat_times.size(), "N");
  } else if (!Fill(fields[0], s.subbeat_times, "N", &s.chord_arr, error)) {
    return false;
  }
  for (const Interval& r : fields[2]) {
    const int t =
        Clampi(Quantize(r.start, s.subbeat_times), 0,
               static_cast<int>(s.subbeat_times.size()) - 1);
    s.structure_events.push_back({t, r.label});
  }
  return ScoreToAbc(s, abc, error);
}

}  // namespace gufo::models::sheetsage2
#include "grammar.hpp"

#include <algorithm>
#include <cmath>
#include <tuple>

#include "tokenizer.hpp"

namespace gufo::models::sheetsage2 {
namespace {

void Allow(std::vector<char>* allowed, const TokenBlock& block) {
  for (std::uint32_t i = block.start; i < block.end; i++)
    (*allowed)[i] = 1;
}

double Median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const std::size_t n = values.size();
  return n % 2 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

constexpr int kFieldIndex(NotField field) {
  return static_cast<int>(field);
}

}  // namespace

TokenKind ClassifyToken(std::uint32_t token) {
  static constexpr struct {
    TokenKind kind;
    TokenBlock (*block)();
  } kTable[] = {
      {TokenKind::kPrompt, &tables::Prompt},
      {TokenKind::kShift, &tables::SubbeatShift},
      {TokenKind::kTime, &tables::Time},
      {TokenKind::kMeter, &tables::Meter},
      {TokenKind::kEighth, &tables::EighthPosition},
      {TokenKind::kStructure, &tables::Structure},
      {TokenKind::kKey, &tables::Key},
      {TokenKind::kMajmin, &tables::MajminChord},
      {TokenKind::kChord, &tables::FullChord},
      {TokenKind::kPitch, &tables::Pitch},
      {TokenKind::kDuration, &tables::Duration},
  };
  for (const auto& entry : kTable) {
    if (entry.block().Contains(token))
      return entry.kind;
  }
  return TokenKind::kSpecial;
}

std::vector<std::uint32_t> TaskPrefix() {
  std::vector<std::uint32_t> prefix{kSosToken};
  const TokenBlock prompt = tables::Prompt();
  const auto names = tables::PromptNames();
  for (const char* name :
       {"timestamp", "downbeat_meter", "structure", "key", "chord_full", "melody_full"}) {
    for (std::size_t i = 0; i < names.size(); i++) {
      if (names[i] == name)
        prefix.push_back(prompt.start + static_cast<std::uint32_t>(i));
    }
  }
  prefix.push_back(kOutToken);
  return prefix;
}

void Grammar::Allowed(std::vector<char>* allowed) const {
  std::fill(allowed->begin(), allowed->end(), 0);
  if (payload_count_ > 0)
    (*allowed)[kEosToken] = 1;
  if ((payload_count_ > 0 || in_shift_) && shift_run_ < 4)
    Allow(allowed, tables::SubbeatShift());
  if (incomplete_ == Incomplete::kRhythmAfterMeter) {
    Allow(allowed, tables::EighthPosition());
    return;
  }
  if (incomplete_ == Incomplete::kMelodyAfterPitch) {
    Allow(allowed, tables::Duration());
    Allow(allowed, tables::Pitch());
    return;
  }
  if (last_field_ < kFieldIndex(NotField::kTimestamp))
    Allow(allowed, tables::Time());
  if (last_field_ < kFieldIndex(NotField::kRhythm)) {
    Allow(allowed, tables::Meter());
    Allow(allowed, tables::EighthPosition());
  }
  if (last_field_ < kFieldIndex(NotField::kStructure))
    Allow(allowed, tables::Structure());
  if (last_field_ < kFieldIndex(NotField::kKey))
    Allow(allowed, tables::Key());
  if (last_field_ < kFieldIndex(NotField::kChord))
    Allow(allowed, tables::FullChord());
  if (last_field_ <= kFieldIndex(NotField::kMelody))
    Allow(allowed, tables::Pitch());
}

bool Grammar::Update(std::uint32_t token) {
  if (token == kEosToken)
    return true;
  const TokenKind kind = ClassifyToken(token);
  if (kind == TokenKind::kShift) {
    if (!in_shift_ && payload_count_ > 0) {
      payload_count_ = 0;
      last_field_ = kNoField;
      incomplete_ = Incomplete::kNone;
    }
    in_shift_ = true;
    shift_run_++;
    return false;
  }
  in_shift_ = false;
  shift_run_ = 0;
  payload_count_++;
  incomplete_ = Incomplete::kNone;
  switch (kind) {
    case TokenKind::kTime:
      last_field_ = kFieldIndex(NotField::kTimestamp);
      break;
    case TokenKind::kMeter:
      last_field_ = kFieldIndex(NotField::kRhythm);
      incomplete_ = Incomplete::kRhythmAfterMeter;
      break;
    case TokenKind::kEighth:
      last_field_ = kFieldIndex(NotField::kRhythm);
      break;
    case TokenKind::kStructure:
      last_field_ = kFieldIndex(NotField::kStructure);
      break;
    case TokenKind::kKey:
      last_field_ = kFieldIndex(NotField::kKey);
      break;
    case TokenKind::kMajmin:
    case TokenKind::kChord:
      last_field_ = kFieldIndex(NotField::kChord);
      break;
    case TokenKind::kPitch:
      last_field_ = kFieldIndex(NotField::kMelody);
      incomplete_ = Incomplete::kMelodyAfterPitch;
      break;
    case TokenKind::kDuration:
      last_field_ = kFieldIndex(NotField::kMelody);
      break;
    default:
      // The reference raises here; a drawn token can never reach this state,
      // so end the stream instead of corrupting it.
      return true;
  }
  return false;
}

bool DecodeEvents(const HeadConfig& head, std::span<const std::uint32_t> tokens,
                  double window_start, double accept_start, double accept_end,
                  double song_duration, int base_subbeat,
                  std::vector<NotEvent>* events, std::string* error) {
  const auto fail = [&](std::string message) {
    if (error != nullptr)
      *error = std::move(message);
    return false;
  };
  events->clear();
  std::size_t out_index = 0;
  for (std::size_t i = 1; i < tokens.size(); i++) {
    if (tokens[i] == kOutToken) {
      out_index = i;
      break;
    }
  }
  if (tokens.empty() || tokens[0] != kSosToken || out_index == 0)
    return fail("token stream without prefix");
  const TokenBlock shift = tables::SubbeatShift();
  const TokenBlock time = tables::Time();
  const TokenBlock meter = tables::Meter();
  const TokenBlock eighth = tables::EighthPosition();
  const TokenBlock structure = tables::Structure();
  const TokenBlock key = tables::Key();
  const TokenBlock majmin = tables::MajminChord();
  const TokenBlock chord = tables::FullChord();
  const TokenBlock pitch = tables::Pitch();
  const TokenBlock duration = tables::Duration();
  const auto meter_pairs = tables::MeterPairs();
  const auto structure_labels = tables::StructureLabels();
  const auto key_labels = tables::KeyLabels();
  const auto majmin_labels = tables::MajminChordLabels();
  const auto chord_labels = tables::FullChordLabels();
  const auto duration_templates = tables::DurationTemplates();

  std::vector<double> anchor_steps, anchor_times;
  std::size_t position = out_index + 1;
  int step = 0;
  while (position < tokens.size() && tokens[position] != kEosToken) {
    while (position < tokens.size() && ClassifyToken(tokens[position]) == TokenKind::kShift) {
      step += static_cast<int>(tokens[position]) - static_cast<int>(shift.start);
      position++;
    }
    NotEvent e;
    e.subbeat = step;
    bool payload = false;
    while (position < tokens.size()) {
      const std::uint32_t token = tokens[position];
      const TokenKind kind = ClassifyToken(token);
      if (kind == TokenKind::kShift || token == kEosToken)
        break;
      payload = true;
      switch (kind) {
        case TokenKind::kTime:
          e.has_timestamp = true;
          e.field_tokens[kFieldIndex(NotField::kTimestamp)].push_back(token);
          break;
        case TokenKind::kMeter: {
          const std::int64_t id = token - meter.start;
          e.has_meter = true;
          e.meter_num = meter_pairs[id].numerator;
          e.meter_den = meter_pairs[id].denominator;
          e.field_tokens[kFieldIndex(NotField::kRhythm)].push_back(token);
          break;
        }
        case TokenKind::kEighth:
          e.eighth = static_cast<int>(token - eighth.start);
          e.field_tokens[kFieldIndex(NotField::kRhythm)].push_back(token);
          break;
        case TokenKind::kStructure:
          e.structure = structure_labels[token - structure.start];
          e.field_tokens[kFieldIndex(NotField::kStructure)].push_back(token);
          break;
        case TokenKind::kKey:
          e.key = key_labels[token - key.start];
          e.field_tokens[kFieldIndex(NotField::kKey)].push_back(token);
          break;
        case TokenKind::kMajmin:
          e.chord = majmin_labels[token - majmin.start];
          e.field_tokens[kFieldIndex(NotField::kChord)].push_back(token);
          break;
        case TokenKind::kChord:
          e.chord = chord_labels[token - chord.start];
          e.field_tokens[kFieldIndex(NotField::kChord)].push_back(token);
          break;
        case TokenKind::kPitch: {
          const std::int64_t pitch_id = token - pitch.start;
          std::int64_t bin = 0;
          e.field_tokens[kFieldIndex(NotField::kMelody)].push_back(token);
          if (position + 1 < tokens.size() &&
              ClassifyToken(tokens[position + 1]) == TokenKind::kDuration) {
            bin = tokens[position + 1] - duration.start;
            e.field_tokens[kFieldIndex(NotField::kMelody)].push_back(tokens[position + 1]);
            position++;
          }
          e.melody.push_back({static_cast<int>(pitch_id % 128), pitch_id >= 128 ? 1 : 0,
                              duration_templates[bin], 0.0});
          break;
        }
        default:
          return fail("token " + std::to_string(token) + " has no field");
      }
      position++;
    }
    if (!payload)
      continue;
    if (e.field_tokens[kFieldIndex(NotField::kTimestamp)].size() == 1) {
      // A later timestamp at the same step replaces the earlier one.
      const double anchored =
          static_cast<double>(e.field_tokens[kFieldIndex(NotField::kTimestamp)][0] - time.start) /
          head.time_hz;
      if (!anchor_steps.empty() && anchor_steps.back() == step) {
        anchor_times.back() = anchored;
      } else {
        anchor_steps.push_back(step);
        anchor_times.push_back(anchored);
      }
    }
    events->push_back(e);
  }

  // Steps to seconds: linear between anchors, the median step length beyond
  // them, an eighth of a second per step without any.
  double step_seconds = 0.125;
  if (anchor_steps.size() >= 2) {
    std::vector<double> rates;
    for (std::size_t i = 0; i + 1 < anchor_steps.size(); i++) {
      rates.push_back((anchor_times[i + 1] - anchor_times[i]) /
                      std::max(anchor_steps[i + 1] - anchor_steps[i], 1.0));
    }
    const double median = Median(rates);
    if (std::isfinite(median) && median > 0)
      step_seconds = median;
  }
  const double window_length = head.window_seconds;
  const auto lookup = [&](double s) {
    if (anchor_steps.empty())
      return std::min(window_length, std::max(0.0, s * 0.125));
    if (s <= anchor_steps.front())
      return std::min(window_length, std::max(
                                         0.0, anchor_times.front() +
                                                  (s - anchor_steps.front()) * step_seconds));
    if (s >= anchor_steps.back())
      return std::min(window_length, std::max(
                                         0.0, anchor_times.back() +
                                                  (s - anchor_steps.back()) * step_seconds));
    std::size_t hi = 1;
    while (anchor_steps[hi] < s)
      hi++;
    const double a = anchor_steps[hi - 1];
    const double b = anchor_steps[hi];
    return anchor_times[hi - 1] +
           (anchor_times[hi] - anchor_times[hi - 1]) * (s - a) / (b - a);
  };
  std::vector<NotEvent> accepted;
  for (NotEvent& e : *events) {
    const double abs_time = window_start + lookup(e.subbeat);
    if (abs_time < accept_start - 1e-4 || abs_time >= accept_end - 1e-4 ||
        abs_time >= song_duration - 1e-4)
      continue;
    e.time = std::min(song_duration, std::max(0.0, abs_time));
    e.global_subbeat = base_subbeat + e.subbeat;
    for (NotNote& n : e.melody) {
      const double end = window_start + lookup(e.subbeat + n.duration_steps);
      n.end_time = std::min(song_duration, std::max(e.time + 0.04, end));
    }
    accepted.push_back(e);
  }
  *events = accepted;
  return true;
}

std::vector<std::uint32_t> OverlapPrefix(
    const std::vector<std::uint32_t>& task_prefix,
    const std::vector<NotEvent>& stitched, double window_start, double prefix_end,
    int* base_subbeat) {
  std::vector<const NotEvent*> source;
  for (const NotEvent& e : stitched) {
    if (e.time >= window_start - 1e-4 && e.time < prefix_end - 1e-4)
      source.push_back(&e);
  }
  std::stable_sort(source.begin(), source.end(), [](const NotEvent* a, const NotEvent* b) {
    return std::tie(a->global_subbeat, a->time) < std::tie(b->global_subbeat, b->time);
  });
  std::size_t first = 0;
  while (first < source.size() && !source[first]->has_timestamp &&
         source[first]->field_tokens[kFieldIndex(NotField::kRhythm)].empty())
    first++;
  if (first == source.size())
    return {};
  source.erase(source.begin(), source.begin() + static_cast<long>(first));
  *base_subbeat = source[0]->global_subbeat;

  // The context in force before the first prefix event.
  std::vector<std::uint32_t> context[kFieldIndex(NotField::kCount)];
  for (const NotEvent& e : stitched) {
    if (e.time > source[0]->time + 1e-6)
      continue;
    for (const NotField field :
         {NotField::kStructure, NotField::kKey, NotField::kChord}) {
      if (!e.field_tokens[kFieldIndex(field)].empty())
        context[kFieldIndex(field)] = e.field_tokens[kFieldIndex(field)];
    }
    for (std::uint32_t token : e.field_tokens[kFieldIndex(NotField::kRhythm)]) {
      if (ClassifyToken(token) == TokenKind::kMeter) {
        context[kFieldIndex(NotField::kRhythm)] = {token};
        break;
      }
    }
  }

  const TokenBlock shift = tables::SubbeatShift();
  const TokenBlock time = tables::Time();
  std::vector<std::uint32_t> out = task_prefix;
  int previous = 0;
  for (std::size_t i = 0; i < source.size(); i++) {
    const NotEvent& e = *source[i];
    const int step = std::max(0, e.global_subbeat - *base_subbeat);
    int shift_amount = step - previous;
    previous = step;
    const int chunk = shift.end - shift.start - 1;
    while (shift_amount > chunk) {
      out.push_back(shift.end - 1);
      shift_amount -= chunk;
    }
    out.push_back(shift.start + static_cast<std::uint32_t>(shift_amount));
    std::vector<std::uint32_t> fields[kFieldIndex(NotField::kCount)];
    for (int f = 0; f < kFieldIndex(NotField::kCount); f++)
      fields[f] = e.field_tokens[f];
    if (!fields[kFieldIndex(NotField::kTimestamp)].empty()) {
      int time_id = static_cast<int>(std::lround(
          (e.time - window_start) *
          static_cast<double>(time.end - time.start) / tables::AudioLengthSeconds()));
      time_id = std::max(0, std::min(time_id, static_cast<int>(time.end - time.start) - 1));
      fields[kFieldIndex(NotField::kTimestamp)] = {
          time.start + static_cast<std::uint32_t>(time_id)};
    }
    if (i == 0) {
      for (const NotField field :
           {NotField::kStructure, NotField::kKey, NotField::kChord}) {
        if (fields[kFieldIndex(field)].empty() &&
            !context[kFieldIndex(field)].empty())
          fields[kFieldIndex(field)] = context[kFieldIndex(field)];
      }
      bool has_meter = false;
      bool has_eighth = false;
      for (std::uint32_t token : fields[kFieldIndex(NotField::kRhythm)]) {
        has_meter = has_meter || ClassifyToken(token) == TokenKind::kMeter;
        has_eighth = has_eighth || ClassifyToken(token) == TokenKind::kEighth;
      }
      if (has_eighth && !has_meter && !context[kFieldIndex(NotField::kRhythm)].empty())
        fields[kFieldIndex(NotField::kRhythm)].insert(
            fields[kFieldIndex(NotField::kRhythm)].begin(),
            context[kFieldIndex(NotField::kRhythm)][0]);
    }
    for (int f = 0; f < kFieldIndex(NotField::kCount); f++)
      out.insert(out.end(), fields[f].begin(), fields[f].end());
  }
  return out;
}

}  // namespace gufo::models::sheetsage2
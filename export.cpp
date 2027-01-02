#include "export.hpp"

#include <algorithm>
#include <cstdio>

namespace gufo::models::sheetsage2 {
namespace {

std::string Seconds(double value) {
  char text[32];
  std::snprintf(text, sizeof(text), "%.6f", value);
  return text;
}

}  // namespace

std::vector<SongSection> SongSections(const std::vector<NotEvent>& events,
                                      double duration) {
  std::vector<SongSection> sections;
  for (const NotEvent& e : events) {
    if (e.structure.empty() || e.time >= duration)
      continue;
    if (!sections.empty()) {
      if (sections.back().label == e.structure)
        continue;
      sections.back().end = e.time;
    }
    sections.push_back({e.time, duration, e.structure});
  }
  std::erase_if(sections, [](const SongSection& s) { return s.end <= s.start; });
  return sections;
}

std::string EventsTsv(const std::vector<NotEvent>& events) {
  std::string out = "time\tglobal_subbeat\tfields\n";
  for (const NotEvent& e : events) {
    std::string fields;
    const auto add = [&](const std::string& field) {
      fields += (fields.empty() ? "" : "; ") + field;
    };
    if (e.has_meter)
      add("meter=" + std::to_string(e.meter_num) + "/" + std::to_string(e.meter_den));
    if (e.eighth >= 0)
      add("eighth_position=" + std::to_string(e.eighth));
    if (!e.structure.empty())
      add("structure=" + e.structure);
    if (!e.key.empty())
      add("key=" + e.key);
    if (!e.chord.empty())
      add("chord=" + e.chord);
    if (!e.melody.empty()) {
      std::string notes;
      for (const NotNote& n : e.melody) {
        notes += (notes.empty() ? "" : ",") + ("pitch=" + std::to_string(n.pitch)) +
                 ":track=" + std::to_string(n.track) + ":end=" + Seconds(n.end_time);
      }
      add("melody=[" + notes + "]");
    }
    out += Seconds(e.time) + "\t" + std::to_string(e.global_subbeat) + "\t" + fields + "\n";
  }
  return out;
}

}  // namespace gufo::models::sheetsage2

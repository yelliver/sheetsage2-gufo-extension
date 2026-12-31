#ifndef GUFO_MODELS_SHEETSAGE2_EXPORT_HPP_
#define GUFO_MODELS_SHEETSAGE2_EXPORT_HPP_

#include <string>
#include <vector>

#include "notation.hpp"

namespace gufo::models::sheetsage2 {

/// One labelled part of the song, in seconds.
struct SongSection {
  double start{0.0};
  double end{0.0};
  std::string label;
};

/// The structure labels of the events as consecutive sections: each lasts
/// until the label changes or the song ends.
[[nodiscard]] std::vector<SongSection> SongSections(
    const std::vector<NotEvent>& events, double duration);

/// The decoded events as tab-separated text with a header row: time in
/// seconds, global subbeat and the fields each event carries. It needs no
/// score, so it survives a song whose events do not fit the ABC grid.
[[nodiscard]] std::string EventsTsv(const std::vector<NotEvent>& events);

}  // namespace gufo::models::sheetsage2

#endif  // GUFO_MODELS_SHEETSAGE2_EXPORT_HPP_

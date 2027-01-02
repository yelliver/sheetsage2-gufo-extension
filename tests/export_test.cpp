// The results that do not depend on an ABC score: timed sections and the
// event listing.
#include <iostream>
#include <string>
#include <vector>

#include "export.hpp"

namespace sheetsage2 = gufo::models::sheetsage2;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& message) {
  std::cout << (condition ? "ok   " : "FAIL ") << message << '\n';
  if (!condition)
    ++failures;
}

sheetsage2::NotEvent Section(double time, const std::string& label) {
  sheetsage2::NotEvent event;
  event.time = time;
  event.structure = label;
  return event;
}

}  // namespace

int main() {
  const auto sections = sheetsage2::SongSections(
      {Section(1.0, "intro"), Section(5.0, ""), Section(8.0, "verse"),
       Section(12.0, "verse"), Section(20.0, "chorus"), Section(20.0, "bridge"),
       Section(31.0, "outro")},
      30.0);
  Expect(sections.size() == 3U, "repeated, empty and out-of-song labels add no section");
  if (sections.size() == 3U) {
    Expect(sections[0].label == "intro" && sections[0].start == 1.0 && sections[0].end == 8.0,
           "a section ends where the next label starts");
    Expect(sections[1].label == "verse" && sections[1].end == 20.0,
           "a repeated label extends its section");
    Expect(sections[2].label == "bridge" && sections[2].end == 30.0,
           "the last section ends with the song");
  }
  Expect(sheetsage2::SongSections({}, 30.0).empty(), "no events, no sections");

  sheetsage2::NotEvent event = Section(1.5, "verse");
  event.global_subbeat = 4;
  event.has_meter = true;
  event.meter_num = 3;
  event.meter_den = 4;
  event.eighth = 2;
  event.key = "C:major";
  event.chord = "G:7";
  event.melody = {{60, 0, 2, 1.75}, {48, 1, 4, 2.0}};
  Expect(sheetsage2::EventsTsv({event}) ==
             "time\tglobal_subbeat\tfields\n"
             "1.500000\t4\tmeter=3/4; eighth_position=2; structure=verse; key=C:major; "
             "chord=G:7; melody=[pitch=60:track=0:end=1.750000,"
             "pitch=48:track=1:end=2.000000]\n",
         "the event listing carries every field");
  return failures == 0 ? 0 : 1;
}

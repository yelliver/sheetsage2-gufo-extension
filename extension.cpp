#include <gufo/ext/asr.hpp>
#include <gufo/ext/registry.hpp>

#include <string>
#include <string_view>

#include "config.hpp"
#include "probe.hpp"

namespace gufo::models::sheetsage2 {

bool ProbeSheetSage2(std::string_view model_root) {
  return IsSheetSage2Directory(std::string(model_root));
}

bool ResolveSheetSage2Artifacts(std::string_view model_root, std::string* error) {
  HeadConfig head{};
  MertConfig mert{};
  // The released shape only; the encoder directory is resolved when the
  // runner is created, because --mert-model only reaches that far.
  return LoadSheetSage2Config(std::string(model_root), &head, &mert, error);
}

}  // namespace gufo::models::sheetsage2

void sheetsage2_register(gufo::ext::Registry& registry) {
  using namespace gufo::models::sheetsage2;
  registry.AddAsrProvider({
      .id = "sheetsage2",
      .probe = &ProbeSheetSage2,
      .resolve = &ResolveSheetSage2Artifacts,
      .create = nullptr,
  });
}
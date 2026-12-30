#pragma once

#include <memory>
#include <string>
#include <string_view>

#include <gufo/ext/asr.hpp>

namespace gufo::models::sheetsage2 {

[[nodiscard]] bool ProbeSheetSage2(std::string_view model_root);
[[nodiscard]] bool ResolveSheetSage2Artifacts(std::string_view model_root,
                                              std::string* error = nullptr);

#if defined(ENGINE_ENABLE_HIP)
[[nodiscard]] std::unique_ptr<ext::AsrRunner> CreateSheetSage2Runner(
    const std::string& model_root, std::size_t maximum_context_tokens,
    std::string* error = nullptr);
[[nodiscard]] std::unique_ptr<ext::AsrRunner> CreateSheetSage2RunnerWithOptions(
    const ext::AsrRunnerOptions& options, std::string* error = nullptr);
#endif

}  // namespace gufo::models::sheetsage2
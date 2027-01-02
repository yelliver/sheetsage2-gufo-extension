#include <gufo/ext/asr.hpp>
#include <gufo/ext/generated/sheetsage2_constants.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/registry.hpp>

#include <string>

#include "hip/runtime.hpp"
#include "probe.hpp"

namespace gufo::models::sheetsage2 {

#if defined(ENGINE_ENABLE_HIP)
class SheetSage2RunnerImpl : public ext::AsrRunner {
 public:
  explicit SheetSage2RunnerImpl(std::unique_ptr<hip::SheetSage2Runtime> runtime)
      : runtime_(std::move(runtime)) {}

  bool Transcribe(const ext::TranscriptionRequest& request,
                  const ext::CancellationCheck& is_cancelled,
                  ext::TranscriptionResult* result,
                  std::string* error) override {
    return runtime_->Transcribe(request, is_cancelled, result, error);
  }

  std::size_t DefaultNewTokens() const override {
    return runtime_->DefaultNewTokens();
  }
  std::size_t MaximumNewTokens() const override {
    return runtime_->MaximumNewTokens();
  }
  std::uint64_t MaximumAudioSeconds() const override {
    return runtime_->MaximumAudioSeconds();
  }
  std::uint32_t InputSampleRate() const override {
    return runtime_->InputSampleRate();
  }

  std::string ModelId() const override { return "sheetsage2"; }

 private:
  std::unique_ptr<hip::SheetSage2Runtime> runtime_;
};

std::unique_ptr<ext::AsrRunner> CreateSheetSage2Runner(
    const std::string& model_root, std::size_t maximum_context_tokens,
    std::string* error) {
  (void)maximum_context_tokens;
  auto runtime = hip::SheetSage2Runtime::Create(model_root, {}, error);
  if (!runtime) {
    return nullptr;
  }
  return std::make_unique<SheetSage2RunnerImpl>(std::move(runtime));
}

std::unique_ptr<ext::AsrRunner> CreateSheetSage2RunnerWithOptions(
    const ext::AsrRunnerOptions& options, std::string* error) {
  if (!options.projector_path.empty()) {
    if (error != nullptr) {
      *error = "SheetSage2 does not take --mmproj";
    }
    return nullptr;
  }
  const std::string* mert_model =
      ext::FindOption<std::string>(options.provider_options, "--mert-model");
  const bool* melody_only =
      ext::FindOption<bool>(options.provider_options, "--melody-only");
  const bool* bf16 = ext::FindOption<bool>(options.provider_options, "--bf16");
  auto runtime = hip::SheetSage2Runtime::Create(
      options.model_root, mert_model != nullptr ? *mert_model : std::string(),
      error, {.melody_only = melody_only != nullptr && *melody_only,
              .bf16 = bf16 != nullptr && *bf16});
  if (!runtime) {
    return nullptr;
  }
  return std::make_unique<SheetSage2RunnerImpl>(std::move(runtime));
}
#endif

}  // namespace gufo::models::sheetsage2

void sheetsage2_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_sheetsage2::kProvider_sheetsage2);
#if defined(ENGINE_ENABLE_HIP)
  using namespace gufo::models::sheetsage2;
  registry.AddAsrProvider({
      .id = "sheetsage2",
      .probe = &ProbeSheetSage2,
      .resolve = &ResolveSheetSage2Artifacts,
      .create = &CreateSheetSage2Runner,
      .create_with_options = &CreateSheetSage2RunnerWithOptions,
  });
#endif
}
#ifndef GUFO_MODELS_SHEETSAGE2_AUDIO_HPP_
#define GUFO_MODELS_SHEETSAGE2_AUDIO_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace gufo::models::sheetsage2 {

/// The sample rate of the whole pipeline.
inline constexpr std::uint32_t kSampleRate = 24000;

/// Decodes an audio file into the mono 24 kHz waveform the model reads: a
/// strict PCM or float WAV first, other containers the shared decoder reads as
/// a fallback, the channels mixed down, and the rate converted only when it
/// differs. An input already at 24 kHz is copied exactly, preserving the
/// official-reference waveform.
[[nodiscard]] bool LoadModelAudio(std::span<const std::byte> bytes,
                                  std::vector<float>* mono24k,
                                  std::string* error = nullptr);

}  // namespace gufo::models::sheetsage2

#endif  // GUFO_MODELS_SHEETSAGE2_AUDIO_HPP_
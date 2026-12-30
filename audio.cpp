#include "audio.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>

#include "gufo/ext/audio.hpp"
#include "gufo/ext/experimental/audio_resample.hpp"

namespace gufo::models::sheetsage2 {
namespace {

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

// The strict reader serve, Qwen3-ASR and Qwen3-TTS share: interleaved PCM16 up
// to 32 bits or float32 WAV.
constexpr core::AudioLimits kWavLimits{
    .max_channels = 8,
    .max_sample_rate = 192000,
    .max_seconds = 3600,
    .max_pcm_bits = 32,
};

// Everything else the shared decoder reads, mixed down while decoding: a
// transcription only ever needs one channel.
constexpr core::AudioLimits kEncodedLimits{
    .formats = core::AudioFormats::kAll,
    .max_channels = kWavLimits.max_channels,
    .max_sample_rate = kWavLimits.max_sample_rate,
    .max_seconds = kWavLimits.max_seconds,
    .downmix_mono = true,
};

std::string Message(core::AudioStatus status) {
  switch (status) {
    case core::AudioStatus::kUnrecognized:
    case core::AudioStatus::kUnsupportedCodec:
    case core::AudioStatus::kUnsupportedLayout:
      return "SheetSage2 input must be WAV, FLAC, MP3, Ogg, WebM or M4A";
    case core::AudioStatus::kMalformedHeader:
      return "SheetSage2 audio header is invalid";
    case core::AudioStatus::kOutOfBounds:
      return "SheetSage2 audio must have 1 to 8 channels, at most 192 kHz and at most one hour";
    case core::AudioStatus::kNoAudio:
      return "SheetSage2 audio contains no samples";
    case core::AudioStatus::kTooLong:
      return "SheetSage2 audio must be at most one hour";
    case core::AudioStatus::kTruncated:
      return "SheetSage2 audio is truncated";
    case core::AudioStatus::kNonFinite:
      return "SheetSage2 audio contains non-finite samples";
    case core::AudioStatus::kStopped:
      break;
  }
  return "SheetSage2 audio could not be decoded";
}

}  // namespace

bool LoadModelAudio(std::span<const std::byte> bytes,
                    std::vector<float>* mono24k, std::string* error) {
  if (mono24k == nullptr) {
    SetError(error, "SheetSage2 audio output must not be null");
    return false;
  }
  mono24k->clear();
  core::DecodedAudio audio;
  try {
    audio = core::DecodeAudio(bytes, kWavLimits);
  } catch (const core::AudioError& first) {
    // Only a container, codec or sample width the strict reader does not take
    // goes on to the shared decoder; a WAV it rejected for any other reason,
    // such as its length, would be rejected there too.
    if (first.status() != core::AudioStatus::kUnrecognized &&
        first.status() != core::AudioStatus::kUnsupportedCodec &&
        first.status() != core::AudioStatus::kUnsupportedLayout) {
      SetError(error, Message(first.status()));
      return false;
    }
    try {
      audio = core::DecodeAudio(bytes, kEncodedLimits);
    } catch (const core::AudioError& second) {
      SetError(error, Message(second.status()));
      return false;
    }
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }

  std::vector<float> mono = std::move(audio.samples);
  if (audio.channels > 1U) {
    mono = core::DownmixMono(std::span<const float>(mono), audio.channels);
  }
  if (audio.sample_rate != kSampleRate) {
    mono = core::ResampleWindowedSinc(std::move(mono), audio.sample_rate,
                                      kSampleRate);
  }
  *mono24k = std::move(mono);
  return true;
}

}  // namespace gufo::models::sheetsage2
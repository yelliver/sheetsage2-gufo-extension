#ifndef GUFO_MODELS_SHEETSAGE2_HIP_MEL_HPP_
#define GUFO_MODELS_SHEETSAGE2_HIP_MEL_HPP_

#include <cstddef>
#include <vector>

namespace gufo::models::sheetsage2::hip {

/// The log mel frontend tables, read from the MERT checkpoint's
/// feature_extractor tensors.
struct MelTables {
  std::vector<float> window;  ///< [win] the spectrogram window.
  std::vector<float> fb;      ///< [n_fft / 2 + 1][mel_bins] filterbank.
  std::vector<float> mean;    ///< [mel_bins] per-bin dB mean.
  std::vector<float> scale;   ///< [mel_bins] per-bin dB std.
  std::vector<int> lo;        ///< [mel_bins] first nonzero filterbank row.
  std::vector<int> hi;        ///< [mel_bins] one past the last nonzero row.
};

/// Computes the per-bin filterbank spans of `tables` from its filterbank.
void PrepareMelTables(MelTables* tables);

/// The torchaudio pipeline of the checkpoint over one window: centered
/// reflect-padded STFT, power spectrum, mel filterbank, dB, per-bin
/// normalization. The output is frame-major [frames][mel_bins] with
/// frames = n_samples / hop; the last partial frame is dropped, exactly as
/// the reference drops it.
void ComputeMel(const MelTables& tables, std::size_t hop, const float* audio,
                std::size_t n_samples, std::vector<float>* mel);

}  // namespace gufo::models::sheetsage2::hip

#endif  // GUFO_MODELS_SHEETSAGE2_HIP_MEL_HPP_
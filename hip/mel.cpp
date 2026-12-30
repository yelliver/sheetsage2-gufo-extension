#include "hip/mel.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <thread>
#include <vector>

namespace gufo::models::sheetsage2::hip {
namespace {

// In-place radix-2 FFT on interleaved complex pairs, n a power of two: the
// reference's algorithm; its twiddles come from a float recurrence, so the
// match is within float rounding, not bit for bit.
void Fft(float* re, float* im, std::size_t n) {
  for (std::size_t i = 1, j = 0; i < n; i++) {
    std::size_t bit = n >> 1;
    for (; j & bit; bit >>= 1) {
      j ^= bit;
    }
    j ^= bit;
    if (i < j) {
      std::swap(re[i], re[j]);
      std::swap(im[i], im[j]);
    }
  }
  for (std::size_t len = 2; len <= n; len <<= 1) {
    const double angle = -2.0 * std::numbers::pi_v<double> /
                         static_cast<double>(len);
    const float wr = static_cast<float>(std::cos(angle));
    const float wi = static_cast<float>(std::sin(angle));
    for (std::size_t i = 0; i < n; i += len) {
      float cr = 1.0F, ci = 0.0F;
      for (std::size_t j = 0; j < len / 2; j++) {
        const std::size_t a = i + j;
        const std::size_t b = i + j + len / 2;
        const float xr = re[b] * cr - im[b] * ci;
        const float xi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
        const float nr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = nr;
      }
    }
  }
}

void Frames(const MelTables& tables, std::size_t hop, const float* audio,
            std::size_t n_samples, std::size_t first, std::size_t last,
            std::vector<float>* mel) {
  const std::size_t n_fft = tables.window.size();
  const std::size_t half = n_fft / 2;
  const std::size_t bins = half + 1;
  const std::size_t mel_bins = tables.mean.size();
  std::vector<float> re(n_fft), im(n_fft), power(bins);
  for (std::size_t f = first; f < last; f++) {
    const long long start =
        static_cast<long long>(f) * static_cast<long long>(hop) -
        static_cast<long long>(half);
    for (std::size_t i = 0; i < n_fft; i++) {
      long long index = start + static_cast<long long>(i);
      // The reflect padding of the centered frames, at both ends.
      if (index < 0) {
        index = -index;
      } else if (index >= static_cast<long long>(n_samples)) {
        index = 2 * (static_cast<long long>(n_samples) - 1) - index;
      }
      re[i] = audio[static_cast<std::size_t>(index)] * tables.window[i];
      im[i] = 0.0F;
    }
    Fft(re.data(), im.data(), n_fft);
    for (std::size_t b = 0; b < bins; b++) {
      power[b] = re[b] * re[b] + im[b] * im[b];
    }
    float* row = mel->data() + f * mel_bins;
    for (std::size_t k = 0; k < mel_bins; k++) {
      double acc = 0.0;
      for (int b = tables.lo[k]; b < tables.hi[k]; b++) {
        acc += static_cast<double>(power[static_cast<std::size_t>(b)]) *
               tables.fb[static_cast<std::size_t>(b) * mel_bins + k];
      }
      const float db =
          10.0F * std::log10f(std::fmax(static_cast<float>(acc), 1e-10F));
      row[k] = (db - tables.mean[k]) /
               std::fmax(tables.scale[k], 1e-5F);
    }
  }
}

}  // namespace

void PrepareMelTables(MelTables* tables) {
  const std::size_t mel_bins = tables->mean.size();
  const std::size_t bins = tables->fb.size() / mel_bins;
  tables->lo.assign(mel_bins, bins);
  tables->hi.assign(mel_bins, 0);
  for (std::size_t k = 0; k < mel_bins; k++) {
    int lo = static_cast<int>(bins);
    int hi = 0;
    for (std::size_t b = 0; b < bins; b++) {
      if (tables->fb[b * mel_bins + k] != 0.0F) {
        lo = std::min(lo, static_cast<int>(b));
        hi = std::max(hi, static_cast<int>(b) + 1);
      }
    }
    tables->lo[k] = lo;
    tables->hi[k] = hi;
  }
}

void ComputeMel(const MelTables& tables, std::size_t hop, const float* audio,
                std::size_t n_samples, std::vector<float>* mel) {
  const std::size_t mel_bins = tables.mean.size();
  const std::size_t frames = n_samples / hop;
  mel->assign(frames * mel_bins, 0.0F);
  if (frames == 0) {
    return;
  }
  unsigned threads = std::thread::hardware_concurrency();
  if (threads == 0) {
    threads = 1;
  }
  threads = std::min<std::size_t>(threads, frames);
  threads = std::min<std::size_t>(threads, 32);
  if (threads <= 1) {
    Frames(tables, hop, audio, n_samples, 0, frames, mel);
    return;
  }
  std::vector<std::thread> workers;
  workers.reserve(threads - 1);
  const std::size_t chunk = (frames + threads - 1) / threads;
  for (unsigned t = 1; t < threads; t++) {
    const std::size_t first = std::min(frames, t * chunk);
    const std::size_t last = std::min(frames, first + chunk);
    if (first >= last) {
      break;
    }
    workers.emplace_back([&tables, hop, audio, n_samples, first, last, mel] {
      Frames(tables, hop, audio, n_samples, first, last, mel);
    });
  }
  Frames(tables, hop, audio, n_samples, 0, std::min(frames, chunk), mel);
  for (std::thread& worker : workers) {
    worker.join();
  }
}

}  // namespace gufo::models::sheetsage2::hip
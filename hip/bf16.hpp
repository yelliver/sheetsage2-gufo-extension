#ifndef GUFO_MODELS_SHEETSAGE2_HIP_BF16_HPP_
#define GUFO_MODELS_SHEETSAGE2_HIP_BF16_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstring>

namespace gufo::models::sheetsage2::hip {

/// The bits of `value` as BF16, rounded to nearest even; NaN stays NaN.
__host__ __device__ inline std::uint16_t Bf16FromFloat(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7FFFFFFFU) > 0x7F800000U) {
    return static_cast<std::uint16_t>((bits >> 16U) | 0x40U);
  }
  bits += 0x7FFFU + ((bits >> 16U) & 1U);
  return static_cast<std::uint16_t>(bits >> 16U);
}

}  // namespace gufo::models::sheetsage2::hip

#endif  // GUFO_MODELS_SHEETSAGE2_HIP_BF16_HPP_

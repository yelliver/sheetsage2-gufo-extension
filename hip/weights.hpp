#ifndef GUFO_MODELS_SHEETSAGE2_HIP_WEIGHTS_HPP_
#define GUFO_MODELS_SHEETSAGE2_HIP_WEIGHTS_HPP_

#include <array>
#include <cstddef>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "config.hpp"
#include "hip/mel.hpp"
#include "safetensors.hpp"

namespace gufo::models::sheetsage2::hip {

/// FP32 weights staged on the host, uploaded as one device allocation. The
/// host staging is freed by Upload.
class WeightStore {
 public:
  WeightStore() = default;
  WeightStore(const WeightStore&) = delete;
  WeightStore& operator=(const WeightStore&) = delete;
  ~WeightStore();

  /// Makes room for `count` floats, so staging does not regrow the buffer.
  void Reserve(std::size_t count) { blob_.reserve(count); }
  /// Stages a copy of `values` under `name`; a second Stage replaces it.
  void Stage(std::string name, std::vector<float> values);
  /// Stages `values` rounded to BF16, two to a float slot; Device() then
  /// points at the packed BF16 values.
  void StageBf16(std::string name, std::span<const float> values);
  /// The staged host values, valid until Upload.
  [[nodiscard]] std::span<const float> Host(std::string_view name) const;
  /// One hipMalloc for every staged tensor; frees the host staging.
  void Upload(std::string* error);
  /// The bytes Upload allocates on the device.
  [[nodiscard]] std::size_t Bytes() const {
    return blob_.size() * sizeof(float);
  }
  /// The device pointer of a staged tensor; null when it was not staged.
  [[nodiscard]] const float* Device(std::string_view name) const;

 private:
  struct Entry {
    std::size_t offset{0};
    std::size_t count{0};
  };
  std::vector<float> blob_;
  std::map<std::string, Entry, std::less<>> entries_;
  void* device_{nullptr};
};

/// One ConvNeXt block of a subsampling module.
struct MertConvNextWeights {
  const float *dw_w{nullptr}, *dw_b{nullptr};
  const float *ln_w{nullptr}, *ln_b{nullptr};
  const float *up_w{nullptr}, *up_b{nullptr};
  const float *grn_w{nullptr}, *grn_b{nullptr};
  const float *down_w{nullptr}, *down_b{nullptr};
};

/// One subsampling module: the resampling kernel of blocks after the first,
/// then its ConvNeXt blocks.
struct MertSubWeights {
  const float *rs_ln_w{nullptr}, *rs_ln_b{nullptr}, *rs_w{nullptr},
      *rs_b{nullptr};
  std::array<MertConvNextWeights, 5> layers;
};

/// One conformer layer.
struct MertLayerWeights {
  const float *ffn1_ln_w{nullptr}, *ffn1_ln_b{nullptr}, *ffn1_w1{nullptr},
      *ffn1_b1{nullptr}, *ffn1_w2{nullptr}, *ffn1_b2{nullptr};
  const float *attn_ln_w{nullptr}, *attn_ln_b{nullptr}, *q_w{nullptr},
      *q_b{nullptr}, *k_w{nullptr}, *k_b{nullptr}, *v_w{nullptr}, *v_b{nullptr},
      *o_w{nullptr}, *o_b{nullptr};
  const float *conv_ln_w{nullptr}, *conv_ln_b{nullptr}, *conv_pw1{nullptr},
      *conv_dw{nullptr}, *conv_dw_ln_w{nullptr}, *conv_dw_ln_b{nullptr},
      *conv_pw2{nullptr};
  const float *ffn2_ln_w{nullptr}, *ffn2_ln_b{nullptr}, *ffn2_w1{nullptr},
      *ffn2_b1{nullptr}, *ffn2_w2{nullptr}, *ffn2_b2{nullptr};
  const float *final_ln_w{nullptr}, *final_ln_b{nullptr};
};

struct MertWeights {
  std::array<MertSubWeights, 3> sub;
  std::array<MertLayerWeights, 24> layers;
};

struct DecoderLayerWeights {
  const float *sa_q_w{nullptr}, *sa_q_b{nullptr}, *sa_k_w{nullptr},
      *sa_k_b{nullptr}, *sa_v_w{nullptr}, *sa_v_b{nullptr}, *sa_o_w{nullptr},
      *sa_o_b{nullptr}, *sa_ln_w{nullptr}, *sa_ln_b{nullptr};
  const float *ca_q_w{nullptr}, *ca_q_b{nullptr}, *ca_k_w{nullptr},
      *ca_k_b{nullptr}, *ca_v_w{nullptr}, *ca_v_b{nullptr}, *ca_o_w{nullptr},
      *ca_o_b{nullptr}, *ca_ln_w{nullptr}, *ca_ln_b{nullptr};
  const float *fc1_w{nullptr}, *fc1_b{nullptr}, *fc2_w{nullptr},
      *fc2_b{nullptr}, *final_ln_w{nullptr}, *final_ln_b{nullptr};
};

struct HeadWeights {
  /// The tied embedding and output projection, [vocabulary][hidden].
  const float* embed{nullptr};
  /// The learned positions, [max_output + 2][hidden]; row pos + 2 is the
  /// position of the token at cache row pos, like BART.
  const float* positions{nullptr};
  const float* emb_ln_w{nullptr};
  const float* emb_ln_b{nullptr};
  std::array<DecoderLayerWeights, 6> layers;
  /// encoder_projection, [head hidden][encoder hidden].
  const float* proj_w{nullptr};
  const float* proj_b{nullptr};
  /// The 25 layer-mix logits, softmaxed by the runtime.
  const float* layer_weight{nullptr};
};

/// The floats LoadMert and LoadHead stage together: every tensor but the mel
/// frontend's and the LoRA terms, which are merged.
[[nodiscard]] std::size_t StagedFloats(const SafetensorsFile& mert,
                                       const SafetensorsFile& head);

/// Stages the MERT encoder into `store`: the 24 attention projections with
/// the SheetSage2 LoRA terms merged in, the resampling kernels permuted to
/// the frame-major pair layout, every other tensor as released. The mel
/// frontend tables come back on the host for ComputeMel. With `bf16` the
/// weights of the encoder's projections are staged as packed BF16.
bool LoadMert(const SafetensorsFile& mert, const SafetensorsFile& head,
              const MertConfig& config, float lora_scale,
              std::size_t lora_rank, WeightStore* store,
              MelTables* mel_tables, std::string* error, bool bf16 = false);

/// Stages the SheetSage2 head into `store`. `encoder` gives the MERT hidden
/// width the encoder projection reads.
bool LoadHead(const SafetensorsFile& head, const HeadConfig& config,
              const MertConfig& encoder, WeightStore* store,
              std::string* error);

/// Reads the device pointers of the staged MERT tensors. Throws when a
/// tensor is missing, which only a checkpoint bug can cause.
[[nodiscard]] MertWeights BindMert(const WeightStore& store,
                                   const MertConfig& config);

/// Reads the device pointers of the staged head tensors.
[[nodiscard]] HeadWeights BindHead(const WeightStore& store);

}  // namespace gufo::models::sheetsage2::hip

#endif  // GUFO_MODELS_SHEETSAGE2_HIP_WEIGHTS_HPP_
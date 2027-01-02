#include "safetensors.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstring>
#include <gufo/ext/safetensors.hpp>
#include <stdexcept>

namespace gufo::models::sheetsage2 {

std::unique_ptr<SafetensorsFile> SafetensorsFile::Open(
    const std::filesystem::path& path, std::string* error) {
  const auto fail = [&](std::string message) {
    if (error != nullptr)
      *error = path.string() + ": " + message;
    return nullptr;
  };
  auto result = std::unique_ptr<SafetensorsFile>(new SafetensorsFile());
  std::string open_error;
  result->file_ = platform::ReadOnlyMappedFile::Open(path, &open_error);
  if (!result->file_.valid())
    return fail(open_error.empty() ? "cannot map file" : open_error);
  const std::uint8_t* data = result->file_.data();
  // Gufo's reader checks that every tensor's bytes match its type and shape
  // and that the tensors tile the payload.
  try {
    const safetensors::Header header = safetensors::Parse(
        {reinterpret_cast<const std::byte*>(data), result->file_.size()});
    result->payload_offset_ = static_cast<std::size_t>(header.payload_offset);
    for (const safetensors::Tensor& tensor : header.tensors) {
      result->tensors_.emplace(
          tensor.name,
          TensorInfo{.dtype = std::string(safetensors::Name(tensor.dtype)),
                     .shape = tensor.shape,
                     .offset = tensor.begin,
                     .bytes = tensor.end - tensor.begin});
    }
  } catch (const std::exception& exception) {
    return fail(exception.what());
  }
  return result;
}

const TensorInfo* SafetensorsFile::Find(std::string_view name) const {
  const auto found = tensors_.find(name);
  return found == tensors_.end() ? nullptr : &found->second;
}

const TensorInfo& SafetensorsFile::Require(
    std::string_view name, std::string_view dtype,
    std::span<const std::uint64_t> shape) const {
  const TensorInfo* tensor = Find(name);
  if (tensor == nullptr)
    throw std::runtime_error("missing tensor " + std::string(name));
  if (tensor->dtype != dtype || !std::ranges::equal(tensor->shape, shape))
    throw std::runtime_error("unexpected dtype or shape for tensor " +
                             std::string(name));
  return *tensor;
}

std::vector<float> SafetensorsFile::ReadFloat(const TensorInfo& tensor) const {
  const std::uint8_t* source = payload() + tensor.offset;
  std::vector<float> values;
  if (tensor.dtype == "F32") {
    values.resize(tensor.bytes / sizeof(float));
    std::memcpy(values.data(), source, values.size() * sizeof(float));
  } else if (tensor.dtype == "BF16") {
    values.resize(tensor.bytes / 2);
    for (std::size_t i = 0; i < values.size(); ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, source + 2 * i, 2);
      values[i] = std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
    }
  } else {
    throw std::runtime_error("unsupported tensor dtype " + tensor.dtype);
  }
  return values;
}

}  // namespace gufo::models::sheetsage2
// Xenithium · streaming reader for the FITQ container (FORMAT.md §3/§4).
//
// Unlike fitq-sycl's prototype FitqFile, this reader never loads the payload into RAM:
// it preads the 16-byte prefix and header, keeps the tensor/part catalog, and reads
// parts on demand. Offsets are 64-bit throughout; model.fitq is >100 GB.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/util/json.hpp"

namespace xenithium::fitq {

struct Part {
  uint64_t offset = 0;  // absolute file offset
  uint64_t bytes = 0;
};

struct Tensor {
  std::string name;
  std::string kind;      // packed, plain8, int8row, packedrow, exact, signs
  std::string code;      // t2, t2p5, t3, t3p5, t4, t5, t6 (packed/packedrow)
  std::string dtype;     // exact tensors
  std::string role;      // FORMAT §8 role
  std::string effort;
  std::string sign_in;   // empty when null/absent
  std::string sign_out;
  std::vector<int64_t> shape;
  int64_t N = 0;         // shape[0] for rank >= 1
  int64_t K = 0;         // shape[1] for rank >= 2
  int rot_in = 1;
  int rot_out = 1;
  int layer = -1;
  int L = 0;
  int V = 0;
  int kS = 0;
  int n = 0;
  int block = 0;
  double centre = 0.0;
  double unit = 1.0;
  std::map<std::string, Part> parts;
  std::map<std::string, std::string> extra;  // unlisted scalar fields, stringified

  int rank() const { return static_cast<int>(shape.size()); }
};

class Index {
 public:
  explicit Index(const std::string &path);
  ~Index();
  Index(const Index &) = delete;
  Index &operator=(const Index &) = delete;
  Index(Index &&) noexcept;
  Index &operator=(Index &&) noexcept;

  const std::string &path() const { return path_; }
  uint64_t file_size() const { return file_size_; }
  uint64_t payload_base() const { return payload_base_; }
  uint64_t header_bytes() const { return header_bytes_; }
  const json::Value &meta() const { return meta_; }

  const std::map<std::string, Tensor> &tensors() const { return tensors_; }
  size_t size() const { return tensors_.size(); }
  const Tensor *find(std::string_view name) const;
  const Tensor &at(std::string_view name) const;

  // Read a part into memory. `part_offset` is relative to the start of the part.
  std::vector<uint8_t> read_part(const Tensor &t, std::string_view part, uint64_t part_offset = 0,
                                 uint64_t bytes = UINT64_MAX) const;
  void read_part_into(const Tensor &t, std::string_view part, void *dst, uint64_t bytes,
                      uint64_t part_offset = 0) const;
  void read_range(uint64_t offset, void *dst, uint64_t bytes) const;

 private:
  void load();

  std::string path_;
  int fd_ = -1;
  uint64_t file_size_ = 0;
  uint64_t payload_base_ = 0;
  uint64_t header_bytes_ = 0;
  json::Value meta_;
  std::map<std::string, Tensor> tensors_;
};

}  // namespace xenithium::fitq

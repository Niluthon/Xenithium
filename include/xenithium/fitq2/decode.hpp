// Xenithium · experimental FITQ 2.0 host decoder.
#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

#include "xenithium/fitq2/manifest.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace xenithium::fitq2 {

enum class Family : uint8_t { V16_LIN, V16_TERN, U4_V8, Q2, Q3, Q4 };

struct CodeInfo {
  std::string_view name;
  int V = 0;
  int L = 0;
  int kS = 0;       // total bits per step
  int kS_c = 0;     // coarse bits per step (== kS for non-split)
  int f_bits = 0;   // 0 = non-split, else fine bits per value
  int W = 0;        // u32 words per 256-value tile
  int sc = 1;
  int delta = 0;
  int c256 = 0;
  Family family = Family::Q3;
  bool split() const { return f_bits != 0; }
  double centre() const { return static_cast<double>(c256) / 256.0; }
};

CodeInfo code_info(std::string_view name);

// Part bytes from the safetensors shard named by the manifest.
std::vector<uint8_t> read_part(const Manifest &m, const model::Checkpoint &ck, const TensorRecord &t,
                               std::string_view part);

std::vector<int8_t> decode_signs(const Manifest &m, const model::Checkpoint &ck, const TensorRecord &t);

// Decode a packed/plain8 matrix into the stored (rotated-basis) float32 weights [N,K].
std::vector<float> decode_matrix_rotated(const Manifest &m, const model::Checkpoint &ck, const TensorRecord &t);

// Decode int8row/packedrow tables [R,D] to float32.
std::vector<float> decode_rows(const Manifest &m, const model::Checkpoint &ck, const TensorRecord &t);

}  // namespace xenithium::fitq2

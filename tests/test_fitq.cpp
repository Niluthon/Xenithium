// FITQ container + host decode gates. Uses the official vectors when present
// (XEN_FITQ_VECTORS or ../fitq-official/vectors) and an optional real model
// (XEN_FITQ_MODEL or argv[3]).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "xenithium/fitq/container.hpp"
#include "xenithium/fitq/decode.hpp"

namespace fs = std::filesystem;
using namespace xenithium::fitq;

namespace {

int fails = 0;
void check(bool ok, const std::string &what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}

std::vector<uint8_t> read_file(const fs::path &p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) return {};
  std::vector<uint8_t> b(static_cast<size_t>(f.tellg()));
  f.seekg(0);
  f.read(reinterpret_cast<char *>(b.data()), static_cast<std::streamsize>(b.size()));
  return b;
}

}  // namespace

int main(int argc, char **argv) {
  const char *env_vec = std::getenv("XEN_FITQ_VECTORS");
  const char *env_case = std::getenv("XEN_FITQ_CASE");
#ifdef XENITHIUM_FITQ_VECTORS
  const char *def_vec = XENITHIUM_FITQ_VECTORS;
#else
  const char *def_vec = "../fitq-official/vectors";
#endif
#ifdef XENITHIUM_FITQ_CASE
  const char *def_case = XENITHIUM_FITQ_CASE;
#else
  const char *def_case = "../fitq-sycl/case";
#endif
  fs::path vec = argc > 1 ? argv[1] : (env_vec ? env_vec : def_vec);
  fs::path case_dir = argc > 2 ? argv[2] : (env_case ? env_case : def_case);
  if (!fs::exists(vec / "ends.fitq")) {
    std::printf("SKIP: FITQ vectors not found at %s\n", vec.c_str());
    return 0;
  }

  const Index ends((vec / "ends.fitq").string());
  check(ends.size() == 12, "ends.fitq tensor count = 12");
  const auto &lm = ends.at("lm_head.weight");
  check(lm.N == 64 && lm.K == 256, "lm_head shape 64x256");
  check(lm.kind == "packed" && lm.code == "t2", "lm_head kind/code");
  check(lm.rot_in == 256 && lm.rot_out == 1, "lm_head rotations");
  check(std::fabs(lm.centre - 126.35546875) < 1e-6, "lm_head centre");
  check(std::fabs(lm.unit - 0.01878814958035946) < 1e-9, "lm_head unit");
  check(lm.sign_in == "HEAD.in.lm_head", "lm_head sign_in");
  check(lm.parts.size() == 2, "lm_head has 2 parts");
  check(ends.read_part(lm, "streams").size() == 4096, "lm_head streams size");
  check(ends.read_part(lm, "s_row").size() == 128, "lm_head s_row size");
  const auto &sign = ends.at("HEAD.in.lm_head");
  check(sign.kind == "signs" && sign.parts.at("bits").bytes == 32, "sign bits size = 32");
  const auto signs = decode_signs(ends, sign);
  check(signs.size() == 256 && (signs[0] == 1 || signs[0] == -1), "sign decode length/values");

  if (fs::exists(case_dir / "streams.bin")) {
    check(ends.read_part(lm, "streams") == read_file(case_dir / "streams.bin"), "streams.bin matches Python reader");
    check(ends.read_part(lm, "s_row") == read_file(case_dir / "srow.bin"), "srow.bin matches Python reader");
    check(ends.read_part(sign, "bits") == read_file(case_dir / "signs.bin"), "signs.bin matches Python reader");
  }

  const auto q = unpack_matrix_q(ends, lm);
  check(q.size() == 64u * 256u, "lm_head unpack size");
  const auto signed_q = unpack_matrix_signed(ends, lm);
  check(signed_q.size() == q.size(), "lm_head signed unpack size");
  bool signed_ok = true;
  for (size_t i = 0; i < q.size(); ++i)
    if (static_cast<uint8_t>(signed_q[i]) != static_cast<uint8_t>(q[i] ^ 0x80u)) signed_ok = false;
  check(signed_ok, "lm_head signed unpack uses XOR form");
  const auto w = decode_matrix(ends, lm);
  bool finite = w.size() == 64u * 256u;
  for (float v : w) finite = finite && std::isfinite(v);
  check(finite, "lm_head dequant finite");

  const auto emb = ends.at("golden.embedding_int8.weight");
  const auto emb_rows = decode_rows(ends, emb);
  check(emb_rows.size() == 32u * 160u, "int8row decode size");
  bool emb_finite = true;
  for (float v : emb_rows) emb_finite = emb_finite && std::isfinite(v);
  check(emb_finite, "int8row decode finite");

  const auto table = ends.at("model.language_model.embed_tokens.weight");
  const auto table_rows = decode_rows(ends, table);
  check(table_rows.size() == 32u * 416u, "packedrow t5 decode size");
  bool table_finite = true;
  for (float v : table_rows) table_finite = table_finite && std::isfinite(v);
  check(table_finite, "packedrow decode finite");

  const Index rows((vec / "rows.fitq").string());
  const Index drafter((vec / "drafter.fitq").string());
  check(rows.size() == 10, "rows.fitq tensor count = 10");
  check(drafter.size() == 8, "drafter.fitq tensor count = 8");
  for (const auto &kv : rows.tensors()) {
    const auto &t = kv.second;
    if (t.kind != "packedrow") continue;
    const auto r = decode_rows(rows, t);
    bool ok = r.size() == static_cast<size_t>(t.N * t.K);
    for (float v : r) ok = ok && std::isfinite(v);
    check(ok, "packedrow decode " + t.name);
  }

  // Rotation round-trip: R^-1(R(x)) == x.
  std::vector<float> x(128);
  for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(static_cast<float>(i) * 0.17f);
  std::vector<int8_t> sig(128);
  for (size_t i = 0; i < sig.size(); ++i) sig[i] = (i * 7 % 5 < 2) ? -1 : 1;
  std::vector<float> y = x;
  rht_forward(y, 64, &sig);
  rht_inverse(y, 64, &sig);
  float max_diff = 0;
  for (size_t i = 0; i < x.size(); ++i) max_diff = std::max(max_diff, std::fabs(y[i] - x[i]));
  check(max_diff < 1e-5f, "RHT forward/inverse round-trip");

  const auto a8 = quantize_a8(x, 64, &sig);
  check(a8.a.size() == x.size() && a8.amax > 0 && a8.scale > 0, "A8 quantize shape/scale");
  check(a8.sum_a >= -127 * static_cast<int64_t>(x.size()) && a8.sum_a <= 127 * static_cast<int64_t>(x.size()),
        "A8 sum range");

  const char *env_model = std::getenv("XEN_FITQ_MODEL");
  const std::string model_path = argc > 3 ? argv[3] : (env_model ? env_model : "");
  if (!model_path.empty() && fs::exists(model_path)) {
    const Index model(model_path);
    check(model.size() > 60000, "real model tensor count > 60000");
    const auto *emb_t = model.find("model.embed_tokens.weight");
    check(emb_t && emb_t->kind == "int8row" && emb_t->N > 100000, "real model embedding int8row");
    const auto *head_t = model.find("lm_head.weight");
    check(head_t && head_t->kind == "plain8" && head_t->K == 3072, "real model head plain8");
    const auto *table_t = model.find("model.layers.1.engram_layer.multi_head_embedding.embedding.weight");
    check(table_t && table_t->kind == "packedrow" && table_t->code == "t6" && table_t->K == 96,
          "real model Engram table packedrow t6 d=96");
    if (emb_t) {
      const auto r = decode_rows(model, *emb_t);
      check(r.size() == static_cast<size_t>(emb_t->N * emb_t->K), "real model embedding row decode size");
      bool ok = !r.empty() && std::isfinite(r[0]);
      check(ok, "real model embedding first value finite");
    }
  }

  std::printf("%s: FITQ backend, %d failures\n", fails ? "FAILED" : "PASSED", fails);
  return fails ? 1 : 0;
}

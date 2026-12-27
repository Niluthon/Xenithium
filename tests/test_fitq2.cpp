// Experimental FITQ 2.0 manifest + host decoder gates against the official vectors_v2.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "xenithium/fitq2/decode.hpp"
#include "xenithium/fitq2/manifest.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/util/json.hpp"

namespace fs = std::filesystem;
using namespace xenithium;

namespace {

int fails = 0;
void check(bool ok, const std::string &what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}

const json::Value *array_at(const json::Value &obj, const char *key) {
  const auto *v = obj.get(key);
  return v && v->is_array() ? v : nullptr;
}

bool compare_first(const std::vector<float> &got, const json::Value &want, const std::string &what) {
  const auto *a = want.get_array("first16_rotated");
  if (!a) a = want.get_array("first16");
  if (!a) return true;
  if (got.size() < a->arr.size()) return false;
  for (size_t i = 0; i < a->arr.size(); ++i) {
    const double w = a->arr[i].num;
    const double g = got[i];
    const double tol = 1e-5 * std::max(1.0, std::fabs(w));
    if (std::fabs(g - w) > tol) {
      std::printf("  mismatch %s[%zu]: got %.9g want %.9g\n", what.c_str(), i, g, w);
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char **argv) {
  const char *env = std::getenv("XEN_FITQ2_VECTORS");
#ifdef XENITHIUM_FITQ2_VECTORS
  const char *def = XENITHIUM_FITQ2_VECTORS;
#else
  const char *def = "../tests/data/fitq2";
#endif
  const fs::path vec = argc > 1 ? argv[1] : (env ? env : def);
  if (!fs::exists(vec / "single" / "fitq_manifest.json")) {
    std::printf("SKIP: FITQ2 vectors not found at %s\n", vec.c_str());
    return 0;
  }

  const auto manifest = fitq2::Manifest::open((vec / "single").string());
  const auto ck = model::Checkpoint::open((vec / "single").string());
  check(manifest.snapshot == "2.0-dev" || manifest.snapshot == "2.0", "manifest snapshot is 2.0/2.0-dev");
  check(manifest.a8_block_size == 128, "a8_block_size = 128");
  check(manifest.required_features.empty(), "required_features empty");
  check(manifest.names.count("embedding") && manifest.names.count("experts") && manifest.names.count("head") &&
            manifest.names.count("layers"),
        "meta.names has embedding/experts/head/layers");
  check(!manifest.tensors.empty(), "manifest has tensors");

  std::ifstream f(vec / "EXPECTED.json");
  std::ostringstream ss;
  ss << f.rdbuf();
  json::Value expected;
  std::string err;
  check(json::parse(ss.str(), expected, &err), "EXPECTED.json parses");
  const auto *files = expected.get_object("files");
  const auto *single = files ? files->get_object("single") : nullptr;
  const auto *want_tensors = single ? single->get_object("tensors") : nullptr;
  check(want_tensors != nullptr, "EXPECTED.json has files.single.tensors");

  size_t checked = 0;
  for (const auto &kv : manifest.tensors) {
    const auto &t = kv.second;
    const auto *w = want_tensors ? want_tensors->get_object(t.name) : nullptr;
    if (!w) continue;
    if (t.kind == "packed" || t.kind == "plain8") {
      const auto got = fitq2::decode_matrix_rotated(manifest, ck, t);
      check(compare_first(got, *w, t.name), "matrix decode " + t.name);
      ++checked;
    } else if (t.kind == "packedrow" || t.kind == "int8row") {
      const auto got = fitq2::decode_rows(manifest, ck, t);
      check(compare_first(got, *w, t.name), "rows decode " + t.name);
      ++checked;
    } else if (t.kind == "signs") {
      const auto got = fitq2::decode_signs(manifest, ck, t);
      const auto *neg = array_at(*w, "first16_neg");
      bool ok = neg != nullptr && got.size() >= neg->arr.size();
      for (size_t i = 0; ok && i < neg->arr.size(); ++i)
        ok = (got[i] < 0 ? 1 : 0) == static_cast<int>(neg->arr[i].num);
      check(ok, "sign decode " + t.name);
      ++checked;
    }
  }
  check(checked > 20, "decoded a meaningful set of tensors (" + std::to_string(checked) + ")");

  // Sharded folder must decode the same logical tensor identically.
  if (fs::exists(vec / "sharded" / "fitq_manifest.json")) {
    const auto sm = fitq2::Manifest::open((vec / "sharded").string());
    const auto sc = model::Checkpoint::open((vec / "sharded").string(), true, true);
    const auto &t = sm.at("model.language_model.layers.0.proj_fq2.weight");
    const auto got = fitq2::decode_matrix_rotated(sm, sc, t);
    const auto &orig = manifest.at("model.language_model.layers.0.proj_fq2.weight");
    const auto got_orig = fitq2::decode_matrix_rotated(manifest, ck, orig);
    bool same = got.size() == got_orig.size();
    for (size_t i = 0; same && i < got.size(); ++i) same = std::fabs(got[i] - got_orig[i]) < 1e-6f;
    check(same, "sharded == single for proj_fq2.weight");
  }

  std::printf("%s: FITQ2 backend, %d failures, %zu tensors checked\n", fails ? "FAILED" : "PASSED", fails, checked);
  return fails ? 1 : 0;
}

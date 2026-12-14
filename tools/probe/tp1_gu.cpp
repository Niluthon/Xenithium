// Real target-model steps, not a synthetic GEMM: restore the same committed prefix per trial,
// force the same tokens, and bracket shuffled split-K candidates with the shipped split.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "probe.hpp"
#include "xenithium/arch/qwen35/model.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/json.hpp"

namespace {
namespace q35 = xenithium::arch::qwen35;
namespace k = xenithium::kernels;
namespace j = xenithium::json;
struct Shape { int seqs, rows; };
struct Options {
  std::string model, prompt, output, drafter, kv = "int8-v4";
  std::vector<int> contexts{8192}, splits{1, 2, 4, 8, 16};
  std::vector<Shape> shapes{{1, 1}, {1, 4}, {1, 8}, {4, 4}};
  int rounds = 6, steps = 32, warmup = 8, device = 0, head_w4 = 0, drafter_bytes = 2;
  bool graphs = false, profile = false;
};
int number(const std::string &v) {
  size_t end = 0;
  const int n = std::stoi(v, &end);
  if (end != v.size()) throw std::invalid_argument("expected an integer: " + v);
  return n;
}
std::vector<int> numbers(const std::string &v) {
  std::vector<int> out;
  std::stringstream in(v);
  std::string item;
  while (std::getline(in, item, ',')) out.push_back(number(item));
  if (out.empty()) throw std::invalid_argument("empty list");
  return out;
}
bool boolean(const std::string &v) {
  if (v != "0" && v != "1") throw std::invalid_argument("expected 0 or 1");
  return v == "1";
}
double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
j::Value array(const std::vector<double> &v) {
  auto a = j::Value::array();
  for (double x : v) a.push(j::Value::real(x));
  return a;
}
void emit(std::ofstream &out, j::Value v) {
  out << j::dump(v) << '\n';
  out.flush();
  if (!out) throw std::runtime_error("writing result file failed");
}
std::map<std::string, double> stages(const q35::StepProfile &p) {
  return {{"span", p.span / 1000}, {"embed", p.embed / 1000}, {"norms", p.norms / 1000},
          {"gdn", p.gdn / 1000}, {"gdn_qkvz", p.gdn_parts[0] / 1000}, {"gdn_core", p.gdn_parts[1] / 1000},
          {"gdn_out", p.gdn_parts[2] / 1000}, {"gdn_reduce", p.gdn_parts[3] / 1000},
          {"attention", p.attn / 1000}, {"attn_qkv", p.attn_parts[0] / 1000}, {"attn_prep", p.attn_parts[1] / 1000},
          {"attn_walk", p.attn_parts[2] / 1000}, {"attn_merge", p.attn_parts[3] / 1000},
          {"attn_o", p.attn_parts[4] / 1000}, {"attn_reduce", p.attn_parts[5] / 1000},
          {"mlp", p.mlp / 1000}, {"gate_up", p.mlp_parts[0] / 1000}, {"swiglu", p.mlp_parts[1] / 1000},
          {"down", p.mlp_parts[2] / 1000}, {"mlp_reduce", p.mlp_parts[3] / 1000}, {"head", p.head / 1000}};
}
}  // namespace

int cmd_tp1_gu(int argc, char **argv) {
  Options o;
  for (int i = 0; i < argc; ++i) {
    const std::string key = argv[i];
    if (key == "--help") {
      std::printf("tp1-gu --model DIR --prompt TEXT_FILE --output JSONL [--drafter DIR] [--contexts 8192,32768]\n"
                  "  [--shapes 1x1,1x4,1x8,1x16,4x4] [--splits 1,2,4,8,16] [--rounds 6] [--steps 32]\n"
                  "  [--warmup 8] [--graphs 0|1] [--profile 0|1] [--device 0] [--head-w4 0|1]\n"
                  "  [--kv int8|int8-v4|bf16] [--drafter-bytes 1|2|4]\n"
                  "16-row segments need a 16-block drafter. Profile mode is eager and not a wall-time ranking.\n");
      return 0;
    }
    if (++i == argc) throw std::invalid_argument("missing value for " + key);
    const std::string v = argv[i];
    if (key == "--model") o.model = v;
    else if (key == "--prompt") o.prompt = v;
    else if (key == "--output") o.output = v;
    else if (key == "--drafter") o.drafter = v;
    else if (key == "--kv") o.kv = v;
    else if (key == "--contexts") o.contexts = numbers(v);
    else if (key == "--splits") o.splits = numbers(v);
    else if (key == "--shapes") {
      o.shapes.clear();
      std::stringstream in(v);
      std::string s;
      while (std::getline(in, s, ',')) {
        const auto x = s.find('x');
        if (x == std::string::npos) throw std::invalid_argument("shape must be SxR");
        o.shapes.push_back({number(s.substr(0, x)), number(s.substr(x + 1))});
      }
    } else if (key == "--rounds") o.rounds = number(v);
    else if (key == "--steps") o.steps = number(v);
    else if (key == "--warmup") o.warmup = number(v);
    else if (key == "--device") o.device = number(v);
    else if (key == "--head-w4") o.head_w4 = boolean(v);
    else if (key == "--graphs") o.graphs = boolean(v);
    else if (key == "--profile") o.profile = boolean(v);
    else if (key == "--drafter-bytes") o.drafter_bytes = number(v);
    else throw std::invalid_argument("unknown option " + key);
  }
  if (o.model.empty() || o.prompt.empty() || o.output.empty() || o.shapes.empty() || o.device < 0 ||
      o.rounds < 2 || o.rounds > 100 || o.steps < 4 || o.steps > 1024 || o.warmup < 4 || o.warmup > 128 || (o.profile && o.graphs))
    throw std::invalid_argument("model/prompt/output required; rounds 2..100, steps 4..1024, warmup 4..128; profile requires graphs=0");
  if (o.drafter_bytes != 1 && o.drafter_bytes != 2 && o.drafter_bytes != 4) throw std::invalid_argument("drafter-bytes 1, 2 or 4");
  for (int ctx : o.contexts)
    if (ctx < 64 || ctx > 131072 || ctx % 64) throw std::invalid_argument("contexts must be page aligned, 64..131072");
  for (int ks : o.splits)
    if (ks != 1 && ks != 2 && ks != 4 && ks != 8 && ks != 16) throw std::invalid_argument("splits must be 1,2,4,8,16");
  int slots = 1, max_rows = 1;
  for (const auto &s : o.shapes) {
    if (s.seqs < 1 || s.seqs > 4 || s.rows < 1 || s.rows > 16 || s.seqs * s.rows > 32)
      throw std::invalid_argument("shapes: 1..4 sequences, 1..16 rows, at most 32 rows total");
    slots = std::max(slots, s.seqs);
    max_rows = std::max(max_rows, s.rows);
  }
  if (max_rows > 8 && o.drafter.empty()) throw std::invalid_argument("16-row shapes need --drafter pointing at DSpine b16");
  if (std::filesystem::exists(o.output)) throw std::invalid_argument("result file already exists; choose a fresh path");
  if (const char *v = std::getenv("XEN_TRAINED_QSA_DELTA_DIR"); v && *v)
    throw std::invalid_argument("this initial kernel screen excludes trained QSA; unset XEN_TRAINED_QSA_DELTA_DIR");
  setenv("XEN_TP1_MIX_NORM", "0", 1);
  setenv("XEN_STEP_GRAPHS", o.graphs ? "1" : "0", 1);
  const auto mc = xenithium::model::ModelConfig::load(o.model);
  if (xenithium::model::open_arch(mc)->id() != "qwen35") throw std::invalid_argument("only the dense qwen35 target is supported");
  std::ifstream prompt(o.prompt, std::ios::binary);
  if (!prompt) throw std::invalid_argument("cannot open prompt text");
  const std::string text((std::istreambuf_iterator<char>(prompt)), std::istreambuf_iterator<char>());
  xenithium::text::Tokenizer tokenizer;
  std::string err;
  if (!tokenizer.load(o.model, err)) throw std::runtime_error(err);
  const auto corpus = tokenizer.encode(text);
  if (corpus.size() < 32) throw std::invalid_argument("prompt needs at least 32 tokens");

  const auto loader = xenithium::l0::Loader::open();
  xenithium::Fabric fabric(loader, {static_cast<size_t>(o.device)}, o.profile);
  q35::ModelOptions mo;
  mo.context = *std::max_element(o.contexts.begin(), o.contexts.end()) + o.steps + 2 * o.warmup + max_rows + 128;
  mo.slots = slots; mo.step_rows = 32; mo.rows8 = true; mo.snap_gib = 2; mo.head_w4 = o.head_w4 != 0;
  mo.dflash_dir = o.drafter; mo.dflash_dense_bytes = o.drafter_bytes; mo.seg_rows = max_rows > 8 ? 16 : 8;
  if (o.kv == "bf16") mo.kv = k::QsaKv::bf16;
  else if (o.kv == "int8") mo.kv = k::QsaKv::i8;
  else if (o.kv == "int8-v4") mo.kv = k::QsaKv::i8v4;
  else throw std::invalid_argument("unknown KV format");
  q35::Model model(fabric, o.model, mo);
  q35::StepOptions base;
  base.graphs = o.graphs;
  if (o.kv != "bf16") base.attn_qk = 1, base.attn_p_lo = false;
  model.set_step_options(base);
  if (!model.config().w_sym || model.config().w_group != 128)
    throw std::invalid_argument("the GU screen requires symmetric int4 group-128 weights");
  for (int32_t token : corpus)
    if (token < 0 || token >= model.config().vocab) throw std::invalid_argument("prompt contains a token outside the target vocabulary");
  const int n = 2 * model.config().inter, H = model.config().hidden;
  const int baseline = model.gate_up_items() > 0 ? k::w4a16_ksplit_for(n, H, model.gate_up_items())
                                                 : k::w4a16_auto_ksplit(fabric.compute(0), n, H);
  for (int ks : o.splits)
    if (k::w4a16_ksplit_for(n, H, n / 16 * ks) != ks) throw std::invalid_argument("requested split not supported by this matrix");
  if (model.snap_capacity() < slots) throw std::runtime_error("snapshot budget too small for selected slots");
  std::ofstream out(o.output);
  if (!out) throw std::runtime_error("cannot create output");
  auto meta = j::Value::object();
  meta.set("type", j::Value::string("meta")); meta.set("schema", j::Value::integer(1));
  meta.set("model", j::Value::string(o.model)); meta.set("gpu", j::Value::string(loader.info(o.device).name));
  meta.set("vram_bytes", j::Value::integer(static_cast<int64_t>(loader.info(o.device).vram_bytes)));
  meta.set("capacity", j::Value::integer(model.capacity())); meta.set("yarn_factor", j::Value::real(model.yarn_factor()));
  meta.set("prompt_tokens", j::Value::integer(static_cast<int64_t>(corpus.size())));
  meta.set("baseline_split", j::Value::integer(baseline)); meta.set("n", j::Value::integer(n)); meta.set("k", j::Value::integer(H));
  meta.set("graphs", j::Value::boolean(o.graphs)); meta.set("profile", j::Value::boolean(o.profile));
  meta.set("kv", j::Value::string(o.kv)); meta.set("drafter", j::Value::string(o.drafter));
  meta.set("rounds", j::Value::integer(o.rounds)); meta.set("steps", j::Value::integer(o.steps));
  meta.set("warmup", j::Value::integer(o.warmup)); meta.set("head_w4", j::Value::integer(o.head_w4));
  meta.set("device", j::Value::integer(o.device)); meta.set("teacher_forced", j::Value::boolean(true));
  auto contexts = j::Value::array(); for (int c : o.contexts) contexts.push(j::Value::integer(c));
  auto shapes = j::Value::array();
  for (const auto &s : o.shapes) {
    auto sh = j::Value::object(); sh.set("seqs", j::Value::integer(s.seqs)); sh.set("rows", j::Value::integer(s.rows)); shapes.push(std::move(sh));
  }
  auto splits = j::Value::array(); for (int ks : o.splits) splits.push(j::Value::integer(ks));
  meta.set("contexts", std::move(contexts)); meta.set("shapes", std::move(shapes)); meta.set("splits", std::move(splits));
  emit(out, std::move(meta));
  std::mt19937 order_rng(20261208);
  for (int ctx : o.contexts) {
    model.set_profile(false); model.set_step_options(base);
    std::vector<int32_t> fill(ctx);
    for (int i = 0; i < ctx; ++i) fill[i] = corpus[static_cast<size_t>(i) % corpus.size()];
    std::vector<int> snaps;
    for (int sl = 0; sl < slots; ++sl) {
      model.use_slot(sl); model.reset(); model.prefill(fill.data(), ctx);
      const int id = model.snap_save(sl);
      if (id < 0) throw std::runtime_error("cannot save prefix snapshot");
      snaps.push_back(id);
    }
    model.snap_sync();
    for (const Shape shape : o.shapes) {
      std::vector<float> reference;
      for (int rep = 0; rep < o.rounds; ++rep) {
        std::vector<int> candidates;
        for (int ks : o.splits)
          if (ks != baseline && std::find(candidates.begin(), candidates.end(), ks) == candidates.end()) candidates.push_back(ks);
        std::shuffle(candidates.begin(), candidates.end(), order_rng);
        candidates.insert(candidates.begin(), baseline); candidates.push_back(baseline);
        for (size_t order = 0; order < candidates.size(); ++order) {
          const int ks = candidates[order];
          const std::string role = order == 0 ? "before" : order + 1 == candidates.size() ? "after" : "candidate";
          auto so = base; so.w4_items_gu = n / 16 * ks;
          model.set_step_options(so); model.set_profile(o.profile);
          for (int sl = 0; sl < shape.seqs; ++sl) model.snap_restore(sl, snaps[sl]);
          model.use_slot(0);
          std::vector<int32_t> ids(shape.seqs * shape.rows);
          std::vector<q35::Model::SeqRows> segs;
          for (int sl = 0; sl < shape.seqs; ++sl) segs.push_back({sl, ids.data() + sl * shape.rows, shape.rows});
          const std::vector<int> accepted(shape.seqs, 1);
          int tick = 0;
          auto step = [&] {
            for (size_t i = 0; i < ids.size(); ++i) ids[i] = corpus[(static_cast<size_t>(ctx) + static_cast<size_t>(tick) * ids.size() + i) % corpus.size()];
            ++tick;
            model.verify_batch(segs);
          };
          for (int i = 0; i < o.warmup; ++i) { step(); model.accept_batch(accepted); }
          // Audit outside the timed interval at the same prefix position in every trial.
          step();
          std::vector<float> logits; model.logits(shape.seqs * shape.rows, logits);
          for (float v : logits) if (!std::isfinite(v)) throw std::runtime_error("nonfinite audit logits");
          if (reference.empty()) reference = logits;
          double max_delta = 0, squared = 0, reference_squared = 0;
          size_t unequal = 0, picks_equal = 0;
          const size_t vocab = static_cast<size_t>(model.config().vocab);
          for (size_t i = 0; i < logits.size(); ++i) {
            const double d = static_cast<double>(logits[i]) - reference[i];
            max_delta = std::max(max_delta, std::fabs(d)); squared += d * d; reference_squared += static_cast<double>(reference[i]) * reference[i];
            unequal += logits[i] != reference[i];
          }
          for (size_t r = 0; r < logits.size() / vocab; ++r) {
            const auto a = logits.begin() + r * vocab, b = reference.begin() + r * vocab;
            picks_equal += std::max_element(a, a + vocab) - a == std::max_element(b, b + vocab) - b;
          }
          if (ks == baseline && unequal) throw std::runtime_error("baseline logits changed after snapshot restore; timing comparison is invalid");
          model.accept_batch(accepted);
          for (int i = 0; i < o.warmup; ++i) { step(); model.accept_batch(accepted); }
          const int64_t timed_pos = model.position(0);
          std::vector<double> samples, submit;
          std::map<std::string, std::vector<double>> gpu;
          const auto trial_start = std::chrono::steady_clock::now();
          for (int i = 0; i < o.steps; ++i) {
            const auto t0 = std::chrono::steady_clock::now(); step();
            samples.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            submit.push_back(model.submit_ms());
            if (o.profile) for (const auto &[key, value] : stages(model.profile())) gpu[key].push_back(value);
            model.accept_batch(accepted);
          }
          if (o.graphs && model.step_graphs() == 0) throw std::runtime_error("graph mode recorded no step graph");
          auto row = j::Value::object(); row.set("type", j::Value::string("trial"));
          row.set("context", j::Value::integer(ctx)); row.set("seqs", j::Value::integer(shape.seqs)); row.set("rows", j::Value::integer(shape.rows));
          row.set("round", j::Value::integer(rep)); row.set("order", j::Value::integer(static_cast<int64_t>(order)));
          row.set("role", j::Value::string(role)); row.set("split", j::Value::integer(ks));
          row.set("timed_position", j::Value::integer(timed_pos)); row.set("median_ms", j::Value::real(median(samples)));
          row.set("samples_ms", array(samples)); row.set("submit_ms", array(submit));
          auto parts = j::Value::object(); for (const auto &[key, values] : gpu) parts.set(key, j::Value::real(median(values)));
          row.set("gpu_ms", std::move(parts)); row.set("graph_count", j::Value::integer(model.step_graphs()));
          row.set("audit_unequal", j::Value::integer(static_cast<int64_t>(unequal))); row.set("audit_max_abs", j::Value::real(max_delta));
          row.set("audit_relative_rms", j::Value::real(std::sqrt(squared / std::max(reference_squared, 1e-300))));
          row.set("audit_picks_equal", j::Value::integer(static_cast<int64_t>(picks_equal))); row.set("audit_rows", j::Value::integer(shape.seqs * shape.rows));
          row.set("trial_elapsed_s", j::Value::real(std::chrono::duration<double>(std::chrono::steady_clock::now() - trial_start).count()));
          emit(out, std::move(row));
          std::printf("tp1-gu ctx=%d %dx%d round=%d %s ks=%d: %.3f ms, audit delta %.6g\n", ctx, shape.seqs, shape.rows, rep, role.c_str(), ks, median(samples), max_delta);
          std::fflush(stdout);
        }
      }
    }
    for (int id : snaps) model.snap_free(id);
  }
  if (model.wire_errors()) throw std::runtime_error("device/mailbox error");
  auto done = j::Value::object(); done.set("type", j::Value::string("complete")); emit(out, std::move(done));
  return 0;
}

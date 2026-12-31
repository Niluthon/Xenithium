// Host tests of arch gemma4: the released configs (tests/data), what is refused and by which name, the budgets' shapes,
// the drafter's fit to its target. With the checkpoints in ~/models: every tensor present, classified and planned once.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

#include "xenithium/arch/common/drafter_archs.hpp"
#include "xenithium/arch/gemma4/arch.hpp"
#include "xenithium/kernels/moe/moe_g32_ref.hpp"
#include "xenithium/load/dense_layout.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace {

namespace fs = std::filesystem;
namespace g = xenithium::arch::gemma4;
namespace m = xenithium::model;

int g_pass = 0, g_fail = 0;
void expect(bool ok, const std::string &what) {
  std::printf("%s %s\n", ok ? "[PASS]" : "[FAIL]", what.c_str());
  ok ? ++g_pass : ++g_fail;
}

std::string read(const fs::path &p) {
  std::ifstream f(p, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  if (!f) throw std::runtime_error("cannot read " + p.string());
  return ss.str();
}
std::string data(const std::string &name) { return read(fs::path(XENITHIUM_SOURCE_DIR) / "tests/data" / name); }

struct TempDir {
  fs::path path;
  TempDir() {
    const char *tmp = std::getenv("TMPDIR");
    path = fs::path(tmp ? tmp : "/tmp") / ("xen-test-gemma4-" + std::to_string(::getpid()));
    fs::create_directories(path);
  }
  ~TempDir() { fs::remove_all(path); }
};
m::ModelConfig config(const std::string &text) {
  const TempDir d;
  std::ofstream(d.path / "config.json", std::ios::binary) << text;
  return m::ModelConfig::load(d.path.string());
}
// text with its one `from` replaced
std::string with(std::string text, const std::string &from, const std::string &to) {
  const size_t at = text.find(from);
  if (at == std::string::npos) throw std::runtime_error("not in the config: " + from);
  return text.replace(at, from.size(), to);
}
std::string refusal(const std::function<void()> &f) {
  try {
    f();
  } catch (const std::exception &e) {
    return e.what();
  }
  return "";
}
void refused(const std::string &text, const std::string &from, const std::string &to, const std::string &names) {
  const std::string e = refusal([&] { (void)g::Config::parse(config(with(text, from, to))); });
  expect(e.find(names) != std::string::npos, "refused: " + to + " (" + e + ")");
}

void configs() {
  const auto cfg = config(data("gemma-4-26b-a4b-config.json"));
  expect(m::open_arch(cfg)->id() == "gemma4", "26B-A4B: config.json selects arch gemma4");
  const auto a = g::Config::parse(cfg);
  expect(a.hidden == 2816 && a.layers == 30 && a.inter == 2112 && a.vocab == 262144 && a.sliding_layers() == 25 && a.full_layers() == 5 && a.window == 1024 &&
             a.moe && a.experts == 128 && a.topk == 8 && a.moe_inter == 704 && a.logit_cap == 30 && a.w_group == 32 && a.max_positions == 262144,
         "26B-A4B: 30 x 2816, 25 sliding 1,024 + 5 full, 128 experts top 8 beside a dense MLP, int4 g32");
  expect(a.slide.q_heads == 16 && a.slide.kv_heads == 8 && a.slide.head_dim == 256 && a.slide.rope_theta == 1e4 && a.slide.rope_dims == 128 &&
             a.full.kv_heads == 2 && a.full.head_dim == 512 && a.full.rope_theta == 1e6 && a.full.rope_dims == 64,
         "26B-A4B: sliding 16 / 8 x 256 theta 1e4; full 16 / 2 x 512 theta 1e6, 64 of 256 pairs rotated");
  expect(a.last(true) == 28 && a.last(false) == 29, "26B-A4B: the drafter reads layers 28 and 29");

  const auto cfg31 = config(data("gemma-4-31b-config.json"));
  const auto b = g::Config::parse(cfg31);
  expect(m::open_arch(cfg31)->id() == "gemma4" && b.hidden == 5376 && b.layers == 60 && b.inter == 21504 && !b.moe && b.sliding_layers() == 50 &&
             b.full_layers() == 10 && b.slide.q_heads == 32 && b.slide.kv_heads == 16 && b.full.kv_heads == 4 && b.w_group == 32,
         "31B: 60 x 5376 dense, 50 sliding + 10 full, 32 / 16 and 32 / 4 heads");

  // KV: a full layer holds the context, a sliding one a ring of the window and one call's rows
  expect(g::ring_tokens(1024, 1024) == 2048 && g::ring_tokens(1024, 1000) == 2048 && g::ring_tokens(1024, 32) == 1056, "ring: window + call rows in runs of 32");
  const int64_t per_full = 5LL * 2 * 2 * 512 * 2, per_slide = 25LL * 2 * 8 * 256 * 2;
  expect(g::slot_kv_bytes(a, 32768, 1024) == per_full * 32768 + per_slide * 2048 &&
             g::slot_kv_bytes(a, 65536, 1024) - g::slot_kv_bytes(a, 32768, 1024) == per_full * 32768,
         "26B-A4B: a slot's KV is 20,480 B per token of context and a fixed ring part (" + std::to_string(g::slot_kv_bytes(a, 32768, 1024)) + ")");
}

void two_cards() {
  const std::string t = data("gemma-4-26b-a4b-config.json");
  const auto a = g::Config::parse(config(t)), b = g::Config::parse(config(data("gemma-4-31b-config.json")));
  expect(refusal([&] { a.check_cards(1), a.check_cards(2), b.check_cards(1), b.check_cards(2); }).empty(), "both models run on one card and on two");
  expect(refusal([&] { a.check_cards(4); }).find("one or two cards") != std::string::npos, "four cards are refused");
  const g::AttnShape s = a.full.part(2);
  expect(s.q_heads == 8 && s.kv_heads == 1 && s.group() == a.full.group() && s.head_dim == 512, "two cards: half of the kv heads, each with its q heads");
  g::Config odd = a;
  odd.full.kv_heads = 1;
  expect(refusal([&] { odd.check_cards(1); }).empty() && refusal([&] { odd.check_cards(2); }).find("num_global_key_value_heads") != std::string::npos,
         "two cards: one kv head does not divide, refused by its key");
  const auto one = xenithium::kernels::moe_g32_shape(2816, 704), two = xenithium::kernels::moe_g32_shape(2816, 352);
  expect(two.bytes < one.bytes * 0.54, "two cards: a card's part of an expert is about half (" + std::to_string(two.bytes) + " of " + std::to_string(one.bytes) + " B)");
}

void refusals() {
  const std::string t = data("gemma-4-26b-a4b-config.json");
  refused(t, "\"top_k_experts\": 8", "\"top_k_experts\": 4", "top_k_experts");
  refused(t, "\"num_kv_shared_layers\": 0", "\"num_kv_shared_layers\": 2", "num_kv_shared_layers");
  refused(t, "\"group_size\": 32", "\"group_size\": 128", "group_size");
  refused(t, "\"symmetric\": true", "\"symmetric\": false", "symmetric");
  refused(t, "\"num_bits\": 4", "\"num_bits\": 8", "num_bits");
  refused(t, "\"hidden_activation\": \"gelu_pytorch_tanh\"", "\"hidden_activation\": \"silu\"", "hidden_activation");
  refused(t, "\"hidden_size_per_layer_input\": 0", "\"hidden_size_per_layer_input\": 256", "hidden_size_per_layer_input");
  refused(t, "\"quant_method\": \"compressed-tensors\"", "\"quant_method\": \"gptq\"", "quant_method");
}

void drafter() {
  const std::string t = data("gemma-4-26b-a4b-assistant-config.json");
  const auto d = g::DrafterConfig::parse(config(t));
  const auto a = g::Config::parse(config(data("gemma-4-26b-a4b-config.json"))), b = g::Config::parse(config(data("gemma-4-31b-config.json")));
  expect(d.target_hidden == 2816 && d.hidden == 1024 && d.layers == 4 && d.inter == 8192 && d.sliding == std::vector<bool>({true, true, true, false}),
         "drafter: 4 x 1024, three sliding layers and a full one, for a target of 2,816");
  expect(refusal([&] { d.check_target(a); }).empty(), "drafter: fits the 26B-A4B");
  expect(refusal([&] { d.check_target(b); }).find("backbone_hidden_size") != std::string::npos, "drafter: refused by the 31B, naming the key");
  const std::string t31 = data("gemma-4-31b-assistant-config.json");
  const auto d31 = g::DrafterConfig::parse(config(t31));
  expect(d31.target_hidden == 5376 && d31.hidden == d.hidden && d31.layers == 4 && d31.inter == d.inter && d31.sliding == d.sliding && d31.full.q_heads == 32 &&
             d31.full.kv_heads == 4 && d31.slide.kv_heads == 16 && d.full.q_heads == 16 && d.full.kv_heads == 2 && d.slide.kv_heads == 8,
         "drafter: the 31B's has the same 4 x 1024 layers for a target of 5,376, with the 31B's heads (32 over 16 and 4 kv heads)");
  expect(refusal([&] { d31.check_target(b); }).empty() && refusal([&] { d31.check_target(a); }).find("backbone_hidden_size") != std::string::npos,
         "drafter: the 31B's fits the 31B and is refused by the 26B-A4B, naming the key");
  expect(xenithium::arch::names_drafter(t31) && !xenithium::arch::names_block_drafter(t31), "drafter: the 31B's is known as one too");
  expect(refusal([&] { (void)g::DrafterConfig::parse(config(data("gemma-4-26b-a4b-config.json"))); }).find("gemma4_assistant") != std::string::npos,
         "drafter: a target checkpoint is refused as one");
  expect(refusal([&] { (void)g::DrafterConfig::parse(config(with(t, "\"use_ordered_embeddings\": false", "\"use_ordered_embeddings\": true"))); })
                 .find("use_ordered_embeddings") != std::string::npos,
         "drafter: use_ordered_embeddings is refused");
  expect(xenithium::arch::names_drafter(t) && !xenithium::arch::names_drafter(data("gemma-4-26b-a4b-config.json")), "drafter: XEN_DRAFTER_MODEL's check knows it");
  expect(!xenithium::arch::names_block_drafter(t) && xenithium::arch::names_block_drafter("{\"architectures\": [\"DSpineDraftModel\"]}") &&
             xenithium::arch::names_drafter("{\"architectures\": [\"DFlash2DraftModel\"]}"),
         "drafter: not a block drafter (the launcher's DFlash list leaves it out)");
}

void checkpoint(const std::string &name, const std::string &assistant) {
  const std::string root = std::string(std::getenv("HOME") ? std::getenv("HOME") : "") + "/models/";
  if (!fs::exists(root + name + "/config.json")) {
    std::printf("[SKIP] %s%s not present\n", root.c_str(), name.c_str());
    return;
  }
  const auto cfg = m::ModelConfig::load(root + name);
  const auto arch = m::open_arch(cfg);
  const auto ck = m::Checkpoint::open(root + name);
  std::vector<std::string> notes;
  expect(arch->validate(ck, &notes).empty(), name + ": every tensor present with its shape");
  size_t vision = 0, unloaded = 0;
  for (const auto &t : ck.tensors()) vision += arch->classify(t.name).comp == m::Component::vision;
  for (const std::string &n : notes) unloaded += n.find("not loaded") != std::string::npos;
  expect(unloaded == (vision > 0) + (ck.find("lm_head.weight") != nullptr), name + ": a notice for each kind of tensor the runtime leaves out (" + std::to_string(unloaded) + ")");
  {  // the budget's rings are the load's: a prompt call of the default chunk, or of the one asked for
    const g::Config c = g::Config::parse(cfg);
    m::DeployParams p;
    p.cards = 1, p.context = 32768, p.seqs = 2;
    const auto kv = [&](int rows) {
      p.prefill_rows = rows;
      for (const auto &r : arch->budget(ck, p).rows)
        if (r.name.rfind("KV cache", 0) == 0) return r.resident_bytes;
      return -1.0;
    };
    expect(kv(0) == 2.0 * static_cast<double>(g::slot_kv_bytes(c, 32768, g::kDefaultPrefillChunk)) && kv(2048) == 2.0 * static_cast<double>(g::slot_kv_bytes(c, 32768, 2048)) &&
               kv(2048) > kv(0),
           name + ": the budget's KV holds the rings of the prompt call it is asked for, the default chunk's otherwise");
  }
  size_t other = 0;
  for (const auto &t : ck.tensors()) other += arch->classify(t.name).comp == m::Component::other;
  expect(other == 0, name + ": every tensor classified");
  size_t bytes[3] = {};
  for (const int cards : {1, 2}) {
    m::DeployParams p;
    p.cards = cards, p.kv_bytes = 2, p.rows = 1;
    std::set<std::string> seen;
    size_t twice = 0;
    const auto plan = arch->dense_plan(ck, p);
    for (const auto &s : plan) {
      twice += !seen.insert(s.name).second;
      for (const auto &x : s.append) twice += !seen.insert(x).second;
    }
    expect(!seen.empty() && twice == 0, name + ", " + std::to_string(cards) + " card(s): no tensor planned twice (" + std::to_string(seen.size()) + ")");
    const auto each = xenithium::load::dense_card_bytes(ck, plan, cards);
    bytes[cards] = *std::max_element(each.begin(), each.end());
  }
  const double part = static_cast<double>(bytes[2]) / static_cast<double>(bytes[1]);
  expect(part >= 0.5 && part < 0.52, name + ": a card of two holds half of the dense weights and the norms (" + std::to_string(part) + ")");
  if (!fs::exists(root + assistant + "/config.json")) return;
  const auto d = g::DrafterConfig::parse(m::ModelConfig::load(root + assistant));
  const auto dk = m::Checkpoint::open(root + assistant);
  size_t planned = 0, planned2 = 0;
  for (const auto &s : d.dense_plan(dk, 1)) planned += 1 + s.append.size();
  for (const auto &s : d.dense_plan(dk, 2)) planned2 += 1 + s.append.size();
  expect(refusal([&] { d.check_target(g::Config::parse(cfg)); }).empty() && d.validate(dk).empty() && planned == dk.size() && planned2 == planned,
         assistant + ": fits " + name + ", every tensor planned (" + std::to_string(planned) + " of " + std::to_string(dk.size()) + ")");
}

}  // namespace

int main() {
  try {
    configs();
    two_cards();
    refusals();
    drafter();
    checkpoint("gemma4-26b-a4b-qat-w4a16", "gemma4-26b-a4b-qat-assistant");
    checkpoint("gemma4-31b-qat-w4a16", "gemma4-31b-qat-assistant");
  } catch (const std::exception &e) {
    expect(false, std::string("unexpected exception: ") + e.what());
  }
  std::printf("gemma4: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}

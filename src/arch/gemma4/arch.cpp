#include "xenithium/arch/gemma4/arch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <sstream>
#include <stdexcept>

#include "xenithium/arch/gemma4/settings.hpp"
#include "xenithium/kernels/moe/moe_g32_ref.hpp"  // an expert's bytes on the card (host-only)

namespace xenithium::arch::gemma4 {

using model::Component;
using model::DType;
using model::ModelConfig;

namespace {

[[noreturn]] void invariant(const std::string &what) { throw std::runtime_error("gemma4 config: " + what); }

int as_int(int64_t v, const char *key) {
  if (v < 0 || v > (1ll << 31) - 1) invariant(std::string(key) + " out of range");
  return static_cast<int>(v);
}
int need_int(const json::Value &o, const char *key) { return as_int(ModelConfig::need_int(o, key), key); }

bool flag_true(const json::Value &obj, std::string_view key) {
  const json::Value *v = obj.get(key);
  return v && v->is_bool() && v->b;
}
bool set(const json::Value &obj, std::string_view key) {
  const json::Value *v = obj.get(key);
  return v && !v->is_null();
}

// The keys a target and its drafter share: geometry, rotary, layer kinds. Values without an implementation are refused.
template <class C>
void parse_text(const json::Value &t, C &c) {
  c.hidden = need_int(t, "hidden_size");
  c.layers = need_int(t, "num_hidden_layers");
  c.inter = need_int(t, "intermediate_size");
  c.vocab = ModelConfig::need_int(t, "vocab_size");
  c.rms_eps = ModelConfig::need_num(t, "rms_norm_eps");
  c.window = need_int(t, "sliding_window");
  c.slide.q_heads = c.full.q_heads = need_int(t, "num_attention_heads");
  c.slide.kv_heads = need_int(t, "num_key_value_heads");
  c.slide.head_dim = need_int(t, "head_dim");
  c.full.kv_heads = set(t, "num_global_key_value_heads") ? need_int(t, "num_global_key_value_heads") : c.slide.kv_heads;
  c.full.head_dim = set(t, "global_head_dim") ? need_int(t, "global_head_dim") : c.slide.head_dim;
  if (const std::string act = ModelConfig::need_str(t, "hidden_activation"); act != "gelu_pytorch_tanh")
    invariant("hidden_activation '" + act + "' (only gelu_pytorch_tanh is implemented)");
  if (flag_true(t, "attention_bias")) invariant("attention_bias true is not implemented");
  if (flag_true(t, "use_double_wide_mlp")) invariant("use_double_wide_mlp true is not implemented");
  if (!flag_true(t, "attention_k_eq_v")) invariant("attention_k_eq_v false is not implemented");
  if (!ModelConfig::need_bool(t, "tie_word_embeddings")) invariant("tie_word_embeddings false is not implemented");
  if (ModelConfig::int_or(t, "hidden_size_per_layer_input", 0) != 0) invariant("hidden_size_per_layer_input (per-layer embeddings) is not implemented");
  if (const std::string b = ModelConfig::str_or(t, "use_bidirectional_attention", ""); !b.empty() && b != "vision")
    invariant("use_bidirectional_attention '" + b + "' is not implemented");

  const std::vector<std::string> types = ModelConfig::need_strs(t, "layer_types");
  if (static_cast<int>(types.size()) != c.layers) invariant("layer_types length differs from num_hidden_layers");
  for (const std::string &k : types) {
    if (k != "sliding_attention" && k != "full_attention") invariant("layer_types '" + k + "' is not implemented");
    c.sliding.push_back(k == "sliding_attention");
  }
  const json::Value &rp = ModelConfig::need(t, "rope_parameters");
  const auto rope = [&](const char *kind, const char *want, AttnShape &a) {
    const json::Value &r = ModelConfig::need(rp, kind);
    if (const std::string ty = ModelConfig::need_str(r, "rope_type"); ty != want)
      invariant(std::string("rope_parameters.") + kind + ".rope_type '" + ty + "' (only " + want + " is implemented)");
    if (ModelConfig::num_or(r, "factor", 1.0) != 1.0) invariant(std::string("rope_parameters.") + kind + ".factor is not implemented");
    a.rope_theta = ModelConfig::need_num(r, "rope_theta");
    const double part = ModelConfig::num_or(r, "partial_rotary_factor", 1.0);
    a.rope_dims = static_cast<int>(part * a.head_dim) / 2;
    if (a.rope_dims < 1 || a.rope_dims > a.head_dim / 2) invariant(std::string("rope_parameters.") + kind + ".partial_rotary_factor");
  };
  rope("sliding_attention", "default", c.slide);
  rope("full_attention", "proportional", c.full);

  for (const AttnShape *a : {&c.slide, &c.full}) {
    if (a->q_heads < 1 || a->kv_heads < 1 || a->q_heads % a->kv_heads) invariant("num_attention_heads not a multiple of the kv heads");
    if (a->group() != 2 && a->group() != 8) invariant("q heads per kv head " + std::to_string(a->group()) + " (2 and 8 are implemented)");
  }
  if (c.slide.head_dim != 256) invariant("head_dim " + std::to_string(c.slide.head_dim) + " (the attention kernels take 256)");
  if (c.full.head_dim != 512) invariant("global_head_dim " + std::to_string(c.full.head_dim) + " (the attention kernels take 512)");
  if (c.hidden % 128 || c.hidden < 128) invariant("hidden_size not a multiple of 128");
  if (c.inter % 32 || c.inter < 128) invariant("intermediate_size not a multiple of 32");
  if (c.vocab % 16 || c.vocab < 16) invariant("vocab_size not a multiple of 16");
  if (c.window < 16) invariant("sliding_window below 16");
  if (std::find(c.sliding.begin(), c.sliding.end(), true) == c.sliding.end() || std::find(c.sliding.begin(), c.sliding.end(), false) == c.sliding.end())
    invariant("layer_types needs both sliding and full layers");
}

bool eat(std::string_view &s, std::string_view p) {
  if (s.substr(0, p.size()) != p) return false;
  s.remove_prefix(p.size());
  return true;
}
int eat_int(std::string_view &s) {
  int v = 0;
  size_t i = 0;
  while (i < s.size() && s[i] >= '0' && s[i] <= '9' && v < 100000000) v = v * 10 + (s[i++] - '0');
  if (i == 0) return -1;
  s.remove_prefix(i);
  return v;
}

std::string shape_text(const std::vector<int64_t> &v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + std::to_string(v[i]);
  return s + "]";
}
void want(const model::Checkpoint &ck, std::vector<std::string> &bad, const std::string &name, std::initializer_list<DType> dts, const std::vector<int64_t> &shape) {
  const model::TensorInfo *t = ck.find(name);
  if (!t) {
    bad.push_back("missing " + name);
    return;
  }
  if (std::find(dts.begin(), dts.end(), t->dtype) == dts.end() || t->shape != shape)
    bad.push_back(name + ": " + t->dtype_str + " " + shape_text(t->shape) + ", want " + std::string(model::dtype_name(*dts.begin())) + " " + shape_text(shape));
}

std::string T(std::string_view rest) { return std::string(kPrefix) + std::string(rest); }

}  // namespace

int Config::sliding_layers() const { return static_cast<int>(std::count(sliding.begin(), sliding.end(), true)); }
int Config::last(bool kind) const {
  for (int l = layers - 1; l >= 0; --l)
    if (sliding[static_cast<size_t>(l)] == kind) return l;
  throw std::logic_error("gemma4: no layer of that kind");
}

Config Config::parse(const ModelConfig &mc) {
  const json::Value &t = mc.text();
  Config c;
  parse_text(t, c);
  c.max_positions = ModelConfig::need_int(t, "max_position_embeddings");
  if (ModelConfig::int_or(t, "num_kv_shared_layers", 0) != 0) invariant("num_kv_shared_layers (layers that reuse another's KV) is not implemented");
  c.logit_cap = set(t, "final_logit_softcapping") ? ModelConfig::need_num(t, "final_logit_softcapping") : 0;
  if (c.logit_cap < 0) invariant("final_logit_softcapping is negative");
  c.moe = flag_true(t, "enable_moe_block");
  if (c.moe) {
    c.experts = need_int(t, "num_experts");
    c.topk = need_int(t, "top_k_experts");
    c.moe_inter = need_int(t, "moe_intermediate_size");
    if (c.topk != 8) invariant("top_k_experts " + std::to_string(c.topk) + " (the expert kernels take 8)");
    if (c.experts < c.topk || c.experts > 256 || c.experts % 16) invariant("num_experts " + std::to_string(c.experts) + " (a multiple of 16, at most 256)");
    if (c.moe_inter % 32 || c.moe_inter < 32) invariant("moe_intermediate_size not a multiple of 32");
  }

  const json::Value *q = mc.root().get("quantization_config");
  if (!q || q->is_null()) invariant("quantization_config missing (only int4 compressed-tensors checkpoints are served)");
  if (const std::string m = ModelConfig::str_or(*q, "quant_method", ""); m != "compressed-tensors")
    invariant("quantization_config.quant_method '" + m + "' (want compressed-tensors)");
  if (const std::string f = ModelConfig::str_or(*q, "format", ""); f != "pack-quantized") invariant("quantization_config.format '" + f + "' (want pack-quantized)");
  const json::Value &groups = ModelConfig::need(*q, "config_groups");
  if (!groups.is_object() || groups.obj.size() != 1) invariant("quantization_config.config_groups (want exactly one group)");
  const json::Value &w = ModelConfig::need(groups.obj[0].second, "weights");
  if (ModelConfig::need_str(w, "type") != "int" || ModelConfig::need_str(w, "strategy") != "group") invariant("weights.type / strategy (want int, group)");
  if (const int bits = need_int(w, "num_bits"); bits != 4) invariant("weights.num_bits " + std::to_string(bits) + " (want 4)");
  if (!ModelConfig::need_bool(w, "symmetric")) invariant("weights.symmetric false is not implemented");
  c.w_group = need_int(w, "group_size");
  if (c.w_group != 32) invariant("weights.group_size " + std::to_string(c.w_group) + " (want 32)");
  if (const json::Value *ao = w.get("actorder"); ao && !ao->is_null() && !(ao->is_bool() && !ao->b)) invariant("weights.actorder set (want none)");
  if (flag_true(w, "dynamic")) invariant("weights.dynamic true (want static)");
  if (set(groups.obj[0].second, "input_activations")) invariant("input_activations set: not a weight-only scheme");
  if (!c.moe && c.inter % 128) invariant("intermediate_size not a multiple of 128 (an int4 down_proj)");
  return c;
}

DrafterConfig DrafterConfig::parse(const ModelConfig &mc) {
  if (mc.model_type() != "gemma4_assistant") invariant("drafter: model_type '" + mc.model_type() + "' (want gemma4_assistant)");
  const json::Value &t = mc.text();
  DrafterConfig c;
  parse_text(t, c);
  c.target_hidden = need_int(mc.root(), "backbone_hidden_size");
  if (flag_true(mc.root(), "use_ordered_embeddings")) invariant("drafter: use_ordered_embeddings true is not implemented");
  if (flag_true(t, "enable_moe_block")) invariant("drafter: enable_moe_block true is not implemented");
  if (ModelConfig::int_or(t, "num_kv_shared_layers", 0) != c.layers) invariant("drafter: num_kv_shared_layers must cover every layer");
  if (set(t, "final_logit_softcapping")) invariant("drafter: final_logit_softcapping is not implemented");
  return c;
}

void DrafterConfig::check_target(const Config &t) const {
  const auto same = [](const AttnShape &a, const AttnShape &b) {
    return a.q_heads == b.q_heads && a.kv_heads == b.kv_heads && a.head_dim == b.head_dim && a.rope_theta == b.rope_theta && a.rope_dims == b.rope_dims;
  };
  if (target_hidden != t.hidden)
    invariant("drafter: backbone_hidden_size " + std::to_string(target_hidden) + ", the target's hidden_size is " + std::to_string(t.hidden));
  if (vocab != t.vocab) invariant("drafter: vocab_size differs from the target's");
  if (window != t.window || !same(slide, t.slide) || !same(full, t.full)) invariant("drafter: its attention shape differs from the target's, whose KV it reads");
}

std::vector<std::string> DrafterConfig::validate(const model::Checkpoint &ck) const {
  std::vector<std::string> bad;
  const auto w = [&](const std::string &name, std::vector<int64_t> shape) { want(ck, bad, name, {DType::bf16, DType::f16}, shape); };
  w("model.embed_tokens.weight", {vocab, hidden});
  w("model.norm.weight", {hidden});
  w("pre_projection.weight", {hidden, 2ll * target_hidden});
  w("post_projection.weight", {target_hidden, hidden});
  for (int l = 0; l < layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    for (const char *n : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"}) w(p + n + ".weight", {hidden});
    w(p + "layer_scalar", {1});
    w(p + "self_attn.q_proj.weight", {attn(l).q_dim(), hidden});
    w(p + "self_attn.q_norm.weight", {attn(l).head_dim});
    w(p + "self_attn.o_proj.weight", {hidden, attn(l).q_dim()});
    w(p + "mlp.gate_proj.weight", {inter, hidden});
    w(p + "mlp.up_proj.weight", {inter, hidden});
    w(p + "mlp.down_proj.weight", {hidden, inter});
  }
  return bad;
}

void Config::check_cards(int cards) const {
  if (cards != 1 && cards != 2) throw std::runtime_error("gemma4: one or two cards (asked for " + std::to_string(cards) + ")");
  const auto whole = [&](const char *what, int64_t n, int64_t unit) {
    if (n % (cards * unit)) throw std::runtime_error(std::string("gemma4: ") + what + " " + std::to_string(n) + " does not divide over " + std::to_string(cards) + " cards");
  };
  whole("num_key_value_heads", slide.kv_heads, 1), whole("num_global_key_value_heads", full.kv_heads, 1);
  whole("vocab_size", vocab, 16), whole("intermediate_size", inter, moe ? 16 : 128);
  if (moe) whole("moe_intermediate_size", moe_inter, 32);
}

std::vector<model::DenseSpec> DrafterConfig::dense_plan(const model::Checkpoint &ck, int cards) const {
  using S = model::DenseSpec;
  std::vector<S> out;
  const auto rows = cards > 1 ? S::Split::rows : S::Split::replicate, cols = cards > 1 ? S::Split::cols : S::Split::replicate;
  const auto add = [&](std::string name, S::Store store, Component comp, int layer, std::vector<std::string> append = {}, S::Split split = S::Split::replicate) {
    if (!ck.find(name)) throw std::runtime_error("gemma4 drafter: missing " + name);
    S s;
    s.name = std::move(name), s.store = store, s.split = split, s.append = std::move(append), s.comp = comp, s.layer = layer;
    out.push_back(std::move(s));
  };
  add("model.embed_tokens.weight", S::Store::i8, Component::lm_head, -1, {}, rows);
  for (const char *n : {"pre_projection.weight", "post_projection.weight"}) add(n, S::Store::i8, Component::lm_head, -1);
  add("model.norm.weight", S::Store::raw, Component::norm, -1);
  for (int l = 0; l < layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    add(p + "self_attn.q_proj.weight", S::Store::i8, Component::attention, l, {}, rows);
    add(p + "self_attn.o_proj.weight", S::Store::i8, Component::attention, l, {}, cols);
    add(p + "mlp.gate_proj.weight", S::Store::i8, Component::dense_mlp, l, {p + "mlp.up_proj.weight"});
    add(p + "mlp.down_proj.weight", S::Store::i8, Component::dense_mlp, l);
    for (const char *n : {"input_layernorm.weight", "post_attention_layernorm.weight", "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight",
                          "layer_scalar", "self_attn.q_norm.weight"})
      add(p + n, S::Store::raw, Component::norm, l);
  }
  return out;
}

std::string layer_name(int layer, std::string_view rest) { return T("layers." + std::to_string(layer) + "." + std::string(rest)); }
std::string expert_name(int layer, int expert, std::string_view rest) { return layer_name(layer, "experts." + std::to_string(expert) + "." + std::string(rest)); }

double w4_bytes(double n, double k, int group) { return n * k / 2 + n * (k / group) * 2.5; }

int64_t slot_kv_bytes(const Config &c, int64_t context, int call_rows) {
  const int64_t ring = std::min(ring_tokens(c.window, call_rows), (context + 31) / 32 * 32), all = (context + 31) / 32 * 32;
  return c.sliding_layers() * ring * c.slide.kv_dim() * 4 + c.full_layers() * all * c.full.kv_dim() * 4;
}

namespace {

class Gemma4 final : public model::Arch {
 public:
  explicit Gemma4(Config c) : c_(std::move(c)) {}

  std::string_view id() const override { return "gemma4"; }

  std::string describe() const override {
    std::ostringstream o;
    const auto attn = [&](const char *kind, int n, const AttnShape &a) {
      o << "  " << n << " " << kind << " layers: " << a.q_heads << " q / " << a.kv_heads << " kv heads x " << a.head_dim << ", rope theta " << a.rope_theta << " on "
        << a.rope_dims << " of " << a.head_dim / 2 << " pairs\n";
    };
    o << "gemma4 (Gemma 4 text, HF gemma4): " << c_.layers << " layers, hidden " << c_.hidden << ", vocab " << c_.vocab << "\n";
    attn("sliding", c_.sliding_layers(), c_.slide);
    attn("full", c_.full_layers(), c_.full);
    o << "  window " << c_.window << "; q / k norms with a gain, v norm without; a full layer's values are its k projection\n";
    o << "  MLP: dense GeGLU, inter " << c_.inter << (c_.moe ? " (bf16)" : " (int4)");
    if (c_.moe) o << ", beside " << c_.experts << " experts top-" << c_.topk << ", inter " << c_.moe_inter;
    o << "\n  Linears int4 group " << c_.w_group << " sym (compressed-tensors pack-quantized), tied bf16 embedding / head, logit cap " << c_.logit_cap << "\n"
      << "  positions " << c_.max_positions << ", rms eps " << c_.rms_eps << "; the vision tower is not served (text only)";
    return o.str();
  }

  model::TensorRole classify(std::string_view name) const override {
    std::string_view s = name;
    if (eat(s, "model.vision_tower.") || eat(s, "model.embed_vision.")) return {Component::vision, -1, -1};
    if (eat(s, "lm_head.")) return {Component::lm_head, -1, -1};
    if (!eat(s, kPrefix)) return {};
    if (eat(s, "embed_tokens.")) return {Component::embedding, -1, -1};
    if (eat(s, "norm.")) return {Component::norm, -1, -1};
    if (!eat(s, "layers.")) return {};
    model::TensorRole r;
    r.layer = eat_int(s);
    if (r.layer < 0 || r.layer >= c_.layers || !eat(s, ".")) return {};
    if (eat(s, "self_attn.")) r.comp = Component::attention;
    else if (eat(s, "router.")) r.comp = Component::router;
    else if (eat(s, "experts.")) {
      r.expert = eat_int(s);
      if (r.expert < 0) return {};
      r.comp = Component::routed_experts;
    } else if (eat(s, "mlp.")) r.comp = Component::dense_mlp;
    else if (s == "layer_scalar" || s.find("layernorm") != std::string_view::npos) r.comp = Component::norm;
    else return {};
    return r;
  }

  std::vector<std::string> validate(const model::Checkpoint &ck, std::vector<std::string> *warnings) const override;
  model::Budget budget(const model::Checkpoint &ck, const model::DeployParams &p) const override;
  std::vector<model::DenseSpec> dense_plan(const model::Checkpoint &ck, const model::DeployParams &p) const override;

 private:
  Config c_;
};

std::vector<std::string> Gemma4::validate(const model::Checkpoint &ck, std::vector<std::string> *warnings) const {
  std::vector<std::string> bad;
  const auto dense = [&](const std::string &name, std::vector<int64_t> shape) { want(ck, bad, name, {DType::bf16, DType::f16}, shape); };
  const int64_t G = c_.w_group, H = c_.hidden;
  const auto w4 = [&](const std::string &module, int64_t n, int64_t k) {
    want(ck, bad, module + ".weight_packed", {DType::i32}, {n, k / 8});
    want(ck, bad, module + ".weight_scale", {DType::f16, DType::bf16}, {n, k / G});
    want(ck, bad, module + ".weight_shape", {DType::i64, DType::i32}, {2});
    if (ck.find(module + ".weight_zero_point")) bad.push_back(module + ".weight_zero_point in a checkpoint whose config says symmetric");
  };
  dense(T("embed_tokens.weight"), {c_.vocab, H});
  if (ck.find("lm_head.weight")) dense("lm_head.weight", {c_.vocab, H});  // some exports write the tied head out
  dense(T("norm.weight"), {H});
  for (int l = 0; l < c_.layers; ++l) {
    const AttnShape &a = c_.attn(l);
    const auto L = [l](std::string_view rest) { return layer_name(l, rest); };
    for (const char *n : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"}) dense(L(n) + ".weight", {H});
    dense(L("layer_scalar"), {1});
    w4(L("self_attn.q_proj"), a.q_dim(), H);
    w4(L("self_attn.k_proj"), a.kv_dim(), H);
    if (c_.sliding[static_cast<size_t>(l)]) w4(L("self_attn.v_proj"), a.kv_dim(), H);
    else if (ck.find(L("self_attn.v_proj.weight_packed"))) bad.push_back(L("self_attn.v_proj.weight_packed") + ": a full layer's values are its k projection");
    w4(L("self_attn.o_proj"), H, a.q_dim());
    dense(L("self_attn.q_norm.weight"), {a.head_dim});
    dense(L("self_attn.k_norm.weight"), {a.head_dim});
    if (!c_.moe) {
      w4(L("mlp.gate_proj"), c_.inter, H);
      w4(L("mlp.up_proj"), c_.inter, H);
      w4(L("mlp.down_proj"), H, c_.inter);
      continue;
    }
    dense(L("mlp.gate_proj.weight"), {c_.inter, H});
    dense(L("mlp.up_proj.weight"), {c_.inter, H});
    dense(L("mlp.down_proj.weight"), {H, c_.inter});
    for (const char *n : {"pre_feedforward_layernorm_2", "post_feedforward_layernorm_1", "post_feedforward_layernorm_2"}) dense(L(n) + ".weight", {H});
    dense(L("router.proj.weight"), {c_.experts, H});
    dense(L("router.scale"), {H});
    dense(L("router.per_expert_scale"), {c_.experts});
    for (int e = 0; e < c_.experts; ++e) {
      w4(expert_name(l, e, "gate_proj"), c_.moe_inter, H);
      w4(expert_name(l, e, "up_proj"), c_.moe_inter, H);
      w4(expert_name(l, e, "down_proj"), H, c_.moe_inter);
    }
  }
  size_t other = 0, vision = 0;
  for (const auto &t : ck.tensors()) {
    const Component comp = classify(t.name).comp;
    vision += comp == Component::vision;
    if (comp == Component::other && other++ < 8) bad.push_back("unclassified tensor " + t.name);
  }
  if (other > 8) bad.push_back("... " + std::to_string(other - 8) + " more unclassified");
  if (warnings) {
    if (vision) warnings->push_back(std::to_string(vision) + " vision tensors are not loaded: this arch serves text only");
    if (ck.find("lm_head.weight")) warnings->push_back("lm_head.weight is not loaded: the config ties the head to the embedding");
  }
  return bad;
}

model::Budget Gemma4::budget(const model::Checkpoint &, const model::DeployParams &p) const {
  c_.check_cards(p.cards);
  const double C = p.cards;
  const double H = c_.hidden, I = c_.inter;
  model::Budget b;
  const auto row = [&](std::string name, double resident, double step, std::string note) { b.rows.push_back({std::move(name), resident, step, std::move(note)}); };
  const auto w4 = [&](double n, double k) { return w4_bytes(n, k, c_.w_group); };
  const double head = static_cast<double>(c_.vocab) * H * 2 / C;
  row("embedding + lm_head", head, head, "tied, bf16, one copy: the head reads it, a step gathers its token rows from it");
  double attn = 0;
  for (int l = 0; l < c_.layers; ++l) {
    const AttnShape &a = c_.attn(l);
    attn += w4(a.q_dim() + a.kv_dim() * (c_.sliding[static_cast<size_t>(l)] ? 2.0 : 1.0), H) + w4(H, a.q_dim());
  }
  attn /= C;
  row("attention x" + std::to_string(c_.layers), attn, attn, "int4 g32; q, k, v one GEMM");
  const double mlp = c_.layers * (c_.moe ? 3 * I * H * 2 : w4(2 * I, H) + w4(H, I)) / C;
  row("dense MLP x" + std::to_string(c_.layers), mlp, mlp, c_.moe ? "bf16, as the checkpoint has it" : "int4 g32; gate | up one GEMM");
  if (c_.moe) {
    const double r = c_.layers * static_cast<double>(c_.experts) * H * 2;
    row("router x" + std::to_string(c_.layers), r, r, "bf16");
  }
  const double norms = (c_.layers * (c_.moe ? 8.0 : 4.0) + 1) * H * 2;
  row("norms", norms, norms, "bf16 vectors");
  b.kv_bytes_per_token = c_.full_layers() * c_.full.kv_dim() * 4.0 / C;  // a sliding layer's KV stops growing at its ring
  const int chunk = p.prefill_rows > 0 ? p.prefill_rows : kDefaultPrefillChunk;
  const double kv = (p.kv_tokens > 0 ? static_cast<double>(slot_kv_bytes(c_, p.kv_tokens, chunk)) : static_cast<double>(slot_kv_bytes(c_, p.context, chunk)) * p.seqs) / C;
  row("KV cache (" + std::to_string(p.context) + " x " + std::to_string(p.seqs) + " slot)", kv, kv, "bf16; sliding layers hold a ring of the window + one prefill call of " + std::to_string(chunk) + " rows");
  double step = 0;
  for (const auto &r : b.rows) b.resident_non_expert += r.resident_bytes, step += r.step_bytes;
  const double vram = p.vram_gib * (1ull << 30), reserve = p.reserve_gib * (1ull << 30);
  double left = vram - reserve - b.resident_non_expert;
  if (c_.moe) {
    b.expert_bytes = static_cast<double>(kernels::moe_g32_shape(c_.hidden, c_.moe_inter / p.cards).bytes);
    b.experts_per_card = static_cast<int64_t>(c_.layers) * c_.experts;
    b.unique_experts = p.unique_experts > 0 ? p.unique_experts : c_.experts * (1 - std::pow(1 - static_cast<double>(c_.topk) / c_.experts, p.rows));
    b.expert_step_bytes = c_.layers * b.unique_experts * b.expert_bytes;
    b.hot_experts_fit = left > 0 ? std::min(b.experts_per_card, static_cast<int64_t>(left / b.expert_bytes)) : 0;
    left -= static_cast<double>(b.experts_per_card) * b.expert_bytes;
    step += b.expert_step_bytes;
    b.notes.push_back(p.cards > 1 ? "every routed expert is resident, half of its inner columns on each card: this runtime has no cold experts"
                                  : "every routed expert is resident: this runtime has no cold experts");
  }
  b.floor_ms = p.bandwidth_gbs > 0 ? step / (p.bandwidth_gbs * 1e9) * 1e3 : 0;
  char buf[160];
  std::snprintf(buf, sizeof buf, left < 0 ? "does NOT fit: %.2f GiB short" : "fits: %.2f GiB free after the reserve", std::fabs(left) / (1ull << 30));
  b.notes.push_back(buf);
  b.notes.push_back("not modelled: activation scratch (covered by the reserve), the drafter checkpoint");
  return b;
}

// The tied embedding is stored once, as the head's packed bf16 tiles; the embedding gather reads its rows from them. Two
// cards: q | k | v, gate | up and the head by rows (each card its half of every appended tensor), o and down by columns; the
// norms and the router on both. The routed experts have their own store (Model::load_experts).
std::vector<model::DenseSpec> Gemma4::dense_plan(const model::Checkpoint &ck, const model::DeployParams &p) const {
  using S = model::DenseSpec;
  c_.check_cards(p.cards);
  const auto rows = p.cards > 1 ? S::Split::rows : S::Split::replicate, cols = p.cards > 1 ? S::Split::cols : S::Split::replicate;
  std::vector<S> out;
  const auto add = [&](std::string name, S::Store store, Component comp, int layer, std::vector<std::string> append = {}, S::Split split = S::Split::replicate) {
    if (!ck.find(name)) throw std::runtime_error("gemma4 dense plan: missing " + name);
    for (const std::string &n : append)
      if (!ck.find(n)) throw std::runtime_error("gemma4 dense plan: missing " + n);
    S sp;
    sp.name = std::move(name);
    sp.store = store;
    sp.split = split;
    if (store == S::Store::w4) {
      sp.w4_layout = S::W4Layout::ct_zp;
      sp.w4_group = c_.w_group;
      sp.w4_sym = true;
    }
    sp.append = std::move(append);
    sp.comp = comp;
    sp.layer = layer;
    out.push_back(std::move(sp));
  };
  const auto raw = S::Store::raw, w4 = S::Store::w4, bf = S::Store::bf16;
  add(T("embed_tokens.weight"), bf, Component::lm_head, -1, {}, rows);
  add(T("norm.weight"), raw, Component::norm, -1);
  for (int l = 0; l < c_.layers; ++l) {
    const auto L = [l](std::string_view rest) { return layer_name(l, rest); };
    for (const char *n : {"input_layernorm.weight", "post_attention_layernorm.weight", "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight", "layer_scalar"})
      add(L(n), raw, Component::norm, l);
    std::vector<std::string> kv = {L("self_attn.k_proj.weight_packed")};
    if (c_.sliding[static_cast<size_t>(l)]) kv.push_back(L("self_attn.v_proj.weight_packed"));
    add(L("self_attn.q_proj.weight_packed"), w4, Component::attention, l, kv, rows);
    add(L("self_attn.o_proj.weight_packed"), w4, Component::attention, l, {}, cols);
    add(L("self_attn.q_norm.weight"), raw, Component::attention, l);
    add(L("self_attn.k_norm.weight"), raw, Component::attention, l);
    if (!c_.moe) {
      add(L("mlp.gate_proj.weight_packed"), w4, Component::dense_mlp, l, {L("mlp.up_proj.weight_packed")}, rows);
      add(L("mlp.down_proj.weight_packed"), w4, Component::dense_mlp, l, {}, cols);
      continue;
    }
    add(L("mlp.gate_proj.weight"), bf, Component::dense_mlp, l, {L("mlp.up_proj.weight")}, rows);
    add(L("mlp.down_proj.weight"), bf, Component::dense_mlp, l, {}, cols);
    for (const char *n : {"pre_feedforward_layernorm_2.weight", "post_feedforward_layernorm_1.weight", "post_feedforward_layernorm_2.weight"}) add(L(n), raw, Component::norm, l);
    add(L("router.proj.weight"), bf, Component::router, l);
    add(L("router.scale"), raw, Component::router, l);
    add(L("router.per_expert_scale"), raw, Component::router, l);
  }
  return out;
}

}  // namespace

model::ArchEntry entry() {
  return {
      .id = "gemma4",
      .description = "Gemma 4 text (26B-A4B: 128 experts top-8 beside a dense MLP; 31B: dense): sliding + full GQA, int4 g32 compressed-tensors, multi-token drafter",
      .label = "Gemma 4 26B-A4B / 31B",
      .model_type = "gemma4",
      .matches = [](const ModelConfig &mc) { return mc.model_type() == "gemma4"; },
      .create = [](const ModelConfig &mc) -> std::unique_ptr<model::Arch> { return std::make_unique<Gemma4>(Config::parse(mc)); },
      .settings = settings_profile,
      .card = "Gemma 4, text",
  };
}

}  // namespace xenithium::arch::gemma4

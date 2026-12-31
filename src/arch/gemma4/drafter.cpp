// See arch/gemma4/drafter.hpp.
#include "xenithium/arch/gemma4/drafter.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "xenithium/kernels/gemm/dense.hpp"

namespace xenithium::arch::gemma4 {

namespace k = kernels;

namespace {

class RoundK;
class BackK;

enum Buf : uint8_t { hidden, x_in, sum, r, x, x_mlp, q, attn, h, scratch, logits, pick_scratch, ids, picks, noise, summed, count };

k::SpanShape span_shape(const DrafterConfig &c, const AttnShape &whole, int cards) {
  const AttnShape a = whole.part(cards);
  return {a.q_heads, a.kv_heads, a.head_dim, a.rope_dims, static_cast<float>(c.rms_eps)};
}

std::vector<size_t> buffer_sizes(const DrafterConfig &c, int slots, int cards) {
  const size_t L = static_cast<size_t>(k::row_shape(kStepRows)), T = static_cast<size_t>(c.target_hidden), H = static_cast<size_t>(c.hidden), V = static_cast<size_t>(c.vocab / cards);
  const size_t Q = static_cast<size_t>(std::max(c.slide.q_dim(), c.full.q_dim()) / cards);
  std::vector<size_t> n(Buf::count);
  n[Buf::hidden] = static_cast<size_t>(slots) * T * 2;
  n[Buf::x_in] = L * 2 * T * 2;
  n[Buf::sum] = L * std::max({2 * static_cast<size_t>(c.inter), Q, T, H}) * 4;
  n[Buf::r] = n[Buf::x] = n[Buf::x_mlp] = L * H * 2;
  n[Buf::q] = n[Buf::attn] = L * Q * 2;
  n[Buf::h] = L * static_cast<size_t>(c.inter) * 2;
  n[Buf::scratch] = std::max(k::span_scratch_floats(span_shape(c, c.slide, cards), kStepRows), k::span_scratch_floats(span_shape(c, c.full, cards), kStepRows)) * 4;
  n[Buf::logits] = L * V * 4;
  n[Buf::pick_scratch] = k::pick_scratch_bytes(static_cast<int>(V));
  n[Buf::ids] = static_cast<size_t>(k::kPickMaxRows) * 4;
  n[Buf::picks] = static_cast<size_t>(Drafter::kMaxDepth) * kStepRows * 4;
  n[Buf::noise] = static_cast<size_t>(slots) * sizeof(k::DraftNoiseRec);
  n[Buf::summed] = cards > 1 ? L * std::max(T, H) * 2 : 0;
  for (size_t &b : n) b = load::dense_align_up(b);
  return n;
}

void round_rows(sycl::queue &q, size_t n, const float *in, bf16 *out) {
  q.parallel_for<RoundK>(sycl::range<1>(n), [=](sycl::id<1> i) { out[i] = bf16(in[i]); });
}

}  // namespace

struct Drafter::Layer {
  bool sliding = false;
  k::SpanShape span;
  k::DenseWeights q, o, gate, down;
  const bf16 *q_norm = nullptr;
  k::NormJoinAttn aj;
  k::NormJoinFfn fj;
};

struct Drafter::Card {
  std::vector<Layer> layers;
  k::DenseWeights pre, post, head;
  const bf16 *in_norm = nullptr;
  bf16 *block = nullptr;
  std::vector<bf16 *> buf;
  template <class T = bf16>
  T *at(Buf b) const { return reinterpret_cast<T *>(buf[b]); }
};

size_t Drafter::weight_bytes(const std::string &dir, int cards) {
  const auto ck = model::Checkpoint::open(dir);
  return load::dense_card_bytes(ck, DrafterConfig::parse(model::ModelConfig::load(dir)).dense_plan(ck, cards), cards).front();
}

size_t Drafter::buffer_bytes(const DrafterConfig &c, int slots, int cards) {
  size_t n = 0;
  for (const size_t b : buffer_sizes(c, slots, cards)) n += b;
  return n;
}

Drafter::Drafter(Fabric &fab, Model &target, const std::string &dir, int threads) : fab_(fab), t_(target) {
  const int C = target.cards(), slots = target.options().slots;
  c_ = DrafterConfig::parse(model::ModelConfig::load(dir));
  c_.check_target(target.config());
  const auto ck = model::Checkpoint::open(dir);
  if (const auto bad = c_.validate(ck); !bad.empty()) throw std::runtime_error("gemma4 drafter: " + dir + ": " + bad.front());
  store_ = std::make_unique<load::DenseStore>(fab_);
  store_->load(ck, c_.dense_plan(ck, C), threads);
  for (int c = 0; c < C; ++c) {
    Card m;
    const auto dense = [&](const std::string &n) { return store_->at(c, n).dense(); };
    const auto vec = [&](const std::string &n) { return reinterpret_cast<const bf16 *>(store_->at(c, n).ptr); };
    m.pre = dense("pre_projection.weight"), m.post = dense("post_projection.weight"), m.head = dense("model.embed_tokens.weight");
    m.in_norm = vec("model.layers.0.input_layernorm.weight");
    for (int l = 0; l < c_.layers; ++l) {
      const std::string p = "model.layers." + std::to_string(l) + ".";
      Layer y;
      y.sliding = c_.sliding[static_cast<size_t>(l)];
      y.span = span_shape(c_, c_.attn(l), C);
      y.q = dense(p + "self_attn.q_proj.weight"), y.o = dense(p + "self_attn.o_proj.weight");
      y.gate = dense(p + "mlp.gate_proj.weight"), y.down = dense(p + "mlp.down_proj.weight");
      y.q_norm = vec(p + "self_attn.q_norm.weight");
      y.aj = {vec(p + "post_attention_layernorm.weight"), vec(p + "pre_feedforward_layernorm.weight"), nullptr, nullptr};
      y.fj = {nullptr, nullptr, vec(p + "post_feedforward_layernorm.weight"), vec(p + "layer_scalar"),
              vec(l + 1 < c_.layers ? "model.layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("model.norm.weight"))};
      m.layers.push_back(y);
    }
    m.block = static_cast<bf16 *>(fab_.alloc(static_cast<size_t>(c), buffer_bytes(c_, slots, C)));
    size_t at = 0;
    for (const size_t b : buffer_sizes(c_, slots, C)) m.buf.push_back(m.block + at / 2), at += b;
    card_.push_back(std::move(m));
  }
  noise_.resize(static_cast<size_t>(slots));
}

Drafter::~Drafter() {
  for (size_t c = 0; c < card_.size(); ++c) fab_.compute(c).wait();
  for (Card &m : card_) fab_.release(m.block);
}

void Drafter::keep_hidden(int slot, int row) {
  const size_t T = static_cast<size_t>(c_.target_hidden);
  for (size_t c = 0; c < card_.size(); ++c)
    fab_.compute(c).memcpy(card_[c].at(Buf::hidden) + static_cast<size_t>(slot) * T, t_.view(static_cast<int>(c)).hidden + static_cast<size_t>(row) * T, T * 2);
}

void Drafter::sampling(int slot, uint64_t key, uint64_t pos, float inv_t) { noise_.at(static_cast<size_t>(slot)) = {.key = key, .pos = pos, .inv_t = inv_t}; }

std::vector<std::vector<int32_t>> Drafter::draft(const std::vector<Seq> &seqs) {
  std::vector<std::vector<int32_t>> out(seqs.size());
  // deepest first: a pass runs the sequences that still draft, the first rows
  std::vector<size_t> order;
  std::vector<int> depth(seqs.size());
  for (size_t i = 0; i < seqs.size(); ++i) {
    const int64_t room = t_.capacity() - t_.length(seqs[i].slot) - 1;
    depth[i] = static_cast<int>(std::clamp<int64_t>(std::min<int64_t>(seqs[i].depth, room), 0, kMaxDepth));
    if (depth[i] > 0) order.push_back(i);
  }
  if (order.empty()) return out;
  if (order.size() > static_cast<size_t>(kStepRows)) throw std::invalid_argument("gemma4 drafter: rows");
  std::ranges::stable_sort(order, [&](size_t a, size_t b) { return depth[a] > depth[b]; });
  const int C = static_cast<int>(card_.size()), T = c_.target_hidden, H = c_.hidden, V = static_cast<int>(c_.vocab) / C, all = static_cast<int>(order.size());
  const float eps = static_cast<float>(c_.rms_eps);
  const auto each = [&](auto &&f) {
    for (int c = 0; c < C; ++c) f(c, fab_.compute(static_cast<size_t>(c)), card_[static_cast<size_t>(c)]);
  };
  k::SpanRows at;
  int32_t first[kStepRows];
  bool sampled = false;
  for (int i = 0; i < all; ++i) {
    const Seq &s = seqs[order[static_cast<size_t>(i)]];
    at.slot[i] = s.slot, at.pos[i] = static_cast<int32_t>(t_.length(s.slot)), first[i] = s.token;
    sampled |= noise_[static_cast<size_t>(s.slot)].inv_t > 0;
  }
  std::vector<Model::View> view;
  Model::EmbedOut embed[2];
  float *part[2] = {};
  bf16 *summed[2] = {};
  each([&](int c, sycl::queue &q, const Card &m) {
    for (int i = 0; i < all; ++i)
      q.memcpy(m.at(Buf::x_in) + (static_cast<size_t>(i) * 2 + 1) * T, m.at(Buf::hidden) + static_cast<size_t>(at.slot[i]) * T, static_cast<size_t>(T) * 2);
    q.memcpy(m.at<int32_t>(Buf::ids), first, static_cast<size_t>(all) * sizeof(int32_t));
    if (sampled) q.memcpy(m.at(Buf::noise), noise_.data(), noise_.size() * sizeof(k::DraftNoiseRec));
    view.push_back(t_.view(c));
    part[c] = m.at<float>(Buf::sum), summed[c] = m.at(Buf::summed);
    embed[c] = {m.at<int32_t>(Buf::ids), part[c], summed[c], m.at(Buf::x_in)};
  });
  const int passes = depth[order.front()];
  for (int p = 0; p < passes; ++p) {
    int n = 0;
    while (n < all && depth[order[static_cast<size_t>(n)]] > p) ++n;
    at.rows = n;
    t_.embed_to(embed, n, 2 * static_cast<size_t>(T));
    each([&](int c, sycl::queue &q, const Card &m) {
      k::dense_gemm(q, n, m.at(Buf::x_in), m.pre, part[c]);
      round_rows(q, static_cast<size_t>(n) * H, part[c], m.at(Buf::r));
      k::norm_gain(q, n, H, eps, m.at(Buf::r), m.in_norm, m.at(Buf::x));
    });
    for (size_t l = 0; l < card_[0].layers.size(); ++l) {
      each([&](int c, sycl::queue &q, const Card &m) {
        const Layer &y = m.layers[l];
        const Model::View &v = view[static_cast<size_t>(c)];
        k::dense_gemm(q, n, m.at(Buf::x), y.q, part[c]);
        k::span_qkv(q, y.span, at, part[c], y.span.q_dim(), false, y.q_norm, nullptr, y.sliding ? v.slide_rope : v.full_rope, nullptr, m.at(Buf::q));
        k::span_attend(q, y.span, at, {y.sliding ? c_.window : 0, true}, m.at(Buf::q), y.sliding ? v.slide_kv : v.full_kv, m.at<float>(Buf::scratch), m.at(Buf::attn));
        k::dense_gemm(q, n, m.at(Buf::attn), y.o, part[c]);
      });
      if (C > 1) t_.sum(n, H, part, summed);
      each([&](int c, sycl::queue &q, const Card &m) {
        const Layer &y = m.layers[l];
        if (C > 1) k::norm_join_attn(q, n, H, eps, summed[c], y.aj, m.at(Buf::r), m.at(Buf::x_mlp), nullptr, nullptr);
        else k::norm_join_attn(q, n, H, eps, part[c], y.aj, m.at(Buf::r), m.at(Buf::x_mlp), nullptr, nullptr);
        k::dense_gemm(q, n, m.at(Buf::x_mlp), y.gate, part[c]);
        k::geglu(q, n, c_.inter, part[c], view[static_cast<size_t>(c)].gelu, m.at(Buf::h));
        k::dense_gemm(q, n, m.at(Buf::h), y.down, part[c]);
        k::norm_join_ffn(q, n, H, eps, part[c], nullptr, 0, y.fj, m.at(Buf::r), m.at(Buf::x));
      });
    }
    each([&](int c, sycl::queue &q, const Card &m) {
      float *z = m.at<float>(Buf::logits);
      auto *ids = m.at<int32_t>(Buf::ids);
      k::dense_gemm(q, n, m.at(Buf::x), m.head, z);
      for (int i = 0; i < n && sampled; ++i)
        if (const int slot = at.slot[i]; noise_[static_cast<size_t>(slot)].inv_t > 0)
          k::draft_gumbel(q, z + static_cast<size_t>(i) * V, V, 1, V, c * V, 0, 0, nullptr, 0, 0, slot, m.at<const k::DraftNoiseRec>(Buf::noise), p);
      k::greedy_pick(q, z, V, n, V, c * V, m.at<void>(Buf::pick_scratch), t_.pick_wire(c), ids);
      if (c == 0) q.memcpy(m.at<int32_t>(Buf::picks) + static_cast<size_t>(p) * kStepRows, ids, static_cast<size_t>(n) * sizeof(int32_t));
      if (p + 1 == passes) return;
      k::dense_gemm(q, n, m.at(Buf::x), m.post, part[c]);
      const float *from = part[c];
      bf16 *in = m.at(Buf::x_in);
      const size_t t = static_cast<size_t>(T);
      q.parallel_for<BackK>(sycl::range<2>(static_cast<size_t>(n), t), [=](sycl::item<2> it) { in[(it[0] * 2 + 1) * t + it[1]] = bf16(from[it[0] * t + it[1]]); });
    });
  }
  std::vector<int32_t> got(static_cast<size_t>(passes) * kStepRows);
  fab_.compute(0).memcpy(got.data(), card_[0].at<int32_t>(Buf::picks), got.size() * sizeof(int32_t));
  t_.settle();
  for (int i = 0; i < all; ++i)
    for (int p = 0; p < depth[order[static_cast<size_t>(i)]]; ++p) out[order[static_cast<size_t>(i)]].push_back(got[static_cast<size_t>(p) * kStepRows + i]);
  return out;
}

}  // namespace xenithium::arch::gemma4

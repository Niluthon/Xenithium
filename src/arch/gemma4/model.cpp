// See arch/gemma4/model.hpp.
#include "xenithium/arch/gemma4/model.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/gemm/pf_dense.hpp"
#include "xenithium/kernels/gemm/w4a16_gemm.hpp"
#include "xenithium/kernels/head/head.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/bulk_read.hpp"

namespace xenithium::arch::gemma4 {

namespace k = kernels;

namespace {

class EmbedK;
class EmbedPartK;
class SpreadK;
class SoftcapK;

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// Rows a buffer that a decode GEMM or a prompt GEMM reads or writes holds: the largest call, at least a step's shape.
int row_cap(const ModelOptions &o) { return std::max(o.prefill_chunk, k::row_shape(kStepRows)); }

k::SpanShape span_shape(const Config &c, const AttnShape &whole, int cards) {
  const AttnShape a = whole.part(cards);
  return {a.q_heads, a.kv_heads, a.head_dim, a.rope_dims, static_cast<float>(c.rms_eps)};
}
// Most rows of one exchange: the dense MLP's rows, the experts' behind them.
int sum_rows(const Config &c, int rows) { return c.moe ? 2 * rows : rows; }
int64_t layer_cap(const Config &c, const ModelOptions &o, bool sliding) {
  const int64_t all = kv_capacity(c, o);
  return sliding ? std::min(all, ring_tokens(c.window, std::max(o.prefill_chunk, kStepRows))) : all;
}

}  // namespace

int64_t kv_capacity(const Config &c, const ModelOptions &o) {
  return (std::min<int64_t>(o.context, std::min(c.max_positions, k::kSpanMaxPos)) + k::kSpanSeg - 1) / k::kSpanSeg * k::kSpanSeg;
}

size_t kv_bytes(const Config &c, const ModelOptions &o, int cards) {
  size_t n = 0;
  for (int l = 0; l < c.layers; ++l) n += 2 * k::span_kv_elems(c.attn(l).part(cards).kv_dim(), layer_cap(c, o, c.sliding[static_cast<size_t>(l)]));
  return n * static_cast<size_t>(o.slots) * sizeof(bf16);
}

size_t experts_bytes(const Config &c, int cards) {
  return c.moe ? k::moe_g32_shape(c.hidden, c.moe_inter / cards).bytes * static_cast<size_t>(c.experts) * static_cast<size_t>(c.layers) : 0;
}

std::vector<Buffer> runtime_buffers(const Config &c, const ModelOptions &o, int cards) {
  const size_t R = static_cast<size_t>(row_cap(o)), H = static_cast<size_t>(c.hidden), V = static_cast<size_t>(c.vocab / cards), I = static_cast<size_t>(c.inter / cards);
  const AttnShape slide = c.slide.part(cards), full = c.full.part(cards);
  const size_t sums = static_cast<size_t>(cards > 1 ? sum_rows(c, row_cap(o)) : row_cap(o));
  const size_t L = static_cast<size_t>(k::row_shape(kStepRows));
  const auto qkv = [](const AttnShape &a, bool v) { return static_cast<size_t>(a.q_dim() + (v ? 2 : 1) * a.kv_dim()); };
  const size_t Q = static_cast<size_t>(std::max(slide.q_dim(), full.q_dim())), P = std::max(qkv(slide, true), qkv(full, false));
  const size_t scratch = std::max(k::span_scratch_floats(span_shape(c, c.slide, cards), kStepRows), k::span_scratch_floats(span_shape(c, c.full, cards), kStepRows));
  std::vector<Buffer> b = {
      {Buffer::residual, R * H * 2}, {Buffer::x_attn, R * H * 2},  {Buffer::qkv, R * P * 4},      {Buffer::q, R * Q * 2},
      {Buffer::attn, R * Q * 2},     {Buffer::attn_scratch, scratch * 4}, {Buffer::o, R * H * 4}, {Buffer::x_mlp, R * H * 2},
      {Buffer::gu, R * 2 * I * 4},   {Buffer::h, R * I * 2},       {Buffer::mlp, sums * H * 4},      {Buffer::logits, L * V * 4},
      {Buffer::logits_scratch, k::pick_scratch_bytes(static_cast<int>(V))}, {Buffer::picks, static_cast<size_t>(k::kPickMaxRows) * 4},
      {Buffer::tokens, R * 4},       {Buffer::gelu, k::kGeluTableSize * sizeof(float)},
      {Buffer::rope_slide, 2 * k::span_rope_floats(c.slide.rope_dims) * 4}, {Buffer::rope_full, 2 * k::span_rope_floats(c.full.rope_dims) * 4}};
  if (c.moe) {
    const size_t S = static_cast<size_t>(k::moe_g32_max_segments(row_cap(o))), M = static_cast<size_t>(c.moe_inter / cards), T = static_cast<size_t>(c.topk);
    for (const Buffer x : {Buffer{Buffer::x_moe, R * H * 2}, Buffer{Buffer::x_router, R * H * 2}, Buffer{Buffer::router, R * static_cast<size_t>(c.experts) * 4},
                           Buffer{Buffer::ids, R * T * 4}, Buffer{Buffer::weights, R * T * 4}, Buffer{Buffer::seg_expert, S * 4}, Buffer{Buffer::seg_item, S * k::kMoeG32SegRows * 4},
                           Buffer{Buffer::xs, S * k::kMoeG32SegRows * H * 2}, Buffer{Buffer::eh, S * k::kMoeG32SegRows * M * 2}, Buffer{Buffer::moe, R * T * H * 2}})
      b.push_back(x);
  }
  if (cards > 1)
    for (const Buffer x : {Buffer{Buffer::summed, sums * H * 2}, Buffer{Buffer::split_recv, k::pair_split_recv_elems(static_cast<int>(sums), c.hidden) * 4},
                           Buffer{Buffer::split_seq, k::kPairSplitSeqTabBytes}, Buffer{Buffer::wire_error, 4}, Buffer{Buffer::pick_step, 4},
                           Buffer{Buffer::wire_mail, k::pair_wire_words(c.hidden) * 4}, Buffer{Buffer::pick_mail, k::kPickWireWords * 4},
                           Buffer{Buffer::split_mail, k::kPairSplitFlagBytes}})
      b.push_back(x);
  for (Buffer &x : b) x.bytes = load::dense_align_up(x.bytes);
  return b;
}

struct Model::Layer {
  bool sliding = false;
  k::SpanShape span;
  load::W4Weights qkv, o;
  const bf16 *q_norm = nullptr, *k_norm = nullptr;
  k::SpanKv kv;
  k::SpanRope rope;
  load::W4Weights gu4, dn4;        // the dense MLP: int4 (a dense checkpoint) or bf16 (beside experts)
  k::DenseWeights gate, down;
  k::DenseWeights router;
  const bf16 *expert_scale = nullptr;
  k::NormJoinAttn aj;
  k::NormJoinFfn fj;
};

// One card's side of the model.
struct Model::Card {
  std::vector<Layer> layers;
  std::vector<uint8_t *> experts;  // [layer]
  bf16 *kv = nullptr;
  std::vector<void *> buf = std::vector<void *>(Buffer::count, nullptr);
  const bf16 *embed = nullptr;  // the tied embedding (this card's tokens) as the head's packed tiles
  k::DenseWeights head;
  // two cards
  k::PairWire wire;
  k::PairSplit split;
  k::PickWire pick;
  std::optional<sycl::queue> side;  // the split sums' copies, beside the compute queue
};

template <class T>
T *Model::buf(int card, Buffer::Id id) const {
  return static_cast<T *>(card_[static_cast<size_t>(card)]->buf[id]);
}

Model::Model(Fabric &fab, const std::string &dir, const ModelOptions &o) : fab_(fab), o_(o) {
  const double t0 = now_s();
  const int C = static_cast<int>(fab.size());
  const model::ModelConfig mc = model::ModelConfig::load(dir);
  c_ = Config::parse(mc);
  c_.check_cards(C);
  if (c_.moe && (c_.experts != k::kMoeG32Experts || c_.topk != k::kMoeG32Topk)) throw std::runtime_error("gemma4: 128 experts, top 8");
  if (o_.slots < 1 || o_.prefill_chunk < 1 || o_.context < 1) throw std::invalid_argument("gemma4: slots, prefill chunk, context");
  cap_ = kv_capacity(c_, o_);
  const model::Checkpoint ck = model::Checkpoint::open(dir);
  const auto arch = entry().create(mc);
  if (const auto bad = arch->validate(ck, &notes_); !bad.empty()) throw std::runtime_error("gemma4: " + dir + ": " + bad.front());

  model::DeployParams p;
  p.cards = C;
  store_ = std::make_unique<load::DenseStore>(fab_);
  store_->load(ck, arch->dense_plan(ck, p), o_.threads);
  stats_.dense_s = now_s() - t0;
  for (int c = 0; c < C; ++c) card_.push_back(std::make_unique<Card>());
  if (c_.moe) load_experts(ck);
  for (int c = 0; c < C; ++c) open_card(c);
  if (C > 1) link_cards();

  const int V = static_cast<int>(c_.vocab) / C;
  cands_ = std::make_unique<HeadCands>(fab_, V, kStepRows);
  if (c_.moe) h_ids_ = static_cast<int32_t *>(fab_.alloc_host(static_cast<size_t>(k::moe_g32_max_segments(row_cap(o_))) * (k::kMoeG32SegRows + 1) * sizeof(int32_t)));
  h_logits_ = static_cast<float *>(fab_.alloc_host(static_cast<size_t>(kStepRows) * static_cast<size_t>(c_.vocab) * sizeof(float)));
  h_error_ = static_cast<uint32_t *>(fab_.alloc_host(static_cast<size_t>(C) * sizeof(uint32_t)));
  len_.assign(static_cast<size_t>(o_.slots), 0);
  double v = static_cast<double>(store_->stats().card_alloc.at(0)) + static_cast<double>(experts_bytes(c_, C)) + static_cast<double>(kv_bytes(c_, o_, C)) +
             static_cast<double>(HeadCands::card_bytes(V, kStepRows));
  for (const Buffer &b : runtime_buffers(c_, o_, C)) v += static_cast<double>(b.bytes);
  stats_.vram_gib = v / (1ull << 30);
  stats_.total_s = now_s() - t0;
}

// A card's buffers, tables, KV and layers.
void Model::open_card(int card) {
  const size_t ci = static_cast<size_t>(card);
  const int C = cards();
  Card &m = *card_[ci];
  sycl::queue &q = fab_.compute(ci);
  for (const Buffer &b : runtime_buffers(c_, o_, C)) m.buf[b.id] = b.mailbox() ? fab_.alloc_mailbox(ci, b.bytes) : fab_.alloc(ci, b.bytes);
  m.kv = static_cast<bf16 *>(fab_.alloc(ci, kv_bytes(c_, o_, C)));
  q.memset(m.kv, 0, kv_bytes(c_, o_, C)).wait();  // a masked position is multiplied, never skipped: it must be finite
  const auto table = [&](Buffer::Id id, const AttnShape &a) {
    const size_t n = k::span_rope_floats(a.rope_dims);
    std::vector<float> t(2 * n);
    k::span_rope_tables(a.rope_theta, a.head_dim, a.rope_dims, t.data(), t.data() + n);
    q.memcpy(m.buf[id], t.data(), t.size() * sizeof(float)).wait();
    return k::SpanRope{buf<float>(card, id), buf<float>(card, id) + n};
  };
  const k::SpanRope slide = table(Buffer::rope_slide, c_.slide), full = table(Buffer::rope_full, c_.full);
  const std::vector<float> gelu = k::gelu_tanh_table();
  q.memcpy(m.buf[Buffer::gelu], gelu.data(), gelu.size() * sizeof(float)).wait();

  const auto vec = [&](const std::string &n) { return reinterpret_cast<const bf16 *>(store_->at(card, n).ptr); };
  m.head = store_->at(card, std::string(kPrefix) + "embed_tokens.weight").dense();
  m.embed = static_cast<const bf16 *>(m.head.w);
  bf16 *kv = m.kv;
  m.layers.resize(static_cast<size_t>(c_.layers));
  for (int l = 0; l < c_.layers; ++l) {
    Layer &y = m.layers[static_cast<size_t>(l)];
    const auto L = [l](std::string_view rest) { return layer_name(l, rest); };
    const auto dense = [&](std::string_view rest) { return store_->at(card, L(rest)); };
    y.sliding = c_.sliding[static_cast<size_t>(l)];
    y.span = span_shape(c_, c_.attn(l), C);
    y.qkv = dense("self_attn.q_proj.weight_packed").w4(), y.o = dense("self_attn.o_proj.weight_packed").w4();
    y.q_norm = vec(L("self_attn.q_norm.weight")), y.k_norm = vec(L("self_attn.k_norm.weight"));
    y.rope = y.sliding ? slide : full;
    y.kv.cap = layer_cap(c_, o_, y.sliding);
    y.kv.stride = k::span_kv_elems(y.span.kv_dim(), y.kv.cap);
    y.kv.k = kv, y.kv.v = kv + y.kv.stride * static_cast<size_t>(o_.slots);
    kv += 2 * y.kv.stride * static_cast<size_t>(o_.slots);
    y.aj = {vec(L("post_attention_layernorm.weight")), vec(L("pre_feedforward_layernorm.weight")), nullptr, nullptr};
    y.fj = {nullptr, nullptr, vec(L("post_feedforward_layernorm.weight")), vec(L("layer_scalar")),
            vec(l + 1 < c_.layers ? layer_name(l + 1, "input_layernorm.weight") : std::string(kPrefix) + "norm.weight")};
    if (!c_.moe) {
      y.gu4 = dense("mlp.gate_proj.weight_packed").w4(), y.dn4 = dense("mlp.down_proj.weight_packed").w4();
      continue;
    }
    y.gate = dense("mlp.gate_proj.weight").dense(), y.down = dense("mlp.down_proj.weight").dense();
    y.router = dense("router.proj.weight").dense();
    y.expert_scale = vec(L("router.per_expert_scale"));
    y.aj.pre_moe = vec(L("pre_feedforward_layernorm_2.weight")), y.aj.router = vec(L("router.scale"));
    y.fj.post_1 = vec(L("post_feedforward_layernorm_1.weight")), y.fj.post_2 = vec(L("post_feedforward_layernorm_2.weight"));
  }
}

// Two cards: the exchanges' ends, once both cards' buffers exist.
void Model::link_cards() {
  const int H = c_.hidden, rows = sum_rows(c_, row_cap(o_));
  each([&](int c, sycl::queue &q) {
    Card &m = *card_[static_cast<size_t>(c)];
    k::pair_wire_init(q, H, buf<uint32_t>(c, Buffer::wire_mail));
    q.memset(m.buf[Buffer::pick_mail], 0xFF, k::kPickWireWords * 4);  // kMailEmpty
    q.memset(m.buf[Buffer::split_mail], 0, k::kPairSplitFlagBytes);
    q.memset(m.buf[Buffer::pick_step], 0, 4), q.memset(m.buf[Buffer::wire_error], 0, 4);
    k::pair_split_seq_tab_init(q, buf<uint32_t>(c, Buffer::split_seq));
    m.side.emplace(fab_.card_context(static_cast<size_t>(c)), fab_.device(static_cast<size_t>(c)), Fabric::queue_props(fab_.profiling()));
    const int p = 1 - c;
    uint32_t *error = buf<uint32_t>(c, Buffer::wire_error);
    m.wire = {.inbox = buf<uint32_t>(c, Buffer::wire_mail), .peer_inbox = buf<uint32_t>(p, Buffer::wire_mail), .error = error};
    m.pick = {.inbox = buf<uint32_t>(c, Buffer::pick_mail), .peer_inbox = buf<uint32_t>(p, Buffer::pick_mail), .step = buf<int32_t>(c, Buffer::pick_step), .error = error};
    m.split.recv = buf<float>(c, Buffer::split_recv), m.split.peer_recv = buf<float>(p, Buffer::split_recv);
    m.split.flags = buf<uint32_t>(c, Buffer::split_mail), m.split.peer_flags = buf<uint32_t>(p, Buffer::split_mail);
    m.split.error = error, m.split.seq_tab = buf<uint32_t>(c, Buffer::split_seq);
    m.split.rows_max = rows, m.split.n_max = H, m.split.card = c;
  });
  each([&](int, sycl::queue &q) { q.wait(); });
  each([&](int c, sycl::queue &) {
    const Card &m = *card_[static_cast<size_t>(c)];
    void *written[3] = {m.buf[Buffer::split_recv], m.buf[Buffer::summed], m.buf[Buffer::residual]};  // by the other card's copies
    fab_.ready_for_peer_copies(static_cast<size_t>(c), written);
  });
}

Model::~Model() {
  each([&](int, sycl::queue &q) { q.wait(); });
  for (auto &m : card_)
    if (m->side) m->side->wait();
  cands_.reset();
  for (auto &m : card_) {
    for (void *p : m->buf)
      if (p) fab_.release(p);
    for (uint8_t *p : m->experts) fab_.release(p);
    if (m->kv) fab_.release(m->kv);
  }
  if (h_ids_) fab_.release(h_ids_);
  if (h_logits_) fab_.release(h_logits_);
  if (h_error_) fab_.release(h_error_);
}

// A layer's experts at a time: read ahead of the packing, packed on threads into pinned memory, copied in one piece.
void Model::load_experts(const model::Checkpoint &ck) {
  const double t0 = now_s();
  const int C = cards(), part = c_.moe_inter / C;
  es_ = k::moe_g32_shape(c_.hidden, part);
  const size_t card_bytes = es_.bytes * static_cast<size_t>(c_.experts), layer_bytes = card_bytes * static_cast<size_t>(C);
  static constexpr const char *kParts[3] = {"gate_proj", "up_proj", "down_proj"};
  const auto tensors = [&](int l) {
    std::vector<const model::TensorInfo *> t;
    for (int e = 0; e < c_.experts; ++e)
      for (const char *p : kParts)
        for (const char *what : {".weight_packed", ".weight_scale"}) t.push_back(ck.find(expert_name(l, e, std::string(p) + what)));
    return t;
  };
  model::BufferPool pool;
  model::BulkOptions bo = pool.options();
  bo.threads = std::max(1, std::min(o_.threads, 16));
  model::SeqReader reader(c_.layers, 1, [&](int l) { return model::bulk_read(ck, tensors(l), bo); });
  // two staging halves: one is packed while the other is on its way to the card
  auto *stage = static_cast<uint8_t *>(fab_.alloc_host(2 * layer_bytes));
  const auto wait_all = [&] { each([](int, sycl::queue &q) { q.wait(); }); };
  try {
    std::vector<sycl::event> sent[2];
    for (int l = 0; l < c_.layers; ++l) {
      const model::BulkBuffer data = reader.take(l);
      const auto t = tensors(l);
      uint8_t *dst = stage + static_cast<size_t>(l % 2) * layer_bytes;
      sycl::event::wait(sent[l % 2]);
      sent[l % 2].clear();
      std::atomic<int> next{0};
      std::vector<std::thread> th;
      for (int w = 0; w < std::max(1, std::min(o_.threads, 32)); ++w)
        th.emplace_back([&] {
          std::vector<uint16_t> half[3];
          for (int e; (e = next.fetch_add(1)) < c_.experts;) {
            const uint32_t *codes[3];
            const uint16_t *scales[3];
            for (int i = 0; i < 3; ++i) {
              const model::TensorInfo &tw = *t[static_cast<size_t>(e * 6 + i * 2)], &ts = *t[static_cast<size_t>(e * 6 + i * 2 + 1)];
              codes[i] = data.as<uint32_t>(tw), scales[i] = data.as<uint16_t>(ts);
              if (ts.dtype != model::DType::bf16) continue;
              half[i].resize(static_cast<size_t>(ts.numel()));  // the card reads fp16 scales
              for (size_t j = 0; j < half[i].size(); ++j) half[i][j] = sycl::bit_cast<uint16_t>(sycl::half(k::bf16_value(scales[i][j])));
              scales[i] = half[i].data();
            }
            for (int c = 0; c < C; ++c)
              k::moe_g32_pack(es_, {codes[0], codes[1], codes[2], scales[0], scales[1], scales[2], c_.moe_inter, c * part},
                          dst + static_cast<size_t>(c) * card_bytes + static_cast<size_t>(e) * es_.bytes);
          }
        });
      for (auto &x : th) x.join();
      each([&](int c, sycl::queue &q) {
        std::vector<uint8_t *> &held = card_[static_cast<size_t>(c)]->experts;
        held.push_back(static_cast<uint8_t *>(fab_.alloc(static_cast<size_t>(c), card_bytes)));
        sent[l % 2].push_back(q.memcpy(held.back(), dst + static_cast<size_t>(c) * card_bytes, card_bytes));
      });
    }
    wait_all();
  } catch (...) {
    wait_all();
    fab_.release(stage);
    throw;
  }
  fab_.release(stage);
  stats_.experts_s = now_s() - t0;
}

namespace {
// Value i of token id's row among the head's packed tiles (pack.hpp's dense tiles; `tiles` = tokens / 16).
inline size_t tile_at(size_t tiles, size_t id, size_t i) {
  const size_t kin = i % 16;
  return (i / 128 * tiles + id / 16) * 2048 + i % 128 / 16 * 256 + kin / 2 * 32 + id % 16 * 2 + (kin & 1);
}
float embed_scale(int hidden) { return static_cast<float>(bf16(std::sqrt(static_cast<float>(hidden)))); }
}  // namespace

sycl::event embed_rows(sycl::queue &q, const bf16 *embed, const int32_t *ids, int rows, int hidden, int64_t vocab, bf16 *out, size_t stride) {
  const size_t tiles = static_cast<size_t>(vocab) / 16;
  const float scale = embed_scale(hidden);
  return q.parallel_for<EmbedK>(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(hidden)), [=](sycl::item<2> it) {
    out[it[0] * stride + it[1]] = bf16(static_cast<float>(embed[tile_at(tiles, static_cast<size_t>(ids[it[0]]), it[1])]) * scale);
  });
}

sycl::event embed_part(sycl::queue &q, const bf16 *embed, const int32_t *ids, int rows, int hidden, int64_t first, int64_t n, float *out) {
  const size_t tiles = static_cast<size_t>(n) / 16, H = static_cast<size_t>(hidden);
  const float scale = embed_scale(hidden);
  return q.parallel_for<EmbedPartK>(sycl::range<2>(static_cast<size_t>(rows), H), [=](sycl::item<2> it) {
    const int64_t id = ids[it[0]] - first;
    const bool here = id >= 0 && id < n;
    out[it[0] * H + it[1]] = here ? static_cast<float>(bf16(static_cast<float>(embed[tile_at(tiles, static_cast<size_t>(id), it[1])]) * scale)) : 0.f;
  });
}

Model::View Model::view(int card) const {
  const Card &m = *card_[static_cast<size_t>(card)];
  const Layer &s = m.layers[static_cast<size_t>(c_.last(true))], &f = m.layers[static_cast<size_t>(c_.last(false))];
  return {buf<bf16>(card, Buffer::x_attn), s.kv, f.kv, s.rope, f.rope, buf<float>(card, Buffer::gelu)};
}

const k::PickWire *Model::pick_wire(int card) const { return cards() > 1 ? &card_[static_cast<size_t>(card)]->pick : nullptr; }

void Model::sum(int rows, int cols, float *const *part, bf16 *const *out) {
  if (cards() != 2 || cols > c_.hidden) throw std::logic_error("gemma4: a sum needs two cards and at most hidden columns");
  if (rows < k::kPairSplitMinRows * 2) {  // a step's (at most kPairRows rows), a short prompt call's
    const int parity = parity_;
    parity_ ^= 1;
    each([&](int c, sycl::queue &q) { note(c, "sums", k::pair_reduce(q, rows, cols, part[c], &card_[static_cast<size_t>(c)]->wire, parity, out[c])); });
    return;
  }
  seq_ = k::pair_split_next_seq(seq_);
  sycl::queue *const q[2] = {&fab_.compute(0), &fab_.compute(1)}, *const side[2] = {&*card_[0]->side, &*card_[1]->side};
  const k::PairSplit sp[2] = {card_[0]->split, card_[1]->split};
  note(0, "sums", k::pair_split_rows(q, rows, cols, part, out, sp, seq_, nullptr, side).done[0]);
}

void Model::settle() {
  if (cards() > 1) each([&](int c, sycl::queue &q) { q.memcpy(h_error_ + c, buf<uint32_t>(c, Buffer::wire_error), sizeof(uint32_t)); });
  each([&](int, sycl::queue &q) { q.wait(); });
  for (int c = 0; c < cards() && cards() > 1; ++c)
    if (h_error_[c]) throw std::runtime_error("gemma4: card " + std::to_string(c) + " timed out waiting for the other card's part of a sum");
}

void Model::embed_to(const EmbedOut *at, int rows, size_t stride) {
  const size_t H = static_cast<size_t>(c_.hidden);
  const int64_t V = c_.vocab / cards();
  if (cards() == 1) {
    embed_rows(fab_.compute(0), card_[0]->embed, at[0].ids, rows, c_.hidden, V, at[0].out, stride);
    return;
  }
  each([&](int c, sycl::queue &q) { embed_part(q, card_[static_cast<size_t>(c)]->embed, at[c].ids, rows, c_.hidden, c * V, V, at[c].part); });
  float *const part[2] = {at[0].part, at[1].part};
  bf16 *const summed[2] = {at[0].sum, at[1].sum};
  sum(rows, c_.hidden, part, summed);
  each([&](int c, sycl::queue &q) {
    const bf16 *from = at[c].sum;
    bf16 *to = at[c].out;
    if (from == to) return;
    q.parallel_for<SpreadK>(sycl::range<2>(static_cast<size_t>(rows), H), [=](sycl::item<2> it) { to[it[0] * stride + it[1]] = from[it[0] * H + it[1]]; });
  });
}

void Model::embed(const int32_t *tokens, int rows) {
  for (int r = 0; r < rows; ++r)
    if (tokens[r] < 0 || tokens[r] >= c_.vocab) throw std::invalid_argument("gemma4: token id " + std::to_string(tokens[r]));
  each([&](int c, sycl::queue &q) { q.memcpy(buf<int32_t>(c, Buffer::tokens), tokens, static_cast<size_t>(rows) * sizeof(int32_t)).wait(); });
  EmbedOut at[2];
  each([&](int c, sycl::queue &) {
    bf16 *r = buf<bf16>(c, Buffer::residual);
    at[c] = {buf<int32_t>(c, Buffer::tokens), buf<float>(c, Buffer::o), r, r};
  });
  embed_to(at, rows, static_cast<size_t>(c_.hidden));
}

void Model::trace_row() {
  if (trace_rows_ <= 0) return;
  const size_t n = static_cast<size_t>(trace_rows_) * static_cast<size_t>(c_.hidden), at = traced_.size();
  std::vector<uint16_t> b(n);
  fab_.compute(0).memcpy(b.data(), buf<bf16>(0, Buffer::residual) + static_cast<size_t>(trace_row0_) * static_cast<size_t>(c_.hidden), n * 2).wait();
  traced_.resize(at + n);
  for (size_t i = 0; i < n; ++i) traced_[at + i] = k::bf16_value(b[i]);
}

// The router runs on both cards from the same rows: the same bits, the same experts.
void Model::routed(int l, int rows, bool many) {
  each([&](int c, sycl::queue &q) {
    const Layer &y = card_[static_cast<size_t>(c)]->layers[static_cast<size_t>(l)];
    float *logits = buf<float>(c, Buffer::router), *w = buf<float>(c, Buffer::weights);
    int32_t *ids = buf<int32_t>(c, Buffer::ids);
    if (many) note(c, "router", k::pf_dense(q, rows, y.router, buf<bf16>(c, Buffer::x_router), c_.hidden, {logits, nullptr, 0}));
    else note(c, "router", k::dense_gemm(q, rows, buf<bf16>(c, Buffer::x_router), y.router, logits));
    note(c, "route", k::moe_g32_route(q, rows, logits, y.expert_scale, ids, w));
    if (!many)
      note(c, "experts", k::moe_g32_experts(q, es_, rows, card_[static_cast<size_t>(c)]->experts[static_cast<size_t>(l)], ids, w, buf<bf16>(c, Buffer::x_moe), buf<float>(c, Buffer::gelu),
                                 buf<bf16>(c, Buffer::eh), buf<bf16>(c, Buffer::moe)));
  });
  if (!many) return;
  // Card 0's ids of this layer come behind the last layer's sum, so behind both cards' copies of the last lists out of h_ids_.
  fab_.compute(0).memcpy(h_ids_, buf<int32_t>(0, Buffer::ids), static_cast<size_t>(rows) * k::kMoeG32Topk * sizeof(int32_t)).wait();
  seg_.build(rows, h_ids_);
  std::copy(seg_.expert.begin(), seg_.expert.end(), h_ids_);
  std::copy(seg_.item.begin(), seg_.item.end(), h_ids_ + seg_.n());
  each([&](int c, sycl::queue &q) {
    int32_t *expert = buf<int32_t>(c, Buffer::seg_expert), *item = buf<int32_t>(c, Buffer::seg_item);
    q.memcpy(expert, h_ids_, seg_.expert.size() * sizeof(int32_t));
    q.memcpy(item, h_ids_ + seg_.n(), seg_.item.size() * sizeof(int32_t));
    note(c, "experts", k::moe_g32_segments(q, es_, seg_.n(), expert, item, card_[static_cast<size_t>(c)]->experts[static_cast<size_t>(l)], buf<float>(c, Buffer::weights),
                                       buf<bf16>(c, Buffer::x_moe), buf<float>(c, Buffer::gelu), buf<bf16>(c, Buffer::xs), buf<bf16>(c, Buffer::eh), buf<bf16>(c, Buffer::moe)));
  });
}

// The rows' tokens are embedded (residual); leaves the final norm's rows in x_attn.
void Model::forward(const k::SpanRows &at, int rows, bool many) {
  const int H = c_.hidden, I = c_.inter / cards();
  const bool two = cards() > 1;
  const float eps = static_cast<float>(c_.rms_eps);
  const auto w4 = [&](int c, sycl::queue &q, const char *name, const load::W4Weights &w, const bf16 *a, float *out) {
    note(c, name, many ? k::w4a16_gemm_pf(q, rows, a, w.k, w.w, w.scales, out, w.n, w.n, w.k) : k::w4a16_gemm_rows(q, rows, a, w.w, w.scales, out, w.n, w.k));
  };
  const auto dense = [&](int c, sycl::queue &q, const char *name, const k::DenseWeights &w, const bf16 *a, float *out) {
    note(c, name, many ? k::pf_dense(q, rows, w, a, w.k, {out, nullptr, 0}) : k::dense_gemm(q, rows, a, w, out));
  };
  float *o[2] = {}, *mlp[2] = {};
  bf16 *summed[2] = {};
  each([&](int c, sycl::queue &) { o[c] = buf<float>(c, Buffer::o), mlp[c] = buf<float>(c, Buffer::mlp), summed[c] = buf<bf16>(c, Buffer::summed); });
  const size_t tail = static_cast<size_t>(rows) * static_cast<size_t>(H);  // the experts' rows behind the dense MLP's
  trace_row();
  each([&](int c, sycl::queue &q) {
    k::norm_gain(q, rows, H, eps, buf<bf16>(c, Buffer::residual), reinterpret_cast<const bf16 *>(store_->at(c, layer_name(0, "input_layernorm.weight")).ptr), buf<bf16>(c, Buffer::x_attn));
  });
  for (int l = 0; l < c_.layers; ++l) {
    const auto layer = [&](int c) -> const Layer & { return card_[static_cast<size_t>(c)]->layers[static_cast<size_t>(l)]; };
    each([&](int c, sycl::queue &q) {
      const Layer &y = layer(c);
      const k::SpanReach reach{y.sliding ? c_.window : 0, false};
      float *qkv = buf<float>(c, Buffer::qkv);
      bf16 *qn = buf<bf16>(c, Buffer::q), *att = buf<bf16>(c, Buffer::attn);
      w4(c, q, "qkv gemm", y.qkv, buf<bf16>(c, Buffer::x_attn), qkv);
      note(c, "qkv norms", k::span_qkv(q, y.span, at, qkv, y.qkv.n, !y.sliding, y.q_norm, y.k_norm, y.rope, &y.kv, qn));
      if (many) note(c, "attention", k::span_attend_run(q, y.span, at, reach, qn, y.kv, att));
      else note(c, "attention", k::span_attend(q, y.span, at, reach, qn, y.kv, buf<float>(c, Buffer::attn_scratch), att));
      w4(c, q, "o gemm", y.o, att, o[c]);
    });
    if (two) sum(rows, H, o, summed);
    each([&](int c, sycl::queue &q) {
      const Layer &y = layer(c);
      bf16 *r = buf<bf16>(c, Buffer::residual), *xm = buf<bf16>(c, Buffer::x_mlp), *h = buf<bf16>(c, Buffer::h);
      bf16 *xe = c_.moe ? buf<bf16>(c, Buffer::x_moe) : nullptr, *xr = c_.moe ? buf<bf16>(c, Buffer::x_router) : nullptr;
      float *gu = buf<float>(c, Buffer::gu);
      note(c, "joins", two ? k::norm_join_attn(q, rows, H, eps, summed[c], y.aj, r, xm, xe, xr) : k::norm_join_attn(q, rows, H, eps, o[c], y.aj, r, xm, xe, xr));
      if (c_.moe) dense(c, q, "mlp gemm", y.gate, xm, gu);
      else w4(c, q, "mlp gemm", y.gu4, xm, gu);
      note(c, "geglu", k::geglu(q, rows, I, gu, buf<float>(c, Buffer::gelu), h));
      if (c_.moe) dense(c, q, "mlp gemm", y.down, h, mlp[c]);
      else w4(c, q, "mlp gemm", y.dn4, h, mlp[c]);
    });
    if (c_.moe) routed(l, rows, many);
    if (two) {
      if (c_.moe) each([&](int c, sycl::queue &q) { note(c, "joins", k::topk_sum(q, rows, H, buf<bf16>(c, Buffer::moe), c_.topk, mlp[c] + tail)); });
      sum(sum_rows(c_, rows), H, mlp, summed);
    }
    each([&](int c, sycl::queue &q) {
      const Layer &y = layer(c);
      bf16 *r = buf<bf16>(c, Buffer::residual), *x = buf<bf16>(c, Buffer::x_attn);
      note(c, "joins", two ? k::norm_join_ffn(q, rows, H, eps, summed[c], c_.moe ? summed[c] + tail : nullptr, y.fj, r, x)
                           : k::norm_join_ffn(q, rows, H, eps, mlp[c], c_.moe ? buf<bf16>(c, Buffer::moe) : nullptr, c_.topk, y.fj, r, x));
    });
    trace_row();
  }
  last_rows_ = rows;
}

void Model::head(Buffer::Id x, int rows) {
  const int V = static_cast<int>(c_.vocab) / cards();
  each([&](int c, sycl::queue &q) {
    float *z = buf<float>(c, Buffer::logits);
    note(c, "head", k::dense_gemm(q, rows, buf<bf16>(c, x), card_[static_cast<size_t>(c)]->head, z));
    if (c_.logit_cap > 0) {
      const float cap = static_cast<float>(c_.logit_cap);
      q.parallel_for<SoftcapK>(sycl::range<1>(static_cast<size_t>(rows) * static_cast<size_t>(V)), [=](sycl::id<1> i) { z[i] = cap * sycl::tanh(z[i] / cap); });
    }
    note(c, "pick", k::greedy_pick(q, z, V, rows, V, c * V, buf<void>(c, Buffer::logits_scratch), pick_wire(c), buf<int32_t>(c, Buffer::picks)));
  });
}

void Model::prefill(int slot, const int32_t *tokens, int n, bool with_head) {
  int64_t &len = len_.at(static_cast<size_t>(slot));
  if (n < 1 || n > o_.prefill_chunk || len + n > cap_) throw std::invalid_argument("gemma4 prefill: rows or capacity");
  k::SpanRows at;
  at.rows = n, at.run = true, at.slot[0] = slot, at.pos[0] = static_cast<int32_t>(len);
  embed(tokens, n);
  forward(at, n, true);
  len += n;
  if (with_head) prefill_head(n - 1, 1);
}

void Model::prefill_head(int row0, int rows) {
  if (row0 < 0 || rows < 1 || rows > kStepRows || row0 + rows > last_rows_) throw std::invalid_argument("gemma4 head: rows");
  // the head GEMM reads whole row shapes: the rows go to the front of a buffer that holds one
  const size_t H = static_cast<size_t>(c_.hidden);
  each([&](int c, sycl::queue &q) {
    q.memcpy(buf<bf16>(c, Buffer::x_mlp), buf<bf16>(c, Buffer::x_attn) + static_cast<size_t>(row0) * H, static_cast<size_t>(rows) * H * 2);
  });
  head(Buffer::x_mlp, rows);
}

void Model::step(const std::vector<Row> &rows) {
  const int n = static_cast<int>(rows.size());
  if (n < 1 || n > kStepRows) throw std::invalid_argument("gemma4 step: rows");
  k::SpanRows at;
  at.rows = n;
  int32_t tokens[kStepRows];
  for (int r = 0; r < n; ++r) {
    int64_t &len = len_.at(static_cast<size_t>(rows[static_cast<size_t>(r)].slot));
    if (len >= cap_) throw std::invalid_argument("gemma4 step: the slot is full");
    at.slot[r] = rows[static_cast<size_t>(r)].slot, at.pos[r] = static_cast<int32_t>(len++), tokens[r] = rows[static_cast<size_t>(r)].token;
  }
  embed(tokens, n);
  forward(at, n, false);
  head(Buffer::x_attn, n);
}

void Model::picks(int rows, int32_t *out) {
  fab_.compute(0).memcpy(out, buf<int32_t>(0, Buffer::picks), static_cast<size_t>(rows) * sizeof(int32_t));
  settle();
}

void Model::logits(int row0, int rows, float *out) {
  const size_t V = static_cast<size_t>(c_.vocab), n = V / static_cast<size_t>(cards()), R = static_cast<size_t>(rows), region = static_cast<size_t>(kStepRows) * n;
  if (row0 < 0 || rows < 1 || row0 + rows > kStepRows) throw std::invalid_argument("gemma4 logits: rows");
  each([&](int c, sycl::queue &q) {
    q.memcpy(h_logits_ + static_cast<size_t>(c) * region, buf<float>(c, Buffer::logits) + static_cast<size_t>(row0) * n, R * n * sizeof(float));
  });
  settle();
  for (size_t c = 0; c < card_.size(); ++c)
    for (size_t r = 0; r < R; ++r) k::bf16_round_floats(h_logits_ + c * region + r * n, out + r * V + c * n, n);
}

std::vector<Model::KernelTime> Model::kernel_times() {
  settle();
  std::vector<KernelTime> t;
  for (const auto &[name, e] : events_) {
    auto it = std::ranges::find_if(t, [n = name](const KernelTime &x) { return std::strcmp(x.name, n) == 0; });
    if (it == t.end()) it = t.insert(t.end(), {name});
    it->ms += static_cast<double>(e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()) / 1e6;
    ++it->launches;
  }
  events_.clear();
  return t;
}

int Model::cands(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals, const uint64_t *const *masks) {
  std::vector<const float *> z;
  each([&](int c, sycl::queue &) { z.push_back(buf<float>(c, Buffer::logits)); });
  const int n = cands_->run(z, rows, T, ids, vals, masks, c_.vocab);
  if (cards() > 1) settle();
  return n;
}

}  // namespace xenithium::arch::gemma4

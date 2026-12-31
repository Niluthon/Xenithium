// Xenithium · Gemma 4 on one or two cards: the weights, the KV and the forward pass of a prompt call or a decode step.
//
// Both run the same layer: q | k | v (one GEMM) -> norms, rotary, KV write -> span attention -> o -> the norms and joins of
// kernels/residual/norm_join.hpp -> the dense MLP (kernels/gemm/geglu.hpp) and, on a MoE checkpoint, the routed experts
// (kernels/moe/moe_g32.hpp). A prompt call takes the many-row
// GEMMs and the experts by segments (the routed ids are read back once a layer); a step takes the decode GEMMs and the
// experts per (row, k). A step's rows are any positions of any slots; a slot's rows write their KV before any row reads.
//
// Two cards: each holds half of the kv heads with their q heads and KV, half of the inner columns of the MLP and of every
// expert, and half of the vocabulary (Config::check_cards); norms and router run on both. The cards add their parts of the
// attention's output, and of the dense MLP's and the experts' in one exchange, and then hold the same residual bits. A
// token's embedding row comes from the card that has it.
//
// KV per slot: a full layer holds the context, a sliding layer a ring of ring_tokens(window, the largest call): a row that
// is rolled back (a rejected draft) is overwritten before any row's window reaches what it had overwritten.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "xenithium/arch/common/head_cands.hpp"
#include "xenithium/arch/gemma4/arch.hpp"
#include "xenithium/kernels/attention/gqa_span.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/gemm/geglu.hpp"
#include "xenithium/kernels/head/head.hpp"
#include "xenithium/kernels/moe/moe_g32.hpp"
#include "xenithium/kernels/residual/norm_join.hpp"
#include "xenithium/load/dense_store.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::gemma4 {

using bf16 = sycl::ext::oneapi::bfloat16;

struct ModelOptions {
  int slots = 1;
  int64_t context = 8192;
  int prefill_chunk = kDefaultPrefillChunk;
  int threads = 16;
};
inline constexpr int kStepRows = kernels::kSpanRows;  // rows of a decode step

// One buffer of a card's runtime and its bytes: the load allocates exactly these, the memory plan sums them.
struct Buffer {
  enum Id : uint8_t {
    residual, x_attn, qkv, q, attn, attn_scratch, o, x_mlp, x_moe, x_router, gu, h, mlp, router, ids, weights, seg_expert, seg_item, xs, eh, moe,
    logits, logits_scratch, picks, tokens, gelu, rope_slide, rope_full,
    // two cards: the sums' outputs, the exchanges' buffers and their mailboxes (written by the other card)
    summed, split_recv, split_seq, wire_error, pick_step, wire_mail, pick_mail, split_mail, count
  };
  Id id;
  size_t bytes;
  bool mailbox() const { return id >= wire_mail; }
};
std::vector<Buffer> runtime_buffers(const Config &c, const ModelOptions &o, int cards);
size_t kv_bytes(const Config &c, const ModelOptions &o, int cards);  // one card's: every slot, every layer
size_t experts_bytes(const Config &c, int cards);                    // one card's: every layer's routed experts
int64_t kv_capacity(const Config &c, const ModelOptions &o);   // tokens of a slot

// The token rows of the tied embedding (kept once, as the head's packed tiles), x sqrt(hidden) rounded to bf16; out rows
// `stride` values apart.
sycl::event embed_rows(sycl::queue &q, const bf16 *embed, const int32_t *ids, int rows, int hidden, int64_t vocab, bf16 *out, size_t stride);
// A card that holds the tokens [first, first + n) only: fp32 [rows][hidden], the rows of other tokens 0.
sycl::event embed_part(sycl::queue &q, const bf16 *embed, const int32_t *ids, int rows, int hidden, int64_t first, int64_t n, float *out);

class Model {
 public:
  Model(Fabric &fab, const std::string &dir, const ModelOptions &o);
  Model(const Model &) = delete;
  Model &operator=(const Model &) = delete;
  ~Model();

  const Config &config() const { return c_; }
  const ModelOptions &options() const { return o_; }
  int64_t capacity() const { return cap_; }
  int64_t length(int slot) const { return len_.at(static_cast<size_t>(slot)); }

  void begin(int slot) { len_.at(static_cast<size_t>(slot)) = 0; }
  // n tokens (1 .. prefill_chunk) after what the slot holds; then the head on the last of them (row 0 of logits()).
  void prefill(int slot, const int32_t *tokens, int n, bool head = true);
  // The head on rows [row0, row0 + rows) of the last prefill call.
  void prefill_head(int row0, int rows);
  // A step: row r = tokens[r] at the r-th next position of its slot (a slot's rows are consecutive). keep() then sets how
  // many of a slot's rows stay.
  struct Row {
    int slot = 0;
    int32_t token = 0;
  };
  void step(const std::vector<Row> &rows);
  void keep(int slot, int64_t length) { len_.at(static_cast<size_t>(slot)) = length; }

  void picks(int rows, int32_t *out);                       // argmax (bf16-rounded logits, ties to the lower id)
  void logits(int row0, int rows, float *out);              // [rows][vocab], bf16-rounded
  int cands(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals, const uint64_t *const *masks);

  // Probe: the residual after each layer of the next prompt call's rows [row0, row0 + rows) (layer 0 = the embedding).
  void trace(int row0, int rows) { trace_row0_ = row0, trace_rows_ = rows, traced_.clear(); }
  const std::vector<float> &traced() const { return traced_; }  // [layers + 1][rows][hidden]

  // What a drafter reads of the target: the embedding, the KV of its last sliding and last full layer, the final norm's
  // rows of the last call, the shared tables; per card.
  struct View {
    const bf16 *hidden = nullptr;
    kernels::SpanKv slide_kv, full_kv;
    kernels::SpanRope slide_rope, full_rope;
    const float *gelu = nullptr;
  };
  View view(int card) const;
  int cards() const { return static_cast<int>(card_.size()); }
  // rows (at most kStepRows) token ids, the same on every card -> their scaled embedding rows, `stride` values apart. Two
  // cards: part fp32 and sum bf16, [rows][hidden] each, are scratch.
  struct EmbedOut {
    const int32_t *ids;
    float *part;
    bf16 *sum, *out;
  };
  void embed_to(const EmbedOut *per_card, int rows, size_t stride);
  // Two cards: out = bf16(part of card 0 + part of card 1) on both, fp32 [rows][cols] parts, cols <= hidden.
  void sum(int rows, int cols, float *const *part, bf16 *const *out);
  const kernels::PickWire *pick_wire(int card) const;  // null: one card
  // Waits for every card; throws when an exchange between them timed out.
  void settle();

  // The card time of each kernel since the last call, by name (a fabric with profiling queues; else empty).
  struct KernelTime {
    const char *name;
    double ms = 0;
    int launches = 0;
  };
  std::vector<KernelTime> kernel_times();

  struct LoadStats {
    double total_s = 0, dense_s = 0, experts_s = 0;
    double vram_gib = 0;
  };
  const LoadStats &load_stats() const { return stats_; }
  // What the checkpoint holds that this runtime does not load (the arch's validate warnings), for the caller's log.
  const std::vector<std::string> &load_notes() const { return notes_; }

 private:
  struct Layer;
  struct Card;
  template <class T>
  T *buf(int card, Buffer::Id id) const;
  void open_card(int card);
  void link_cards();
  // f(card, its queue) on every card in turn: the cards' queues run at the same time, the exchanges keep them in step
  template <class F>
  void each(F &&f) {
    for (int c = 0; c < cards(); ++c) f(c, fab_.compute(static_cast<size_t>(c)));
  }
  void load_experts(const model::Checkpoint &ck);
  void forward(const kernels::SpanRows &at, int rows, bool many);
  void routed(int l, int rows, bool many);
  void embed(const int32_t *tokens, int rows);
  void head(Buffer::Id x, int rows);
  void trace_row();
  void note(int card, const char *name, const sycl::event &e) {  // card 0's times
    if (card == 0 && fab_.profiling()) events_.emplace_back(name, e);
  }

  Fabric &fab_;
  Config c_;
  ModelOptions o_;
  int64_t cap_ = 0;
  std::unique_ptr<load::DenseStore> store_;
  std::vector<std::unique_ptr<Card>> card_;
  kernels::MoeG32Shape es_;  // one card's part of an expert
  int parity_ = 0;      // of the next mailbox sum
  uint32_t seq_ = 0;    // of the last split sum
  std::unique_ptr<HeadCands> cands_;
  std::vector<int64_t> len_;
  int32_t *h_ids_ = nullptr;     // pinned: the routed ids of a prompt call, its segment lists
  float *h_logits_ = nullptr;    // pinned [cards][kStepRows][vocab / cards]
  uint32_t *h_error_ = nullptr;  // pinned [cards]
  kernels::MoeG32Segments seg_;
  int last_rows_ = 0;
  int trace_row0_ = 0, trace_rows_ = 0;
  std::vector<float> traced_;
  std::vector<std::pair<const char *, sycl::event>> events_;
  LoadStats stats_;
  std::vector<std::string> notes_;
};

}  // namespace xenithium::arch::gemma4

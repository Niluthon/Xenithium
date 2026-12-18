// Xenithium · Mistral 5 NemoChonk-Nano-95B-A7B-Preview multi-card model (TP=2).
#include "xenithium/arch/nemochonk/model.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "xenithium/kernels/gemm/pf_dense.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"

namespace xenithium::arch::nemochonk {

namespace k = kernels;
using Clock = std::chrono::steady_clock;

namespace {

void pread_exact(int fd, void *dst, size_t n, uint64_t off) {
  auto *p = static_cast<uint8_t *>(dst);
  while (n > 0) {
    const ssize_t got = ::pread(fd, p, n, static_cast<off_t>(off));
    if (got < 0 && errno == EINTR) continue;
    if (got <= 0) throw std::runtime_error("nemochonk: pread failed");
    p += got;
    n -= static_cast<size_t>(got);
    off += static_cast<uint64_t>(got);
  }
}

struct ShardFds {
  std::vector<int> fds;
  explicit ShardFds(const model::Checkpoint &ck) {
    fds.reserve(ck.shards().size());
    for (const auto &s : ck.shards()) {
      const int fd = ::open(s.path.c_str(), O_RDONLY | O_CLOEXEC);
      if (fd < 0) throw std::runtime_error("nemochonk: cannot open " + s.path);
      fds.push_back(fd);
    }
  }
  ~ShardFds() {
    for (int fd : fds)
      if (fd >= 0) ::close(fd);
  }
  ShardFds(const ShardFds &) = delete;
  ShardFds &operator=(const ShardFds &) = delete;

  void read_tensor(const model::Checkpoint &ck, const std::string &name, void *dst, size_t expected_bytes) const {
    const model::TensorInfo *t = ck.find(name);
    if (!t) throw std::runtime_error("nemochonk: missing tensor " + name);
    if (t->bytes != expected_bytes)
      throw std::runtime_error("nemochonk: tensor " + name + " bytes " + std::to_string(t->bytes) +
                               " != expected " + std::to_string(expected_bytes));
    pread_exact(fds[t->shard], dst, expected_bytes, t->offset);
  }

  void read_slice(const model::Checkpoint &ck, const std::string &name, uint64_t byte_off, void *dst, size_t bytes) const {
    const model::TensorInfo *t = ck.find(name);
    if (!t) throw std::runtime_error("nemochonk: missing tensor " + name);
    if (byte_off + bytes > t->bytes)
      throw std::runtime_error("nemochonk: slice out of range for " + name);
    pread_exact(fds[t->shard], dst, bytes, t->offset + byte_off);
  }
};

}  // namespace

struct Model::LayerWeights {
  // Common mixer wide-residual & norm
  bf16 *attn_norm = nullptr;
  float *attn_read = nullptr;
  float *attn_write = nullptr;
  float *attn_ret = nullptr;

  // GDP linear attention weights (TP2 split by heads)
  k::DenseWeights gdp_wqkv{};
  k::DenseWeights gdp_wo_gate{};
  k::DenseWeights gdp_w_decay_beta{};
  k::DenseWeights gdp_wo{};
  bf16 *gdp_conv_w = nullptr;   // [total_ch_local, 4]
  float *gdp_a_log = nullptr;   // [local_heads]
  float *gdp_dt_bias = nullptr; // [local_heads]
  bf16 *gdp_o_norm = nullptr;   // [local_heads * v_dim]

  // DSA sparse MQA weights
  k::DenseWeights dsa_wq{};
  k::DenseWeights dsa_wk{};
  k::DenseWeights dsa_wv{};
  k::DenseWeights dsa_wo{};
  bf16 *idx_q_norm_w = nullptr;
  bf16 *idx_q_norm_b = nullptr;
  k::DenseWeights idx_wq_b{};
  k::DenseWeights idx_wk{};
  bf16 *idx_k_norm_w = nullptr;
  bf16 *idx_k_norm_b = nullptr;
  k::DenseWeights idx_weights_proj{};  // [16, hidden] (rows 0..3 active, 4..15 zero)

  // FFN / MoE wide-residual & norm
  bf16 *ffn_norm = nullptr;
  float *ffn_read = nullptr;
  float *ffn_write = nullptr;
  float *ffn_ret = nullptr;

  // Dense FFN weights (TP2 split)
  k::DenseWeights dense_w1{};
  k::DenseWeights dense_w2{};

  // Latent Shortcut MoE weights
  float *shortcut_read = nullptr;
  bf16 *shortcut_norm = nullptr;
  k::DenseWeights shared_w1{};
  k::DenseWeights shared_w2{};
  k::DenseWeights router_gate{};
  float *router_bias = nullptr;
  k::DenseWeights routed_down{};
  bf16 *routed_norm = nullptr;
  k::DenseWeights routed_up{};
  uint8_t *exp_w1_data = nullptr;   // [E, inter_local, latent/2]
  uint8_t *exp_w1_scale = nullptr;  // [E, inter_local, latent/32]
  uint8_t *exp_w2_data = nullptr;   // [E, latent, inter_local/2]
  uint8_t *exp_w2_scale = nullptr;  // [E, latent, inter_local/32]
};

struct Model::CardMem {
  std::vector<void *> dev_allocs;
  std::vector<void *> mail_allocs;
  size_t total_vram_bytes = 0;

  // Final readout & LM head
  float *readout_logit = nullptr;
  bf16 *final_norm = nullptr;
  k::DenseWeights lm_head{};
  int vocab_local = 0;
  int vocab_base = 0;

  std::vector<LayerWeights> blocks;

  // Per-slot states:
  // GDP: [n_linear] pointers to [slots, 3, total_ch_local] bf16 conv_state and [slots, local_heads, 64, 128] fp32 ssm_state
  std::vector<bf16 *> gdp_conv_state;
  std::vector<float *> gdp_ssm_state;
  // DSA: [n_attn] pointers to [slots, cap, 256] bf16 K & V, and [slots, cap, 128] bf16 indexer K
  std::vector<bf16 *> dsa_k_cache;
  std::vector<bf16 *> dsa_v_cache;
  std::vector<bf16 *> dsa_idx_k_cache;

  // Scratch buffers (sized for max_rows = max(chunk_, 64))
  int32_t *d_tokens = nullptr;
  int32_t *d_slots = nullptr;
  int64_t *d_positions = nullptr;
  bf16 *R = nullptr;               // [max_rows, 3, hidden]
  bf16 *x_attn = nullptr;          // [max_rows, hidden]
  bf16 *x_shortcut = nullptr;      // [max_rows, hidden]
  bf16 *x_ffn = nullptr;           // [max_rows, hidden]
  bf16 *y_attn = nullptr;          // [max_rows, hidden]
  bf16 *y_sh = nullptr;            // [max_rows, hidden]
  bf16 *y_routed = nullptr;        // [max_rows, hidden]
  float *part_hidden = nullptr;    // [max_rows, hidden]
  float *part_latent = nullptr;    // [max_rows, latent]
  bf16 *z_in = nullptr;            // [max_rows, latent]
  bf16 *z_out = nullptr;           // [max_rows, latent]
  bf16 *z_norm = nullptr;          // [max_rows, latent]
  float *qkv_f32 = nullptr;        // [max_rows, 8448] (covers both GDP qkv 8448 and DSA q 2048, dense_w1 6144)
  bf16 *qkv_bf16 = nullptr;        // [max_rows, 8448] (covers GDP conv+silu, dense_w1 act 6144, shared_w1 act 2048)
  float *gate_f32 = nullptr;       // [max_rows, 768] (also DSA k/v 256, indexer wq_b 512)
  float *decay_beta_f32 = nullptr; // [max_rows, 48] (also DSA v 256, idx wk 128)
  float *dsa_v_f32 = nullptr;      // [max_rows, 256]
  bf16 *gdp_o = nullptr;           // [max_rows, 2048] (covers GDP 768 and DSA 2048)
  bf16 *gdp_o_normed = nullptr;    // [max_rows, 768]
  bf16 *idx_q_in = nullptr;        // [max_rows, hidden]
  float *idx_q_f32 = nullptr;      // [max_rows, 512]
  float *idx_k_f32 = nullptr;      // [max_rows, 128]
  bf16 *idx_k_bf16 = nullptr;      // [max_rows, 128]
  float *idx_w_f32 = nullptr;      // [max_rows, 16]
  float *idx_scores = nullptr;     // [max_rows, cap] (allocated lazily if seq_len > topk)
  int32_t *idx_topk = nullptr;     // [max_rows, topk]
  float *router_logits = nullptr;  // [max_rows, 512]
  int32_t *topk_ids = nullptr;     // [max_rows, topk]
  float *topk_weights = nullptr;   // [max_rows, topk]
  bf16 *moe_h = nullptr;           // [max_rows, topk, inter_local]

  // Head & greedy pick
  float *logits_f32 = nullptr;     // [max_decode_rows, vocab_local]
  void *pick_scratch = nullptr;
  int32_t *d_picks = nullptr;
  uint32_t *pick_inbox = nullptr;
  int32_t *pick_step = nullptr;
  uint32_t *pick_err = nullptr;
  k::PickWire pick_wire{};

  // Two-card all-reduce wires
  uint32_t *wire_inbox = nullptr;
  uint32_t *wire_err = nullptr;
  k::PairWire wire{};
  uint32_t *rows_wire_inbox = nullptr;
  uint32_t *rows_wire_err = nullptr;
  k::PairRowsWire rows_wire{};

  void *alloc(Fabric &fab, int c, size_t bytes) {
    bytes = std::max<size_t>(bytes, 64);
    void *p = fab.alloc(static_cast<size_t>(c), bytes);
    dev_allocs.push_back(p);
    total_vram_bytes += bytes;
    return p;
  }

  void *alloc_mail(Fabric &fab, int c, size_t bytes) {
    bytes = std::max<size_t>(bytes, 64);
    void *p = fab.alloc_mailbox(static_cast<size_t>(c), bytes);
    mail_allocs.push_back(p);
    return p;
  }

  void release_all(Fabric &fab) {
    for (void *p : dev_allocs) fab.release(p);
    for (void *p : mail_allocs) fab.release(p);
    dev_allocs.clear();
    mail_allocs.clear();
  }
};

Model::Model(const l0::Loader &, Fabric &fab, const std::string &model_dir, const ModelOptions &opt)
    : fab_(fab),
      cfg_(Config::parse(model::ModelConfig::load(model_dir))),
      nc_(static_cast<int>(fab.size())),
      slots_(std::max(1, opt.slots)),
      cap_(std::max<int64_t>(256, opt.context)),
      chunk_(std::clamp(opt.prefill_chunk, 16, 512)),
      threads_(std::max(1, opt.threads)),
      pos_(static_cast<size_t>(slots_), 0) {
  if (nc_ != 2) throw std::runtime_error("nemochonk: currently requires TP=2 (2 GPUs)");
  for (int c = 0; c < nc_; ++c) card_[c] = std::make_unique<CardMem>();

  const auto t0 = Clock::now();
  load_weights(model_dir);
  alloc_state_and_scratch();
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
  stats_.total_s = std::chrono::duration<double>(Clock::now() - t0).count();
  stats_.vram_per_card_gib = static_cast<double>(card_[0]->total_vram_bytes) / 1073741824.0;
}

Model::~Model() {
  for (int c = 0; c < nc_; ++c) {
    if (card_[c]) {
      fab_.compute(static_cast<size_t>(c)).wait();
      card_[c]->release_all(fab_);
    }
  }
  if (embed_host_) fab_.release(embed_host_);
}

void Model::load_weights(const std::string &model_dir) {
  const auto t_dense0 = Clock::now();
  const model::Checkpoint ck = model::Checkpoint::open(model_dir, false);
  ShardFds fds(ck);

  const int H = cfg_.hidden;
  const int local_gdp_heads = cfg_.gdp_qk_heads / nc_;
  const int q_ch_l = local_gdp_heads * cfg_.gdp_qk_dim;
  const int k_ch_l = local_gdp_heads * cfg_.gdp_householder * cfg_.gdp_qk_dim;
  const int v_ch_l = local_gdp_heads * cfg_.gdp_householder * cfg_.gdp_v_dim;
  const int qkv_ch_l = q_ch_l + k_ch_l + v_ch_l;
  const int o_ch_l = local_gdp_heads * cfg_.gdp_v_dim;
  const int local_q_heads = cfg_.q_heads / nc_;
  const int local_q_dim = local_q_heads * cfg_.head_dim;
  const int dense_inter_l = cfg_.dense_inter / nc_;
  const int shared_inter_l = cfg_.shared_inter / nc_;
  const int moe_inter_l = cfg_.moe_inter / nc_;
  const int latent = cfg_.latent_dim;

  // Helper to upload raw bytes to card c (wait before caller destroys host staging vector)
  auto upload = [&](int c, const void *src, size_t bytes) -> void * {
    void *dst = card_[c]->alloc(fab_, c, bytes);
    fab_.compute(static_cast<size_t>(c)).memcpy(dst, src, bytes).wait();
    return dst;
  };
  auto upload_bf16_as_f32 = [&](int c, const std::vector<uint16_t> &raw) -> float * {
    std::vector<float> f(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) f[i] = k::bf16_value(raw[i]);
    return static_cast<float *>(upload(c, f.data(), f.size() * sizeof(float)));
  };
  auto pack_and_upload_bf16 = [&](int c, const uint16_t *raw, int n, int k_dim) -> k::DenseWeights {
    const size_t elems = k::dense_packed_elems(n, k_dim);
    std::vector<uint16_t> packed(elems);
    // Multi-threaded packing for large matrices
    if (static_cast<size_t>(n) * k_dim >= 4ull * 1024 * 1024 && n >= 64) {
      const int nt = std::min(threads_, n / 16);
      std::vector<std::thread> pool;
      for (int t = 0; t < nt; ++t) {
        const int r0 = (t * (n / 16) / nt) * 16;
        const int r1 = ((t + 1) * (n / 16) / nt) * 16;
        if (r0 < r1) {
          pool.emplace_back([&, r0, r1] { k::pack_dense_bf16_rows(raw, n, k_dim, r0, r1, packed.data()); });
        }
      }
      for (auto &th : pool) th.join();
    } else {
      k::pack_dense_bf16(raw, n, k_dim, packed.data());
    }
    void *dev = upload(c, packed.data(), elems * sizeof(uint16_t));
    k::DenseWeights dw;
    dw.w = dev;
    dw.kind = k::DenseKind::bf16;
    dw.n = n;
    dw.k = k_dim;
    return dw;
  };

  auto load_row_split_bf16 = [&](const std::string &name, int n_total, int k_dim, k::DenseWeights out_w[kMaxCards]) {
    const int n_l = n_total / nc_;
    std::vector<uint16_t> raw(static_cast<size_t>(n_l) * k_dim);
    for (int c = 0; c < nc_; ++c) {
      const uint64_t off = static_cast<uint64_t>(c) * n_l * k_dim * 2;
      fds.read_slice(ck, name, off, raw.data(), raw.size() * 2);
      out_w[c] = pack_and_upload_bf16(c, raw.data(), n_l, k_dim);
    }
  };
  auto load_col_split_bf16 = [&](const std::string &name, int n_total, int k_total, k::DenseWeights out_w[kMaxCards]) {
    const int k_l = k_total / nc_;
    std::vector<uint16_t> full(static_cast<size_t>(n_total) * k_total);
    fds.read_tensor(ck, name, full.data(), full.size() * 2);
    std::vector<uint16_t> slice(static_cast<size_t>(n_total) * k_l);
    for (int c = 0; c < nc_; ++c) {
      for (int r = 0; r < n_total; ++r) {
        std::memcpy(slice.data() + static_cast<size_t>(r) * k_l,
                    full.data() + static_cast<size_t>(r) * k_total + static_cast<size_t>(c) * k_l,
                    static_cast<size_t>(k_l) * 2);
      }
      out_w[c] = pack_and_upload_bf16(c, slice.data(), n_total, k_l);
    }
  };
  auto load_replicated_bf16 = [&](const std::string &name, int n_total, int k_dim, k::DenseWeights out_w[kMaxCards]) {
    std::vector<uint16_t> raw(static_cast<size_t>(n_total) * k_dim);
    fds.read_tensor(ck, name, raw.data(), raw.size() * 2);
    const size_t elems = k::dense_packed_elems(n_total, k_dim);
    std::vector<uint16_t> packed(elems);
    k::pack_dense_bf16(raw.data(), n_total, k_dim, packed.data());
    for (int c = 0; c < nc_; ++c) {
      void *dev = upload(c, packed.data(), elems * sizeof(uint16_t));
      out_w[c] = {dev, nullptr, k::DenseKind::bf16, n_total, k_dim, k::DenseL2::keep};
    }
  };

  // 1. Embeddings (host pinned)
  const size_t emb_bytes = static_cast<size_t>(cfg_.vocab) * H * sizeof(bf16);
  embed_host_ = static_cast<bf16 *>(fab_.alloc_host(emb_bytes));
  fds.read_tensor(ck, "tok_embeddings.weight", embed_host_, emb_bytes);

  // 2. Final readout & norm & LM head
  {
    std::vector<uint16_t> rl(static_cast<size_t>(cfg_.num_residuals));
    fds.read_tensor(ck, "wide_residual_readout.read_logit", rl.data(), rl.size() * 2);
    std::vector<uint16_t> fn(static_cast<size_t>(H));
    fds.read_tensor(ck, "norm.weight", fn.data(), fn.size() * 2);
    for (int c = 0; c < nc_; ++c) {
      card_[c]->readout_logit = upload_bf16_as_f32(c, rl);
      card_[c]->final_norm = static_cast<bf16 *>(upload(c, fn.data(), fn.size() * 2));
      card_[c]->vocab_local = static_cast<int>(cfg_.vocab / nc_);
      card_[c]->vocab_base = c * card_[c]->vocab_local;
    }
    k::DenseWeights lmw[kMaxCards];
    load_row_split_bf16("output.weight", static_cast<int>(cfg_.vocab), H, lmw);
    for (int c = 0; c < nc_; ++c) card_[c]->lm_head = lmw[c];
  }

  // 3. Per-block dense weights
  for (int c = 0; c < nc_; ++c) card_[c]->blocks.resize(cfg_.blocks.size());

  for (size_t bi = 0; bi < cfg_.blocks.size(); ++bi) {
    const BlockSpec &bs = cfg_.blocks[bi];
    const std::string mp = "layers." + std::to_string(bs.mixer_sublayer) + ".";

    // Mixer wide residual & norm
    {
      std::vector<uint16_t> an(static_cast<size_t>(H)), rl(3), wl(3), retl(3);
      fds.read_tensor(ck, mp + "attention_norm.weight", an.data(), an.size() * 2);
      fds.read_tensor(ck, mp + "attention_connection.reader.read_logit", rl.data(), 6);
      fds.read_tensor(ck, mp + "attention_connection.writer.write_logit", wl.data(), 6);
      fds.read_tensor(ck, mp + "attention_connection.writer.discount.retention_logit", retl.data(), 6);
      for (int c = 0; c < nc_; ++c) {
        auto &lw = card_[c]->blocks[bi];
        lw.attn_norm = static_cast<bf16 *>(upload(c, an.data(), an.size() * 2));
        lw.attn_read = upload_bf16_as_f32(c, rl);
        lw.attn_write = upload_bf16_as_f32(c, wl);
        lw.attn_ret = upload_bf16_as_f32(c, retl);
      }
    }

    if (bs.is_linear) {
      // GDP: stack [wq | wk | wv] per card
      std::vector<uint16_t> qkv_buf(static_cast<size_t>(qkv_ch_l) * H);
      std::vector<uint16_t> conv_buf(static_cast<size_t>(qkv_ch_l) * 4);
      std::vector<uint16_t> db_buf(static_cast<size_t>(local_gdp_heads * (1 + cfg_.gdp_householder)) * H);
      std::vector<uint16_t> a_log_raw(static_cast<size_t>(local_gdp_heads));
      std::vector<uint16_t> dt_raw(static_cast<size_t>(local_gdp_heads));
      std::vector<uint16_t> onorm_raw(static_cast<size_t>(o_ch_l));
      for (int c = 0; c < nc_; ++c) {
        fds.read_slice(ck, mp + "attention.wq.weight", static_cast<uint64_t>(c) * q_ch_l * H * 2,
                       qkv_buf.data(), static_cast<size_t>(q_ch_l) * H * 2);
        fds.read_slice(ck, mp + "attention.wk.weight", static_cast<uint64_t>(c) * k_ch_l * H * 2,
                       qkv_buf.data() + static_cast<size_t>(q_ch_l) * H, static_cast<size_t>(k_ch_l) * H * 2);
        fds.read_slice(ck, mp + "attention.wv.weight", static_cast<uint64_t>(c) * v_ch_l * H * 2,
                       qkv_buf.data() + static_cast<size_t>(q_ch_l + k_ch_l) * H, static_cast<size_t>(v_ch_l) * H * 2);
        card_[c]->blocks[bi].gdp_wqkv = pack_and_upload_bf16(c, qkv_buf.data(), qkv_ch_l, H);

        fds.read_slice(ck, mp + "attention.q_conv1d.weight", static_cast<uint64_t>(c) * q_ch_l * 4 * 2,
                       conv_buf.data(), static_cast<size_t>(q_ch_l) * 4 * 2);
        fds.read_slice(ck, mp + "attention.k_conv1d.weight", static_cast<uint64_t>(c) * k_ch_l * 4 * 2,
                       conv_buf.data() + static_cast<size_t>(q_ch_l) * 4, static_cast<size_t>(k_ch_l) * 4 * 2);
        fds.read_slice(ck, mp + "attention.v_conv1d.weight", static_cast<uint64_t>(c) * v_ch_l * 4 * 2,
                       conv_buf.data() + static_cast<size_t>(q_ch_l + k_ch_l) * 4, static_cast<size_t>(v_ch_l) * 4 * 2);
        card_[c]->blocks[bi].gdp_conv_w = static_cast<bf16 *>(upload(c, conv_buf.data(), conv_buf.size() * 2));

        const int beta_ch_l = local_gdp_heads * cfg_.gdp_householder;
        fds.read_slice(ck, mp + "attention.w_decay.weight", static_cast<uint64_t>(c) * local_gdp_heads * H * 2,
                       db_buf.data(), static_cast<size_t>(local_gdp_heads) * H * 2);
        fds.read_slice(ck, mp + "attention.w_beta.weight", static_cast<uint64_t>(c) * beta_ch_l * H * 2,
                       db_buf.data() + static_cast<size_t>(local_gdp_heads) * H, static_cast<size_t>(beta_ch_l) * H * 2);
        card_[c]->blocks[bi].gdp_w_decay_beta = pack_and_upload_bf16(c, db_buf.data(), local_gdp_heads + beta_ch_l, H);

        fds.read_slice(ck, mp + "attention.decay.A_log", static_cast<uint64_t>(c) * local_gdp_heads * 2,
                       a_log_raw.data(), a_log_raw.size() * 2);
        fds.read_slice(ck, mp + "attention.decay.dt_bias", static_cast<uint64_t>(c) * local_gdp_heads * 2,
                       dt_raw.data(), dt_raw.size() * 2);
        fds.read_slice(ck, mp + "attention.o_norm.weight", static_cast<uint64_t>(c) * o_ch_l * 2,
                       onorm_raw.data(), onorm_raw.size() * 2);
        card_[c]->blocks[bi].gdp_a_log = upload_bf16_as_f32(c, a_log_raw);
        card_[c]->blocks[bi].gdp_dt_bias = upload_bf16_as_f32(c, dt_raw);
        card_[c]->blocks[bi].gdp_o_norm = static_cast<bf16 *>(upload(c, onorm_raw.data(), onorm_raw.size() * 2));
      }
      k::DenseWeights og[kMaxCards], wo[kMaxCards];
      load_row_split_bf16(mp + "attention.wo_gate.weight", cfg_.gdp_v_heads * cfg_.gdp_v_dim, H, og);
      load_col_split_bf16(mp + "attention.wo.weight", H, cfg_.gdp_v_heads * cfg_.gdp_v_dim, wo);
      for (int c = 0; c < nc_; ++c) {
        card_[c]->blocks[bi].gdp_wo_gate = og[c];
        card_[c]->blocks[bi].gdp_wo = wo[c];
      }
    } else {
      // DSA Sparse MQA
      k::DenseWeights wq[kMaxCards], wk[kMaxCards], wv[kMaxCards], wo[kMaxCards];
      load_row_split_bf16(mp + "attention.wq.weight", cfg_.q_heads * cfg_.head_dim, H, wq);
      load_replicated_bf16(mp + "attention.wk.weight", cfg_.kv_heads * cfg_.head_dim, H, wk);
      load_replicated_bf16(mp + "attention.wv.weight", cfg_.kv_heads * cfg_.head_dim, H, wv);
      load_col_split_bf16(mp + "attention.wo.weight", H, cfg_.q_heads * cfg_.head_dim, wo);
      for (int c = 0; c < nc_; ++c) {
        auto &lw = card_[c]->blocks[bi];
        lw.dsa_wq = wq[c];
        lw.dsa_wk = wk[c];
        lw.dsa_wv = wv[c];
        lw.dsa_wo = wo[c];
      }
      if (bs.has_indexer) {
        std::vector<uint16_t> qnw(static_cast<size_t>(H)), qnb(static_cast<size_t>(H));
        std::vector<uint16_t> knw(static_cast<size_t>(cfg_.dsa_idx_dim)), knb(static_cast<size_t>(cfg_.dsa_idx_dim));
        fds.read_tensor(ck, mp + "attention.indexer.q_input_norm.weight", qnw.data(), qnw.size() * 2);
        fds.read_tensor(ck, mp + "attention.indexer.q_input_norm.bias", qnb.data(), qnb.size() * 2);
        fds.read_tensor(ck, mp + "attention.indexer.k_norm.weight", knw.data(), knw.size() * 2);
        fds.read_tensor(ck, mp + "attention.indexer.k_norm.bias", knb.data(), knb.size() * 2);
        k::DenseWeights wqb[kMaxCards], iwk[kMaxCards];
        load_replicated_bf16(mp + "attention.indexer.wq_b.weight", cfg_.dsa_idx_heads * cfg_.dsa_idx_dim, H, wqb);
        load_replicated_bf16(mp + "attention.indexer.wk.weight", cfg_.dsa_idx_dim, H, iwk);
        // weights_proj: [4, H] zero-padded to [16, H]
        std::vector<uint16_t> wp(static_cast<size_t>(16) * H, 0);
        fds.read_tensor(ck, mp + "attention.indexer.weights_proj.weight", wp.data(), static_cast<size_t>(cfg_.dsa_idx_heads) * H * 2);
        std::vector<uint16_t> wp_packed(k::dense_packed_elems(16, H));
        k::pack_dense_bf16(wp.data(), 16, H, wp_packed.data());
        for (int c = 0; c < nc_; ++c) {
          auto &lw = card_[c]->blocks[bi];
          lw.idx_q_norm_w = static_cast<bf16 *>(upload(c, qnw.data(), qnw.size() * 2));
          lw.idx_q_norm_b = static_cast<bf16 *>(upload(c, qnb.data(), qnb.size() * 2));
          lw.idx_k_norm_w = static_cast<bf16 *>(upload(c, knw.data(), knw.size() * 2));
          lw.idx_k_norm_b = static_cast<bf16 *>(upload(c, knb.data(), knb.size() * 2));
          lw.idx_wq_b = wqb[c];
          lw.idx_wk = iwk[c];
          void *dev_wp = upload(c, wp_packed.data(), wp_packed.size() * 2);
          lw.idx_weights_proj = {dev_wp, nullptr, k::DenseKind::bf16, 16, H, k::DenseL2::keep};
        }
      }
    }

    if (bs.has_ffn) {
      const std::string fp = "layers." + std::to_string(bs.ffn_sublayer) + ".";
      std::vector<uint16_t> fn(static_cast<size_t>(H)), rl(3), wl(3), retl(3);
      fds.read_tensor(ck, fp + "ffn_norm.weight", fn.data(), fn.size() * 2);
      fds.read_tensor(ck, fp + "ffn_connection.reader.read_logit", rl.data(), 6);
      fds.read_tensor(ck, fp + "ffn_connection.writer.write_logit", wl.data(), 6);
      fds.read_tensor(ck, fp + "ffn_connection.writer.discount.retention_logit", retl.data(), 6);
      for (int c = 0; c < nc_; ++c) {
        auto &lw = card_[c]->blocks[bi];
        lw.ffn_norm = static_cast<bf16 *>(upload(c, fn.data(), fn.size() * 2));
        lw.ffn_read = upload_bf16_as_f32(c, rl);
        lw.ffn_write = upload_bf16_as_f32(c, wl);
        lw.ffn_ret = upload_bf16_as_f32(c, retl);
      }

      if (!bs.is_moe) {
        k::DenseWeights w1[kMaxCards], w2[kMaxCards];
        load_row_split_bf16(fp + "ffn.ffn.w1.weight", cfg_.dense_inter, H, w1);
        load_col_split_bf16(fp + "ffn.ffn.w2.weight", H, cfg_.dense_inter, w2);
        for (int c = 0; c < nc_; ++c) {
          card_[c]->blocks[bi].dense_w1 = w1[c];
          card_[c]->blocks[bi].dense_w2 = w2[c];
        }
      } else {
        std::vector<uint16_t> srl(3), sn(static_cast<size_t>(H)), rn(static_cast<size_t>(latent));
        std::vector<float> rb(static_cast<size_t>(cfg_.num_experts));
        fds.read_tensor(ck, fp + "shortcut_moe_reader.read_logit", srl.data(), 6);
        fds.read_tensor(ck, fp + "shortcut_moe_pre_norm.weight", sn.data(), sn.size() * 2);
        fds.read_tensor(ck, fp + "routed_expert_norm.weight", rn.data(), rn.size() * 2);
        fds.read_tensor(ck, fp + "router_biases", rb.data(), rb.size() * sizeof(float));
        k::DenseWeights sw1[kMaxCards], sw2[kMaxCards], gw[kMaxCards], rdn[kMaxCards], rup[kMaxCards];
        load_row_split_bf16(fp + "shared_experts.w1.weight", cfg_.shared_inter, H, sw1);
        load_col_split_bf16(fp + "shared_experts.w2.weight", H, cfg_.shared_inter, sw2);
        load_replicated_bf16(fp + "gate.weight", cfg_.num_experts, H, gw);
        load_replicated_bf16(fp + "routed_expert_down_proj.weight", latent, H, rdn);
        load_replicated_bf16(fp + "routed_expert_up_proj.weight", H, latent, rup);
        for (int c = 0; c < nc_; ++c) {
          auto &lw = card_[c]->blocks[bi];
          lw.shortcut_read = upload_bf16_as_f32(c, srl);
          lw.shortcut_norm = static_cast<bf16 *>(upload(c, sn.data(), sn.size() * 2));
          lw.routed_norm = static_cast<bf16 *>(upload(c, rn.data(), rn.size() * 2));
          lw.router_bias = static_cast<float *>(upload(c, rb.data(), rb.size() * sizeof(float)));
          lw.shared_w1 = sw1[c];
          lw.shared_w2 = sw2[c];
          lw.router_gate = gw[c];
          lw.routed_down = rdn[c];
          lw.routed_up = rup[c];
        }
      }
    }
  }
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
  stats_.dense_s = std::chrono::duration<double>(Clock::now() - t_dense0).count();
  std::fprintf(stderr, "nemochonk: dense weights loaded in %.1fs\n", stats_.dense_s);

  // 4. Routed MXFP4 experts: 28 MoE layers x 512 experts, TP=2 split along intermediate dim (4096 -> 2048/card).
  const auto t_exp0 = Clock::now();
  const int E = cfg_.num_experts;
  const size_t w1d_exp = static_cast<size_t>(moe_inter_l) * (latent / 2);
  const size_t w1s_exp = static_cast<size_t>(moe_inter_l) * (latent / 32);
  const size_t w2d_exp = static_cast<size_t>(latent) * (moe_inter_l / 2);
  const size_t w2s_exp = static_cast<size_t>(latent) * (moe_inter_l / 32);

  std::vector<uint8_t> stage_w1d[kMaxCards], stage_w1s[kMaxCards], stage_w2d[kMaxCards], stage_w2s[kMaxCards];
  for (int c = 0; c < nc_; ++c) {
    stage_w1d[c].resize(static_cast<size_t>(E) * w1d_exp);
    stage_w1s[c].resize(static_cast<size_t>(E) * w1s_exp);
    stage_w2d[c].resize(static_cast<size_t>(E) * w2d_exp);
    stage_w2s[c].resize(static_cast<size_t>(E) * w2s_exp);
  }

  int moe_done = 0;
  for (size_t bi = 0; bi < cfg_.blocks.size(); ++bi) {
    const BlockSpec &bs = cfg_.blocks[bi];
    if (!bs.has_ffn || !bs.is_moe) continue;
    const std::string fp = "layers." + std::to_string(bs.ffn_sublayer) + ".";

    // Allocate device memory for this layer's 512 experts on each card
    for (int c = 0; c < nc_; ++c) {
      auto &lw = card_[c]->blocks[bi];
      lw.exp_w1_data = static_cast<uint8_t *>(card_[c]->alloc(fab_, c, stage_w1d[c].size()));
      lw.exp_w1_scale = static_cast<uint8_t *>(card_[c]->alloc(fab_, c, stage_w1s[c].size()));
      lw.exp_w2_data = static_cast<uint8_t *>(card_[c]->alloc(fab_, c, stage_w2d[c].size()));
      lw.exp_w2_scale = static_cast<uint8_t *>(card_[c]->alloc(fab_, c, stage_w2s[c].size()));
    }

    // Parallel read all 512 experts of this layer into host staging
    std::atomic<int> next_e{0};
    std::vector<std::thread> workers;
    const int nt = std::min(threads_, 16);
    for (int t = 0; t < nt; ++t) {
      workers.emplace_back([&] {
        std::vector<uint8_t> tmp_w2d(static_cast<size_t>(latent) * (cfg_.moe_inter / 2));
        std::vector<uint8_t> tmp_w2s(static_cast<size_t>(latent) * (cfg_.moe_inter / 32));
        for (;;) {
          const int e = next_e.fetch_add(1, std::memory_order_relaxed);
          if (e >= E) break;
          const std::string ep = fp + "experts." + std::to_string(e) + ".";
          // w1: row-split contiguous halves
          for (int c = 0; c < nc_; ++c) {
            fds.read_slice(ck, ep + "w1.weight", static_cast<uint64_t>(c) * w1d_exp,
                           stage_w1d[c].data() + static_cast<size_t>(e) * w1d_exp, w1d_exp);
            fds.read_slice(ck, ep + "w1.weight_scale", static_cast<uint64_t>(c) * w1s_exp,
                           stage_w1s[c].data() + static_cast<size_t>(e) * w1s_exp, w1s_exp);
          }
          // w2: col-split per row d in 0..latent-1
          fds.read_tensor(ck, ep + "w2.weight", tmp_w2d.data(), tmp_w2d.size());
          fds.read_tensor(ck, ep + "w2.weight_scale", tmp_w2s.data(), tmp_w2s.size());
          const size_t full_d_row = static_cast<size_t>(cfg_.moe_inter / 2);
          const size_t half_d_row = static_cast<size_t>(moe_inter_l / 2);
          const size_t full_s_row = static_cast<size_t>(cfg_.moe_inter / 32);
          const size_t half_s_row = static_cast<size_t>(moe_inter_l / 32);
          for (int c = 0; c < nc_; ++c) {
            uint8_t *dst_d = stage_w2d[c].data() + static_cast<size_t>(e) * w2d_exp;
            uint8_t *dst_s = stage_w2s[c].data() + static_cast<size_t>(e) * w2s_exp;
            for (int d = 0; d < latent; ++d) {
              std::memcpy(dst_d + static_cast<size_t>(d) * half_d_row,
                          tmp_w2d.data() + static_cast<size_t>(d) * full_d_row + static_cast<size_t>(c) * half_d_row,
                          half_d_row);
              std::memcpy(dst_s + static_cast<size_t>(d) * half_s_row,
                          tmp_w2s.data() + static_cast<size_t>(d) * full_s_row + static_cast<size_t>(c) * half_s_row,
                          half_s_row);
            }
          }
        }
      });
    }
    for (auto &th : workers) th.join();

    // Upload this layer to both GPUs and wait before reusing staging
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      auto &lw = card_[c]->blocks[bi];
      q.memcpy(lw.exp_w1_data, stage_w1d[c].data(), stage_w1d[c].size());
      q.memcpy(lw.exp_w1_scale, stage_w1s[c].data(), stage_w1s[c].size());
      q.memcpy(lw.exp_w2_data, stage_w2d[c].data(), stage_w2d[c].size());
      q.memcpy(lw.exp_w2_scale, stage_w2s[c].data(), stage_w2s[c].size());
    }
    for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
    ++moe_done;
    if (moe_done % 7 == 0 || moe_done == cfg_.n_moe) {
      std::fprintf(stderr, "nemochonk: loaded %d/%d MoE layers (%.1fs)\n",
                   moe_done, cfg_.n_moe, std::chrono::duration<double>(Clock::now() - t_exp0).count());
    }
  }
  stats_.experts_s = std::chrono::duration<double>(Clock::now() - t_exp0).count();
  (void)local_q_dim;
  (void)dense_inter_l;
  (void)shared_inter_l;
}

void Model::alloc_state_and_scratch() {
  const int H = cfg_.hidden;
  const int local_gdp_heads = cfg_.gdp_qk_heads / nc_;
  const int qkv_ch_l = local_gdp_heads * (cfg_.gdp_qk_dim * (1 + cfg_.gdp_householder) + cfg_.gdp_v_dim * cfg_.gdp_householder);
  const int max_rows = std::max(chunk_, 64);
  const int moe_inter_l = cfg_.moe_inter / nc_;
  const int max_dec_rows = std::max(slots_, 16);

  for (int c = 0; c < nc_; ++c) {
    auto &cm = *card_[c];
    auto &q = fab_.compute(static_cast<size_t>(c));

    // GDP states
    cm.gdp_conv_state.resize(static_cast<size_t>(cfg_.n_linear));
    cm.gdp_ssm_state.resize(static_cast<size_t>(cfg_.n_linear));
    for (int i = 0; i < cfg_.n_linear; ++i) {
      const size_t cb = static_cast<size_t>(slots_) * 3 * qkv_ch_l * sizeof(bf16);
      const size_t sb = static_cast<size_t>(slots_) * local_gdp_heads * cfg_.gdp_v_dim * cfg_.gdp_qk_dim * sizeof(float);
      cm.gdp_conv_state[static_cast<size_t>(i)] = static_cast<bf16 *>(cm.alloc(fab_, c, cb));
      cm.gdp_ssm_state[static_cast<size_t>(i)] = static_cast<float *>(cm.alloc(fab_, c, sb));
      q.memset(cm.gdp_conv_state[static_cast<size_t>(i)], 0, cb);
      q.memset(cm.gdp_ssm_state[static_cast<size_t>(i)], 0, sb);
    }

    // DSA KV caches + indexer K caches
    cm.dsa_k_cache.resize(static_cast<size_t>(cfg_.n_attn));
    cm.dsa_v_cache.resize(static_cast<size_t>(cfg_.n_attn));
    cm.dsa_idx_k_cache.resize(static_cast<size_t>(cfg_.n_attn));
    for (int i = 0; i < cfg_.n_attn; ++i) {
      const size_t kvb = static_cast<size_t>(slots_) * static_cast<size_t>(cap_) * cfg_.head_dim * sizeof(bf16);
      const size_t ikb = static_cast<size_t>(slots_) * static_cast<size_t>(cap_) * cfg_.dsa_idx_dim * sizeof(bf16);
      cm.dsa_k_cache[static_cast<size_t>(i)] = static_cast<bf16 *>(cm.alloc(fab_, c, kvb));
      cm.dsa_v_cache[static_cast<size_t>(i)] = static_cast<bf16 *>(cm.alloc(fab_, c, kvb));
      cm.dsa_idx_k_cache[static_cast<size_t>(i)] = static_cast<bf16 *>(cm.alloc(fab_, c, ikb));
    }

    // Scratch buffers
    cm.d_tokens = static_cast<int32_t *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * sizeof(int32_t)));
    cm.d_slots = static_cast<int32_t *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * sizeof(int32_t)));
    cm.d_positions = static_cast<int64_t *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * sizeof(int64_t)));
    cm.R = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.num_residuals * H * sizeof(bf16)));
    cm.x_attn = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * H * sizeof(bf16)));
    cm.x_shortcut = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * H * sizeof(bf16)));
    cm.x_ffn = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * H * sizeof(bf16)));
    cm.y_attn = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * H * sizeof(bf16)));
    cm.y_sh = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * H * sizeof(bf16)));
    cm.y_routed = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * H * sizeof(bf16)));
    cm.part_hidden = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * H * sizeof(float)));
    cm.part_latent = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.latent_dim * sizeof(float)));
    cm.z_in = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.latent_dim * sizeof(bf16)));
    cm.z_out = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.latent_dim * sizeof(bf16)));
    cm.z_norm = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.latent_dim * sizeof(bf16)));
    cm.qkv_f32 = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * qkv_ch_l * sizeof(float)));
    cm.qkv_bf16 = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * qkv_ch_l * sizeof(bf16)));
    cm.gate_f32 = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * 768 * sizeof(float)));
    cm.decay_beta_f32 = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * 256 * sizeof(float)));
    cm.dsa_v_f32 = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.head_dim * sizeof(float)));
    cm.gdp_o = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * (cfg_.q_heads / nc_ * cfg_.head_dim) * sizeof(bf16)));
    cm.gdp_o_normed = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * 768 * sizeof(bf16)));
    cm.idx_q_in = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * H * sizeof(bf16)));
    cm.idx_q_f32 = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.dsa_idx_heads * cfg_.dsa_idx_dim * sizeof(float)));
    cm.idx_k_f32 = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.dsa_idx_dim * sizeof(float)));
    cm.idx_k_bf16 = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.dsa_idx_dim * sizeof(bf16)));
    cm.idx_w_f32 = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * 16 * sizeof(float)));
    cm.idx_topk = static_cast<int32_t *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.dsa_topk * sizeof(int32_t)));
    cm.router_logits = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.num_experts * sizeof(float)));
    cm.topk_ids = static_cast<int32_t *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.topk * sizeof(int32_t)));
    cm.topk_weights = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.topk * sizeof(float)));
    cm.moe_h = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.topk * moe_inter_l * sizeof(bf16)));

    // Head & pick buffers
    cm.logits_f32 = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_dec_rows) * cm.vocab_local * sizeof(float)));
    cm.pick_scratch = cm.alloc(fab_, c, k::pick_scratch_bytes(cm.vocab_local));
    cm.d_picks = static_cast<int32_t *>(cm.alloc(fab_, c, static_cast<size_t>(k::kPickMaxRows) * sizeof(int32_t)));
    cm.pick_inbox = static_cast<uint32_t *>(cm.alloc_mail(fab_, c, k::kPickWireWords * sizeof(uint32_t)));
    cm.pick_step = static_cast<int32_t *>(cm.alloc(fab_, c, sizeof(int32_t)));
    cm.pick_err = static_cast<uint32_t *>(cm.alloc(fab_, c, sizeof(uint32_t)));
    q.memset(cm.pick_inbox, 0xFF, k::kPickWireWords * sizeof(uint32_t));
    q.memset(cm.pick_step, 0, sizeof(int32_t));
    q.memset(cm.pick_err, 0, sizeof(uint32_t));

    // All-reduce mailboxes
    const size_t w_words = k::pair_wire_words(H, nc_);
    cm.wire_inbox = static_cast<uint32_t *>(cm.alloc_mail(fab_, c, w_words * sizeof(uint32_t)));
    cm.wire_err = static_cast<uint32_t *>(cm.alloc(fab_, c, sizeof(uint32_t)));
    k::pair_wire_init(q, H, cm.wire_inbox, nc_);
    q.memset(cm.wire_err, 0, sizeof(uint32_t));

    const size_t rw_words = k::pair_rows_wire_words(max_rows, H, nc_);
    cm.rows_wire_inbox = static_cast<uint32_t *>(cm.alloc_mail(fab_, c, rw_words * sizeof(uint32_t)));
    cm.rows_wire_err = static_cast<uint32_t *>(cm.alloc(fab_, c, sizeof(uint32_t)));
    k::pair_rows_wire_init(q, max_rows, H, cm.rows_wire_inbox, nc_);
    q.memset(cm.rows_wire_err, 0, sizeof(uint32_t));
  }

  // Link peer mailboxes across cards 0 and 1
  for (int c = 0; c < nc_; ++c) {
    const int p = c ^ 1;
    card_[c]->pick_wire = {card_[c]->pick_inbox, card_[p]->pick_inbox, card_[c]->pick_step, card_[c]->pick_err};
    card_[c]->wire = {card_[c]->wire_inbox, card_[p]->wire_inbox, card_[c]->wire_err};
    card_[c]->rows_wire = {card_[c]->rows_wire_inbox, card_[p]->rows_wire_inbox, card_[c]->rows_wire_err, max_rows, H};
  }
}

void Model::gemm_card(int c, int rows, const bf16 *x, const k::DenseWeights &w, float *y_f32, bf16 *y_b16) {
  auto &q = fab_.compute(static_cast<size_t>(c));
  if (rows <= 16 && y_f32 != nullptr && y_b16 == nullptr) {
    k::dense_gemm(q, rows, x, w, y_f32);
  } else {
    k::pf_dense(q, rows, w, x, w.k, k::PfOut{y_f32, y_b16, w.n});
  }
}

void Model::all_reduce(int rows, int n, float *const part[kMaxCards], bf16 *const out[kMaxCards]) {
  if (rows <= 8) {
    const int par = wire_parity_;
    wire_parity_ ^= 1;
    for (int c = 0; c < nc_; ++c) {
      k::pair_reduce(fab_.compute(static_cast<size_t>(c)), rows, n, part[c], &card_[c]->wire, par, out[c]);
    }
  } else {
    const int par = rows_wire_parity_;
    rows_wire_parity_ ^= 1;
    for (int c = 0; c < nc_; ++c) {
      k::pair_reduce_rows(fab_.compute(static_cast<size_t>(c)), rows, n, part[c], &card_[c]->rows_wire, par, out[c]);
    }
  }
}

void Model::begin_sequence(int slot) {
  if (slot < 0 || slot >= slots_) throw std::out_of_range("nemochonk: bad slot");
  pos_[static_cast<size_t>(slot)] = 0;
  const int local_gdp_heads = cfg_.gdp_qk_heads / nc_;
  const int qkv_ch_l = local_gdp_heads * (cfg_.gdp_qk_dim * (1 + cfg_.gdp_householder) + cfg_.gdp_v_dim * cfg_.gdp_householder);
  const size_t cb = static_cast<size_t>(3) * qkv_ch_l * sizeof(bf16);
  const size_t sb = static_cast<size_t>(local_gdp_heads) * cfg_.gdp_v_dim * cfg_.gdp_qk_dim * sizeof(float);
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    for (int i = 0; i < cfg_.n_linear; ++i) {
      q.memset(card_[c]->gdp_conv_state[static_cast<size_t>(i)] + static_cast<size_t>(slot) * 3 * qkv_ch_l, 0, cb);
      q.memset(card_[c]->gdp_ssm_state[static_cast<size_t>(i)] +
                   static_cast<size_t>(slot) * local_gdp_heads * cfg_.gdp_v_dim * cfg_.gdp_qk_dim,
               0, sb);
    }
  }
}

void Model::run_blocks(int rows, bool is_prefill, int prefill_slot, int64_t pos0,
                       const int32_t *host_slot_ids, const int64_t *host_positions) {
  const int H = cfg_.hidden;
  const int S = cfg_.num_residuals;
  const float eps = static_cast<float>(cfg_.norm_eps);
  const float max_forget = static_cast<float>(cfg_.max_forget);
  const float clamp_scale = static_cast<float>(cfg_.clamp_scale);
  const float routed_scale = static_cast<float>(cfg_.routed_scale);
  const int local_gdp_heads = cfg_.gdp_qk_heads / nc_;
  const int qkv_ch_l = local_gdp_heads * (cfg_.gdp_qk_dim * (1 + cfg_.gdp_householder) + cfg_.gdp_v_dim * cfg_.gdp_householder);
  const int local_q_heads = cfg_.q_heads / nc_;
  const int dense_inter_l = cfg_.dense_inter / nc_;
  const int shared_inter_l = cfg_.shared_inter / nc_;
  const int moe_inter_l = cfg_.moe_inter / nc_;

  // Check if any row exceeds dsa_topk (need sparse indexer scoring)
  bool need_sparse = false;
  if (is_prefill) {
    need_sparse = (pos0 + rows > cfg_.dsa_topk);
  } else {
    for (int b = 0; b < rows; ++b) {
      if (host_positions[b] + 1 > cfg_.dsa_topk) need_sparse = true;
    }
  }
  if (need_sparse && !card_[0]->idx_scores) {
    const int max_rows = std::max(chunk_, 64);
    for (int c = 0; c < nc_; ++c) {
      card_[c]->idx_scores = static_cast<float *>(
          card_[c]->alloc(fab_, c, static_cast<size_t>(max_rows) * static_cast<size_t>(cap_) * sizeof(float)));
    }
  }

  for (size_t bi = 0; bi < cfg_.blocks.size(); ++bi) {
    const BlockSpec &bs = cfg_.blocks[bi];

    // Step A: Wide residual read for mixer (+ shortcut MoE read BEFORE mixer write!)
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      auto &cm = *card_[c];
      const auto &lw = cm.blocks[bi];
      wide_read_rmsnorm(q, rows, H, S, cm.R, lw.attn_read, lw.attn_norm, eps, cm.x_attn);
      if (bs.has_ffn && bs.is_moe) {
        wide_read_rmsnorm(q, rows, H, S, cm.R, lw.shortcut_read, lw.shortcut_norm, eps, cm.x_shortcut);
      }
    }

    // Step B: Mixer (GDP or DSA Sparse MQA)
    if (bs.is_linear) {
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        auto &cm = *card_[c];
        const auto &lw = cm.blocks[bi];
        gemm_card(c, rows, cm.x_attn, lw.gdp_wqkv, cm.qkv_f32);
        gemm_card(c, rows, cm.x_attn, lw.gdp_wo_gate, cm.gate_f32);
        gemm_card(c, rows, cm.x_attn, lw.gdp_w_decay_beta, cm.decay_beta_f32);
        if (is_prefill) {
          bf16 *conv_st = cm.gdp_conv_state[static_cast<size_t>(bs.linear_idx)] + static_cast<size_t>(prefill_slot) * 3 * qkv_ch_l;
          float *ssm_st = cm.gdp_ssm_state[static_cast<size_t>(bs.linear_idx)] +
                          static_cast<size_t>(prefill_slot) * local_gdp_heads * cfg_.gdp_v_dim * cfg_.gdp_qk_dim;
          gdp_conv1d_silu_prefill(q, rows, qkv_ch_l, prefill_slot, cm.qkv_f32, lw.gdp_conv_w, conv_st, cm.qkv_bf16);
          gdp_recurrence_prefill(q, rows, local_gdp_heads, cfg_.gdp_qk_dim, cfg_.gdp_v_dim, cfg_.gdp_householder,
                                 cm.qkv_bf16, cm.decay_beta_f32, lw.gdp_a_log, lw.gdp_dt_bias, ssm_st, cm.gdp_o);
        } else {
          gdp_conv1d_silu_decode(q, rows, qkv_ch_l, cm.d_slots, cm.qkv_f32, lw.gdp_conv_w,
                                 cm.gdp_conv_state[static_cast<size_t>(bs.linear_idx)], cm.qkv_bf16);
          gdp_recurrence_decode(q, rows, local_gdp_heads, cfg_.gdp_qk_dim, cfg_.gdp_v_dim, cfg_.gdp_householder,
                                cm.d_slots, cm.qkv_bf16, cm.decay_beta_f32, lw.gdp_a_log, lw.gdp_dt_bias,
                                cm.gdp_ssm_state[static_cast<size_t>(bs.linear_idx)], cm.gdp_o);
        }
        gdp_rms_norm_gated(q, rows, local_gdp_heads, cfg_.gdp_v_dim, cm.gdp_o, cm.gate_f32, lw.gdp_o_norm, eps, cm.gdp_o_normed);
        gemm_card(c, rows, cm.gdp_o_normed, lw.gdp_wo, cm.part_hidden);
      }
    } else {
      // DSA Sparse MQA
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        auto &cm = *card_[c];
        const auto &lw = cm.blocks[bi];
        gemm_card(c, rows, cm.x_attn, lw.dsa_wq, cm.qkv_f32);
        gemm_card(c, rows, cm.x_attn, lw.dsa_wk, cm.gate_f32);
        gemm_card(c, rows, cm.x_attn, lw.dsa_wv, cm.dsa_v_f32);

        const size_t ai = static_cast<size_t>(bs.attn_idx);
        if (is_prefill) {
          bf16 *kc = cm.dsa_k_cache[ai] + static_cast<size_t>(prefill_slot) * static_cast<size_t>(cap_) * cfg_.head_dim;
          bf16 *vc = cm.dsa_v_cache[ai] + static_cast<size_t>(prefill_slot) * static_cast<size_t>(cap_) * cfg_.head_dim;
          dsa_kv_write_prefill(q, rows, cfg_.head_dim, pos0, cm.gate_f32, cm.dsa_v_f32, kc, vc);
        } else {
          dsa_kv_write_decode(q, rows, cfg_.head_dim, cap_, cm.d_slots, cm.d_positions,
                              cm.gate_f32, cm.dsa_v_f32, cm.dsa_k_cache[ai], cm.dsa_v_cache[ai]);
        }

        // Indexer K update (always maintain indexer K cache so contexts crossing 2048 work seamlessly)
        const int32_t *topk_ptr = nullptr;
        if (bs.has_indexer) {
          gemm_card(c, rows, cm.x_attn, lw.idx_wk, cm.idx_k_f32);
          layernorm_f32_to_bf16(q, rows, cfg_.dsa_idx_dim, cm.idx_k_f32, lw.idx_k_norm_w, lw.idx_k_norm_b,
                                static_cast<float>(cfg_.dsa_norm_eps), cm.idx_k_bf16);
          if (is_prefill) {
            bf16 *ikc = cm.dsa_idx_k_cache[ai] + static_cast<size_t>(prefill_slot) * static_cast<size_t>(cap_) * cfg_.dsa_idx_dim;
            dsa_idx_k_write_prefill(q, rows, cfg_.dsa_idx_dim, pos0, cm.idx_k_bf16, ikc);
            if (need_sparse) {
              layernorm_bf16(q, rows, H, cm.x_attn, lw.idx_q_norm_w, lw.idx_q_norm_b,
                             static_cast<float>(cfg_.dsa_norm_eps), cm.idx_q_in);
              gemm_card(c, rows, cm.idx_q_in, lw.idx_wq_b, cm.idx_q_f32);
              gemm_card(c, rows, cm.x_attn, lw.idx_weights_proj, cm.idx_w_f32);
              dsa_indexer_topk(q, rows, cfg_.dsa_idx_heads, cfg_.dsa_idx_dim, cfg_.dsa_topk,
                               pos0, cm.idx_q_f32, cm.idx_w_f32, 16, ikc, cm.idx_scores, cm.idx_topk);
              topk_ptr = cm.idx_topk;
            }
          } else {
            dsa_idx_k_write_decode(q, rows, cfg_.dsa_idx_dim, cap_, cm.d_slots, cm.d_positions,
                                   cm.idx_k_bf16, cm.dsa_idx_k_cache[ai]);
            if (need_sparse) {
              layernorm_bf16(q, rows, H, cm.x_attn, lw.idx_q_norm_w, lw.idx_q_norm_b,
                             static_cast<float>(cfg_.dsa_norm_eps), cm.idx_q_in);
              gemm_card(c, rows, cm.idx_q_in, lw.idx_wq_b, cm.idx_q_f32);
              gemm_card(c, rows, cm.x_attn, lw.idx_weights_proj, cm.idx_w_f32);
              for (int b = 0; b < rows; ++b) {
                if (host_positions[b] + 1 > cfg_.dsa_topk) {
                  bf16 *ikc = cm.dsa_idx_k_cache[ai] + static_cast<size_t>(host_slot_ids[b]) * static_cast<size_t>(cap_) * cfg_.dsa_idx_dim;
                  dsa_indexer_topk(q, 1, cfg_.dsa_idx_heads, cfg_.dsa_idx_dim, cfg_.dsa_topk,
                                   host_positions[b],
                                   cm.idx_q_f32 + static_cast<size_t>(b) * cfg_.dsa_idx_heads * cfg_.dsa_idx_dim,
                                   cm.idx_w_f32 + static_cast<size_t>(b) * 16, 16, ikc,
                                   cm.idx_scores, cm.idx_topk + static_cast<size_t>(b) * cfg_.dsa_topk);
                }
              }
              topk_ptr = cm.idx_topk;
            }
          }
        }

        if (is_prefill) {
          bf16 *kc = cm.dsa_k_cache[ai] + static_cast<size_t>(prefill_slot) * static_cast<size_t>(cap_) * cfg_.head_dim;
          bf16 *vc = cm.dsa_v_cache[ai] + static_cast<size_t>(prefill_slot) * static_cast<size_t>(cap_) * cfg_.head_dim;
          dsa_mqa_prefill(q, rows, local_q_heads, cfg_.head_dim, pos0, cm.qkv_f32, kc, vc, topk_ptr, cfg_.dsa_topk, cm.gdp_o);
        } else {
          dsa_mqa_decode(q, rows, local_q_heads, cfg_.head_dim, cap_, cm.d_slots, cm.d_positions,
                         cm.qkv_f32, cm.dsa_k_cache[ai], cm.dsa_v_cache[ai], topk_ptr, cfg_.dsa_topk, cm.gdp_o);
        }
        gemm_card(c, rows, cm.gdp_o, lw.dsa_wo, cm.part_hidden);
      }
    }

    // All-reduce mixer output -> y_attn, then write into wide residual R
    {
      float *parts[kMaxCards] = {card_[0]->part_hidden, card_[1]->part_hidden};
      bf16 *outs[kMaxCards] = {card_[0]->y_attn, card_[1]->y_attn};
      all_reduce(rows, H, parts, outs);
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        const auto &lw = card_[c]->blocks[bi];
        wide_write(q, rows, H, S, card_[c]->R, card_[c]->y_attn, nullptr, lw.attn_write, lw.attn_ret, max_forget);
      }
    }

    // Step C: Optional FFN (Dense or Latent Shortcut MoE)
    if (!bs.has_ffn) continue;

    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      auto &cm = *card_[c];
      const auto &lw = cm.blocks[bi];
      wide_read_rmsnorm(q, rows, H, S, cm.R, lw.ffn_read, lw.ffn_norm, eps, cm.x_ffn);
    }

    if (!bs.is_moe) {
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        auto &cm = *card_[c];
        const auto &lw = cm.blocks[bi];
        gemm_card(c, rows, cm.x_ffn, lw.dense_w1, cm.qkv_f32);
        clamped_relu2_f32_to_bf16(q, static_cast<size_t>(rows) * dense_inter_l, cm.qkv_f32, cm.qkv_bf16, clamp_scale);
        gemm_card(c, rows, cm.qkv_bf16, lw.dense_w2, cm.part_hidden);
      }
      float *parts[kMaxCards] = {card_[0]->part_hidden, card_[1]->part_hidden};
      bf16 *outs[kMaxCards] = {card_[0]->y_sh, card_[1]->y_sh};
      all_reduce(rows, H, parts, outs);
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        const auto &lw = card_[c]->blocks[bi];
        wide_write(q, rows, H, S, card_[c]->R, card_[c]->y_sh, nullptr, lw.ffn_write, lw.ffn_ret, max_forget);
      }
    } else {
      // Shared expert (on x_ffn)
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        auto &cm = *card_[c];
        const auto &lw = cm.blocks[bi];
        gemm_card(c, rows, cm.x_ffn, lw.shared_w1, cm.qkv_f32);
        clamped_relu2_f32_to_bf16(q, static_cast<size_t>(rows) * shared_inter_l, cm.qkv_f32, cm.qkv_bf16, clamp_scale);
        gemm_card(c, rows, cm.qkv_bf16, lw.shared_w2, cm.part_hidden);
      }
      {
        float *parts[kMaxCards] = {card_[0]->part_hidden, card_[1]->part_hidden};
        bf16 *outs[kMaxCards] = {card_[0]->y_sh, card_[1]->y_sh};
        all_reduce(rows, H, parts, outs);
      }

      // Routed experts (on x_shortcut saved BEFORE mixer write!)
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        auto &cm = *card_[c];
        const auto &lw = cm.blocks[bi];
        gemm_card(c, rows, cm.x_shortcut, lw.router_gate, cm.router_logits);
        moe_route_sigmoid(q, rows, cfg_.num_experts, cfg_.topk, routed_scale,
                          cm.router_logits, lw.router_bias, cm.topk_ids, cm.topk_weights);
        gemm_card(c, rows, cm.x_shortcut, lw.routed_down, cm.part_latent);
        f32_to_bf16(q, static_cast<size_t>(rows) * cfg_.latent_dim, cm.part_latent, cm.z_in);
        moe_mxfp4_w1_act(q, rows, cfg_.topk, moe_inter_l, cfg_.latent_dim, clamp_scale,
                         cm.z_in, cm.topk_ids, lw.exp_w1_data, lw.exp_w1_scale, cm.moe_h);
        moe_mxfp4_w2_accum(q, rows, cfg_.topk, moe_inter_l, cfg_.latent_dim,
                           cm.moe_h, cm.topk_ids, cm.topk_weights, lw.exp_w2_data, lw.exp_w2_scale, cm.part_latent);
      }
      {
        float *parts[kMaxCards] = {card_[0]->part_latent, card_[1]->part_latent};
        bf16 *outs[kMaxCards] = {card_[0]->z_out, card_[1]->z_out};
        all_reduce(rows, cfg_.latent_dim, parts, outs);
      }
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        auto &cm = *card_[c];
        const auto &lw = cm.blocks[bi];
        rmsnorm_bf16(q, rows, cfg_.latent_dim, cm.z_out, lw.routed_norm, eps, cm.z_norm);
        gemm_card(c, rows, cm.z_norm, lw.routed_up, cm.part_hidden);
        f32_to_bf16(q, static_cast<size_t>(rows) * H, cm.part_hidden, cm.y_routed);
        wide_write(q, rows, H, S, cm.R, cm.y_sh, cm.y_routed, lw.ffn_write, lw.ffn_ret, max_forget);
      }
    }
  }
}

void Model::run_head(int rows, int last_row_only) {
  const int H = cfg_.hidden;
  const int S = cfg_.num_residuals;
  const float eps = static_cast<float>(cfg_.norm_eps);
  const int head_rows = last_row_only ? 1 : rows;
  const size_t r_off = last_row_only ? static_cast<size_t>(rows - 1) * S * H : 0;

  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    auto &cm = *card_[c];
    wide_read_rmsnorm(q, head_rows, H, S, cm.R + r_off, cm.readout_logit, cm.final_norm, eps, cm.x_attn);
    gemm_card(c, head_rows, cm.x_attn, cm.lm_head, cm.logits_f32);
    k::greedy_pick(q, cm.logits_f32, cm.vocab_local, head_rows, cm.vocab_local, cm.vocab_base,
                   cm.pick_scratch, &cm.pick_wire, cm.d_picks);
  }
  last_rows_ = head_rows;
  last_pick_row_ = 0;
}

void Model::prefill(int slot, const int32_t *tokens, int n) {
  if (slot < 0 || slot >= slots_) throw std::out_of_range("nemochonk: bad slot");
  if (n <= 0 || n > chunk_) throw std::invalid_argument("nemochonk: prefill n out of range");
  const int64_t pos0 = pos_[static_cast<size_t>(slot)];
  if (pos0 + n > cap_) throw std::runtime_error("nemochonk: context capacity exceeded");

  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    q.memcpy(card_[c]->d_tokens, tokens, static_cast<size_t>(n) * sizeof(int32_t)).wait();
    k::embed_gather(q, embed_host_, card_[c]->d_tokens, n, cfg_.hidden, cfg_.num_residuals, card_[c]->R);
  }
  run_blocks(n, true, slot, pos0, nullptr, nullptr);
  run_head(n, 1);
  pos_[static_cast<size_t>(slot)] = pos0 + n;
}

int32_t Model::prefill_pick() {
  int32_t tok = 0;
  auto &q = fab_.compute(0);
  q.memcpy(&tok, card_[0]->d_picks, sizeof(int32_t)).wait();
  fab_.compute(1).wait();
  return tok;
}

void Model::prefill_logits(std::vector<float> &row) {
  row.resize(static_cast<size_t>(cfg_.vocab));
  for (int c = 0; c < nc_; ++c) {
    auto &cm = *card_[c];
    fab_.compute(static_cast<size_t>(c))
        .memcpy(row.data() + cm.vocab_base, cm.logits_f32, static_cast<size_t>(cm.vocab_local) * sizeof(float));
  }
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
}

void Model::step(const std::vector<int> &slots, const int32_t *tokens) {
  const int batch = static_cast<int>(slots.size());
  if (batch <= 0 || batch > slots_) throw std::invalid_argument("nemochonk: step batch out of range");
  std::vector<int32_t> sids(static_cast<size_t>(batch));
  std::vector<int64_t> poss(static_cast<size_t>(batch));
  for (int b = 0; b < batch; ++b) {
    const int s = slots[static_cast<size_t>(b)];
    if (s < 0 || s >= slots_) throw std::out_of_range("nemochonk: bad slot in step");
    sids[static_cast<size_t>(b)] = s;
    poss[static_cast<size_t>(b)] = pos_[static_cast<size_t>(s)];
    if (poss[static_cast<size_t>(b)] >= cap_) throw std::runtime_error("nemochonk: context capacity exceeded");
  }
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    q.memcpy(card_[c]->d_tokens, tokens, static_cast<size_t>(batch) * sizeof(int32_t));
    q.memcpy(card_[c]->d_slots, sids.data(), static_cast<size_t>(batch) * sizeof(int32_t));
    q.memcpy(card_[c]->d_positions, poss.data(), static_cast<size_t>(batch) * sizeof(int64_t)).wait();
    k::embed_gather(q, embed_host_, card_[c]->d_tokens, batch, cfg_.hidden, cfg_.num_residuals, card_[c]->R);
  }
  run_blocks(batch, false, -1, 0, sids.data(), poss.data());
  run_head(batch, 0);
  for (int b = 0; b < batch; ++b) pos_[static_cast<size_t>(sids[static_cast<size_t>(b)])]++;
}

void Model::picks(int rows, int32_t *out) {
  auto &q = fab_.compute(0);
  q.memcpy(out, card_[0]->d_picks, static_cast<size_t>(rows) * sizeof(int32_t)).wait();
  fab_.compute(1).wait();
}

void Model::logits(int rows, std::vector<float> &out) {
  out.resize(static_cast<size_t>(rows) * static_cast<size_t>(cfg_.vocab));
  for (int c = 0; c < nc_; ++c) {
    auto &cm = *card_[c];
    auto &q = fab_.compute(static_cast<size_t>(c));
    for (int r = 0; r < rows; ++r) {
      q.memcpy(out.data() + static_cast<size_t>(r) * static_cast<size_t>(cfg_.vocab) + cm.vocab_base,
               cm.logits_f32 + static_cast<size_t>(r) * static_cast<size_t>(cm.vocab_local),
               static_cast<size_t>(cm.vocab_local) * sizeof(float));
    }
  }
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
}

}  // namespace xenithium::arch::nemochonk

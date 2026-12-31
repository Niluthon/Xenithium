// Xenithium · serving backend for Gemma 4 on one or two cards.
#include "xenithium/arch/gemma4/serve.hpp"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/arch/gemma4/drafter.hpp"
#include "xenithium/arch/gemma4/model.hpp"
#include "xenithium/arch/gemma4/step_model.hpp"
#include "xenithium/load/dense_layout.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/settings/check.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/host_mem.hpp"

namespace xenithium::arch::gemma4 {

namespace {

int cards_of(const serve::Options &o) { return o.tp == 1 ? 1 : 2; }

ModelOptions model_options(const serve::Options &o) {
  ModelOptions m;
  m.slots = o.slots, m.context = o.context;
  m.prefill_chunk = o.prefill_chunk > 0 ? o.prefill_chunk : kDefaultPrefillChunk;
  if (o.threads > 0) m.threads = o.threads;
  return m;
}

bool drafts(const serve::Options &o) { return o.drafter != 0 && !o.drafter_model.empty(); }

// The options' target and drafter parsed and checked against each other, before anything loads.
void check_checkpoints(const serve::Options &o, const model::ModelConfig &cfg) {
  try {
    const Config c = Config::parse(cfg);
    c.check_cards(cards_of(o));
    if (!drafts(o)) return;
    DrafterConfig::parse(model::ModelConfig::load(o.drafter_model)).check_target(c);
  } catch (const std::exception &e) {
    throw serve::OptionError(settings::engine_rule(settings::EngineRule::unreadable_checkpoint), e.what());
  }
}

// Drafts per sequence in a step of 1, 2, ... sequences (XEN_DRAFT_DEPTHS, else a table). The dense model's keeps a step
// within the 8 rows its int4 GEMMs take in one launch.
std::vector<int> draft_depths(const serve::Options &o, const Config &c) {
  std::vector<int> d;
  if (serve::parse_draft_depths(o.draft_depths, d) && !d.empty()) return d;
  return c.moe ? std::vector<int>{6, 4, 3, 2, 2, 2, 1, 1} : std::vector<int>{7, 3, 1, 1};
}

// What no size function counts (the kernels' code and first-use scratch, queues, the driver's own), measured on a B70 as
// the card's free VRAM before the load and after the warm-up, less the buffers.
constexpr double kUnsizedGib = 0.15;

class Gemma4Backend final : public serve::Backend {
 public:
  Gemma4Backend(const serve::Options &o, const model::ModelConfig &cfg)
      : loader_(l0::Loader::open()),
        fab_(loader_, serve::cards_for(loader_, o.tp, o.card, "gemma4", true), util::env_flag("XEN_DEC_PROFILE")),
        model_(fab_, cfg.dir(), model_options(o)),
        drafter_(drafts(o) ? std::make_unique<Drafter>(fab_, model_, o.drafter_model, model_options(o).threads) : nullptr),
        adapter_(model_, drafter_.get(), draft_depths(o, model_.config())) {
    const auto &st = model_.load_stats();
    for (const std::string &n : model_.load_notes()) std::fprintf(stderr, "server: gemma4: %s\n", n.c_str());
    const Config &c = model_.config();
    std::fprintf(stderr, "server: gemma4 (%s) loaded in %.1f s (%s, %.2f GiB a card); %d slots x %lld tokens, KV bf16, prefill chunk %d, %s; VRAM free %.2f GiB\n",
                 c.moe ? "MoE beside a dense MLP, every expert in VRAM" : "dense", st.total_s, model_.cards() > 1 ? "TP2 on cards 0 and 1" : ("TP1 on card " + std::to_string(o.card)).c_str(), st.vram_gib, adapter_.slots(),
                 static_cast<long long>(model_.capacity()), adapter_.prefill_chunk(), drafter_ ? ("drafter " + o.drafter_model).c_str() : "no drafter", serve::vram_free_gib(loader_, fab_));
  }

  core::StepModel &step_model() override { return adapter_; }
  int64_t vocab() const override { return model_.config().vocab; }
  double prefill_part_ms() const override { return 0; }  // a call's bits do not depend on its size: the engine cuts calls
  void start(core::BatchEngine &engine, const text::Tokenizer &tok, bool warmup) override {
    if (!warmup) return;
    const double ms = engine.warm_up(serve::warm_plan(tok, adapter_.prefill_chunk(), adapter_.capacity(), engine.model().prompt_logprobs, adapter_.slots()));
    std::fprintf(stderr, "server: warm-up took %.0f ms; VRAM free %.2f GiB\n", ms, serve::vram_free_gib(loader_, fab_));
  }
  std::vector<server::Device> devices() const override { return serve::devices_of(loader_, fab_); }
  std::string drafter() const override { return drafter_ ? "assistant" : "none"; }

 private:
  l0::Loader loader_;
  Fabric fab_;
  Model model_;
  std::unique_ptr<Drafter> drafter_;
  StepModelAdapter adapter_;
};

// The load's own arithmetic: every buffer's size comes from the function the load allocates it by.
memory::Demand demand_of(const serve::Options &o, const model::ModelConfig &cfg, std::string_view arch_id) {
  constexpr double G = memory::kGiB;
  const Config c = Config::parse(cfg);
  const ModelOptions m = model_options(o);
  const int C = cards_of(o);
  c.check_cards(C);
  model::DeployParams p;
  p.cards = C, p.context = o.context, p.seqs = o.slots, p.prefill_rows = m.prefill_chunk;
  const auto ck = model::Checkpoint::open(cfg.dir());
  const auto arch = model::open_arch(cfg);
  double runtime = static_cast<double>(HeadCands::card_bytes(static_cast<int>(c.vocab) / C, kStepRows));
  for (const Buffer &b : runtime_buffers(c, m, C)) runtime += static_cast<double>(b.bytes);
  double weights = static_cast<double>(load::dense_card_bytes(ck, arch->dense_plan(ck, p), C).front()) + static_cast<double>(experts_bytes(c, C));
  if (drafts(o)) {
    const DrafterConfig d = DrafterConfig::parse(model::ModelConfig::load(o.drafter_model));
    d.check_target(c);
    weights += static_cast<double>(Drafter::weight_bytes(o.drafter_model, C)), runtime += static_cast<double>(Drafter::buffer_bytes(d, o.slots, C));
  }
  // a full layer's KV grows with the context; the sliding layers' rings and what the slots round up to do not
  const double per_token = c.full_layers() * c.full.kv_dim() * 4.0 / C;
  constexpr int64_t kPage = 64;
  const double paged = per_token * static_cast<double>(o.context / kPage * kPage) * o.slots;
  return {.arch = std::string(arch_id),
          .cards = C,
          .slots = o.slots,
          .context = o.context,
          .card = {.weights_gib = weights / G,
                   .runtime_gib = runtime / G + kUnsizedGib,
                   .reserve_gib = o.reserve_gib},
          .kv = {.sizing = memory::PoolSizing::per_slot,
                 .bytes_per_token = per_token,
                 .page_tokens = kPage,
                 .rings_gib = (static_cast<double>(kv_bytes(c, m, C)) - paged) / G,
                 .can_share = false,
                 .first_check_keep_gib = o.reserve_gib,
                 .auto_keep_gib = o.reserve_gib},
          .host = {.process_gib = util::kLoadHostOverheadGib, .keep_gib = util::kHostKeepGib},
          .decode_step_bytes = model::least_decode_step_bytes(*arch, ck, p)};
}

memory::Demand demand(const serve::Options &o, const model::ModelConfig &cfg, std::string_view arch_id) {
  try {
    return demand_of(o, cfg, arch_id);
  } catch (const std::exception &e) {  // a checkpoint or drafter directory the load would refuse too
    throw serve::OptionError(settings::engine_rule(settings::EngineRule::unreadable_checkpoint), e.what());
  }
}

}  // namespace

serve::BackendEntry serve_entry() {
  return {.name = "gemma4",
          .archs = {"gemma4"},
          .open = [](const serve::Options &o, const model::ModelConfig &cfg, std::string_view) -> std::unique_ptr<serve::Backend> {
            check_checkpoints(o, cfg);
            return std::make_unique<Gemma4Backend>(o, cfg);
          },
          .demand = demand,
          .lora_archs = {}};
}

}  // namespace xenithium::arch::gemma4

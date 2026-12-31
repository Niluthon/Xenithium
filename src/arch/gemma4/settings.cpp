// Xenithium · the gemma4 arch's settings profile: one or two cards, bf16 KV, a ring per sliding layer (no prefix cache).
#include "xenithium/arch/gemma4/settings.hpp"

#include "xenithium/arch/gemma4/arch.hpp"

namespace xenithium::arch::gemma4 {

namespace {
constexpr double kMaxSlots = 16, kMaxPrefillChunk = 2048;  // the model's buffers
}

settings::Profile settings_profile(const model::ModelConfig *cfg) {
  settings::Profile p;
  p.arch = "gemma4";
  p.setup_key = "XEN_TP";
  p.trained_positions = cfg ? Config::parse(*cfg).max_positions : 262144;
  p.max_context = p.trained_positions;
  // By name: their capability (dense_runtime_cards) would also claim settings this runtime has not.
  p.reads = {"XEN_TP", "XEN_CARD"};
  // Values the runtime has no path for are refused, never replaced by one it has.
  p.narrow = {
      {.key = "XEN_TP", .without = {"4"}, .why = "gemma4 runs on one or two cards"},
      {.key = "XEN_KV", .without = {"int8", "int8-v4"}, .why = "bf16 only for gemma4: set XEN_KV=bf16 (its attention kernels have no int8 KV)"},
      {.key = "XEN_SLOTS", .lo = 1, .hi = kMaxSlots},
      {.key = "XEN_PREFILL_CHUNK", .hi = kMaxPrefillChunk, .multiple_of = 32, .why = "a multiple of 32 for gemma4, at most 2,048"},
  };
  p.has = {settings::Capability::block_drafter, settings::Capability::drafter_switch};
  const settings::Condition assistant = settings::all_of({settings::is("XEN_DRAFTER", "1"), settings::set("XEN_DRAFTER_MODEL")});
  p.rules = {{.id = "drafter.needs-assistant", .keys = {"XEN_DRAFTER"}, .when = settings::set("XEN_DRAFTER_MODEL"),
              .why = "gemma4 has no MTP layer: needs its assistant checkpoint (XEN_DRAFTER_MODEL)"},
             {.id = "drafter.switches-need-assistant", .keys = {"XEN_DRAFT_DEPTHS", "XEN_ADAPTIVE_DEPTH"}, .when = assistant,
              .why = "needs the assistant drafter (XEN_DRAFTER on + XEN_DRAFTER_MODEL)"},
             {.id = "drafter.no-block-switches", .keys = {"XEN_DRAFTER_DEFER", "XEN_DRAFTER_CUT"}, .when = settings::never(),
              .why = "gemma4's drafter is not a DFlash block drafter"},
             {.id = "kv-pool.fixed-per-slot", .keys = {"XEN_KV_POOL_TOKENS"}, .when = settings::never(),
              .why = "gemma4 allocates max context x slots at load: size it with XEN_CONTEXT and XEN_SLOTS"},
             {.id = "prefix-cache.ring-kv", .keys = {"XEN_PREFIX_CACHE"}, .when = settings::never(),
              .why = "gemma4's sliding layers keep the last window of positions only: every prompt is read from its start"}};
  return p;
}

}  // namespace xenithium::arch::gemma4

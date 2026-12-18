#include "xenithium/arch/nemochonk/settings.hpp"

#include "xenithium/arch/nemochonk/arch.hpp"

namespace xenithium::arch::nemochonk {

settings::Profile settings_profile(const model::ModelConfig *cfg) {
  settings::Profile p;
  p.arch = "nemochonk";
  p.setup_key = "XEN_TP";
  p.max_context = 131072;
  p.trained_positions = cfg ? Config::parse(*cfg).max_positions : 1048576;
  p.reads = {"XEN_TP", "XEN_CARD", "XEN_SLOTS", "XEN_CONTEXT", "XEN_PREFILL_CHUNK", "XEN_THREADS"};
  return p;
}

}  // namespace xenithium::arch::nemochonk

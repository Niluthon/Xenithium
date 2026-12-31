// Xenithium · the drafters' `architectures` names (config.json): the settings' check, the drafters' loaders and the
// launcher's model scan read this one list.
#pragma once

#include <string>
#include <string_view>

namespace xenithium::arch {

// DFlash 2 (`DFlash2DraftModel`).
inline constexpr std::string_view kDFlash2Arch = "DFlash2DraftModel";
// DSpine (`DFlashDraftModel` + the DSpine code bridge, kernels/drafter/dspine.hpp). Its public b16 checkpoint was
// renamed `DSpineDraftModel` later with nothing else changed: both names load as DSpine.
inline constexpr std::string_view kDSpineArchs[] = {"DFlashDraftModel", "DSpineDraftModel"};

inline bool is_dspine_arch(std::string_view a) {
  for (const auto n : kDSpineArchs)
    if (a == n) return true;
  return false;
}
inline bool is_block_drafter_arch(std::string_view a) { return a == kDFlash2Arch || is_dspine_arch(a); }

// Gemma 4's drafter checkpoint (`gemma4_assistant`): not a block drafter, read by arch gemma4 alone.
inline constexpr std::string_view kGemma4AssistantArch = "Gemma4AssistantForCausalLM";

// Whether a config.json's text names an architecture (the folder scans' test: no parse).
inline bool config_names(std::string_view config, std::string_view arch) { return config.find("\"" + std::string(arch) + "\"") != std::string_view::npos; }
// A block drafter (DFlash 2 or DSpine).
inline bool names_block_drafter(std::string_view config) {
  if (config_names(config, kDFlash2Arch)) return true;
  for (const auto n : kDSpineArchs)
    if (config_names(config, n)) return true;
  return false;
}
// Any drafter XEN_DRAFTER_MODEL takes (each runtime checks its own kind at load).
inline bool names_drafter(std::string_view config) { return names_block_drafter(config) || config_names(config, kGemma4AssistantArch); }

// "DFlash2DraftModel, DFlashDraftModel or DSpineDraftModel", for messages
inline std::string block_drafter_arch_names() {
  std::string s(kDFlash2Arch);
  constexpr size_t n = std::size(kDSpineArchs);
  for (size_t i = 0; i < n; ++i) s += (i + 1 < n ? ", " : " or ") + std::string(kDSpineArchs[i]);
  return s;
}

}  // namespace xenithium::arch

# gemma4: Gemma 4 text (26B-A4B: MoE beside a dense MLP; 31B: dense).
xenithium_arch_sources(
  HOST   arch.cpp settings.cpp
  DEVICE model.cpp drafter.cpp
  SERVE  serve.cpp)

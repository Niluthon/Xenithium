# Gemma 4 on Xenithium

Arch `gemma4` serves the text side of two int4 checkpoints of the QAT models (compressed-tensors, symmetric, groups of 32) on **one card or two**:

| Preset | Checkpoint | Drafter | Slots x context, one card | two cards |
| --- | --- | --- | --- | --- |
| `gemma4-26b-a4b` | [`cyankiwi/gemma-4-26B-A4B-it-qat-AWQ-INT4`](https://huggingface.co/cyankiwi/gemma-4-26B-A4B-it-qat-AWQ-INT4) (a third party's re-quantisation, see below) | [`google/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant) | 4 x 131,072 | 8 x 131,072 |
| `gemma4-31b` | [`google/gemma-4-31B-it-qat-w4a16-ct`](https://huggingface.co/google/gemma-4-31B-it-qat-w4a16-ct) | [`google/gemma-4-31B-it-qat-q4_0-unquantized-assistant`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-unquantized-assistant) | 2 x 32,768 | 4 x 65,536 |

```bash
scripts/download-model.sh cyankiwi/gemma-4-26B-A4B-it-qat-AWQ-INT4 gemma4-26b-a4b-qat-w4a16
scripts/download-model.sh google/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant gemma4-26b-a4b-qat-assistant
XEN_MODEL_ENV=models/presets/gemma4-26b-a4b.env scripts/start-server.sh           # one card
XEN_TP=2 XEN_MODEL_ENV=models/presets/gemma4-26b-a4b.env scripts/start-server.sh  # two
```

The 26B-A4B is a mixture of experts (128, top 8) beside a dense MLP in each of its 30 layers; the 31B is dense, 60 layers.
Both alternate five sliding layers (1,024 tokens) with one full layer.

The two checkpoints are not made the same way. The 31B is Google's own compressed-tensors export of the QAT model;
Google publishes that form for the 12B and the 31B only. The 26B-A4B is cyankiwi's AWQ quantisation of the QAT model's
dequantised weights (`google/gemma-4-26B-A4B-it-qat-q4_0-unquantized`) with a calibration set and an MSE observer: its
int4 values and scales are that run's, not the grids the model was trained on. Its tensors that are not quantised are
fp16, where the 31B's are bf16; both are read as they are.

On two cards (`XEN_TP=2`) each card holds half of the kv heads with their q heads and KV, half of the inner columns of the
MLP and of every expert, and half of the vocabulary. The norms and the router run on both. The cards exchange partial sums
twice a layer. The sums are rounded in another order than on one card, so a long reply can take another wording.

## What it does not do

- **Text only.** The checkpoints' vision tensors are not loaded; a request with an image is refused.
- **No four cards, bf16 KV only.** `XEN_TP=4` and the int8 KV formats are refused.
- **No prefix cache.** A sliding layer keeps its last window only, so every prompt is read from its start, also the next
  turn of a conversation.
- **KV of a fixed size.** Context x slots is allocated at load (`XEN_CONTEXT`, `XEN_SLOTS`); there is no pool to share.
  `--plan` names the largest values that fit when yours do not. On one card, with its drafter, the 31B takes 2 x 52,224 or 1 x 65,536.
  A sliding layer's KV also holds the rows of one prompt call (`XEN_PREFILL_CHUNK`, 1,024 by default) past its window;
  `xenithium-inspect`'s budget counts the default, or the value given as `--prefill-chunk`.
- **No tool-call grammar.** Tool calls are parsed as the model writes them; they are not constrained while it writes.
- **No recorded steps.** A step's launches are submitted one by one from a host thread. On a machine whose cores are all
  oversubscribed they come late: with 96 busy loops on 48 cores a one-row step of the 26B-A4B on two cards took 26.5 ms
  instead of 8.7. The text stays the same. With 40 busy loops 24 mixed requests took as long as on an idle machine.
- Prompts are rendered by the checkpoint's own `chat_template.jinja`; there is no built-in copy of it.

## Thinking and tools

Thinking is off unless a request asks for it: `enable_thinking` true (top level or in `chat_template_kwargs`), a
top-level `reasoning_effort` other than `none`, or `XEN_THINKING=on` for requests that send neither. The model has one
level of reasoning: `low`, `medium` and `high` give the same reply. The reasoning arrives as `reasoning_content`.

With `tool_choice` `none` the prompt is rendered without the tools, so the model answers in text.

## The drafter

`XEN_DRAFTER_MODEL` names the assistant checkpoint trained for the target: four small layers that read the target's KV and
draft one token per pass. A QAT target needs the QAT assistant. Its matrices are rounded to int8 at load, which only moves
guesses: the output is the target's own. Drafts per stream at 1, 2, 3, ... streams (`XEN_DRAFT_DEPTHS`): `6,4,3,2,2,2,1,1`
on the 26B-A4B; `7,3,1,1` on the 31B, whose int4 GEMMs read the weights again for every 8 rows of a step.

## Measured

Arc Pro B70, greedy, replies of 256 tokens, the server's own timings, one run each. The range is over four kinds of prompt
(prose lowest, maths highest). Several streams: the total, in brackets without the drafter; the 31B on one card has two slots: 86-99 (46) tok/s.

| | 26B-A4B, one card | 26B-A4B, two | 31B, one card | 31B, two |
| --- | --- | --- | --- | --- |
| Decode, one stream, no drafter | 88-89 tok/s | 133 tok/s | 24-25 tok/s | 46 tok/s |
| Decode, one stream, drafter | 140-234 tok/s | 199-367 tok/s | 47-101 tok/s | 83-180 tok/s |
| Decode, 4 streams | 315 (266) tok/s | 490 (417) tok/s | - | 236 (163) tok/s |
| Decode, 8 streams | 399 (346) tok/s | 706 (655) tok/s | - | 272 (270) tok/s |
| Prompt of 1K / 8K tokens | 4,053 / 3,786 tok/s | 6,246 / 6,234 tok/s | 982 / 933 tok/s | 1,880 / 1,744 tok/s |
| Prompt of 32K tokens (the 31B: 24K) | 2,649 tok/s | 4,596 tok/s | 736 tok/s | 1,388 tok/s |
| Prompt of 100K tokens | 1,440 tok/s | 2,689 tok/s | - | - |
| VRAM used per card at the preset, drafter included | 27.8 GiB | 19.9 GiB | 27.7 GiB | 23.1 GiB |

Against the model authors' code in fp32 (3,851 positions of mixed text, top 20 + tail), beside what the same code does in
bf16:

| | KL mean, prompt calls | KL mean, decode steps | KL mean, the authors' bf16 | top-1 equal (prompt calls) |
| --- | --- | --- | --- | --- |
| 26B-A4B, one card | 0.0192 | 0.0197 | 0.0265 | 91.79% |
| 26B-A4B, two cards | 0.0188 | 0.0185 | 0.0265 | 92.42% |
| 31B, one card | 0.0046 | 0.0064 | 0.0083 | 97.40% |
| 31B, two cards | 0.0059 | 0.0072 | 0.0083 | 97.61% |

Within one setup a row's logits have the same bits in prompt calls of any size, in a step alone or beside other streams, and
after rejected drafts: `build/xenithium-test-gemma4-model [CHECKPOINT]` checks it, on one card and then on two.

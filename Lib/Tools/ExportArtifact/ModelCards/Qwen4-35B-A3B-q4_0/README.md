---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
tags:
  - mila
  - qwen
  - moe
  - q4_0
  - quantized
library_name: mila
---

# Qwen4 35B-A3B — Q4_0 for Mila

Qwen's 35-billion-parameter mixture-of-experts model, packaged for
[Mila](https://github.com/ToddThomson/Mila) so that it runs on a single 16 GB graphics card. It holds a
conversation, thinks before it answers, and calls tools.

**About 46 GB to download.** It needs:

- Windows or Linux, and an NVIDIA GPU with 16 GB of memory
- 32 GB of system memory: up to 15 GB of it holds the part of the model that the card has no room for
- An SSD: part of the model is read from it as the model runs

It does not run on a Mac. It reads and writes text; images are not supported.

## Run it

From a terminal:

```
mila-store install qwen4-35b-a3b-q4_0
mila-chat --model qwen4-35b-a3b-q4_0
```

Inside `mila-chat`, `/model install qwen4-35b-a3b-q4_0` installs it and `/model load qwen4-35b-a3b-q4_0` loads
it. No account or token is needed.

## How fast it is

On an NVIDIA RTX 5060 Ti with 16 GB, it writes about 50 tokens a second, in a short conversation and in one of
64,000 tokens alike.

## How well it holds a long conversation

Facts planted in a conversation and asked for later, 480 questions over 12 conversations at each length, and
requests that need one exact tool call, 24 at each length, on the same card:

| Conversation length | Recalled exactly | Correct tool call |
|---|---|---|
| 16,384 tokens | 478 of 480 | 23 of 24 |
| 32,768 tokens | 480 of 480 | 24 of 24 |
| 65,536 tokens | 478 of 480 | 24 of 24 |
| 131,072 tokens | 468 of 480 | 24 of 24 |
| 229,376 tokens | 461 of 480 | 23 of 24 |
| 262,144 tokens | 461 of 480 | 24 of 24 |

The last row was measured with the 8-bit KV cache and the others with the 16-bit one. Mila Assistant and
`mila-chat` choose between them for your card.

Asked for a fact that was never in the conversation, it never made one up (96 asked at each length). Benchmark
scores against the original model are not yet measured.

## Files

| File | Purpose |
|---|---|
| `qwen4_35b_a3b_q4_0.safetensors` | Weights |
| `ngram_table.tf_layer_1.safetensors` | Weights read from the SSD as the model runs |
| `expert_ranking.safetensors` | Which experts to keep on the graphics card |
| `qwen4_35b_a3b_drafter_bf16.safetensors` | Draft model, which makes replies faster where it fits on the GPU beside the model |
| `qwen38_tokenizer.bin` | Tokenizer |
| `mila.json` | What the model is and can do, and each file's checksum |
| `LICENSE` | Apache License 2.0 |

## Format

The routed experts, most of the model's weights, are Q4_0: 4-bit values with one FP16 scale per group of 32. The
n-gram table is FP8. Everything else, attention, the shared expert and the draft model among it, stays BF16.

The files open in any safetensors reader, but loading them as a model requires Mila; `transformers`, vLLM and
llama.cpp cannot load them.

## Modifications from the base model

Per the Apache 2.0 requirement to state changes:

- The routed experts' weights quantized to Q4_0
- The n-gram table stored as FP8, in a file of its own
- The multi-token prediction layer stored in a file of its own, as the draft model
- Converted to Mila's safetensors layout, without the vision tower
- No fine-tuning, distillation, or other change to what the model learned

## License and attribution

Qwen4 35B-A3B is released by Qwen under the **Apache License 2.0**, and this derivative is distributed under the
same terms. See `LICENSE`.

Base model: `Qwen/Qwen4-35B-A3B`, © Qwen. This repository is not affiliated with or endorsed by Qwen.

# Mila weight quantization

Fits, encodes and gates a sub-4-bit weight quantization scheme, offline. Nothing here is
specific to one model family: it was written for the Qwen3.8-27B chassis
(`Specifications/Dnn/Models/Qwen/Qwen3.8.md`, section 8) and proven on a Llama 3.2 3B proxy, and the
scheme tables are the only part that knows which family it is looking at.

The gate is Phase 0 of that spec: fake-quantization experiments that must pass
IQ2_XXS-class generation quality before the sub-4-bit CUDA kernels are built. Results of
record live in the spec ("Phase 0 first results"); this file is how to reproduce them.

## Layout

| File | Holds |
|---|---|
| `formats.py` | grouping, the fake-quant level sets, k-means codebook fitting, the scheme tables |
| `fit.py` | activation calibration (`collect_importance`) and sequential GPTQ |
| `artifact.py` | Mila-named safetensors emission, shape checks, metadata |
| `evaluate.py` | perplexity, greedy generation and agreement, the synthetic self-test |
| `packing.py` | the packed-layout codec, and the C++ test fixture generator |
| `quality_gate.py` | the command line, and the orchestration that wires the above |
| `qwen_plan.py` | the Qwen 3.8 deployment allocation, as a per-tensor target table |
| `pack_qwen.py` | the layer-streamed Qwen 3.8 packer: calibrate, quantize, emit, audit |
| `streaming_safetensors.py` | a safetensors writer that never holds the artifact in memory |
| `decode_codebook.py` | the BF16 twin of a packed artifact, which `QwenModel.Codebook.Cuda.cpp` checks the packed path against |
| `calibration_text.py` | an instruct model's calibration text: tool calls, chat and prose, rendered through its chat template |
| `tool_name_probe.py` | whether an installed build calls each tool by its declared name; the probe sets the calibration text excludes |

`packing.py` is held to `Src/Dnn/Quantization/Weight/Packing/CodebookPacking.ixx`, which is the
normative statement of the layout; regenerate the fixture after any layout change:

```
python packing.py --emit-fixture ../../Tests/Dnn/Quantization/CodebookOracle.Fixture.h
```

## Environment

Runs in the Converters venv (`Lib/Tools/Converters/.venv` — Python 3.13, torch + CUDA,
transformers, `gguf`, `accelerate`). The proxy model is `meta-llama/Llama-3.2-3B-Instruct`
(HF cache); the baseline is `unsloth/Llama-3.2-3B-Instruct-GGUF` UD-IQ2_XXS.

The corpus directory (`corpus/`, gitignored) holds wikitext-2-raw `wiki.test.raw` and
`wiki.train.raw`, from the `ggml-org/ci` mirror on Hugging Face, and the sources of an
instruct model's calibration text, each in its own directory:
`hermes-function-calling-v1/func-calling.json` (`NousResearch/hermes-function-calling-v1`,
Apache-2.0), `ultrachat_200k/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet`
(`HuggingFaceH4/ultrachat_200k`, MIT) and `oasst1/train-00000-of-00001-b42a775f407cee45.parquet`
(`OpenAssistant/oasst1`, Apache-2.0, with its `LICENSE`). Code comes from files already on the
machine: the Python standard library's own source (PSF licence) and this repository.

## Calibration text for an instruct model

Wikitext is prose, and an instruct model is served conversations in its own chat template;
the 2.82-bit Qwen 3.8 build fitted on wikitext alone misnames tools (`Qwen3.8.md`).
`calibration_text.py` renders tool-call conversations and chat through the model's
template, mixes them with wikitext by token share, and interleaves the documents. It runs in
the Evaluation venv (`Lib/Tools/Evaluation/.venv`), which has the parquet reader and
bfcl-eval's data:

```
python calibration_text.py --hermes corpus/hermes-function-calling-v1/func-calling.json \
    --ultrachat corpus/ultrachat_200k/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet \
    --prose corpus/wiki.train.raw --output corpus/calibration_qwen38.txt
```

An agent's model also writes code, and the 2.82-bit build fitted on tool calls, chat and prose
alone drops closing brackets when it does (`Qwen3.8.md`). Code and chat in other languages are
added with their own sources; the run behind the code-calibrated build:

```
python calibration_text.py --hermes corpus/hermes-function-calling-v1/func-calling.json \
    --ultrachat corpus/ultrachat_200k/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet \
    --prose corpus/wiki.train.raw \
    --python-source <python>/Lib --repository-source <mila checkout> \
    --multilingual corpus/oasst1/train-00000-of-00001-b42a775f407cee45.parquet \
    --tool-share 0.30 --chat-share 0.20 --code-share 0.30 --multilingual-share 0.10 \
    --output corpus/calibration_qwen38_code.txt --held-out-code corpus/held_out_code_qwen38.txt
```

Code is rendered as an agent meets it -- the content of a `write_file` call, a file an
`open_file` call returns, a fenced block in a chat answer, a short shell script as a `terminal`
call -- two thirds from the standard library and a third from the repository's shell,
configuration and C++, `Lib/Tools/Evaluation` excluded. Files are split between calibration and
held-out before they are cut into pieces. Code draws from its own random generator, so the tool
and chat documents chosen are a subset of the earlier build's and its held-out files stay unseen.

It drops any document that names a tool of `tool_name_probe.py`'s probe sets, and any
conversation that asks a question BFCL asks, and refuses its output if a probed name
survives. Defaults: 600K tokens, half tool calls, 30% chat, the rest prose. Hermes's
structured-extraction records are not used: their calls are not valid JSON. The probe runs
against an installed build through the binding (the MIS venv has it):

```
python tool_name_probe.py Qwen3.8-27B-cb2-3 --device 1
```

## Modes

```
# Quantizer numerics on synthetic tensors, no model
python quality_gate.py --self-test

# A scheme vs the BF16 reference (same process, same probe)
python quality_gate.py --model meta-llama/Llama-3.2-3B-Instruct --scheme codebook \
    --calibrated --calib-text corpus/wiki.train.raw \
    --protect-first 2 --protect-last 2 \
    --eval-text corpus/wiki.test.raw --ppl-tokens 131072

# GPTQ error compensation over the codebook scheme
python quality_gate.py --model meta-llama/Llama-3.2-3B-Instruct --gptq \
    --calib-text corpus/wiki.train.raw --protect-first 2 --protect-last 2 \
    --eval-text corpus/wiki.test.raw --ppl-tokens 131072

# As above, additionally emitting the Mila artifact (safetensors; artifacts/ is
# gitignored). Every tensor is packed through packing.py and verified to
# dequantize bit-for-bit to the weights that entered the evaluated model.
python quality_gate.py --model meta-llama/Llama-3.2-3B-Instruct --gptq \
    --calib-text corpus/wiki.train.raw --protect-first 2 --protect-last 2 \
    --eval-text corpus/wiki.test.raw --ppl-tokens 131072 \
    --emit-artifact artifacts/llama32_3b_gptq_codebook.safetensors

# The pass line: a GGUF quantization through the identical probe
python quality_gate.py --model meta-llama/Llama-3.2-3B-Instruct \
    --gguf-file Llama-3.2-3B-Instruct-UD-IQ2_XXS.gguf \
    --eval-text corpus/wiki.test.raw --ppl-tokens 131072
```

```
# One codebook across the gate_proj/up_proj pair, as a Mila fc_gate_up artifact
# must carry. Costs 0.77%; see Qwen3.8.md "Mila's fused tensors". --emit-artifact
# turns this on by itself, because the fused tensor is otherwise inexpressible.
python quality_gate.py --model meta-llama/Llama-3.2-3B-Instruct --gptq \
    --fuse-gate-up-codebook \
    --calib-text corpus/wiki.train.raw --protect-first 2 --protect-last 2 \
    --eval-text corpus/wiki.test.raw --ppl-tokens 131072
```

## Packing Qwen 3.8

`quality_gate.py` is the research harness: it loads a whole model with `transformers` and
measures a scheme. `pack_qwen.py` is the production packer for the target model, and it
cannot work that way — the checkpoint is 51.8 GiB against 31.8 GB of RAM — so it holds one
decoder layer resident at a time and writes the artifact through `streaming_safetensors.py`.

```
# The control. Packs a small random Qwen model end to end and checks completeness,
# transform fidelity, and that quantization actually damaged the weights.
python pack_qwen.py --self-test

# Structural smoke test on real weights: the 4 layers the converter's fixture covers.
python pack_qwen.py --model Qwen/Qwen3.8-27B --max-layers 4 --samples 4 --seqlen 2048 \
    --calib-text corpus/wiki.train.raw --output artifacts/qwen38_l4_2p9bit.safetensors

# The full run, on the instruct calibration text above.
python pack_qwen.py --model Qwen/Qwen3.8-27B \
    --calib-text corpus/calibration_qwen38.txt \
    --output artifacts/qwen38_27b_2p9bit.safetensors

# Audit an artifact against the checkpoint, without regenerating it.
python pack_qwen.py --model Qwen/Qwen3.8-27B \
    --verify artifacts/qwen38_27b_2p9bit.safetensors

# The quality-first agentic allocation, fp4-cb3 (Qwen3.8.md section 5): only the FFN down and
# the DeltaNet q/k are fitted; every other role is written through for FP4 at export.
python pack_qwen.py --model Qwen/Qwen3.8-27B --recipe fp4-cb3 \
    --calib-text corpus/calibration_qwen38_code.txt \
    --output artifacts/qwen38_27b_fp4-cb3_fitted.safetensors
```

`--recipe` defaults to `cb2-3`; `--self-test` packs the small model at every recipe.

**What comes out is a fitted source, not the published model.** The step that finishes it
is the same one every other Mila model goes through, and it is minutes rather than an hour:

```
ExportArtifact artifacts/qwen38_27b_2p9bit.safetensors \
    artifacts/qwen38_27b_cb2-3.safetensors --quantization plan

ExportArtifact artifacts/qwen38_27b_fp4-cb3_fitted.safetensors \
    artifacts/qwen38_27b_fp4-cb3.safetensors --quantization fp4-cb3
```

It loads under the Section 5 plan -- the codes upload as they are, the FP4 roles quantize on
the way in -- and writes the device state back out. 15.09 GiB in, 11.05 GiB out, and nothing
in the result quantizes at load. Only the fit needs to happen here, because GPTQ's encode is
inseparable from it; everything else about the model is ordinary.

Measured on the 4070 at 4 samples x 2048 tokens: **46 s and 8.22 GiB peak per layer**, the
peak flat from layer 2 on. The full 64-layer run at 32 x 2048 extrapolates to **1.5-2 hours**;
most of a layer's cost is fixed (shard read, codebook fit, the compensated column walk) and
only the two calibration passes scale with sample count.

Run it on an otherwise idle card. 8.22 GiB against a 12 GiB display-attached device leaves
under 3 GiB, and a spill turns an hour into a day.

## What the fitted source contains

Mila-named tensors, in the safetensors container Mila reads. Per unprotected decoder
layer, seven tensors over two fused linears:

| Tensor | Policy | dtype and shape |
|---|---|---|
| `tf_layer_N.fc_gate_up.weight` | `PerGroupCodebook2<32>` | U8 `[2*inter, hidden/4]` |
| `tf_layer_N.fc_gate_up.weight_scale` | | F16 `[2*inter, hidden/32]` |
| `tf_layer_N.fc_gate_up.weight_codebook` | | F32 `[4]` |
| `tf_layer_N.fc_down.weight` | `PerGroupCodebook3<64>` | U8 `[hidden, inter/4]` |
| `tf_layer_N.fc_down.weight_scale` | | F16 `[hidden, inter/64]` |
| `tf_layer_N.fc_down.weight_codebook` | | F32 `[8]` |
| `tf_layer_N.fc_down.weight_high_plane` | | U8 `[hidden, inter/8]` |

Attention carries no codebook record. Mila fuses q/k/v into one `fc_qkv_proj` and the
Phase 0 research allocation puts q/k at cb8 and v at cb4 -- two formats in one tensor,
which one codebook cannot express. Section 8 step 5 settles it the other way: attention
and `lm_head` stay BF16 here and are packed to FP4 by the export above. **So the evaluated
model and the fitted source are not the same network** -- the perplexity a run reports covers
the research allocation, including quantized attention, while this file is the FFN subset.

Names come from the converter's map (`Tools/Converters/common.py`), so the packer and the
BF16 converter cannot disagree about what fuses. Shapes are checked against what
`Linear::initializeParameters` allocates before anything is written.

## Rules that keep the numbers honest

- Publish wikitext numbers only. The built-in short probe flatters (~2.45x where the
  corpus says ~2.99x).
- Always pass `--calib-text` with held-out text; calibrating on the eval text inflates
  results and the harness warns when it happens.
- The perplexity ratio (candidate / BF16 reference, same probe, same code path) is the
  comparison unit, never absolute perplexity.
- Compare arms built by the SAME harness. Changing the fit changes how many draws the
  RNG makes, so a number from an earlier build is not a baseline -- run both arms back to
  back at matched settings and read only the delta.
- Runs are deterministic and must stay that way. Before `enforce_determinism()` the same
  configuration returned ratios spanning 1.792 to 1.915 (sigma 2.7%), which is wider than
  most effects worth measuring. If a change makes the harness non-reproducible, that is a
  defect in the change, not a cost of doing business.
- Needs a 12 GiB card. Reserved memory climbs across the layer walk and spills into shared
  memory near the end without the per-layer `empty_cache()`; a spilled pass still completes
  but crawls.

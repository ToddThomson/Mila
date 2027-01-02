# Library architecture

How the library is put together. Paths that start at `Components/`, `Compute/` or `Models/` are under `Lib/Src/Dnn/`.
Two rules every operation keeps are in the root [`CLAUDE.md`](../../CLAUDE.md), *Quantization Pipeline*: the scratch
buffer is fetched at `forward()` time, and a decode step is a pure function of device memory.

## Compile-Time Type Axes

Every component and operation is templated on independent axes:

- **`TDeviceType`** (`DeviceType::Cuda` and `DeviceType::Metal`, the two compute backends; `DeviceType::Cpu` is the host, with memory and tensor ops but no compute operations since 2026-10-11; `DeviceType::Rocm` is a device scaffold with no operations) — determines memory resource and kernel dispatch.
- **`TPrecision`** (`TensorDataType::FP32`, `BF16`, etc.) — activation input and compute type. BF16 is CUDA's reduced-precision target, and FP16 is not used there. **Metal runs FP16 on every chip**, until a measurement shows which chips have native BF16; there is no FP32 model path on Metal (`Specifications/Dnn/Compute/Devices/Metal/MetalBackend.md` 3.2). **The part of a model that reads pictures is BF16 on every device**, whatever its decoder computes in, and the network holds it beside its components rather than among them (`Gemma4Modality.md` 5.3).
- **`TWeightQuantization`** (on `Linear` only) — compile-time weight quantization policy. Defaults to `NoWeightQuant`. Setting `PerChannelFp8<>`, `PerGroupFp4<128>` or a codebook policy selects the storage format the weights must already carry — no runtime config object.

## Operation Dispatch — OperationTraits

Components resolve their concrete operation type at compile time via:

```cpp
using OpType = typename Compute::OperationTraits<
    Compute::OperationType::LinearOp,
    TDeviceType, TComputePrecision, TWeightQuantization>::type;
```

The `OperationTraits` primary template is in `Compute/Operations/OperationTraits.Template.ixx`. Specializations live in `Devices/Cuda/Operations/OperationTraits.Cuda.ixx` (`:Cuda` partition) and `Devices/Metal/Operations/OperationTraits.Metal.ixx` (`:Metal`), both under `Compute/`. **Metal has every weight and cache format CUDA's components use** (`MetalBackend.md` 1, with its short list of exceptions), and in v0.21.0 the Mac has full parity with Windows, not labelled experimental: Llama and Gemma 4 12B (with its drafter) run whole today; Qwen 3.8 whole, the Gemma 26B-A4B and decode replay on Metal are `BACKLOG.md` work, the first two needing a Mac with more than 16 GB to test. `MetalBackend.md`'s status line is the current word. A missing specialization is a **hard compile error**, not a runtime miss. The old `OperationRegistry` string-keyed runtime dispatch is retired (`Mila.ixx`).

`Linear` is the canonical reference implementation of the full dispatch pattern.

## Component Lifecycle

Each component owns its parameters and gradients. Composition is explicit with no shared global state, and `IExecutionContext*` is passed at construction.

Operations derive directly from `Operation`. The `UnaryOperation` / `BinaryOperation` / `PairedOperation` intermediate bases are gone.

## Model Entry Points

- `<Family>Model::planDeployment(path, request)` decides how the model runs on a device -- context length, prefill chunk -- from one reading of it, returning ranked plans or a refusal; `load(path, plan)` executes exactly that plan, and `load(path, config, device_id)` is the fully fixed request, refused when it does not fit. The planner lives in `Lib/Src/Deployment/` (`Mila::Deployment`), beside `Dnn/` rather than in it: a deployment is not a model. See `Specifications/Deployment/Deployment.md`. One per family: Gemma, Llama, Qwen (Gpt keeps its own `load`).
- The dispatch is `Models/QuantizationDispatch.ixx`. It keys on `LanguageModelConfig`'s own enum — **never on an app's type.** `ChatConfig` lives in Chat and `Lib/Src` must not know it exists.
- All use a two-phase KV-cache: prefill (full sequence) + decode (one token at a time, outer_size == 1).

## Quantization Pipeline

Weight quantization is offline: `Tools/ExportArtifact` produces pre-quantized safetensors weights that declare their policy in `__metadata__["mila_quantization"]`, a load refuses weights whose policy is not the compiled one, and `Linear::loadParameter` uploads packed bytes directly. Sub-4-bit codebook formats have no other path — their tables are fitted offline against calibration data by `Tools/Quantization`, and `ExportArtifact` is the only writer. Design of record: `Specifications/Dnn/Quantization/Quantization.md`.

Quantize-on-load is a **supported user path** for FP8 and FP4 (decided 2026-09-14): it runs full-precision weights nobody has exported, and it is the exporter's own engine. Converters always write BF16; `Linear::loadParameter` branches on the stored dtype and calls `operation_->quantize()`. Published models are still exported pre-quantized. Its staging buffer belongs to the load, not to the forward scratch — see `Quantization.md` *Load Pipeline* for that and the per-format kernel detail.

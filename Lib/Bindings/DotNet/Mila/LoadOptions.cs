namespace Mila;

/// <summary>How <see cref="Model.FromStore"/> runs a model on the device.</summary>
public sealed record LoadOptions
{
    /// <summary>Tokens the model holds, prompt and reply together; null for the longest the device can hold.</summary>
    public long? ContextLength { get; init; }

    /// <summary>The CUDA ordinal, as <see cref="CudaDevice.Index"/> reports it.</summary>
    public int DeviceIndex { get; init; }

    /// <summary>
    /// "auto", "bf16" or "fp8", which holds the context in half the memory; null for "auto", which takes FP8 for a model
    /// that needs it to hold a long context on this device, or runs faster with it.
    /// </summary>
    public string? KvCache { get; init; }
}

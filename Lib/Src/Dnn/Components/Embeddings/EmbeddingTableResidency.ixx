/**
 * @file EmbeddingTableResidency.ixx
 * @brief Where an embedding table's bytes live: the device's memory, host memory read across the bus, or a file.
 */

export module Dnn.Components.EmbeddingTableResidency;

namespace Mila::Dnn
{
    /**
     * @brief Where the embedding table's bytes live.
     *
     * Device is what every other parameter in the tree does and stays the default.
     * Host places the table in pinned host memory, which is device-addressable under
     * unified virtual addressing, so the gather kernel reads rows across PCIe and is
     * unchanged -- the table simply costs no VRAM. It is worth doing only for a table
     * large enough to matter and only because a lookup is a gather and never a
     * multiply: the traffic is one row per token, not one pass per matrix. It means
     * something only on a device whose memory is separate from the host's
     * (DeviceTypeTraits::memory_separate_from_host).
     *
     * See Specifications/Dnn/Models/Qwen/Qwen3.8.md section 5, which spends this on 1.271 B parameters
     * (2.37 GiB) to bring a 27B model inside a 12 GiB card.
     *
     * File leaves the table in its file, memory-mapped: the host reads the rows a chunk
     * names into a staging buffer, and the operating system's page cache is the only
     * residency. It is for a table larger than host memory can spare -- Qwen 4 35B-A3B's
     * n-gram table, 20.5 GB at FP8 (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 5.1) -- and only
     * NgramEmbedding offers it.
     */
    export enum class EmbeddingTableResidency
    {
        Device,
        Host,
        File
    };
}

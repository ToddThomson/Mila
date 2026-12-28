# ============================================================================
# File: common.py
# Common utilities for weight conversion
# ============================================================================

import os
import struct
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, BinaryIO
import json


# ============================================================================
# HuggingFace -> Mila tensor name map
# ============================================================================

@dataclass(frozen=True)
class TensorMapping:
    """
    One Mila tensor and the HuggingFace tensors it is built from.

    `sources` carries more than one name wherever Mila fuses projections that
    HuggingFace keeps separate; they concatenate along dim 0 in the order given,
    which is the layout the consuming component expects (SwiGLU reads
    fc_gate_up as [gate | up], GQA reads fc_qkv_proj as [Q | K | V]).

    `is_linear` marks a Linear weight rather than a norm or an embedding. The
    converter does not need the distinction -- it writes every tensor the same
    way -- but a quantizing packer does, since only Linear weights are weight
    quantization targets.

    `transform` names the rearrangement between the sources and the Mila tensor,
    for the families where concatenation is not the whole story; `rows` is the
    half-open row range the row-selecting transforms take. Both are applied by
    apply_transform, so a packer rearranges exactly as the converter does.
    """
    mila: str
    sources: Tuple[str, ...]
    is_linear: bool = False
    transform: str = 'concat'
    rows: Tuple[int, int] = None


# Emitted before the layers.
LLAMA_PRE_LAYER_TENSORS: Tuple[TensorMapping, ...] = (
    TensorMapping('temb.wte', ('model.embed_tokens.weight',)),
)

# Emitted once per layer, with '{i}' resolved by expand_llama_tensor_map.
#
# HF names the two norms 'layernorm' historically even though the implementation
# is LlamaRMSNorm. No transposition is needed anywhere: HF nn.Linear is already
# [out, in], which is Mila's convention. There is no positional embedding tensor
# (RoPE is computed) and no attention or MLP bias.
LLAMA_LAYER_TENSORS: Tuple[TensorMapping, ...] = (
    TensorMapping(
        'tf_layer_{i}.rmsn_1.weight',
        ('model.layers.{i}.input_layernorm.weight',)),
    TensorMapping(
        'tf_layer_{i}.fc_qkv_proj.weight',
        ('model.layers.{i}.self_attn.q_proj.weight',
         'model.layers.{i}.self_attn.k_proj.weight',
         'model.layers.{i}.self_attn.v_proj.weight'),
        is_linear=True),
    TensorMapping(
        'tf_layer_{i}.fc_out_proj.weight',
        ('model.layers.{i}.self_attn.o_proj.weight',),
        is_linear=True),
    TensorMapping(
        'tf_layer_{i}.rmsn_2.weight',
        ('model.layers.{i}.post_attention_layernorm.weight',)),
    TensorMapping(
        'tf_layer_{i}.fc_gate_up.weight',
        ('model.layers.{i}.mlp.gate_proj.weight',
         'model.layers.{i}.mlp.up_proj.weight'),
        is_linear=True),
    TensorMapping(
        'tf_layer_{i}.fc_down.weight',
        ('model.layers.{i}.mlp.down_proj.weight',),
        is_linear=True),
)

# Emitted after the layers. lm_head is written explicitly even when the model
# ties it to the embedding, so Mila's loader needs no tying logic; a caller must
# substitute 'model.embed_tokens.weight' when 'lm_head.weight' is absent from
# the state dict (Llama 3.2 1B/3B tie, Llama 3.1 8B does not).
LLAMA_POST_LAYER_TENSORS: Tuple[TensorMapping, ...] = (
    TensorMapping('rmsn_final.weight', ('model.norm.weight',)),
    TensorMapping('lm_head.weight', ('lm_head.weight',), is_linear=True),
)


def expand_llama_tensor_map(num_layers: int) -> List[TensorMapping]:
    """
    The full HF -> Mila map for a Llama model, with layer indices resolved.

    Sequence order is the order a converter emits, and is kept stable so that a
    rewritten converter can be checked byte-for-byte against an artifact it
    produced earlier. It is not semantic: the MILA container's index carries an
    explicit offset per tensor, and the safetensors writer orders the data
    region itself.
    """
    mappings: List[TensorMapping] = list(LLAMA_PRE_LAYER_TENSORS)

    for i in range(num_layers):
        for mapping in LLAMA_LAYER_TENSORS:
            mappings.append(TensorMapping(
                mapping.mila.format(i=i),
                tuple(source.format(i=i) for source in mapping.sources),
                mapping.is_linear))

    mappings.extend(LLAMA_POST_LAYER_TENSORS)

    return mappings


# ============================================================================
# HuggingFace -> Mila tensor name map: Qwen 3.8
# ============================================================================
#
# Two block kinds alternate (3 Gated DeltaNet : 1 full attention at the published
# `full_attention_interval` of 4), so the per-layer map is chosen per layer rather
# than repeated. '{p}' is the checkpoint's prefix for the text model, which differs
# between the text-only and the conditional-generation packagings; the caller
# resolves it once and every source name is formatted with it.
#
# Three of these mappings rearrange rather than concatenate, and each is a contract
# stated in the consuming block's header rather than a convenience here:
#
#  1. `q_proj` is DOUBLE width and interleaved per head, [q_h0 | gate_h0 | q_h1 | ...],
#     because the reference views it as [..., heads, 2 * head_dim] and chunks the last
#     axis. QwenAttentionBlock's fused projection is [query | gate | key | value] with
#     query and gate as CONTIGUOUS halves, so the query projection is de-interleaved
#     before the three sources concatenate.
#  2. `in_proj_qkv` fuses DeltaNet q, k and v into one [2*key_dim + value_dim] tensor.
#     Mila takes it as two projections -- [q|k] and [v] -- because one tensor cannot
#     carry two storage policies and the precision plan puts q/k a half step above v.
#  3. `conv1d.weight` is split on the same boundary, and drops its singleton axis
#     ([channels, 1, kernel] -> [channels, kernel]). The split is exact rather than an
#     approximation: the convolution is depthwise, so no channel ever reads another.

QWEN_PRE_LAYER_TENSORS: Tuple[TensorMapping, ...] = (
    TensorMapping('temb.wte', ('{p}embed_tokens.weight',)),
)

# The full-attention layers. QK-norm is not a config field in this architecture --
# it is unconditional in the reference and visible only in the tensor names.
QWEN_ATTENTION_LAYER_TENSORS: Tuple[TensorMapping, ...] = (
    TensorMapping(
        'tf_layer_{i}.input_norm.weight',
        ('{p}layers.{i}.input_layernorm.weight',)),
    TensorMapping(
        'tf_layer_{i}.fc_qkv_proj.weight',
        ('{p}layers.{i}.self_attn.q_proj.weight',
         '{p}layers.{i}.self_attn.k_proj.weight',
         '{p}layers.{i}.self_attn.v_proj.weight'),
        is_linear=True, transform='gated_qkv'),
    TensorMapping(
        'tf_layer_{i}.q_norm.weight',
        ('{p}layers.{i}.self_attn.q_norm.weight',)),
    TensorMapping(
        'tf_layer_{i}.k_norm.weight',
        ('{p}layers.{i}.self_attn.k_norm.weight',)),
    TensorMapping(
        'tf_layer_{i}.fc_o_proj.weight',
        ('{p}layers.{i}.self_attn.o_proj.weight',),
        is_linear=True),
)

# The Gated DeltaNet layers. A_log and dt_bias belong to the delta rule itself: it
# derives the decay and the forget gate from them rather than taking g and beta from
# the block, so they load into the GatedDeltaRule component, not into a projection.
QWEN_DELTANET_LAYER_TENSORS: Tuple[TensorMapping, ...] = (
    TensorMapping(
        'tf_layer_{i}.input_norm.weight',
        ('{p}layers.{i}.input_layernorm.weight',)),
    TensorMapping(
        'tf_layer_{i}.fc_in_proj_qk.weight',
        ('{p}layers.{i}.linear_attn.in_proj_qkv.weight',),
        is_linear=True, transform='rows'),
    TensorMapping(
        'tf_layer_{i}.fc_in_proj_v.weight',
        ('{p}layers.{i}.linear_attn.in_proj_qkv.weight',),
        is_linear=True, transform='rows'),
    TensorMapping(
        'tf_layer_{i}.fc_in_proj_z.weight',
        ('{p}layers.{i}.linear_attn.in_proj_z.weight',),
        is_linear=True),
    TensorMapping(
        'tf_layer_{i}.fc_in_proj_a.weight',
        ('{p}layers.{i}.linear_attn.in_proj_a.weight',),
        is_linear=True),
    TensorMapping(
        'tf_layer_{i}.fc_in_proj_b.weight',
        ('{p}layers.{i}.linear_attn.in_proj_b.weight',),
        is_linear=True),
    TensorMapping(
        'tf_layer_{i}.conv_qk.weight',
        ('{p}layers.{i}.linear_attn.conv1d.weight',),
        transform='conv_rows'),
    TensorMapping(
        'tf_layer_{i}.conv_v.weight',
        ('{p}layers.{i}.linear_attn.conv1d.weight',),
        transform='conv_rows'),
    TensorMapping(
        'tf_layer_{i}.delta_rule.A_log',
        ('{p}layers.{i}.linear_attn.A_log',)),
    TensorMapping(
        'tf_layer_{i}.delta_rule.dt_bias',
        ('{p}layers.{i}.linear_attn.dt_bias',)),
    TensorMapping(
        'tf_layer_{i}.norm_gate.weight',
        ('{p}layers.{i}.linear_attn.norm.weight',)),
    TensorMapping(
        'tf_layer_{i}.fc_out_proj.weight',
        ('{p}layers.{i}.linear_attn.out_proj.weight',),
        is_linear=True),
)

# The SwiGLU feed-forward half, identical on both block kinds -- `intermediate_size`
# is one scalar in the config and is confirmed uniform in every shard header.
QWEN_FEEDFORWARD_TENSORS: Tuple[TensorMapping, ...] = (
    TensorMapping(
        'tf_layer_{i}.post_attn_norm.weight',
        ('{p}layers.{i}.post_attention_layernorm.weight',)),
    TensorMapping(
        'tf_layer_{i}.fc_gate_up.weight',
        ('{p}layers.{i}.mlp.gate_proj.weight',
         '{p}layers.{i}.mlp.up_proj.weight'),
        is_linear=True),
    TensorMapping(
        'tf_layer_{i}.fc_down.weight',
        ('{p}layers.{i}.mlp.down_proj.weight',),
        is_linear=True),
)

# lm_head is a top-level tensor rather than a member of the text model, and Qwen 3.8
# is UNTIED, so it is always present and always written.
QWEN_POST_LAYER_TENSORS: Tuple[TensorMapping, ...] = (
    TensorMapping('rmsn_final.weight', ('{p}norm.weight',)),
    TensorMapping('lm_head.weight', ('lm_head.weight',), is_linear=True),
)


def expand_qwen_tensor_map(num_layers: int, full_attention_interval: int,
                           key_dim: int, value_dim: int,
                           prefix: str = 'model.') -> List[TensorMapping]:
    """
    The full HF -> Mila map for a Qwen 3.8 model, with layer indices, the checkpoint
    prefix, and the DeltaNet row splits resolved.

    The row ranges are computed here rather than declared, so the split follows the
    geometry the checkpoint actually has: the reference splits in_proj_qkv as
    [key_dim, key_dim, value_dim], which puts the [q|k] pair in the first 2*key_dim
    rows and v in the rest.
    """
    qk_rows = (0, 2 * key_dim)
    v_rows = (2 * key_dim, 2 * key_dim + value_dim)

    split_rows = {
        'fc_in_proj_qk': qk_rows,
        'conv_qk': qk_rows,
        'fc_in_proj_v': v_rows,
        'conv_v': v_rows,
    }

    def resolve(mapping: TensorMapping, i: int) -> TensorMapping:
        mila = mapping.mila.format(i=i)
        rows = mapping.rows

        if mapping.transform in ('rows', 'conv_rows'):
            rows = split_rows[mila.split('.')[1]]

        return TensorMapping(
            mila,
            tuple(source.format(i=i, p=prefix) for source in mapping.sources),
            mapping.is_linear,
            mapping.transform,
            rows)

    mappings: List[TensorMapping] = [resolve(m, 0) for m in QWEN_PRE_LAYER_TENSORS]

    for i in range(num_layers):
        is_full_attention = ((i + 1) % full_attention_interval) == 0
        mixer = QWEN_ATTENTION_LAYER_TENSORS if is_full_attention else QWEN_DELTANET_LAYER_TENSORS

        for mapping in list(mixer) + list(QWEN_FEEDFORWARD_TENSORS):
            mappings.append(resolve(mapping, i))

    mappings.extend(resolve(m, 0) for m in QWEN_POST_LAYER_TENSORS)

    return mappings


def apply_transform(mapping: TensorMapping, sources: List, head_dim: int = 0):
    """
    Build one Mila tensor from its HuggingFace sources.

    `sources` are torch tensors in map order. `head_dim` is required only by the
    'gated_qkv' transform, which is the one rearrangement that needs to know how the
    rows are grouped.
    """
    import torch

    if mapping.transform == 'concat':
        return sources[0] if len(sources) == 1 else torch.cat(sources, dim=0)

    if mapping.transform == 'rows':
        start, stop = mapping.rows

        return sources[0][start:stop]

    if mapping.transform == 'conv_rows':
        start, stop = mapping.rows

        # [channels, 1, kernel] -> [channels, kernel]: the singleton is torch's
        # depthwise-Conv1d input-group axis and has no counterpart in CausalConv1d.
        return sources[0][start:stop].reshape(stop - start, sources[0].shape[-1])

    if mapping.transform == 'gated_qkv':
        query_gate, key, value = sources

        if head_dim <= 0:
            raise ValueError("the 'gated_qkv' transform needs head_dim")

        # Rows run [head][query|gate][within-head]; the two halves are wanted whole.
        in_features = query_gate.shape[1]
        per_head = query_gate.reshape(-1, 2, head_dim, in_features)
        query = per_head[:, 0].reshape(-1, in_features)
        gate = per_head[:, 1].reshape(-1, in_features)

        return torch.cat([query, gate, key, value], dim=0)

    raise ValueError(f"unknown transform '{mapping.transform}' for {mapping.mila}")


class MilaWeightWriter:
    """
    Writes weights in Mila's binary format.
    
    Format:
        [Header]
        - magic: uint32 (0x4D494C41 = "MILA")
        - version: uint32 (1)
        - num_tensors: uint32
        - metadata_size: uint32
        [Metadata JSON]
        - Architecture config as JSON string
        [Tensor Index]
        - For each tensor:
            - name_length: uint32
            - name: char[name_length]
            - dtype: uint32 (0=float32, 1=float16, 2=bfloat16, 3=int32, 4=uint8)
            - ndim: uint32
            - shape: uint32[ndim]
            - offset: uint64 (byte offset to tensor data)
            - nbytes: uint64
        [Tensor Data]
        - Raw tensor bytes (all tensors concatenated)
    """
    
    MAGIC = 0x4D494C41  # "MILA"
    VERSION = 1
    
    DTYPE_MAP = {
        'float32': 0,
        'float16': 1,
        'bfloat16': 2,
        'int32': 3,
        'uint8': 4,
    }
    
    def __init__(self, output_path: Path):
        self.output_path = Path(output_path)
        self.tensors: List[Tuple[str, np.ndarray]] = []
        self.metadata: Dict = {}
    
    def set_metadata(self, metadata: Dict):
        """Set architecture metadata (config, hyperparameters, etc.)"""
        self.metadata = metadata
    
    def add_tensor(self, name: str, data: np.ndarray):
        """Add a tensor to be written"""
        self.tensors.append((name, data))
    
    def write(self):
        """Write all tensors to binary file"""
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(self.output_path, 'wb') as f:
            # Write header
            self._write_header(f)
            
            # Write metadata
            metadata_bytes = json.dumps(self.metadata, indent=2).encode('utf-8')
            f.write(struct.pack('I', len(metadata_bytes)))
            f.write(metadata_bytes)
            
            # Calculate tensor offsets
            index_start = f.tell()
            index_size = sum(
                4 + len(name) + 4 + 4 + 4*len(data.shape) + 8 + 8
                for name, data in self.tensors
            )
            data_start = index_start + index_size
            
            # Write tensor index
            current_offset = data_start
            tensor_info = []
            for name, data in self.tensors:
                dtype_code = self._get_dtype_code(data.dtype)
                nbytes = data.nbytes
                
                # Write index entry
                f.write(struct.pack('I', len(name)))
                f.write(name.encode('utf-8'))
                f.write(struct.pack('I', dtype_code))
                f.write(struct.pack('I', len(data.shape)))
                f.write(struct.pack('I' * len(data.shape), *data.shape))
                f.write(struct.pack('Q', current_offset))
                f.write(struct.pack('Q', nbytes))
                
                tensor_info.append((current_offset, data))
                current_offset += nbytes
            
            # Write tensor data
            for offset, data in tensor_info:
                assert f.tell() == offset, f"Offset mismatch: expected {offset}, got {f.tell()}"
                data.tofile(f)
        
        print(f"Wrote {len(self.tensors)} tensors to {self.output_path}")
        print(f"File size: {self.output_path.stat().st_size / 1024**2:.2f} MB")
    
    def _write_header(self, f: BinaryIO):
        """Write file header"""
        f.write(struct.pack('I', self.MAGIC))
        f.write(struct.pack('I', self.VERSION))
        f.write(struct.pack('I', len(self.tensors)))
    
    def _get_dtype_code(self, dtype) -> int:
        """Convert numpy dtype to Mila dtype code"""
        dtype_str = str(dtype)
        if 'float32' in dtype_str:
            return self.DTYPE_MAP['float32']
        elif 'float16' in dtype_str:
            return self.DTYPE_MAP['float16']
        elif dtype == np.uint16:  # bfloat16 stored as uint16
            return self.DTYPE_MAP['bfloat16']
        elif 'int32' in dtype_str:
            return self.DTYPE_MAP['int32']
        else:
            raise ValueError(f"Unsupported dtype: {dtype}")


class MilaStreamingWeightWriter:
    """
    Writes the same container as MilaWeightWriter without ever holding the model.

    MilaWeightWriter keeps every tensor in a list until write(); at 27B that is 54 GB
    of host memory against 32 GB of RAM, so a large model has to be written a tensor
    at a time. The index sits at the FRONT of the file and carries an explicit offset
    per tensor, so every offset must be known before the first data byte is written:
    declare() takes the name, dtype and shape a tensor WILL have, and write() supplies
    the bytes, in declaration order.

    Declared shapes are checked against what arrives. That check is the reason this
    class validates rather than trusts: a wrong shape would otherwise be discovered by
    Mila as an unexplained offset, hours into a conversion.

    The bytes go to a `.partial` file beside the output, renamed over it once every tensor is
    written, so a conversion that dies never leaves an incomplete file under the output's name.
    """

    def __init__(self, output_path: Path):
        self.output_path = Path(output_path)
        self.partial_path = self.output_path.with_name(self.output_path.name + '.partial')
        self.entries: List[Tuple[str, str, Tuple[int, ...]]] = []
        self.metadata: Dict = {}
        self._file: BinaryIO = None
        self._offsets: List[int] = []
        self._written = 0

    def set_metadata(self, metadata: Dict):
        """Set architecture metadata (config, hyperparameters, etc.)"""
        self.metadata = metadata

    def declare(self, name: str, dtype: str, shape: Tuple[int, ...]):
        """Declare a tensor. Every declaration must happen before the first write."""
        if self._file is not None:
            raise RuntimeError('MilaStreamingWeightWriter: declare() after the index was written')

        if dtype not in MilaWeightWriter.DTYPE_MAP:
            raise ValueError(f'Unsupported dtype: {dtype}')

        self.entries.append((name, dtype, tuple(int(d) for d in shape)))

    def total_data_bytes(self) -> int:
        """Payload size the declarations imply -- known before anything is written."""
        return sum(_dtype_size(dtype) * _element_count(shape)
                   for _, dtype, shape in self.entries)

    def __enter__(self):
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.partial_path, 'wb')

        f = self._file
        f.write(struct.pack('I', MilaWeightWriter.MAGIC))
        f.write(struct.pack('I', MilaWeightWriter.VERSION))
        f.write(struct.pack('I', len(self.entries)))

        metadata_bytes = json.dumps(self.metadata, indent=2).encode('utf-8')
        f.write(struct.pack('I', len(metadata_bytes)))
        f.write(metadata_bytes)

        index_start = f.tell()
        index_size = sum(4 + len(name) + 4 + 4 + 4 * len(shape) + 8 + 8
                         for name, _, shape in self.entries)
        offset = index_start + index_size

        for name, dtype, shape in self.entries:
            nbytes = _dtype_size(dtype) * _element_count(shape)

            f.write(struct.pack('I', len(name)))
            f.write(name.encode('utf-8'))
            f.write(struct.pack('I', MilaWeightWriter.DTYPE_MAP[dtype]))
            f.write(struct.pack('I', len(shape)))
            f.write(struct.pack('I' * len(shape), *shape))
            f.write(struct.pack('Q', offset))
            f.write(struct.pack('Q', nbytes))

            self._offsets.append(offset)
            offset += nbytes

        return self

    def write(self, name: str, data: np.ndarray):
        """Write one declared tensor's bytes. Order and shape must match declare()."""
        if self._written >= len(self.entries):
            raise RuntimeError(f'MilaStreamingWeightWriter: unexpected tensor {name}')

        expected_name, expected_dtype, expected_shape = self.entries[self._written]

        if name != expected_name:
            raise RuntimeError(f'MilaStreamingWeightWriter: expected {expected_name}, got {name}')

        if tuple(data.shape) != expected_shape:
            raise RuntimeError(
                f'{name}: declared shape {expected_shape}, got {tuple(data.shape)}')

        if data.dtype != _expected_numpy_dtype(expected_dtype):
            raise RuntimeError(f'{name}: declared {expected_dtype}, got {data.dtype}')

        if self._file.tell() != self._offsets[self._written]:
            raise RuntimeError(
                f'{name}: offset mismatch -- expected {self._offsets[self._written]}, '
                f'at {self._file.tell()}')

        data.tofile(self._file)
        self._written += 1

    def __exit__(self, exc_type, exc, traceback):
        self._file.close()
        self._file = None

        if exc_type is not None:
            self.partial_path.unlink()
            return False

        if self._written != len(self.entries):
            self.partial_path.unlink()
            raise RuntimeError(
                f'MilaStreamingWeightWriter: declared {len(self.entries)} tensors, '
                f'wrote {self._written}')

        os.replace(self.partial_path, self.output_path)

        print(f'Wrote {self._written} tensors to {self.output_path}')
        print(f'File size: {self.output_path.stat().st_size / 1024**3:.2f} GiB')

        return False


class ShardedCheckpoint:
    """Read-only view of a sharded safetensors checkpoint.

    Shapes come from the shard headers, which cost one small read each -- so the whole
    output index can be declared before any tensor data is touched. Shared by every
    converter that streams a checkpoint larger than host memory.

    A tensor is read at its offset, never through a mapping of its shard: safe_open maps the
    whole file, which Windows refused for a 49.9 GB shard.
    """

    def __init__(self, root: Path):
        self.root = Path(root)
        index_path = self.root / 'model.safetensors.index.json'

        if index_path.exists():
            weight_map = json.loads(index_path.read_text(encoding='utf-8'))['weight_map']
        else:
            # Single-shard checkpoint: no index file is written for one file.
            weight_map = {name: 'model.safetensors'
                          for name in shard_header(self.root / 'model.safetensors')}

        self.weight_map = weight_map
        self.shapes = {}
        self.dtypes = {}
        self._ranges = {}

        for shard in sorted(set(weight_map.values())):
            data_start = shard_data_start(self.root / shard)

            for name, entry in shard_header(self.root / shard).items():
                begin, end = entry['data_offsets']

                self.shapes[name] = tuple(entry['shape'])
                self.dtypes[name] = entry['dtype']
                self._ranges[name] = (data_start + begin, end - begin)

    def shape(self, name: str):
        if name not in self.shapes:
            raise KeyError(f"expected tensor '{name}' not in the checkpoint")

        return self.shapes[name]

    def tensor(self, name: str):
        offset, nbytes = self._ranges[name]

        with open(self.root / self.weight_map[name], 'rb') as f:
            return self._read(f, name, offset, nbytes).reshape(self.shapes[name])

    def rows(self, name: str, row_ids):
        """Only the named rows of a 2-D tensor -- an embedding table need not be materialized."""
        import torch

        offset, nbytes = self._ranges[name]
        count = self.shapes[name][0]
        row_bytes = nbytes // count
        rows = []

        with open(self.root / self.weight_map[name], 'rb') as f:
            for i in map(int, row_ids):
                if not 0 <= i < count:
                    raise IndexError(f'{name} has {count} rows; row {i} was asked for')

                rows.append(self._read(f, name, offset + i * row_bytes, row_bytes))

        return torch.stack(rows).reshape(len(rows), *self.shapes[name][1:])

    def _read(self, f: BinaryIO, name: str, offset: int, nbytes: int):
        """nbytes of `name` from the file, as a flat tensor of its dtype."""
        import torch

        dtype = {'BF16': torch.bfloat16, 'F16': torch.float16, 'F32': torch.float32, 'F64': torch.float64,
                 'I8': torch.int8, 'U8': torch.uint8, 'I16': torch.int16, 'I32': torch.int32,
                 'I64': torch.int64, 'BOOL': torch.bool}[self.dtypes[name]]

        if nbytes == 0:
            return torch.empty(0, dtype=dtype)

        data = bytearray(nbytes)
        f.seek(offset)

        if f.readinto(data) != nbytes:
            raise EOFError(f"'{name}' ends past the end of its file")

        return torch.frombuffer(data, dtype=dtype)

    def state_dict_for(self, prefix: str):
        """Every tensor under `prefix`, keyed relative to it."""
        return {name[len(prefix):]: self.tensor(name)
                for name in self.weight_map if name.startswith(prefix)}

    def names(self):
        return set(self.weight_map)


def shard_data_start(path: Path) -> int:
    """Where a safetensors file's tensor data begins; its header's offsets count from there."""
    with open(path, 'rb') as f:
        return 8 + struct.unpack('<Q', f.read(8))[0]


def shard_header(path: Path):
    """The safetensors header: an 8-byte length, then that many bytes of JSON."""
    with open(path, 'rb') as f:
        length = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(length))

    header.pop('__metadata__', None)

    return header


def _element_count(shape: Tuple[int, ...]) -> int:
    count = 1

    for dim in shape:
        count *= int(dim)

    return count


def _dtype_size(dtype: str) -> int:
    return {'float32': 4, 'int32': 4, 'uint8': 1}.get(dtype, 2)


def _expected_numpy_dtype(dtype: str):
    """The numpy dtype a Mila dtype arrives as. BF16 has no numpy type and travels
    as a uint16 view of its bit pattern, which is what Mila's loader reads."""
    return {
        'float32': np.float32,
        'float16': np.float16,
        'bfloat16': np.uint16,
        'int32': np.int32,
        'uint8': np.uint8,
    }[dtype]


def _signed_extreme_steps(weight: np.ndarray, group: int, half: int) -> Tuple[np.ndarray, np.ndarray]:
    """Q4_0's rounding rule for codes of 2 x half steps: the steps [rows, columns] in uint8 and the scales
    [rows, columns / group] in float16. A group's value of largest magnitude is -half steps of its scale."""
    rows, columns = weight.shape
    values = weight.reshape(rows, columns // group, group)
    magnitudes = np.abs(values)

    # The first value of the largest magnitude; a group of zeros keeps +0, whatever the signs of its zeros.
    holder = magnitudes.argmax(axis=2, keepdims=True)
    extreme = np.take_along_axis(values, holder, axis=2)
    extreme = np.where(np.take_along_axis(magnitudes, holder, axis=2) > 0, extreme, np.float32(0))
    scale = extreme / np.float32(-half)
    inverse = np.divide(np.float32(1), scale, out=np.zeros_like(scale), where=scale != 0)

    # The product is rounded before the half and 0.5 are added, as the rule has it.
    steps = np.minimum(np.trunc(values * inverse + np.float32(half + 0.5)), 2 * half - 1).astype(np.uint8)

    return steps.reshape(rows, columns), scale[:, :, 0].astype(np.float16)


def _require_whole_groups(caller: str, weight: np.ndarray, group: int):
    if weight.dtype != np.float32 or weight.shape[1] % group != 0:
        raise ValueError(f'{caller}: {weight.dtype} {weight.shape} is not float32 with rows of whole groups of {group}')


def pack_q4_0(weight: np.ndarray, group: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    """A float32 matrix [rows, columns] as Q4_0: codes [rows, columns / 2] in uint8, scales [rows, columns / group] in float16.

    The rule and the layout are Int4Packing.ixx's, bit for bit, so what is packed here equals what Mila packs on load.
    """
    _require_whole_groups('pack_q4_0', weight, group)

    rows, columns = weight.shape
    codes = np.empty((rows, columns // 2), np.uint8)
    scales = np.empty((rows, columns // group), np.float16)

    # A slice of rows at a time: an output head at float32 is 2 GB.
    for first in range(0, rows, 8192):
        steps, scales[first:first + 8192] = _signed_extreme_steps(weight[first:first + 8192], group, 8)
        codes[first:first + 8192] = steps[:, 0::2] | (steps[:, 1::2] << 4)

    return codes, scales


def pack_int6(weight: np.ndarray, group: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    """A float32 matrix [rows, columns] as six-bit codes [rows, 3 x columns / 4] in uint8 and scales [rows, columns / group]
    in float16.

    The rule and the layout are Int6Packing.ixx's, bit for bit: a row's low nibbles, then its high two bits, four to a byte.
    """
    _require_whole_groups('pack_int6', weight, group)

    rows, columns = weight.shape
    codes = np.empty((rows, columns // 2 + columns // 4), np.uint8)
    scales = np.empty((rows, columns // group), np.float16)

    for first in range(0, rows, 8192):
        steps, scales[first:first + 8192] = _signed_extreme_steps(weight[first:first + 8192], group, 32)
        low, high = steps & 0xF, steps >> 4
        codes[first:first + 8192, :columns // 2] = low[:, 0::2] | (low[:, 1::2] << 4)
        codes[first:first + 8192, columns // 2:] = (
            high[:, 0::4] | (high[:, 1::4] << 2) | (high[:, 2::4] << 4) | (high[:, 3::4] << 6))

    return codes, scales


def convert_dtype(tensor: np.ndarray, target_dtype: str) -> np.ndarray:
    """Convert tensor to target dtype"""
    if target_dtype == 'float32':
        return tensor.astype(np.float32)
    elif target_dtype == 'float16':
        return tensor.astype(np.float16)
    elif target_dtype == 'bfloat16':
        # Convert to bfloat16 (stored as uint16)
        import torch
        t = torch.from_numpy(tensor).to(torch.bfloat16)
        return t.view(torch.uint16).numpy()
    else:
        return tensor

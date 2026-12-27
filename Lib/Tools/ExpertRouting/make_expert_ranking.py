#!/usr/bin/env python3
"""Rank each layer's experts by how often decode used them in recorded traces, for a split bank to load.

Writes expert_ranking.safetensors: one INT32 tensor, expert_ranking [layers, experts], row l being layer l's experts,
the most used first. Traces recorded with the draft head (mila-expert-routing --head) add a last row for its experts.
Placed beside a model's weights, it chooses which experts are held in device memory, and which are copied there first
(Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 6.1 and 8, phase F step 2). It changes the speed of a reply and nothing it computes.

Decode only: prefill routes differently, and streams every expert a chunk uses. Each trace counts equally, so a long
reply does not outweigh a short one.

Standard library only:

    python make_expert_ranking.py traces/*.mert --output expert_ranking.safetensors
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path

from expert_cache_report import PASS_DECODE, Trace, TraceError, read_trace

TENSOR_NAME = "expert_ranking"


# The draft head's place among the layers: after every one of them.
DRAFT_HEAD = sys.maxsize


def layer_index(name: str) -> int:
    if ".drafter." in name:
        return DRAFT_HEAD

    match = re.search(r"tf_layer_(\d+)\.", name)

    if not match:
        raise TraceError(f"'{name}' does not name a layer")

    return int(match.group(1))


def rank_experts(traces: list[Trace]) -> list[list[int]]:
    """Each layer's experts, most used in decode first; equal use goes to the lower index."""
    shares: dict[int, list[float]] = {}
    expert_count = 0

    for trace in traces:
        uses: dict[int, list[int]] = {}

        for routing in trace.routings:
            if routing.pass_kind != PASS_DECODE:
                continue

            if expert_count not in (0, routing.expert_count):
                raise TraceError(f"{trace.file}: {routing.expert_count} experts a layer; another trace has {expert_count}")

            expert_count = routing.expert_count
            counts = uses.setdefault(layer_index(routing.layer), [0] * expert_count)

            for expert in routing.experts:
                counts[expert] += 1

        if not uses:
            raise TraceError(f"{trace.file}: no decode step recorded")

        for layer, counts in uses.items():
            total = sum(counts)
            layer_shares = shares.setdefault(layer, [0.0] * expert_count)

            for expert, count in enumerate(counts):
                layer_shares[expert] += count / total

    layers = sorted(shares)
    numbered = [layer for layer in layers if layer != DRAFT_HEAD]

    if numbered != list(range(len(numbered))):
        raise TraceError(f"the traces cover layers {numbered}, not every layer from 0")

    return [sorted(range(expert_count), key=lambda expert: (-shares[layer][expert], expert)) for layer in layers]


def write_ranking(ranking: list[list[int]], path: Path) -> None:
    flat = [expert for layer in ranking for expert in layer]
    data = struct.pack(f"<{len(flat)}i", *flat)
    header = json.dumps({TENSOR_NAME: {"dtype": "I32", "shape": [len(ranking), len(ranking[0])],
                                       "data_offsets": [0, len(data)]}}).encode("utf-8")
    header += b" " * (-len(header) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + data)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args(arguments)

    try:
        ranking = rank_experts([read_trace(path) for path in options.traces])
    except (TraceError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    write_ranking(ranking, options.output)
    print(f"{options.output}: {len(ranking)} rows of {len(ranking[0])} experts, from {len(options.traces)} traces")

    return 0


if __name__ == "__main__":
    sys.exit(main())

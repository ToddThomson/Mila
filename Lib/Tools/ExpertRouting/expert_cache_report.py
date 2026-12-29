#!/usr/bin/env python3
"""What an expert cache of each size would have hit, replayed from expert routing traces.

Reads the .mert files ExpertRoutingRecorder writes (Specifications/Dnn/Components/MixtureOfExperts/MixtureOfExperts.md 8.1) and
replays every routing through simulated caches of expert weights on the GPU: LRU and LFU over one
pool, LRU with an equal budget per layer, a static set pinned by frequency (ranked on the whole
trace, or on its first part and scored on the rest), pinned plus LRU, the placement Mila runs, and
the offline optimum (Belady) as the ceiling no policy can pass. For each policy and size it reports the decode hit
rate, the bytes a decode step moves over the host link, and what that costs at each link's speed.

Standard library only:

    python expert_cache_report.py traces/*.mert
    python expert_cache_report.py traces/*.mert --by role --json report.json
    python expert_cache_report.py traces/*.mert --by session --prefill bypass --policies ranked,ranked-traded
    python expert_cache_report.py --synthetic demo.mert      write a synthetic trace to try it on
    python test_expert_cache_report.py                        the tool's own tests

ranked and ranked-traded are Mila's own placement: as many experts of every layer, chosen by their use in
the other groups' traces, then left there or traded by CudaExpertTrader's rule. A group is never ranked on
its own trace, so they need --by role, session or file.

The link times and tokens per second are arithmetic on the bytes, not measurements: transfers at
the link's full rate, either serial with the step or fully hidden behind it.
"""

from __future__ import annotations

import argparse
import collections
import csv
import heapq
import json
import math
import random
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

MAGIC = b"MILAXRT\0"
FORMAT_VERSION = 1

RECORD_TAG = 1
RECORD_ROUTING = 2
RECORD_LAYER = 3

PASS_UNLABELLED = 0
PASS_PREFILL = 1
PASS_DECODE = 2

# Gemma 4 26B-A4B at Q4_0: three 2816 x 704 matrices per expert at 4.5 bits a weight.
GEMMA_26B_Q4_0_EXPERT_BYTES = 3 * 2816 * 704 * 9 // 16

# Qwen 4 35B-A3B at Q4_0: three 2048 x 512 matrices per expert at 4.5 bits a weight (Dnn/Models/Qwen4/Qwen4-MoE.md 4); pass it
# as --expert-bytes.
QWEN4_35B_Q4_0_EXPERT_BYTES = 3 * 2048 * 512 * 9 // 16

# Host links measured in Specifications/Deployment/LayerSplit.md 2.1: the 5060 Ti on Gen5 x8, the 4070 on x4.
DEFAULT_LINKS = ("5060ti=24", "4070=6.5")

# Gemma 4 26B-A4B's resident decode step on the 5060 Ti (129 tokens a second).
DEFAULT_STEP_MS = 7.75

DEFAULT_SIZES = (8, 16, 24, 32, 48, 64, 96)

POLICIES = ("lru", "lru-layer", "lfu", "pinned-oracle", "pinned-layer-oracle", "pinned-train", "pinned-lru", "optimal")

# Policies that learn from the first part of the trace and are scored on the rest.
TRAINED_POLICIES = ("pinned-train", "pinned-lru")

# Policies placed by the other groups' traces, asked for by name.
RANKED_POLICIES = ("ranked", "ranked-traded")

# CudaExpertTrader's rule: the decode steps between two choices, the part of a score each choice keeps, the uses a host
# expert must lead by, and the trades a layer makes from one choice.
TRADE_INTERVAL = 32
SCORE_DECAY = 0.8
TRADE_MARGIN = 2.0
MAXIMUM_TRADES = 8


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

@dataclass
class Routing:
    """One router call: rows of top_k expert ids. layer is a name shared by every file."""

    pass_kind: int
    layer: str
    expert_count: int
    top_k: int
    rows: int
    experts: list[int]
    weights: list[float] | None
    session: str
    role: str
    file: str

    def row(self, index: int) -> list[int]:
        return self.experts[index * self.top_k:(index + 1) * self.top_k]


@dataclass
class Trace:
    file: str
    version: int
    layers: list[str] = field(default_factory=list)
    routings: list[Routing] = field(default_factory=list)


class TraceError(ValueError):
    pass


def _bfloat16_to_float(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def read_trace(path: Path) -> Trace:
    data = path.read_bytes()

    if len(data) < 12 or data[:8] != MAGIC:
        raise TraceError(f"{path}: not an expert routing trace")

    version, _reserved = struct.unpack_from("<HH", data, 8)

    if version != FORMAT_VERSION:
        raise TraceError(f"{path}: format version {version}; this report reads version {FORMAT_VERSION}")

    trace = Trace(file=str(path), version=version)
    offset = 12
    session = ""
    role = ""

    def take(fmt: str):
        nonlocal offset
        size = struct.calcsize(fmt)

        if offset + size > len(data):
            raise TraceError(f"{path}: ends inside a record at byte {offset}")

        values = struct.unpack_from(fmt, data, offset)
        offset += size
        return values

    def take_text() -> str:
        nonlocal offset
        (length,) = take("<H")

        if offset + length > len(data):
            raise TraceError(f"{path}: ends inside a record at byte {offset}")

        text = data[offset:offset + length].decode("utf-8", errors="replace")
        offset += length
        return text

    while offset < len(data):
        (kind,) = take("<B")

        if kind == RECORD_TAG:
            session = take_text()
            role = take_text()
        elif kind == RECORD_LAYER:
            (layer,) = take("<H")
            name = take_text()

            if layer != len(trace.layers):
                raise TraceError(f"{path}: layer {layer} recorded out of order")

            trace.layers.append(name)
        elif kind == RECORD_ROUTING:
            pass_kind, layer, expert_count, top_k, rows, flags = take("<BHHBIB")
            count = rows * top_k
            experts = list(take(f"<{count}H")) if count else []
            weights = None

            if flags & 1:
                weights = [_bfloat16_to_float(bits) for bits in take(f"<{count}H")] if count else []

            if layer >= len(trace.layers):
                raise TraceError(f"{path}: routing for layer {layer} before its layer record")

            trace.routings.append(Routing(pass_kind, trace.layers[layer], expert_count, top_k, rows, experts,
                                          weights, session, role, str(path)))
        else:
            raise TraceError(f"{path}: unknown record kind {kind} at byte {offset - 1}")

    return trace


# ---------------------------------------------------------------------------
# Writing (synthetic traces, and the tests)
# ---------------------------------------------------------------------------

class TraceWriter:
    """Writes the records ExpertRoutingRecorder writes, byte for byte."""

    def __init__(self, session: str = "synthetic", role: str = "session"):
        self.buffer = bytearray(MAGIC + struct.pack("<HH", FORMAT_VERSION, 0))
        self.layers: dict[str, int] = {}
        self.tag(session, role)

    def _text(self, text: str) -> None:
        encoded = text.encode("utf-8")
        self.buffer += struct.pack("<H", len(encoded)) + encoded

    def tag(self, session: str, role: str) -> None:
        self.buffer += struct.pack("<B", RECORD_TAG)
        self._text(session)
        self._text(role)

    def routing(self, pass_kind: int, layer: str, expert_count: int, top_k: int, rows: list[list[int]],
                weights: list[list[float]] | None = None) -> None:
        if layer not in self.layers:
            self.layers[layer] = len(self.layers)
            self.buffer += struct.pack("<BH", RECORD_LAYER, self.layers[layer])
            self._text(layer)

        flat = [expert for row in rows for expert in row]
        self.buffer += struct.pack("<BBHHBIB", RECORD_ROUTING, pass_kind, self.layers[layer], expert_count, top_k,
                                   len(rows), 1 if weights is not None else 0)
        self.buffer += struct.pack(f"<{len(flat)}H", *flat)

        if weights is not None:
            for row in weights:
                for weight in row:
                    bits = struct.unpack("<I", struct.pack("<f", weight))[0]
                    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
                    self.buffer += struct.pack("<H", bits & 0xFFFF)

    def save(self, path: Path) -> None:
        path.write_bytes(bytes(self.buffer))


def synthetic_trace(path: Path, layers: int = 30, experts: int = 128, top_k: int = 8, turns: int = 6,
                    prompt_tokens: int = 400, decode_tokens: int = 200, chunk: int = 256, seed: int = 1) -> None:
    """A trace with Zipf-skewed expert popularity per layer and some stickiness from one token to the next.

    For trying the report and testing it, never as evidence: real routing is what the trace is for.
    """
    rng = random.Random(seed)
    popularity = []

    for _ in range(layers):
        order = list(range(experts))
        rng.shuffle(order)
        weights = [0.0] * experts

        for rank, expert in enumerate(order):
            weights[expert] = 1.0 / (rank + 1) ** 0.8

        popularity.append(weights)

    writer = TraceWriter()
    names = [f"synthetic.tf_layer_{layer}.ffn.router" for layer in range(layers)]
    previous = [rng.sample(range(experts), top_k) for _ in range(layers)]

    def pick(layer: int) -> list[int]:
        chosen: list[int] = []

        for expert in previous[layer]:
            if rng.random() < 0.35 and expert not in chosen:
                chosen.append(expert)

        while len(chosen) < top_k:
            expert = rng.choices(range(experts), weights=popularity[layer])[0]

            if expert not in chosen:
                chosen.append(expert)

        previous[layer] = chosen
        return chosen

    for turn in range(turns):
        writer.tag(f"synthetic-{turn // 2}", "master" if turn % 2 == 0 else "worker")
        remaining = prompt_tokens

        while remaining > 0:
            rows = min(chunk, remaining)
            remaining -= rows

            for layer in range(layers):
                writer.routing(PASS_PREFILL, names[layer], experts, top_k, [pick(layer) for _ in range(rows)])

        for _ in range(decode_tokens):
            for layer in range(layers):
                writer.routing(PASS_DECODE, names[layer], experts, top_k, [pick(layer)])

    writer.save(path)


# ---------------------------------------------------------------------------
# Accesses
# ---------------------------------------------------------------------------

@dataclass
class Step:
    """What one router call loads: the distinct experts its rows chose, in one layer."""

    pass_kind: int
    layer: str
    keys: list[tuple[str, int]]
    rows: int
    group: str


def classify(routing: Routing, unlabelled: str) -> int | None:
    if routing.pass_kind in (PASS_PREFILL, PASS_DECODE):
        return routing.pass_kind

    if unlabelled == "drop":
        return None

    return PASS_DECODE if routing.rows <= 1 else PASS_PREFILL


def group_of(routing: Routing, by: str) -> str:
    if by == "role":
        return routing.role
    if by == "session":
        return routing.session
    if by == "file":
        return routing.file
    return "all"


def steps_from(traces: list[Trace], by: str, unlabelled: str) -> list[Step]:
    steps = []

    for trace in traces:
        for routing in trace.routings:
            pass_kind = classify(routing, unlabelled)

            if pass_kind is None or routing.rows == 0:
                continue

            # A decode step of several rows (a multi-token verify) loads the union of its rows' experts, as a
            # prefill chunk does.
            distinct = sorted(set(routing.experts))
            keys = [(routing.layer, expert) for expert in distinct]
            steps.append(Step(pass_kind, routing.layer, keys, routing.rows, group_of(routing, by)))

    return steps


# ---------------------------------------------------------------------------
# Caches
# ---------------------------------------------------------------------------

class LruCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.entries: collections.OrderedDict = collections.OrderedDict()

    def access(self, key, position: int) -> bool:
        if key in self.entries:
            self.entries.move_to_end(key)
            return True

        if self.capacity <= 0:
            return False

        if len(self.entries) >= self.capacity:
            self.entries.popitem(last=False)

        self.entries[key] = True
        return False


class LayerLruCache:
    """LRU with the same budget in every layer; a layer's budget is total / layers, rounded down."""

    def __init__(self, capacity: int, layers: int):
        self.per_layer = capacity // max(layers, 1)
        self.caches: dict[str, LruCache] = {}

    def access(self, key, position: int) -> bool:
        layer = key[0]

        if layer not in self.caches:
            self.caches[layer] = LruCache(self.per_layer)

        return self.caches[layer].access(key, position)


class LfuCache:
    """Evicts the expert used least often so far (every use counted, evicted or not); ties go to the oldest use."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.counts: collections.Counter = collections.Counter()
        self.resident: dict = {}
        self.heap: list = []

    def access(self, key, position: int) -> bool:
        self.counts[key] += 1
        hit = key in self.resident

        if not hit:
            if self.capacity <= 0:
                return False

            while len(self.resident) >= self.capacity:
                count, last, victim = heapq.heappop(self.heap)

                if self.resident.get(victim) == (count, last):
                    del self.resident[victim]

        self.resident[key] = (self.counts[key], position)
        heapq.heappush(self.heap, (self.counts[key], position, key))
        return hit


class PinnedCache:
    """A fixed set loaded once: every other expert streams in for its use and leaves."""

    def __init__(self, pinned):
        self.pinned = set(pinned)

    def access(self, key, position: int) -> bool:
        return key in self.pinned


class PinnedLruCache:
    """A pinned set, and LRU over what is left of the budget."""

    def __init__(self, pinned, capacity: int):
        self.pinned = set(pinned)
        self.lru = LruCache(capacity - len(self.pinned))

    def access(self, key, position: int) -> bool:
        if key in self.pinned:
            return True

        return self.lru.access(key, position)


class TradingCache:
    """A fixed number of experts of every layer, traded for others by use as CudaExpertTrader does.

    A trade is taken to land at once, where the library's takes a few steps. Only decode counts as use.
    """

    def __init__(self, ranking: dict[str, list[int]], per_layer: int):
        self.order = {layer: {expert: place for place, expert in enumerate(experts)} for layer, experts in ranking.items()}
        self.resident = {layer: set(experts[:per_layer]) for layer, experts in ranking.items()}
        self.scores = {layer: [0.0] * len(experts) for layer, experts in ranking.items()}
        self.uses = {layer: [0] * len(experts) for layer, experts in ranking.items()}
        self.steps: collections.Counter = collections.Counter()
        self.trades = 0

    def access(self, key, position: int) -> bool:
        return key[1] in self.resident[key[0]]

    def end_step(self, step: Step) -> None:
        """Count one decode step's experts, and choose trades after every TRADE_INTERVAL of them."""
        layer = step.layer

        for _, expert in step.keys:
            self.uses[layer][expert] += 1

        self.steps[layer] += 1

        if self.steps[layer] % TRADE_INTERVAL:
            return

        scores = [score * SCORE_DECAY + used for score, used in zip(self.scores[layer], self.uses[layer])]
        self.scores[layer] = scores
        self.uses[layer] = [0] * len(scores)
        resident = self.resident[layer]
        order = self.order[layer]

        most_used = sorted((expert for expert in range(len(scores)) if expert not in resident),
                           key=lambda expert: (-scores[expert], order[expert]))
        least_used = sorted(resident, key=lambda expert: (scores[expert], -order[expert]))

        for arriving, leaving in list(zip(most_used, least_used))[:MAXIMUM_TRADES]:
            if scores[arriving] <= scores[leaving] + TRADE_MARGIN:
                break

            resident.remove(leaving)
            resident.add(arriving)
            self.trades += 1


class OptimalCache:
    """Belady: on a miss with the cache full, evict the expert whose next use is furthest away."""

    def __init__(self, capacity: int, next_use: list[int]):
        self.capacity = capacity
        self.next_use = next_use
        self.resident: dict = {}
        self.heap: list = []

    def access(self, key, position: int) -> bool:
        hit = key in self.resident
        upcoming = self.next_use[position]

        if not hit:
            if self.capacity <= 0:
                return False

            if len(self.resident) >= self.capacity:
                # Bypass when this expert is needed later than everything already resident.
                while True:
                    negative_next, victim = self.heap[0]

                    if self.resident.get(victim) == -negative_next:
                        break

                    heapq.heappop(self.heap)

                if upcoming >= -self.heap[0][0]:
                    return False

                heapq.heappop(self.heap)
                del self.resident[victim]

        self.resident[key] = upcoming
        heapq.heappush(self.heap, (-upcoming, key))
        return hit


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

@dataclass
class Tally:
    decode_steps: int = 0
    decode_accesses: int = 0
    decode_hits: int = 0
    prefill_rows: int = 0
    prefill_accesses: int = 0
    prefill_hits: int = 0

    @property
    def decode_misses(self) -> int:
        return self.decode_accesses - self.decode_hits

    @property
    def prefill_misses(self) -> int:
        return self.prefill_accesses - self.prefill_hits

    @property
    def hit_rate(self) -> float:
        return self.decode_hits / self.decode_accesses if self.decode_accesses else float("nan")


def access_sequence(steps: list[Step], prefill: str) -> list[tuple[int, tuple]]:
    """(step index, key) for every access the cache sees, in order."""
    sequence = []

    for index, step in enumerate(steps):
        if step.pass_kind == PASS_PREFILL and prefill == "bypass":
            continue

        for key in step.keys:
            sequence.append((index, key))

    return sequence


def next_uses(sequence: list[tuple[int, tuple]]) -> list[int]:
    result = [0] * len(sequence)
    upcoming: dict = {}
    never = len(sequence) + 1

    for position in range(len(sequence) - 1, -1, -1):
        key = sequence[position][1]
        result[position] = upcoming.get(key, never)
        upcoming[key] = position

    return result


def frequency_ranking(steps: list[Step], last_step: int) -> list[tuple]:
    counts: collections.Counter = collections.Counter()

    for step in steps[:last_step]:
        if step.pass_kind == PASS_DECODE:
            counts.update(step.keys)

    return [key for key, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]


def per_layer_ranking(steps: list[Step], per_layer: int) -> list[tuple]:
    counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

    for step in steps:
        if step.pass_kind == PASS_DECODE:
            counts[step.layer].update(step.keys)

    pinned = []

    for layer_counts in counts.values():
        ranked = sorted(layer_counts.items(), key=lambda item: (-item[1], item[0]))
        pinned += [key for key, _ in ranked[:per_layer]]

    return pinned


def ranking_from(groups: list[list[Step]], expert_count: int) -> dict[str, list[int]]:
    """Each layer's experts, the most used in decode first, every group counting equally."""
    shares: dict[str, list[float]] = {}

    for steps in groups:
        counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

        for step in steps:
            if step.pass_kind == PASS_DECODE:
                counts[step.layer].update(expert for _, expert in step.keys)

        for layer, used in counts.items():
            total = sum(used.values())
            share = shares.setdefault(layer, [0.0] * expert_count)

            for expert, count in used.items():
                share[expert] += count / total

    return {layer: sorted(range(expert_count), key=lambda expert: (-share[expert], expert))
            for layer, share in shares.items()}


def decode_step_count(steps: list[Step], start: int = 0) -> int:
    """Decode steps of the whole model: the most decode router calls any one layer made."""
    per_layer: collections.Counter = collections.Counter()

    for step in steps[start:]:
        if step.pass_kind == PASS_DECODE:
            per_layer[step.layer] += 1

    return max(per_layer.values()) if per_layer else 0


def simulate(steps: list[Step], policy: str, capacity: int, layers: int, prefill: str, train_fraction: float,
             pinned_share: float, warmup_steps: int, ranking: dict[str, list[int]] | None = None) -> Tally:
    sequence = access_sequence(steps, prefill)
    split = int(len(steps) * train_fraction) if policy in TRAINED_POLICIES else 0

    if policy == "lru":
        cache = LruCache(capacity)
    elif policy == "lru-layer":
        cache = LayerLruCache(capacity, layers)
    elif policy == "lfu":
        cache = LfuCache(capacity)
    elif policy == "pinned-oracle":
        cache = PinnedCache(frequency_ranking(steps, len(steps))[:capacity])
    elif policy == "pinned-layer-oracle":
        cache = PinnedCache(per_layer_ranking(steps, capacity // max(layers, 1)))
    elif policy == "pinned-train":
        cache = PinnedCache(frequency_ranking(steps, split)[:capacity])
    elif policy == "pinned-lru":
        pinned_count = int(capacity * pinned_share)
        cache = PinnedLruCache(frequency_ranking(steps, split)[:pinned_count], capacity)
    elif policy == "ranked":
        cache = PinnedCache((layer, expert) for layer, experts in ranking.items()
                            for expert in experts[:capacity // max(layers, 1)])
    elif policy == "ranked-traded":
        cache = TradingCache(ranking, capacity // max(layers, 1))
    elif policy == "optimal":
        cache = OptimalCache(capacity, next_uses(sequence))
    else:
        raise ValueError(f"unknown policy {policy}")

    # Warm-up: the first decode steps of the scored part load the cache and are not scored.
    first_scored = split
    decode_seen: collections.Counter = collections.Counter()

    for index in range(split, len(steps)):
        step = steps[index]

        if step.pass_kind == PASS_DECODE:
            decode_seen[step.layer] += 1

            if decode_seen[step.layer] > warmup_steps:
                first_scored = index
                break
    else:
        first_scored = len(steps)

    tally = Tally()
    tally.decode_steps = decode_step_count(steps, first_scored)

    for index, step in enumerate(steps):
        if index >= first_scored and step.pass_kind == PASS_PREFILL:
            tally.prefill_rows += step.rows

    for position, (index, key) in enumerate(sequence):
        hit = cache.access(key, position)

        if index < first_scored:
            continue

        if steps[index].pass_kind == PASS_DECODE:
            tally.decode_accesses += 1
            tally.decode_hits += int(hit)
        else:
            tally.prefill_accesses += 1
            tally.prefill_hits += int(hit)

        if policy == "ranked-traded" and steps[index].pass_kind == PASS_DECODE and (
                position + 1 == len(sequence) or sequence[position + 1][0] != index):
            cache.end_step(steps[index])

    return tally


# ---------------------------------------------------------------------------
# Locality
# ---------------------------------------------------------------------------

def locality(steps: list[Step], top_k: int, expert_count: int) -> dict:
    """How skewed and how sticky decode routing is, layer by layer, averaged over layers."""
    by_layer: dict[str, list[set]] = collections.defaultdict(list)

    for step in steps:
        if step.pass_kind == PASS_DECODE and step.rows == 1:
            by_layer[step.layer].append({key[1] for key in step.keys})

    if not by_layer:
        return {}

    repeat = []
    coverage = {fraction: [] for fraction in (0.125, 0.25, 0.5)}
    distinct_in_window = []
    window = 32

    for choices in by_layer.values():
        counts: collections.Counter = collections.Counter()

        for chosen in choices:
            counts.update(chosen)

        total = sum(counts.values())
        ranked = [count for _, count in counts.most_common()]
        experts = expert_count or max(len(counts), 1)

        for fraction in coverage:
            keep = max(1, int(round(experts * fraction)))
            coverage[fraction].append(sum(ranked[:keep]) / total if total else float("nan"))

        for earlier, later in zip(choices, choices[1:]):
            repeat.append(len(earlier & later) / max(len(later), 1))

        for start in range(0, max(len(choices) - window + 1, 0), window):
            seen = set().union(*choices[start:start + window])
            distinct_in_window.append(len(seen))

    def mean(values):
        return sum(values) / len(values) if values else float("nan")

    return {
        "layers": len(by_layer),
        "decode_steps_per_layer": mean([len(choices) for choices in by_layer.values()]),
        "next_token_repeat": mean(repeat),
        "top_eighth_share": mean(coverage[0.125]),
        "top_quarter_share": mean(coverage[0.25]),
        "top_half_share": mean(coverage[0.5]),
        f"distinct_per_{window}_steps": mean(distinct_in_window),
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

@dataclass
class Link:
    name: str
    gigabytes_per_second: float


def parse_link(text: str) -> Link:
    name, _, rate = text.partition("=")

    if not rate:
        raise argparse.ArgumentTypeError(f"link '{text}': expected name=GB/s, e.g. 5060ti=24")

    return Link(name, float(rate))


def capacities(sizes: list[int], gigabytes: list[float], layers: int, expert_bytes: int,
               total_experts: int) -> list[tuple[str, int]]:
    result = []

    for per_layer in sizes:
        result.append((f"{per_layer}/layer", min(per_layer * layers, total_experts)))

    for size in gigabytes:
        result.append((f"{size:g} GB", min(int(size * 1e9 // expert_bytes), total_experts)))

    return result


def report_group(name: str, steps: list[Step], arguments, others: list[list[Step]] = ()) -> dict:
    layers = len({step.layer for step in steps})
    top_k = max((len(step.keys) for step in steps if step.pass_kind == PASS_DECODE and step.rows == 1), default=0)
    expert_count = arguments.expert_count_seen.get(name, 0)
    total_experts = layers * expert_count if expert_count else len({key for step in steps for key in step.keys})
    expert_bytes = arguments.expert_bytes
    rows = []
    ranking = None

    if any(policy in RANKED_POLICIES for policy in arguments.policies):
        ranking = ranking_from(others, expert_count)

    for label, capacity in capacities(arguments.sizes, arguments.gb, layers, expert_bytes, total_experts):
        for policy in arguments.policies:
            tally = simulate(steps, policy, capacity, layers, arguments.prefill, arguments.train_fraction,
                             arguments.pinned_share, arguments.warmup, ranking)
            misses_per_step = tally.decode_misses / tally.decode_steps if tally.decode_steps else float("nan")
            bytes_per_step = misses_per_step * expert_bytes
            row = {
                "group": name,
                "size": label,
                "experts": capacity,
                "gigabytes": capacity * expert_bytes / 1e9,
                "policy": policy,
                "scored": "after training part" if policy in TRAINED_POLICIES else "all",
                "decode_steps": tally.decode_steps,
                "decode_hit_rate": tally.hit_rate,
                "misses_per_step": misses_per_step,
                "megabytes_per_step": bytes_per_step / 1e6,
                "prefill_rows": tally.prefill_rows,
                "prefill_megabytes_per_row": (tally.prefill_misses * expert_bytes / 1e6 / tally.prefill_rows)
                if tally.prefill_rows else float("nan"),
            }

            for link in arguments.links:
                transfer_ms = bytes_per_step / (link.gigabytes_per_second * 1e9) * 1e3
                row[f"{link.name}_ms_per_step"] = transfer_ms
                row[f"{link.name}_tokens_per_second_serial"] = 1e3 / (arguments.step_ms + transfer_ms)
                row[f"{link.name}_tokens_per_second_hidden"] = 1e3 / max(arguments.step_ms, transfer_ms)

            rows.append(row)

    return {
        "group": name,
        "layers": layers,
        "top_k": top_k,
        "expert_count": expert_count,
        "decode_steps": decode_step_count(steps),
        "locality": locality(steps, top_k, expert_count),
        "rows": rows,
    }


def format_number(value: float, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{value:.{digits}f}"


def _cell(text: str, width: int, index: int) -> str:
    """The size reads left to right; the policy and the numbers are set right."""
    return f"{text:<{width}}" if index == 0 else f"{text:>{width}}"


def print_group(group: dict, arguments, out) -> None:
    print(f"\n== {group['group']}: {group['layers']} layers, top {group['top_k']} of {group['expert_count'] or '?'}, "
          f"{group['decode_steps']} decode steps", file=out)

    if group["locality"]:
        stats = group["locality"]
        print(f"   decode locality: {stats['next_token_repeat'] * 100:.0f}% of a token's experts repeat from the "
              f"previous token; the most used eighth / quarter / half of experts take "
              f"{stats['top_eighth_share'] * 100:.0f}% / {stats['top_quarter_share'] * 100:.0f}% / "
              f"{stats['top_half_share'] * 100:.0f}% of uses", file=out)

    links = arguments.links
    header = ["size", "GB", "policy", "hit %", "MB/step"]

    for link in links:
        header += [f"{link.name} ms", f"{link.name} tok/s"]

    widths = [12, 6, 20, 6, 8] + [12, 12] * len(links)

    print("   " + "  ".join(_cell(column, width, index) for index, (column, width) in enumerate(zip(header, widths))),
          file=out)

    previous_size = None

    for row in group["rows"]:
        size = row["size"] if row["size"] != previous_size else ""
        previous_size = row["size"]
        cells = [size, format_number(row["gigabytes"], 2), row["policy"], format_number(row["decode_hit_rate"] * 100),
                 format_number(row["megabytes_per_step"], 0)]

        for link in links:
            cells += [format_number(row[f"{link.name}_ms_per_step"], 1),
                      format_number(row[f"{link.name}_tokens_per_second_serial"], 0)]

        print("   " + "  ".join(_cell(cell, width, index) for index, (cell, width) in enumerate(zip(cells, widths))),
              file=out)

    print(f"   tok/s assumes a {arguments.step_ms} ms resident step plus every missed expert copied at the link's full "
          f"rate, one after the other; the JSON also gives the bound with copies hidden behind the step. Arithmetic, "
          f"not measured. Trained policies are scored only after the first {arguments.train_fraction:.0%} of the "
          f"trace.", file=out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("traces", nargs="*", type=Path, help=".mert files, replayed in the order given")
    parser.add_argument("--sizes", type=lambda text: [int(part) for part in text.split(",")],
                        default=list(DEFAULT_SIZES), help="cache sizes in experts per layer (default %(default)s)")
    parser.add_argument("--gb", type=lambda text: [float(part) for part in text.split(",")], default=[],
                        help="cache sizes in GB (1e9 bytes) of expert weights, e.g. 4,8")
    parser.add_argument("--expert-bytes", type=int, default=GEMMA_26B_Q4_0_EXPERT_BYTES,
                        help="bytes one expert's weights take (default: Gemma 4 26B-A4B at Q4_0, %(default)s)")
    parser.add_argument("--policies", type=lambda text: text.split(","), default=list(POLICIES),
                        help="comma-separated, from " + ", ".join(POLICIES + RANKED_POLICIES))
    parser.add_argument("--link", dest="links", type=parse_link, action="append",
                        help="a host link as name=GB/s; repeatable (default " + " ".join(DEFAULT_LINKS) + ")")
    parser.add_argument("--step-ms", type=float, default=DEFAULT_STEP_MS,
                        help="the resident decode step the copies add to (default %(default)s)")
    parser.add_argument("--prefill", choices=("touch", "bypass"), default="touch",
                        help="touch: prefill loads its experts through the cache; bypass: prefill streams and "
                             "leaves the cache as it was (default %(default)s)")
    parser.add_argument("--unlabelled", choices=("rows", "drop"), default="rows",
                        help="a routing no block labelled: rows treats one row as decode and more as prefill; "
                             "drop leaves it out (default %(default)s)")
    parser.add_argument("--by", choices=("all", "role", "session", "file"), default="all",
                        help="report each group on a cache of its own (default: one cache over everything)")
    parser.add_argument("--train-fraction", type=float, default=0.5,
                        help="the part of the trace pinned-train and pinned-lru rank on (default %(default)s)")
    parser.add_argument("--pinned-share", type=float, default=0.5,
                        help="the part of pinned-lru's budget that is pinned (default %(default)s)")
    parser.add_argument("--warmup", type=int, default=0, help="decode steps per layer loaded but not scored")
    parser.add_argument("--json", type=Path, help="write the whole report as JSON")
    parser.add_argument("--csv", type=Path, help="write one row per group, size and policy as CSV")
    parser.add_argument("--synthetic", type=Path, help="write a synthetic trace to this path and stop")
    arguments = parser.parse_args(argv)

    if arguments.synthetic:
        synthetic_trace(arguments.synthetic)
        print(f"wrote a synthetic trace to {arguments.synthetic}")
        return 0

    if not arguments.traces:
        parser.error("give one or more .mert traces, or --synthetic PATH")

    for policy in arguments.policies:
        if policy not in POLICIES + RANKED_POLICIES:
            parser.error(f"unknown policy '{policy}'")

        if policy in RANKED_POLICIES and arguments.by == "all":
            parser.error(f"'{policy}' ranks a group by the others: give --by role, session or file")

    if arguments.links is None:
        arguments.links = [parse_link(text) for text in DEFAULT_LINKS]

    traces = [read_trace(path) for path in arguments.traces]
    steps = steps_from(traces, arguments.by, arguments.unlabelled)

    if not steps:
        print("no routing in the traces", file=sys.stderr)
        return 1

    arguments.expert_count_seen = collections.defaultdict(int)

    for trace in traces:
        for routing in trace.routings:
            group = group_of(routing, arguments.by)
            arguments.expert_count_seen[group] = max(arguments.expert_count_seen[group], routing.expert_count)

    grouped: dict[str, list[Step]] = collections.defaultdict(list)

    for step in steps:
        grouped[step.group].append(step)

    if len(grouped) == 1 and any(policy in RANKED_POLICIES for policy in arguments.policies):
        parser.error("one group has no others to be ranked by")

    groups = [report_group(name, group_steps, arguments,
                           [other for other_name, other in grouped.items() if other_name != name])
              for name, group_steps in grouped.items()]

    for group in groups:
        print_group(group, arguments, sys.stdout)

    if arguments.json:
        settings = {
            "traces": [str(path) for path in arguments.traces],
            "expert_bytes": arguments.expert_bytes,
            "step_ms": arguments.step_ms,
            "links": {link.name: link.gigabytes_per_second for link in arguments.links},
            "prefill": arguments.prefill,
            "unlabelled": arguments.unlabelled,
            "train_fraction": arguments.train_fraction,
            "pinned_share": arguments.pinned_share,
            "warmup": arguments.warmup,
        }
        arguments.json.write_text(json.dumps({"settings": settings, "groups": groups}, indent=2))

    if arguments.csv:
        rows = [row for group in groups for row in group["rows"]]

        with arguments.csv.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""How often Qwen 4 35B-A3B keeps the tokens its own draft head (`mtp.*`) guesses, on recorded replies.

Reads what mila-qwen4-draft-recorder wrote -- the token ids and the last layer's four-stream state, a row a token --
and runs the draft head over it in PyTorch: at every position of the reply it drafts K tokens from the target's state
there, and the drafts are compared with the reply the target wrote (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md, decision 7).

No published reference of the head's forward was used. Its wiring is read from its tensors' shapes, and --wiring runs
the other readings of them: a wrong one drafts tokens the target does not write.

    row t:   x = fc_hidden( norm_hidden( S_t ) ), a stream at a time, + fc_embedding( norm_embedding( e( token t+1 ) ) )
             O_t = the head's one full-attention layer over x and the rows before it
             draft = argmax lm_head( mixer( O_t ) ), a guess at token t+2
    the next draft of a round runs the same step on O_t and the draft's embedding, one position on.

Attention reads every key: right up to 2,051 rows, which the indexer's budget covers whole; longer records are refused.

    python qwen4_draft_acceptance.py --head mtp_bf16.safetensors --target qwen4_35b_a3b_q4_0.safetensors \\
        --records <dir> [--draft-tokens 6] [--wiring add] [--experts bf16|q4_0]
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HIDDEN, STREAMS, HEADS, KV_HEADS, HEAD_DIM = 2048, 4, 16, 2, 256
ROTARY_DIM, ROPE_THETA, EPSILON, TOP_EXPERTS, EXPERTS = 64, 1.0e7, 1.0e-6, 8, 256
MAXIMUM_ROWS = 2051
WIRINGS = ("add", "whole-norm", "first-stream", "swapped", "no-hidden", "no-embedding")


class Bf16File:
    """The BF16 tensors of a safetensors file, each read by its offset: the target's file is 24 GB, and two are wanted."""

    def __init__(self, path: Path):
        self.path = path

        with open(path, "rb") as file:
            length = struct.unpack("<Q", file.read(8))[0]
            self.entries = json.loads(file.read(length))

        self.start = 8 + length

    def tensor(self, name: str, device: str = "cpu") -> torch.Tensor:
        entry = self.entries[name]

        if entry["dtype"] != "BF16":
            raise ValueError(f"{self.path.name}: {name} is {entry['dtype']}, not BF16")

        first, end = entry["data_offsets"]
        raw = np.fromfile(self.path, dtype=np.int16, count=(end - first) // 2, offset=self.start + first)

        return torch.from_numpy(raw).view(torch.bfloat16).reshape(entry["shape"]).to(device)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, group: int | None = None) -> torch.Tensor:
    """The family's unit-offset norm, computed in FP32; `group` normalizes each slice of that width on its own."""
    wide = x.float()
    sliced = wide.unflatten(-1, (-1, group)) if group else wide
    normed = sliced * torch.rsqrt(sliced.pow(2).mean(-1, keepdim=True) + EPSILON)

    return ((normed.flatten(-2) if group else normed) * (1.0 + weight.float())).type_as(x)


def rotate(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """RoPE over the first ROTARY_DIM of each head; `positions` broadcasts to x's shape without its last axis."""
    frequencies = 1.0 / ROPE_THETA ** (torch.arange(0, ROTARY_DIM, 2, device=x.device).float() / ROTARY_DIM)
    angles = positions[..., None].float() * frequencies
    cos, sin = (torch.cat((f, f), -1).to(x.dtype) for f in (angles.cos(), angles.sin()))
    turned, kept = x[..., :ROTARY_DIM], x[..., ROTARY_DIM:]
    low, high = turned.chunk(2, -1)

    return torch.cat((turned * cos + torch.cat((-high, low), -1) * sin, kept), -1)


def through_q4_0(weight: torch.Tensor) -> torch.Tensor:
    """The weight as Q4_0 holds it: 4-bit codes in groups of 32 of a row, a scale a group from its largest value."""
    groups = weight.float().unflatten(-1, (-1, 32))
    largest = groups.gather(-1, groups.abs().argmax(-1, keepdim=True))
    scale = (largest / -8.0).half().float()
    inverse = torch.where(scale == 0, 0.0, 1.0 / scale)
    codes = (groups * inverse + 8.5).floor().clamp(0, 15) - 8.0

    return (codes * scale).flatten(-2).to(weight.dtype)


class GatedResidual:
    def __init__(self, take, prefix: str, names: dict[str, str]):
        self.norm = take(prefix + names["norm"])
        self.down = take(prefix + names["down"])
        self.up = take(prefix + names["up"])
        self.inject = take(prefix + names["inject"]) if "inject" in names else None

    def read(self, state: torch.Tensor):
        normed = rms_norm(state, self.norm, HIDDEN)
        gate = torch.sigmoid(F.linear(F.silu(F.linear(normed, self.down) / STREAMS), self.up))
        mixed = (gate * normed).unflatten(-1, (STREAMS, HIDDEN)).mean(-2)

        if self.inject is None:
            return mixed

        return mixed, 2 * torch.sigmoid(F.linear(normed, self.inject) / STREAMS)

    @staticmethod
    def add(state: torch.Tensor, output: torch.Tensor, inject: torch.Tensor) -> torch.Tensor:
        return state + (output.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)


CHECKPOINT_NAMES = {"norm": "hc_norm.weight", "down": "input_mix_weight_down.weight", "up": "input_mix_weight_up.weight"}
MILA_NAMES = {"norm": "norm.weight", "down": "fc_down.weight", "up": "fc_up.weight"}


class DraftHead:
    wiring = "add"

    def __init__(self, path: Path, device: str, experts: str):
        file = Bf16File(path)

        def take(name: str) -> torch.Tensor:
            return file.tensor("mtp." + name, device)

        layer = "layers.0."
        with_inject = CHECKPOINT_NAMES | {"inject": "block_inject_weight.weight"}
        self.fc_embedding, self.fc_hidden = take("fc_embedding.weight"), take("fc_hidden.weight")
        self.norm_embedding, self.norm_hidden = take("pre_fc_norm_embedding.weight"), take("pre_fc_norm_hidden.weight")
        self.attention_residual = GatedResidual(take, layer + "attn_hyper_connection.", with_inject)
        self.ffn_residual = GatedResidual(take, layer + "mlp_hyper_connection.", with_inject)
        self.mixer = GatedResidual(take, "hyper_connection_mixer.", CHECKPOINT_NAMES)
        self.q, self.k, self.v, self.o = (take(f"{layer}self_attn.{n}_proj.weight") for n in "qkvo")
        self.q_norm, self.k_norm = take(layer + "self_attn.q_norm.weight"), take(layer + "self_attn.k_norm.weight")
        self.router = take(layer + "mlp.gate.weight")
        self.gate_up, self.down = take(layer + "mlp.experts.gate_up_proj"), take(layer + "mlp.experts.down_proj")
        self.shared = [take(f"{layer}mlp.shared_expert.{n}_proj.weight") for n in ("gate", "up", "down")]
        self.shared_gate = take(layer + "mlp.shared_expert_gate.weight")

        if experts == "q4_0":
            self.gate_up, self.down = through_q4_0(self.gate_up), through_q4_0(self.down)

    def combine(self, state: torch.Tensor, embedded: torch.Tensor) -> torch.Tensor:
        """The four-stream input of the head's layer."""
        whole = self.wiring == "whole-norm"
        normed = rms_norm(state, self.norm_hidden, None if whole else HIDDEN).unflatten(-1, (STREAMS, HIDDEN))
        token = rms_norm(embedded, self.norm_embedding)
        project_hidden, project_token = self.fc_hidden, self.fc_embedding

        if self.wiring == "swapped":
            project_hidden, project_token = project_token, project_hidden

        hidden = F.linear(normed, project_hidden)
        token = F.linear(token, project_token).unsqueeze(-2)

        if self.wiring == "no-hidden":
            hidden = torch.zeros_like(hidden)
        elif self.wiring == "no-embedding":
            token = torch.zeros_like(token)
        elif self.wiring == "first-stream":
            token = torch.cat((token, torch.zeros_like(token).expand(*token.shape[:-2], STREAMS - 1, HIDDEN)), -2)

        return (hidden + token).flatten(-2)

    def queries(self, x: torch.Tensor, positions: torch.Tensor):
        rows = x.shape[0]
        query, gate = F.linear(x, self.q).view(rows, HEADS, 2 * HEAD_DIM).chunk(2, -1)
        query = rotate(rms_norm(query, self.q_norm), positions[:, None])
        key = rotate(rms_norm(F.linear(x, self.k).view(rows, KV_HEADS, HEAD_DIM), self.k_norm), positions[:, None])

        return query, torch.sigmoid(gate.reshape(rows, -1)), key, F.linear(x, self.v).view(rows, KV_HEADS, HEAD_DIM)

    def experts(self, x: torch.Tensor):
        weights, chosen = torch.topk(F.linear(x, self.router).float().softmax(-1), TOP_EXPERTS, -1)
        weights = (weights / weights.sum(-1, keepdim=True)).to(x.dtype)
        out = torch.zeros_like(x)

        for expert in chosen.unique().tolist():
            row, slot = torch.where(chosen == expert)
            gate, up = F.linear(x[row], self.gate_up[expert]).chunk(2, -1)
            out.index_add_(0, row, F.linear(F.silu(gate) * up, self.down[expert]) * weights[row, slot, None])

        gate, up, down = self.shared
        shared = F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)

        return out + torch.sigmoid(F.linear(x, self.shared_gate)) * shared, chosen

    def finish(self, state: torch.Tensor, attended: torch.Tensor, gate: torch.Tensor, inject: torch.Tensor):
        state = GatedResidual.add(state, F.linear(attended.flatten(-2) * gate, self.o), inject)
        x, inject = self.ffn_residual.read(state)
        out, chosen = self.experts(x)

        return GatedResidual.add(state, out, inject), chosen

    def sequence(self, state: torch.Tensor):
        """The layer over a whole run of rows, and the keys and values later drafts attend."""
        x, inject = self.attention_residual.read(state)
        query, gate, key, value = self.queries(x, torch.arange(x.shape[0], device=x.device))
        shared = HEADS // KV_HEADS
        attended = F.scaled_dot_product_attention(query.transpose(0, 1), key.transpose(0, 1).repeat_interleave(shared, 0),
            value.transpose(0, 1).repeat_interleave(shared, 0), is_causal=True).transpose(0, 1)
        out, chosen = self.finish(state, attended, gate, inject)

        return out, key, value, chosen

    def step(self, state, rows, positions, keys, values, own_keys, own_values):
        """One draft step of every chain at once: chain i attends the run's rows 0..rows[i] and its own earlier steps."""
        x, inject = self.attention_residual.read(state)
        query, gate, key, value = self.queries(x, positions)
        own_keys, own_values = own_keys + [key], own_values + [value]
        run = keys.shape[0]
        shared = HEADS // KV_HEADS
        query = query.unflatten(1, (KV_HEADS, shared)).float()
        scale = HEAD_DIM ** -0.5
        chain_keys, chain_values = torch.stack(own_keys, 1).float(), torch.stack(own_values, 1).float()
        against_run = torch.einsum("ighd,tgd->ight", query, keys.float()) * scale
        unseen = torch.arange(run, device=x.device)[None] > rows[:, None]
        against_run.masked_fill_(unseen[:, None, None], float("-inf"))
        against_own = torch.einsum("ighd,isgd->ighs", query, chain_keys) * scale
        weights = torch.cat((against_run, against_own), -1).softmax(-1)
        attended = torch.einsum("ight,tgd->ighd", weights[..., :run], values.float())
        attended += torch.einsum("ighs,isgd->ighd", weights[..., run:], chain_values)
        out, chosen = self.finish(state, attended.flatten(1, 2).to(x.dtype), gate, inject)

        return out, own_keys, own_values, chosen


class TargetHead:
    """The target's embedding, its final mixer and its lm_head, which the draft head shares."""

    def __init__(self, path: Path, device: str):
        file = Bf16File(path)
        self.lm_head = file.tensor("lm_head.weight", device)
        self.mixer = GatedResidual(lambda name: file.tensor(name, device), "final_mixer.", MILA_NAMES)
        # Read by row, so the table stays off the device.
        self.table = file.tensor("temb.wte")
        self.device = device

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.table[tokens.cpu()].to(self.device)


def sampled_probability(logits: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
    """The probability of `token` a row at the thinking mode's published sampling: temperature 1, top-k 20, top-p 0.95."""
    values, ids = logits.float().topk(20, -1)
    weights = values.softmax(-1)
    kept = (weights.cumsum(-1) - weights) < 0.95
    weights = weights * kept

    return ((weights / weights.sum(-1, keepdim=True)) * (ids == token[:, None])).sum(-1)


@torch.no_grad()
def measure(record: Path, head: DraftHead, target: TargetHead, draft_tokens: int) -> dict:
    facts = json.loads(record.read_text(encoding="utf-8"))
    stem = str(record)[:-len(".json")]
    tokens = torch.from_numpy(np.fromfile(stem + ".tokens.i32", dtype=np.int32).astype(np.int64)).to(target.device)
    raw = np.fromfile(stem + ".streams.bf16", dtype=np.int16).reshape(-1, facts["stream_width"])
    state = torch.from_numpy(raw).view(torch.bfloat16).to(target.device)
    run = min(len(tokens) - 1, state.shape[0])

    if run > MAXIMUM_ROWS:
        raise ValueError(f"{record.name}: {run} rows; past {MAXIMUM_ROWS} the indexer chooses the keys, which is not run here")

    # The recording is the target's own: its next token at each row must be the reply's, exactly so when greedy.
    first = facts["prompt_tokens"] - 1
    target_logits = torch.cat([F.linear(part, target.lm_head) for part in target.mixer.read(state[first:run]).split(256)])
    agrees = (target_logits.argmax(-1) == tokens[first + 1:run + 1]).float().mean().item()

    out, keys, values, chosen = head.sequence(head.combine(state[:run], target.embed(tokens[1:run + 1])))

    # A round starts where the token after row t is known and its K successors are on the record.
    rows = torch.arange(first, run - draft_tokens, device=target.device)
    chain_state, own_keys, own_values = out[rows], [], []
    alive = torch.ones(len(rows), dtype=torch.bool, device=target.device)
    kept, routes, held, confidence = [], [chosen[rows]], [], []
    first_expected = None

    for step in range(draft_tokens):
        proposed = [F.linear(part, target.lm_head).float().softmax(-1).max(-1) for part in head.mixer.read(chain_state).split(256)]
        draft = torch.cat([top.indices for top in proposed])
        confidence.append(torch.cat([top.values for top in proposed]).cpu().numpy())

        if step == 0:
            expected = sampled_probability(target_logits[rows + 1 - first], draft)
            first_expected = expected.mean().item()

        alive = alive & (draft == tokens[rows + 2 + step])
        kept.append(alive.float().mean().item())
        held.append(alive.cpu().numpy())

        if step + 1 < draft_tokens:
            chain_state, own_keys, own_values, chosen_step = head.step(head.combine(chain_state, target.embed(draft)), rows,
                rows + 1 + step, keys, values, own_keys, own_values)
            routes.append(chosen_step)

    return {"session": facts["session"], "role": facts["role"], "rounds": len(rows), "target_agrees": agrees, "kept": kept,
            "accepted": np.cumsum(kept).tolist(), "first_expected": first_expected,
            "held": np.stack(held, 1), "confidence": np.stack(confidence, 1),
            "head_experts_a_round": float(np.mean([len(set(torch.stack([r[i] for r in routes]).flatten().tolist()))
                                                  for i in range(len(rows))]))}


def rate(results: list[dict], draft_tokens: int, threshold: float, passes: list[float], draft: float, undo: float):
    """Tokens a second and rows a pass at the given costs in milliseconds, drafting up to draft_tokens and no further
    once the head's own probability for its guess falls below the threshold; that guess is drafted and not checked."""
    written = milliseconds = checked = rounds = 0.0

    for result in results:
        sure = np.cumprod(result["confidence"][:, :draft_tokens] >= threshold, 1).astype(bool)
        proposed = sure.sum(1)
        written += (result["held"][:, :draft_tokens] & sure).sum() + len(sure)
        milliseconds += (np.minimum(proposed + 1, draft_tokens) * draft + np.asarray(passes)[proposed]).sum()
        milliseconds += undo * (proposed > 0).sum()
        checked += (proposed + 1).sum()
        rounds += len(sure)

    return 1000 * written / milliseconds, checked / rounds


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--head", type=Path, required=True, help="the checkpoint's mtp.* tensors")
    parser.add_argument("--target", type=Path, required=True, help="Mila's Qwen 4 35B-A3B weights")
    parser.add_argument("--records", type=Path, nargs="+", required=True, help="what mila-qwen4-draft-recorder wrote")
    parser.add_argument("--draft-tokens", type=int, default=6)
    parser.add_argument("--wiring", choices=WIRINGS, nargs="+", default=["add"], help="one or more, each measured")
    parser.add_argument("--experts", choices=("bf16", "q4_0"), default="bf16", help="the head's routed experts")
    parser.add_argument("--session", help="only this record")
    parser.add_argument("--pass-ms", type=float, nargs="+", metavar="MS",
                        help="what a pass over 1, 2, ... draft-tokens + 1 rows costs: prices each number of drafts")
    parser.add_argument("--draft-ms", type=float, default=0.0, help="what one draft step costs")
    parser.add_argument("--undo-ms", type=float, default=0.0, help="what a round spends keeping and putting back the state")
    parser.add_argument("--out", type=Path, help="write every record's figures as JSON")
    arguments = parser.parse_args()

    device = "cuda"
    head = DraftHead(arguments.head, device, arguments.experts)
    target = TargetHead(arguments.target, device)
    records = [r for folder in arguments.records for r in sorted(folder.glob("*.json")) if arguments.session in (None, r.stem)]

    if arguments.pass_ms and len(arguments.pass_ms) != arguments.draft_tokens + 1:
        parser.error(f"--pass-ms takes {arguments.draft_tokens + 1} costs, one for each number of rows")

    if not records:
        print("no records", file=sys.stderr)

        return 1

    runs = []

    for wiring in arguments.wiring:
        head.wiring = wiring
        results = []
        print(f"wiring {wiring}, experts {arguments.experts}; E[accepted] at K = 1..{arguments.draft_tokens}")

        for record in records:
            result = measure(record, head, target, arguments.draft_tokens)
            results.append(result)
            print(f"{result['session']:<22} {result['rounds']:>5} rounds  target {result['target_agrees']:.3f}  "
                  f"{' / '.join(f'{a:.2f}' for a in result['accepted'])}  p(d1) {result['first_expected']:.3f}  "
                  f"head experts {result['head_experts_a_round']:.1f}", flush=True)

        mean = np.mean([r["accepted"] for r in results], 0)
        print(f"{'mean of records':<22} {'':>12}  {'':>12}  {' / '.join(f'{a:.2f}' for a in mean)}  "
              f"p(d1) {np.mean([r['first_expected'] for r in results]):.3f}\n", flush=True)

        if arguments.pass_ms:
            print(f"tokens a second; undrafted {1000 / arguments.pass_ms[0]:.1f}. Rows: drafts at most. Columns: the head's own "
                  "probability a guess must reach to be checked.")
            thresholds = (0.0, 0.3, 0.5, 0.7, 0.8, 0.9)
            print("      " + "".join(f"{t:>8.1f}" for t in thresholds))

            for most in range(1, arguments.draft_tokens + 1):
                rates = [rate(results, most, t, arguments.pass_ms, arguments.draft_ms, arguments.undo_ms)[0] for t in thresholds]
                print(f"{most:>6}" + "".join(f"{r:>8.1f}" for r in rates))

            print(flush=True)

        runs.append({"wiring": wiring, "experts": arguments.experts,
                     "records": [{k: v for k, v in r.items() if k not in ("held", "confidence")} for r in results]})

    if arguments.out:
        arguments.out.write_text(json.dumps(runs, indent=1), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

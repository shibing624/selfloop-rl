#!/usr/bin/env python3
"""Exact float64 Eckart-Young QR-SVD LoRA & linear bridge souping for LoopedQwen4Moe checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, Tuple

import safetensors.torch as st_torch
import torch


def svd_soup_lora_pair(
    a_1: torch.Tensor,
    b_1: torch.Tensor,
    a_2: torch.Tensor,
    b_2: torch.Tensor,
    *,
    alpha: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Merge ``(1 - alpha) * B_1 @ A_1 + alpha * B_2 @ A_2`` via exact float64 QR-SVD to rank ``r``.

    Uses thin QR factorization in the ``2r``-dimensional subspace so runtime is ``O((m+n) r^2)``
    rather than materializing the full ``m x n`` matrix.
    """
    r = int(a_1.shape[0])
    m = int(b_1.shape[0])
    n = int(a_1.shape[1])
    if r > min(m, n):
        raise ValueError(f"LoRA rank r={r} exceeds matrix dimensions ({m}, {n}); refusing silent rank drop")
    if a_2.shape[0] != r or b_1.shape[1] != r or b_2.shape[1] != r:
        raise ValueError(
            f"LoRA rank mismatch: a_1={tuple(a_1.shape)}, b_1={tuple(b_1.shape)}, "
            f"a_2={tuple(a_2.shape)}, b_2={tuple(b_2.shape)}"
        )
    w1 = 1.0 - float(alpha)
    w2 = float(alpha)
    b_cat = torch.cat([w1 * b_1.to(torch.float64), w2 * b_2.to(torch.float64)], dim=1)  # [m, 2r]
    a_cat = torch.cat([a_1.to(torch.float64), a_2.to(torch.float64)], dim=0)  # [2r, n]
    qb, rb = torch.linalg.qr(b_cat, mode="reduced")
    qa, ra = torch.linalg.qr(a_cat.T, mode="reduced")
    core = rb @ ra.T  # [2r, 2r]
    u, s, vh = torch.linalg.svd(core, full_matrices=False)
    s_r = torch.sqrt(s[:r].clamp_min(0.0))
    b_out = (qb @ u[:, :r]) * s_r.unsqueeze(0)
    a_out = s_r.unsqueeze(1) * (vh[:r, :] @ qa.T)
    return a_out.to(a_1.dtype), b_out.to(b_1.dtype)


def soup_state_dicts(
    sd_a: Dict[str, torch.Tensor],
    sd_b: Dict[str, torch.Tensor],
    *,
    alpha: float = 0.5,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, int]]:
    """Soup two LoopedQwen4Moe checkpoint state dicts.

    Uses exact float64 QR-SVD for un-gated LoRA pairs. For ``HorizonLoRALinear`` pairs that
    carry rank-indexed ``.pass_delta`` / ``.rem_delta`` gates, linearly interpolates in
    float64 so the rank basis stays aligned with the gate tensors (never corrupts gating).
    """
    if set(sd_a.keys()) != set(sd_b.keys()):
        only_a = sorted(set(sd_a.keys()) - set(sd_b.keys()))[:5]
        only_b = sorted(set(sd_b.keys()) - set(sd_a.keys()))[:5]
        raise KeyError(f"Checkpoint key mismatch: only_a={only_a}, only_b={only_b}")

    out: Dict[str, torch.Tensor] = {}
    stats = {"svd_pairs": 0, "lerp_gated_pairs": 0, "lerp_tensors": 0}
    consumed = set()
    w1 = 1.0 - float(alpha)
    w2 = float(alpha)
    for key in sorted(sd_a.keys()):
        if key in consumed:
            continue
        if key.endswith(".lora_a"):
            prefix = key[:-7]
            b_key = prefix + ".lora_b"
            has_rank_gates = (prefix + ".pass_delta") in sd_a or (prefix + ".rem_delta") in sd_a
            if b_key in sd_a:
                if has_rank_gates:
                    out[key] = (w1 * sd_a[key].to(torch.float64) + w2 * sd_b[key].to(torch.float64)).to(sd_a[key].dtype).contiguous()
                    out[b_key] = (w1 * sd_a[b_key].to(torch.float64) + w2 * sd_b[b_key].to(torch.float64)).to(sd_a[b_key].dtype).contiguous()
                    stats["lerp_gated_pairs"] += 1
                else:
                    a_new, b_new = svd_soup_lora_pair(
                        sd_a[key], sd_a[b_key], sd_b[key], sd_b[b_key], alpha=alpha
                    )
                    out[key] = a_new.contiguous()
                    out[b_key] = b_new.contiguous()
                    stats["svd_pairs"] += 1
                consumed.add(key)
                consumed.add(b_key)
                continue
        out[key] = (w1 * sd_a[key].to(torch.float64) + w2 * sd_b[key].to(torch.float64)).to(sd_a[key].dtype).contiguous()
        stats["lerp_tensors"] += 1
        consumed.add(key)
    return out, stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Exact float64 QR-SVD LoRA & bridge souping for Qwen4 checkpoints")
    ap.add_argument("--ckpt_a", required=True)
    ap.add_argument("--ckpt_b", required=True)
    ap.add_argument("--alpha", type=float, default=0.5, help="Weight on ckpt_b (1-alpha on ckpt_a)")
    ap.add_argument("--out_ckpt", required=True)
    args = ap.parse_args()

    pa = Path(args.ckpt_a)
    pb = Path(args.ckpt_b)
    out_p = Path(args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    sd_a = st_torch.load_file(str(pa), device="cpu")
    sd_b = st_torch.load_file(str(pb), device="cpu")
    merged, stats = soup_state_dicts(sd_a, sd_b, alpha=float(args.alpha))
    st_torch.save_file(merged, str(out_p), metadata={"format": "alesha-v3"})

    digest = hashlib.sha256(out_p.read_bytes()).hexdigest()
    meta_a_p = pa.with_suffix(".json")
    meta_b_p = pb.with_suffix(".json")
    meta = json.loads(meta_a_p.read_text(encoding="utf-8")) if meta_a_p.exists() else {}
    meta_b = json.loads(meta_b_p.read_text(encoding="utf-8")) if meta_b_p.exists() else {}
    meta["sha256"] = digest
    meta["soup"] = {
        "ckpt_a": str(pa),
        "ckpt_b": str(pb),
        "step_a": meta.get("step"),
        "step_b": meta_b.get("step"),
        "alpha": float(args.alpha),
        "method": "exact_f64_qr_svd_and_gated_lerp",
        **stats,
    }
    out_p.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"out_ckpt": str(out_p), "n_tensors": len(merged), "sha256": digest, **stats}), flush=True)


if __name__ == "__main__":
    main()

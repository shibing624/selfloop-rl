# Copyright (c) 2026 Jason Titus (checkpoint/adapter spec) & SelfLoop-RL Authors (MIT License).
"""Differentiable 2-GPU Pipeline `LoopedQwen4Moe` wrapper & cached generator for Qwen4-35B-A3B (`qwen4_moe`).

Designed for `transformers>=5.26.0,<5.28` (`Qwen4MoeForConditionalGeneration` / `Qwen4MoeTextModel`):
  - Streams BF16 shards with `POSIX_FADV_DONTNEED`, skipping `model.visual.*` & `mtp.*`.
  - Keeps the `40.96 GB` `layers.1.ple.ple_embedding.ngram_embedding` (128 sharded tables) in host CPU RAM
    (natively supported by `Qwen4MoeTextNGramEmbedding.forward`).
  - Splits `L0..split_layer-1` on `dev0` and `L_split..39` + `hyper_connection_mixer` + `lm_head` on `dev1`
    (~33 GB + ~36 GB on 2x H20/H100/H200, leaving ~60 GB/GPU free for activations & KV/GDN caches).
  - Supports `alesha_v3` checkpoints (`sliderforthewin/Looped-Qwen4-35B-A3B:ckpt_best_alesha_v3.safetensors`)
    and SelfLoop-RL training with 100% frozen 35B MoE backbone (12.8M trainable adapter params).
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import safetensors
import safetensors.torch as st_torch
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .loop_math import (
    FourStreamWorkspaceEntry,
    GroupedCrossPassMixer,
    HorizonLoRALinear,
    LoopNextConfig,
    apply_loop_cd_hidden,
)

_SHARD_RE = re.compile(r"^(.*)\.shard_(\d+)\.weight$")


@dataclass
class LoopedQwen4MoeOutput:
    last_hidden_state: torch.Tensor
    teacher_hidden_state: Optional[torch.Tensor] = None


@dataclass
class GeneratedSample:
    token_ids: List[int]
    finish_reason: str  # "stop" | "length"


def _fadvise_dontneed(path: Path) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            fd = os.open(str(path), os.O_RDONLY)
            try:
                sz = os.fstat(fd).st_size
                os.posix_fadvise(fd, 0, sz, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            pass


def is_alesha_v3_state_dict(tensors: Dict[str, torch.Tensor]) -> bool:
    return any(k.startswith("core_steps.") or k.startswith("coda.") for k in tensors)


def resolve_checkpoint_spec(ckpt_spec: str | Path) -> Tuple[Path, Optional[Path]]:
    raw = str(ckpt_spec).strip()
    cand = Path(raw).expanduser()
    if cand.is_file():
        mp = cand.with_suffix(".json")
        return cand.resolve(), (mp.resolve() if mp.is_file() else None)
    if cand.is_dir():
        for name in ("ckpt_best_alesha_v3.safetensors", "ckpt_final.safetensors"):
            pref = cand / name
            if pref.is_file():
                mp = pref.with_suffix(".json")
                return pref.resolve(), (mp.resolve() if mp.is_file() else None)
        sfs = sorted(cand.glob("*.safetensors"))
        if len(sfs) == 1:
            mp = sfs[0].with_suffix(".json")
            return sfs[0].resolve(), (mp.resolve() if mp.is_file() else None)

    repo_id: Optional[str] = None
    ckpt_rel: Optional[str] = None
    if ":" in raw and not cand.exists():
        repo_id, ckpt_rel = raw.split(":", 1)
    elif "/" in raw and not raw.endswith(".safetensors") and not cand.exists() and len(raw.split("/")) == 2:
        repo_id, ckpt_rel = raw, "ckpt_best_alesha_v3.safetensors"

    if repo_id and ckpt_rel:
        from huggingface_hub import hf_hub_download

        local_ckpt = Path(hf_hub_download(repo_id=repo_id, filename=ckpt_rel))
        meta_path: Optional[Path] = None
        if ckpt_rel.endswith(".safetensors"):
            meta_rel = ckpt_rel[: -len(".safetensors")] + ".json"
            try:
                meta_path = Path(hf_hub_download(repo_id=repo_id, filename=meta_rel))
            except Exception:
                sibling = local_ckpt.with_suffix(".json")
                meta_path = sibling if sibling.is_file() else None
        return local_ckpt, meta_path

    mp = cand.with_suffix(".json")
    return cand, (mp if mp.is_file() else None)


def infer_loop_config_from_ckpt(
    meta: dict,
    tensors: Dict[str, torch.Tensor],
    *,
    default_core_start: int = 12,
    default_core_end: int = 28,
    default_hc_count: int = 4,
    default_hidden_size: int = 2048,
    **overrides,
) -> LoopNextConfig:
    eff_meta = dict(meta or {})
    lc_sub = dict(eff_meta["loop_config"]) if isinstance(eff_meta.get("loop_config"), dict) else dict(eff_meta)
    if is_alesha_v3_state_dict(tensors):
        eff_meta.setdefault("version", 3)
        lc_sub.setdefault("mode", "gated_workspace")
        core_ids = [int(k.split(".")[1]) for k in tensors if k.startswith("core_steps.")]
        coda_ids = [int(k.split(".")[1]) for k in tensors if k.startswith("coda.")]
        cs = int(overrides.get("core_start", lc_sub.get("core_start", default_core_start)))
        ce = int(overrides.get("core_end", lc_sub.get("core_end", cs + (max(core_ids) + 1 if core_ids else (default_core_end - default_core_start)))))
        lc_sub.setdefault("core_start", cs)
        lc_sub.setdefault("core_end", ce)
        lc_sub.setdefault("coda_lora_layers", max(coda_ids) + 1 if coda_ids else 0)
        if "workspace_entry.entry_a" in tensors:
            lc_sub.setdefault("entry_rank", int(tensors["workspace_entry.entry_a"].shape[0]))
        mixer_step_ids = sorted(
            {cs + int(k.split(".")[1]) for k in tensors if k.startswith("core_steps.") and ".mixer." in k}
        )
        if mixer_step_ids:
            lc_sub.setdefault("mixer_layers", tuple(mixer_step_ids))
            first_mix = f"core_steps.{mixer_step_ids[0] - cs}.mixer.mix_a"
            if first_mix in tensors:
                lc_sub.setdefault("mixer_rank", int(tensors[first_mix].shape[0]))
        if "workspace_entry.g_state_pass" in tensors:
            lc_sub.setdefault("max_passes", int(tensors["workspace_entry.g_state_pass"].shape[0]) + 1)
        core_lora_a = next(
            (v for k, v in tensors.items() if k.startswith("core_steps.") and k.endswith(".lora_a") and ".mlp.gate." not in k),
            None,
        )
        lc_sub.setdefault("lora_rank", int(core_lora_a.shape[0]) if core_lora_a is not None else 0)
        coda_lora_a = next(
            (v for k, v in tensors.items() if k.startswith("coda.") and k.endswith(".lora_a") and ".mlp.gate." not in k),
            None,
        )
        lc_sub.setdefault("coda_lora_rank", int(coda_lora_a.shape[0]) if coda_lora_a is not None else 0)
    lc_sub.setdefault("hc_count", int(default_hc_count))
    lc_sub.setdefault("hidden_size", int(default_hidden_size))
    if isinstance(eff_meta.get("loop_config"), dict):
        eff_meta["loop_config"] = lc_sub
    else:
        eff_meta = lc_sub
    return LoopNextConfig.from_dict(eff_meta, **overrides)


def convert_alesha_v3_state_dict(
    raw_tensors: Dict[str, torch.Tensor],
    *,
    core_start: int = 12,
    core_end: int = 28,
    hc_count: int = 4,
    hidden_size: int = 2048,
    router_proj_subkey: str = "mlp.gate.lora_proj",
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    out: Dict[str, torch.Tensor] = {}
    bridges: Dict[str, torch.Tensor] = {}
    hc = int(hc_count)
    hd = int(hidden_size)

    for k, t in raw_tensors.items():
        if k.startswith("dflash_bridges."):
            bridges[k] = t.detach().cpu().contiguous()
            continue
        if k in ("workspace_entry.entry_a", "workspace_entry.entry_b"):
            out[k] = t.float().contiguous()
            continue
        if k in ("workspace_entry.norm_a.weight", "workspace_entry.norm_s.weight"):
            out[k] = (t.float().reshape(hc, hd) - 1.0).contiguous()
            continue
        if k in ("workspace_entry.g_state_base", "workspace_entry.g_mix_base"):
            out[k] = t.float().reshape(hc, hd).contiguous()
            continue
        if k in (
            "workspace_entry.g_state_pass",
            "workspace_entry.g_state_rem",
            "workspace_entry.g_mix_pass",
            "workspace_entry.g_mix_rem",
        ):
            out[k] = t.float().reshape(-1, hc, hd).contiguous()
            continue
        if k.startswith("core_steps."):
            parts = k.split(".")
            step_idx = int(parts[1])
            lid = int(core_start) + step_idx
            kind = parts[2]
            rest = ".".join(parts[3:])
            if kind == "mixer":
                pfx = f"cross_pass_mixers.{lid}."
                if rest == "norm.weight":
                    out[pfx + rest] = (t.float().reshape(hc, hd) - 1.0).contiguous()
                elif rest in ("mix_a", "mix_b"):
                    out[pfx + rest] = t.float().contiguous()
                elif rest in ("gamma", "delta_kappa"):
                    out[pfx + rest] = t.float().reshape(hc, hd).contiguous()
                elif rest in ("gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
                    out[pfx + rest] = t.float().reshape(-1, hc, hd).contiguous()
                else:
                    out[pfx + rest] = t
            elif kind == "layer":
                if rest.startswith("mlp.gate."):
                    leaf = rest[len("mlp.gate.") :]
                    out[f"layers.{lid}.{router_proj_subkey}.{leaf}"] = t.float().contiguous()
                else:
                    out[f"layers.{lid}.{rest}"] = t.float().contiguous()
            else:
                out[k] = t
            continue
        if k.startswith("coda."):
            parts = k.split(".")
            coda_idx = int(parts[1])
            lid = int(core_end) + coda_idx
            rest = ".".join(parts[2:])
            if rest.startswith("mlp.gate."):
                leaf = rest[len("mlp.gate.") :]
                out[f"layers.{lid}.{router_proj_subkey}.{leaf}"] = t.float().contiguous()
            else:
                out[f"layers.{lid}.{rest}"] = t.float().contiguous()
            continue
        out[k] = t
    return out, bridges


def export_alesha_v3_state_dict(
    canonical_tensors: Dict[str, torch.Tensor],
    *,
    core_start: int = 12,
    core_end: int = 28,
    router_proj_subkey: str = "mlp.gate.lora_proj",
    dflash_bridges: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, t in canonical_tensors.items():
        tf = t.detach().cpu().float().contiguous()
        if k in ("workspace_entry.entry_a", "workspace_entry.entry_b"):
            out[k] = tf
            continue
        if k in ("workspace_entry.norm_a.weight", "workspace_entry.norm_s.weight"):
            out[k] = (tf.reshape(-1) + 1.0).contiguous()
            continue
        if k in ("workspace_entry.g_state_base", "workspace_entry.g_mix_base"):
            out[k] = tf.reshape(-1).contiguous()
            continue
        if k in (
            "workspace_entry.g_state_pass",
            "workspace_entry.g_state_rem",
            "workspace_entry.g_mix_pass",
            "workspace_entry.g_mix_rem",
        ):
            out[k] = tf.reshape(tf.shape[0], -1).contiguous()
            continue
        if k.startswith("cross_pass_mixers."):
            parts = k.split(".")
            lid = int(parts[1])
            step_idx = lid - int(core_start)
            rest = ".".join(parts[2:])
            pfx = f"core_steps.{step_idx}.mixer."
            if rest == "norm.weight":
                out[pfx + rest] = (tf.reshape(-1) + 1.0).contiguous()
            elif rest in ("gamma", "delta_kappa"):
                out[pfx + rest] = tf.reshape(-1).contiguous()
            elif rest in ("gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
                out[pfx + rest] = tf.reshape(tf.shape[0], -1).contiguous()
            else:
                out[pfx + rest] = tf
            continue
        if k.startswith("layers."):
            parts = k.split(".")
            lid = int(parts[1])
            rest = ".".join(parts[2:])
            if rest.startswith(f"{router_proj_subkey}."):
                leaf = rest[len(f"{router_proj_subkey}.") :]
                rest_v3 = f"mlp.gate.{leaf}"
            else:
                rest_v3 = rest
            if int(core_start) <= lid < int(core_end):
                out[f"core_steps.{lid - int(core_start)}.layer.{rest_v3}"] = tf
            else:
                out[f"coda.{lid - int(core_end)}.{rest_v3}"] = tf
            continue
        out[k] = tf

    if dflash_bridges:
        for bk, bt in dflash_bridges.items():
            out[bk] = bt.detach().cpu().contiguous()
    return out


class PipelineQwen4MoeLM(nn.Module):
    """Lightweight container matching `text_model` + `lm_head` across `(dev0, dev1)`."""

    def __init__(
        self,
        text_model: nn.Module,
        lm_head: nn.Linear,
        rotary_emb_dev1: nn.Module,
        *,
        split_layer: int,
        dev0: torch.device,
        dev1: torch.device,
    ) -> None:
        super().__init__()
        self.text_model = text_model
        self.lm_head = lm_head
        self.rotary_emb_dev1 = rotary_emb_dev1
        self.split_layer = int(split_layer)
        self.dev0 = dev0
        self.dev1 = dev1
        self.model = text_model  # Alias for uniform `.model` access


def _allocate_module_tensors(mod: nn.Module, target_device: torch.device, compute_dtype: torch.dtype) -> None:
    """Replace meta parameters & buffers on `mod` with materialized empty/default tensors on `target_device`."""
    for name, param in list(mod._parameters.items()):
        if param is not None and param.device.type == "meta":
            dt = compute_dtype if param.dtype.is_floating_point else param.dtype
            # Keep float32 for norms/A_log/dt_bias if model defines them float32, else compute_dtype
            if param.dtype == torch.float32 and any(
                k in name for k in ("A_log", "dt_bias")
            ):
                dt = torch.float32
            mod._parameters[name] = nn.Parameter(
                torch.empty(param.shape, dtype=dt, device=target_device),
                requires_grad=False,
            )
    for name, buf in list(mod._buffers.items()):
        if buf is not None and buf.device.type == "meta":
            mod._buffers[name] = torch.empty(buf.shape, dtype=buf.dtype, device=target_device)


def load_qwen4_moe_pipeline_2gpu(
    model_dir: str | Path,
    *,
    split_layer: int = 20,
    dev0: torch.device | str = "cuda:0",
    dev1: torch.device | str = "cuda:1",
    ple_device: torch.device | str = "cpu",
    compute_dtype: torch.dtype = torch.bfloat16,
    experts_impl: str = "grouped_mm",
) -> PipelineQwen4MoeLM:
    """Load `Qwen4-35B-A3B` (`qwen4_moe`) across `(dev0, dev1)` with `40.96 GB` PLE on `ple_device`."""
    from transformers.models.qwen4_moe import Qwen4MoeConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextModel,
        Qwen4MoeTextRotaryEmbedding,
        _build_layer_multipliers,
    )

    model_path = Path(model_dir)
    d0 = torch.device(dev0)
    d1 = torch.device(dev1)
    ple_d = torch.device(ple_device)

    cfg = Qwen4MoeConfig.from_pretrained(str(model_path))
    text_cfg = cfg.text_config
    text_cfg._attn_implementation = "sdpa"
    text_cfg._experts_implementation = experts_impl

    with torch.device("meta"):
        text_model = Qwen4MoeTextModel(text_cfg)
        lm_head = nn.Linear(text_cfg.hidden_size, text_cfg.vocab_size, bias=False, dtype=compute_dtype)

    # Materialize rotary embeddings on both devices
    text_model.rotary_emb = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(d0)
    rotary_emb_dev1 = (
        text_model.rotary_emb if d0 == d1 else Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(d1)
    )

    # Materialize embed_tokens (d0), hyper_connection_mixer (d1), lm_head (d1)
    for mod in text_model.embed_tokens.modules():
        _allocate_module_tensors(mod, d0, compute_dtype)
    for mod in text_model.hyper_connection_mixer.modules():
        _allocate_module_tensors(mod, d1, compute_dtype)
    _allocate_module_tensors(lm_head, d1, compute_dtype)

    num_layers = int(text_cfg.num_hidden_layers)
    split_ngram_parts = int(getattr(text_cfg, "split_ngram_parts", 128))
    for lid in range(num_layers):
        ldev = d0 if lid < int(split_layer) else d1
        layer = text_model.layers[lid]
        for mod_name, mod in layer.named_modules():
            if "ple_embedding.ngram_embedding" in mod_name:
                continue
            _allocate_module_tensors(mod, ldev, compute_dtype)
        if layer.ple is not None:
            ng = layer.ple.ple_embedding
            ng.layer_multipliers = nn.Buffer(
                _build_layer_multipliers(ng.unigram_vocab_size, ng.ngram_size, ng.ple_layer_index, ng.seed).to(ldev)
            )
            ng.ngram_heads_vocab_sizes = nn.Buffer(torch.tensor(ng.head_vocab_sizes, dtype=torch.long, device=ldev))
            ng.ngram_heads_offsets = nn.Buffer(torch.tensor(ng.head_offsets, dtype=torch.long, device=ldev))
            _allocate_module_tensors(ng.ngram_embedding, ple_d, compute_dtype)

    # Build target parameter map
    param_map: Dict[str, torch.Tensor] = {"lm_head.weight": lm_head.weight}
    for name, p in text_model.named_parameters():
        param_map[name] = p

    idx_path = model_path / "model.safetensors.index.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map: Dict[str, str] = idx_data["weight_map"]
    needed_shards = sorted(
        {
            sf
            for k, sf in weight_map.items()
            if not k.startswith("model.visual.") and not k.startswith("mtp.")
        }
    )

    loaded_keys = set()
    ngram_shard_counts: Dict[str, int] = {}
    with torch.no_grad():
        for sf in needed_shards:
            sp = model_path / sf
            with safetensors.safe_open(str(sp), framework="pt", device="cpu") as f:
                for raw_key in f.keys():
                    if raw_key.startswith("model.visual.") or raw_key.startswith("mtp."):
                        continue
                    k = raw_key[len("model.language_model.") :] if raw_key.startswith("model.language_model.") else raw_key
                    if k.startswith("model.") and k[len("model.") :] in param_map:
                        k = k[len("model.") :]

                    m = _SHARD_RE.match(k)
                    if m:
                        base_k = f"{m.group(1)}.weight"
                        part_idx = int(m.group(2))
                        if base_k in param_map:
                            t = f.get_tensor(raw_key)
                            dst = param_map[base_k]
                            rows_per = t.shape[0]
                            r0 = part_idx * rows_per
                            dst[r0 : r0 + rows_per].copy_(t.to(dtype=dst.dtype))
                            ngram_shard_counts[base_k] = ngram_shard_counts.get(base_k, 0) + 1
                            loaded_keys.add(base_k)
                            continue

                    if k in param_map:
                        t = f.get_tensor(raw_key)
                        dst = param_map[k]
                        dst.copy_(t.to(device=dst.device, dtype=dst.dtype))
                        loaded_keys.add(k)
            _fadvise_dontneed(sp)

    missing = sorted(set(param_map.keys()) - loaded_keys)
    if missing:
        raise RuntimeError(f"Missing {len(missing)} weights while loading Qwen4-35B-A3B, e.g. {missing[:8]}")
    for bk, cnt in ngram_shard_counts.items():
        if cnt != split_ngram_parts:
            raise RuntimeError(f"Incomplete sharded embedding {bk}: loaded {cnt}/{split_ngram_parts} parts")

    pipe = PipelineQwen4MoeLM(
        text_model=text_model,
        lm_head=lm_head,
        rotary_emb_dev1=rotary_emb_dev1,
        split_layer=split_layer,
        dev0=d0,
        dev1=d1,
    )
    pipe.eval()
    return pipe


class LoopedQwen4Moe(nn.Module):
    """Recurrent-depth adapter wrapper around `Qwen4-35B-A3B` (`qwen4_moe`)."""

    def __init__(self, base_model: PipelineQwen4MoeLM | nn.Module, loop_cfg: LoopNextConfig) -> None:
        super().__init__()
        self.base_model = base_model
        if isinstance(base_model, PipelineQwen4MoeLM):
            self.text_model = base_model.text_model
            self.lm_head = base_model.lm_head
            self.rotary_emb_dev1 = base_model.rotary_emb_dev1
            self.split_layer = base_model.split_layer
            self.dev0 = base_model.dev0
            self.dev1 = base_model.dev1
        else:
            self.text_model = (
                base_model.model.language_model
                if hasattr(base_model.model, "language_model")
                else base_model.model
            )
            self.lm_head = base_model.lm_head
            self.rotary_emb_dev1 = self.text_model.rotary_emb
            self.split_layer = int(loop_cfg.core_end)
            d = next(self.text_model.parameters()).device
            self.dev0 = d
            self.dev1 = d

        self.config = self.text_model.config
        self.loop_cfg = loop_cfg

        n_layers = int(self.config.num_hidden_layers)
        if loop_cfg.core_end > n_layers:
            raise ValueError(f"core_end={loop_cfg.core_end} exceeds num_hidden_layers={n_layers}")

        # Freeze 100% of base backbone weights
        for p in self.base_model.parameters():
            p.requires_grad_(False)

        def _layer_dev(lid: int) -> torch.device:
            return self.dev0 if lid < self.split_layer else self.dev1

        self.workspace_entry = FourStreamWorkspaceEntry(
            hc_count=loop_cfg.hc_count,
            hidden_size=loop_cfg.hidden_size,
            rank=loop_cfg.entry_rank,
            max_extra_passes=loop_cfg.max_extra_passes,
            per_pass_conditioning=loop_cfg.per_pass_conditioning,
            s_hat_mode=loop_cfg.s_hat_mode,
            delta_rms_match=loop_cfg.delta_rms_match,
        ).to(_layer_dev(loop_cfg.core_start))

        self.cross_pass_mixers = nn.ModuleDict(
            {
                str(lid): GroupedCrossPassMixer(
                    hc_count=loop_cfg.hc_count,
                    hidden_size=loop_cfg.hidden_size,
                    rank=loop_cfg.mixer_rank,
                    max_extra_passes=loop_cfg.max_extra_passes,
                    per_pass_conditioning=loop_cfg.per_pass_conditioning,
                    delta_rms_match=loop_cfg.delta_rms_match,
                ).to(_layer_dev(lid))
                for lid in loop_cfg.mixer_layers
            }
        )
        self.dflash_bridges: Dict[str, torch.Tensor] = {}

    def _compute_masks_and_pos(
        self,
        embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        cache: Any = None,
    ) -> Tuple[Dict[str, Any], Optional[torch.Tensor], Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            create_compression_mask,
            create_recurrent_attention_mask,
        )

        if position_ids is None:
            past_seen = cache.get_seq_length() if cache is not None else 0
            pos = torch.arange(embeds.shape[1], device=embeds.device) + past_seen
            pos3 = pos.view(1, 1, -1).expand(3, embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            pos3 = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
        elif position_ids.shape[0] == 4:
            pos3 = position_ids[1:]
        else:
            pos3 = position_ids

        if isinstance(attention_mask, dict):
            causal_mask_mapping = attention_mask
        else:
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": embeds,
                "attention_mask": attention_mask,
                "cache": cache,
            }
            causal_mask_mapping = {
                "indexed_attention": create_compression_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }

        conv_mask = causal_mask_mapping.get("linear_attention")
        pos_emb_0 = self.text_model.rotary_emb(embeds, pos3)
        if self.dev1 == self.dev0:
            pos_emb_1 = pos_emb_0
        else:
            pos_emb_1 = (pos_emb_0[0].to(self.dev1), pos_emb_0[1].to(self.dev1))
        return causal_mask_mapping, conv_mask, pos_emb_0, pos_emb_1

    def _layer_inputs_for_dev(
        self,
        lid: int,
        stream_h: torch.Tensor,
        causal_mask_mapping: Dict[str, Any],
        conv_mask: Optional[torch.Tensor],
        pos_emb_0: Tuple[torch.Tensor, torch.Tensor],
        pos_emb_1: Tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, Any, Optional[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
        ldev = self.dev0 if lid < self.split_layer else self.dev1
        if stream_h.device != ldev:
            stream_h = stream_h.to(ldev)
        pos_emb = pos_emb_0 if ldev == self.dev0 else pos_emb_1
        idx_mask = causal_mask_mapping["indexed_attention"]
        if idx_mask is not None and idx_mask.device != ldev:
            idx_mask = idx_mask.to(ldev)
        cmask = conv_mask.to(ldev) if (conv_mask is not None and conv_mask.device != ldev) else conv_mask
        return stream_h, idx_mask, cmask, pos_emb

    def _run_layer(
        self,
        lid: int,
        stream_h: torch.Tensor,
        causal_mask_mapping: Dict[str, Any],
        conv_mask: Optional[torch.Tensor],
        pos_emb_0: Tuple[torch.Tensor, torch.Tensor],
        pos_emb_1: Tuple[torch.Tensor, torch.Tensor],
        *,
        cache: Any = None,
        ple_input_ids: Optional[torch.Tensor] = None,
        use_ckpt: bool = False,
    ) -> torch.Tensor:
        layer = self.text_model.layers[lid]
        sh, idx_m, cm, pe = self._layer_inputs_for_dev(
            lid, stream_h, causal_mask_mapping, conv_mask, pos_emb_0, pos_emb_1
        )
        pids = ple_input_ids.to(sh.device) if (ple_input_ids is not None and layer.ple is not None) else None
        if not use_ckpt:
            return layer(
                sh,
                position_embeddings=pe,
                attention_mask=idx_m,
                conv_mask=cm,
                cache=cache,
                ple_input_ids=pids,
            )

        def _fn(h_in: torch.Tensor) -> torch.Tensor:
            return layer(
                h_in,
                position_embeddings=pe,
                attention_mask=idx_m,
                conv_mask=cm,
                cache=cache,
                ple_input_ids=pids,
            )

        return grad_checkpoint(_fn, sh, use_reentrant=False)

    @torch.no_grad()
    def produce_boundary_anchor(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any], Optional[torch.Tensor], Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
        ids0 = input_ids.to(self.dev0)
        am0 = attention_mask.to(self.dev0) if attention_mask is not None else None
        embeds = self.text_model.embed_tokens(ids0)
        causal_mask_mapping, conv_mask, pos_emb_0, pos_emb_1 = self._compute_masks_and_pos(
            embeds, am0, position_ids, cache=None
        )
        ple_ids = ids0
        if self.config.ple_layer_ids and conv_mask is not None:
            eos = self.config.eos_token_id[0] if isinstance(self.config.eos_token_id, list) else self.config.eos_token_id
            ple_ids = torch.where(conv_mask.bool(), ids0, eos)
        stream_h = embeds.repeat(1, 1, self.config.hc_count)
        for lid in range(self.loop_cfg.core_start):
            stream_h = self._run_layer(
                lid, stream_h, causal_mask_mapping, conv_mask, pos_emb_0, pos_emb_1, ple_input_ids=ple_ids
            )
        return stream_h.detach(), causal_mask_mapping, conv_mask, pos_emb_0, pos_emb_1

    def forward_from_anchor(
        self,
        anchor_h: torch.Tensor,
        causal_mask_mapping: Dict[str, Any],
        conv_mask: Optional[torch.Tensor],
        pos_emb_0: Tuple[torch.Tensor, torch.Tensor],
        pos_emb_1: Tuple[torch.Tensor, torch.Tensor],
        *,
        num_passes: Optional[int] = None,
        return_teacher_coda: bool = False,
        apply_loop_cd: bool = False,
        loop_cd_omega: Optional[float] = None,
        loop_cd_ref: Optional[str] = None,
    ) -> LoopedQwen4MoeOutput:
        T = int(num_passes if num_passes is not None else self.loop_cfg.num_passes)
        n_layers = int(self.config.num_hidden_layers)
        mixer_set = set(self.loop_cfg.mixer_layers)
        is_core_exit = self.loop_cfg.mixer_source == "core_exit"
        use_ckpt = bool(self.training and self.loop_cfg.grad_checkpoint)

        # Pass 0: frozen stem detached from autograd
        prev_taps: Dict[int, torch.Tensor] = {}
        with torch.no_grad():
            h = anchor_h.detach()
            for lid in range(self.loop_cfg.core_start, self.loop_cfg.core_end):
                if not is_core_exit and lid in mixer_set and T > 1:
                    prev_taps[lid] = h.detach()
                h = self._run_layer(lid, h, causal_mask_mapping, conv_mask, pos_emb_0, pos_emb_1)
            s_0 = h.detach()

            if T == 1:
                for lid in range(self.loop_cfg.core_end, n_layers):
                    h = self._run_layer(lid, h, causal_mask_mapping, conv_mask, pos_emb_0, pos_emb_1)
                if h.device != self.dev1:
                    h = h.to(self.dev1)
                last_h = self.text_model.hyper_connection_mixer(h)
                return LoopedQwen4MoeOutput(
                    last_hidden_state=last_h,
                    teacher_hidden_state=last_h if return_teacher_coda else None,
                )

            teacher_h = None
            if return_teacher_coda:
                ht = s_0
                for lid in range(self.loop_cfg.core_end, n_layers):
                    ht = self._run_layer(lid, ht, causal_mask_mapping, conv_mask, pos_emb_0, pos_emb_1)
                if ht.device != self.dev1:
                    ht = ht.to(self.dev1)
                teacher_h = self.text_model.hyper_connection_mixer(ht).detach()

        # Extra recurrent passes p = 1..T-1
        s_prev = s_0
        s_penultimate = s_0
        entry_dev = next(self.workspace_entry.parameters()).device
        for p in range(1, T):
            if p == T - 1:
                s_penultimate = s_prev
            p_eff, r_eff = self.loop_cfg.pass_indices(p, T)
            anc_in = anchor_h.detach().to(entry_dev)
            sp_in = s_prev.to(entry_dev)
            if use_ckpt:
                x_p = grad_checkpoint(
                    lambda a_in, s_in, _pe=p_eff, _re=r_eff: self.workspace_entry(a_in, s_in, _pe, _re),
                    anc_in,
                    sp_in,
                    use_reentrant=False,
                )
            else:
                x_p = self.workspace_entry(anc_in, sp_in, p_eff, r_eff)

            next_taps: Dict[int, torch.Tensor] = {}
            h_cur = x_p
            for lid in range(self.loop_cfg.core_start, self.loop_cfg.core_end):
                if lid in mixer_set:
                    mix_mod = self.cross_pass_mixers[str(lid)]
                    m_dev = next(mix_mod.parameters()).device
                    m_prev = (s_prev if is_core_exit else prev_taps[lid]).to(m_dev)
                    if not is_core_exit and p < T - 1:
                        next_taps[lid] = h_cur
                    h_in_m = h_cur.to(m_dev)
                    if use_ckpt:
                        h_cur = grad_checkpoint(
                            lambda x_in, m_in, _mm=mix_mod, _pe=p_eff, _re=r_eff: _mm(x_in, m_in, _pe, _re),
                            h_in_m,
                            m_prev,
                            use_reentrant=False,
                        )
                    else:
                        h_cur = mix_mod(h_in_m, m_prev, p_eff, r_eff)
                h_cur = self._run_layer(
                    lid, h_cur, causal_mask_mapping, conv_mask, pos_emb_0, pos_emb_1, use_ckpt=use_ckpt
                )
            prev_taps = next_taps
            s_prev = h_cur

        coda_in = s_prev
        omega = float(self.loop_cfg.loop_cd_omega if loop_cd_omega is None else loop_cd_omega)
        eff_cd_ref = self.loop_cfg.loop_cd_ref if loop_cd_ref is None else str(loop_cd_ref)
        if apply_loop_cd and omega != 0.0 and T >= 2:
            ref_s = (s_0 if eff_cd_ref == "first" else s_penultimate).to(coda_in.device)
            coda_in = apply_loop_cd_hidden(
                coda_in,
                ref_s,
                omega,
                hc_count=self.loop_cfg.hc_count,
                rms_match_streams=self.loop_cfg.loop_cd_rms_match,
                rms_mode=self.loop_cfg.loop_cd_rms_mode,
            )

        h_coda = coda_in
        for lid in range(self.loop_cfg.core_end, n_layers):
            h_coda = self._run_layer(
                lid, h_coda, causal_mask_mapping, conv_mask, pos_emb_0, pos_emb_1, use_ckpt=use_ckpt
            )
        if h_coda.device != self.dev1:
            h_coda = h_coda.to(self.dev1)
        last_h = self.text_model.hyper_connection_mixer(h_coda)
        return LoopedQwen4MoeOutput(last_hidden_state=last_h, teacher_hidden_state=teacher_h)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        *,
        num_passes: Optional[int] = None,
        return_logits: bool = True,
        return_teacher_coda: bool = False,
        apply_loop_cd: bool = False,
        loop_cd_omega: Optional[float] = None,
        loop_cd_ref: Optional[str] = None,
    ):
        anchor_h, cmm, cm, pe0, pe1 = self.produce_boundary_anchor(
            input_ids, attention_mask=attention_mask, position_ids=position_ids
        )
        out = self.forward_from_anchor(
            anchor_h,
            cmm,
            cm,
            pe0,
            pe1,
            num_passes=num_passes,
            return_teacher_coda=return_teacher_coda,
            apply_loop_cd=apply_loop_cd,
            loop_cd_omega=loop_cd_omega,
            loop_cd_ref=loop_cd_ref,
        )
        return self.lm_head(out.last_hidden_state) if return_logits else out

    def all_loop_named_parameters(self) -> List[Tuple[str, nn.Parameter]]:
        out: List[Tuple[str, nn.Parameter]] = []
        for n, p in self.workspace_entry.named_parameters():
            out.append((f"workspace_entry.{n}", p))
        for n, p in self.cross_pass_mixers.named_parameters():
            out.append((f"cross_pass_mixers.{n}", p))
        return out

    def trainable_named_parameters(self) -> List[Tuple[str, nn.Parameter]]:
        return [(n, p) for n, p in self.all_loop_named_parameters() if p.requires_grad]

    def loop_state_dict(self) -> Dict[str, torch.Tensor]:
        return {name: p.detach().cpu().contiguous() for name, p in self.all_loop_named_parameters()}

    def parameter_groups(
        self, base_lr: float = 2e-5, gate_lr_mult: float = 10.0, weight_decay: float = 0.0
    ) -> Tuple[List[dict], List[nn.Parameter], List[nn.Parameter]]:
        import math

        gate_params: List[nn.Parameter] = []
        mixer_params: List[nn.Parameter] = []
        state_gate_params: List[nn.Parameter] = []
        gmix_gate_params: List[nn.Parameter] = []
        gamma_gate_params: List[nn.Parameter] = []
        slow_gate_params: List[nn.Parameter] = []
        norm_params: List[nn.Parameter] = []

        slow_suffixes = (
            "g_state_pass",
            "g_state_rem",
            "g_mix_pass",
            "g_mix_rem",
            "gamma_pass",
            "gamma_rem",
            "delta_kappa",
            "dkappa_pass",
            "dkappa_rem",
        )
        for name, param in self.trainable_named_parameters():
            if name.endswith("g_state_base"):
                state_gate_params.append(param)
                gate_params.append(param)
            elif name.endswith("g_mix_base"):
                gmix_gate_params.append(param)
                gate_params.append(param)
            elif name.endswith(".gamma"):
                gamma_gate_params.append(param)
                gate_params.append(param)
            elif name.endswith(slow_suffixes):
                slow_gate_params.append(param)
                gate_params.append(param)
            elif name.endswith(".weight"):
                norm_params.append(param)
                gate_params.append(param)
            else:
                mixer_params.append(param)

        n_mixers = max(1, len(gamma_gate_params))
        gamma_lr = float(base_lr) / math.sqrt(float(n_mixers))
        slow_lr = float(base_lr) * 0.4
        groups: List[dict] = []
        if state_gate_params:
            groups.append({"params": state_gate_params, "lr": float(base_lr) * float(gate_lr_mult), "weight_decay": 0.0})
        if gmix_gate_params:
            groups.append({"params": gmix_gate_params, "lr": float(base_lr), "weight_decay": 0.0})
        if gamma_gate_params:
            groups.append({"params": gamma_gate_params, "lr": gamma_lr, "weight_decay": 0.0})
        if slow_gate_params or norm_params:
            groups.append({"params": slow_gate_params + norm_params, "lr": slow_lr, "weight_decay": 0.0})
        if mixer_params:
            groups.append({"params": mixer_params, "lr": float(base_lr), "weight_decay": float(weight_decay)})
        return groups, gate_params, mixer_params

    def save_alesha_v3_checkpoint(self, path: str | Path, *, step: int = 0, extra_meta: Optional[dict] = None) -> Path:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        sd_v3 = export_alesha_v3_state_dict(
            self.loop_state_dict(),
            core_start=self.loop_cfg.core_start,
            core_end=self.loop_cfg.core_end,
            dflash_bridges=self.dflash_bridges,
        )
        st_torch.save_file(sd_v3, str(ckpt_path), metadata={"format": "alesha-v3"})
        sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        lcfg = self.loop_cfg
        meta = {
            "version": 3,
            "step": int(step),
            "sha256": sha,
            "T_max": int(lcfg.max_trained_passes),
            "num_tensors": len(sd_v3),
            "num_parameters": int(sum(t.numel() for t in sd_v3.values())),
            "loop_config": {
                "mode": "gated_workspace",
                "core_start": int(lcfg.core_start),
                "core_end": int(lcfg.core_end),
                "num_passes": int(lcfg.num_passes),
                "max_passes": int(lcfg.max_passes),
                "max_trained_passes": int(lcfg.max_trained_passes),
                "hc_count": int(lcfg.hc_count),
                "hidden_size": int(lcfg.hidden_size),
                "entry_rank": int(lcfg.entry_rank),
                "mixer_rank": int(lcfg.mixer_rank),
                "lora_rank": int(lcfg.lora_rank),
                "lora_alpha": float(lcfg.lora_alpha),
                "coda_lora_rank": int(lcfg.coda_lora_rank),
                "coda_lora_layers": int(lcfg.coda_lora_layers),
                "per_pass_conditioning": bool(lcfg.per_pass_conditioning),
                "delta_rms_match": bool(lcfg.delta_rms_match),
                "loop_cd_omega": float(lcfg.loop_cd_omega),
                "loop_cd_ref": str(lcfg.loop_cd_ref),
                "loop_cd_rms_match": bool(lcfg.loop_cd_rms_match),
                "loop_cd_rms_mode": str(lcfg.loop_cd_rms_mode),
                "mixer_layers": [int(x) for x in lcfg.mixer_layers],
                "mixer_source": str(lcfg.mixer_source),
                "s_hat_mode": str(lcfg.s_hat_mode),
            },
        }
        if extra_meta:
            meta.update(extra_meta)
        ckpt_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return ckpt_path

    def load_loop_checkpoint(self, path: str | Path, *, verify_sha256: bool = True, strict: bool = True) -> dict:
        ckpt_path, meta_path = resolve_checkpoint_spec(path)
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if (meta_path and meta_path.exists()) else {}
        if verify_sha256 and "sha256" in meta:
            actual = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
            if actual != meta["sha256"]:
                raise ValueError(f"Checkpoint SHA-256 mismatch on {ckpt_path}: expected {meta['sha256']}, got {actual}")

        loaded = st_torch.load_file(str(ckpt_path), device="cpu")
        if is_alesha_v3_state_dict(loaded):
            loaded, bridges = convert_alesha_v3_state_dict(
                loaded,
                core_start=self.loop_cfg.core_start,
                core_end=self.loop_cfg.core_end,
                hc_count=self.loop_cfg.hc_count,
                hidden_size=self.loop_cfg.hidden_size,
            )
            self.dflash_bridges = bridges

        param_map = dict(self.all_loop_named_parameters())
        missing = set(param_map.keys()) - set(loaded.keys())
        unexpected = set(loaded.keys()) - set(param_map.keys())
        if strict and (missing or unexpected):
            raise KeyError(
                f"Loop checkpoint key mismatch: missing={sorted(missing)[:5]}, unexpected={sorted(unexpected)[:5]}"
            )
        with torch.no_grad():
            for k, p in param_map.items():
                if k in loaded and tuple(loaded[k].shape) == tuple(p.shape):
                    p.copy_(loaded[k].to(device=p.device, dtype=p.dtype))
        self.workspace_entry._eval_zero_cache.clear()
        for m in self.cross_pass_mixers.values():
            m._eval_zero_cache.clear()
        return meta

    @classmethod
    def from_checkpoint(
        cls,
        base_model: PipelineQwen4MoeLM | nn.Module,
        ckpt_spec: str | Path,
        *,
        verify_sha256: bool = True,
        **cfg_overrides,
    ) -> "LoopedQwen4Moe":
        ckpt_path, meta_path = resolve_checkpoint_spec(ckpt_spec)
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if (meta_path and meta_path.exists()) else {}
        raw_tensors = st_torch.load_file(str(ckpt_path), device="cpu")
        text_model = (
            base_model.text_model
            if isinstance(base_model, PipelineQwen4MoeLM)
            else (base_model.model.language_model if hasattr(base_model.model, "language_model") else base_model.model)
        )
        tcfg = text_model.config
        lcfg = infer_loop_config_from_ckpt(
            meta,
            raw_tensors,
            default_hc_count=int(tcfg.hc_count),
            default_hidden_size=int(tcfg.hidden_size),
            **cfg_overrides,
        )
        model = cls(base_model, lcfg)
        model.load_loop_checkpoint(ckpt_path, verify_sha256=verify_sha256)
        return model


class BatchedLoopedQwen4MoeGenerator:
    """Batched KV+GDN+PLE cached generator using per-pass `DynamicCache` objects for `LoopedQwen4Moe`."""

    def __init__(self, model: LoopedQwen4Moe, *, pad_token_id: int = 248044, eos_token_ids: Sequence[int] = (248046, 248044)) -> None:
        self.model = model
        self.pad_token_id = int(pad_token_id)
        self.eos_token_ids = tuple(int(x) for x in eos_token_ids)

    @torch.no_grad()
    def _step_forward(
        self,
        input_ids: torch.Tensor,  # [B, S]
        attention_mask: torch.Tensor,  # [B, total_len]
        position_ids: torch.Tensor,  # [3, B, S]
        base_cache: Any,
        extra_caches: List[Any],
        *,
        num_passes: int,
        loop_cd_omega: float,
        loop_cd_ref: str,
    ) -> torch.Tensor:
        m = self.model
        ids0 = input_ids.to(m.dev0)
        am0 = attention_mask.to(m.dev0)
        embeds = m.text_model.embed_tokens(ids0)
        cmm, cm, pe0, pe1 = m._compute_masks_and_pos(embeds, am0, position_ids.to(m.dev0), cache=base_cache)

        ple_ids = ids0
        if m.config.ple_layer_ids and cm is not None:
            eos = m.config.eos_token_id[0] if isinstance(m.config.eos_token_id, list) else m.config.eos_token_id
            ple_ids = torch.where(cm[:, -ids0.shape[1] :].bool(), ids0, eos) if cm.shape[1] >= ids0.shape[1] else ids0

        stream_h = embeds.repeat(1, 1, m.config.hc_count)
        for lid in range(m.loop_cfg.core_start):
            stream_h = m._run_layer(
                lid, stream_h, cmm, cm, pe0, pe1, cache=base_cache, ple_input_ids=ple_ids
            )

        anchor_h = stream_h
        is_core_exit = m.loop_cfg.mixer_source == "core_exit"
        mixer_set = set(m.loop_cfg.mixer_layers)
        prev_taps: Dict[int, torch.Tensor] = {}

        for lid in range(m.loop_cfg.core_start, m.loop_cfg.core_end):
            if not is_core_exit and num_passes > 1 and lid in mixer_set:
                prev_taps[lid] = stream_h
            stream_h = m._run_layer(lid, stream_h, cmm, cm, pe0, pe1, cache=base_cache)

        n_layers = int(m.config.num_hidden_layers)
        if num_passes == 1:
            for lid in range(m.loop_cfg.core_end, n_layers):
                stream_h = m._run_layer(lid, stream_h, cmm, cm, pe0, pe1, cache=base_cache)
            if stream_h.device != m.dev1:
                stream_h = stream_h.to(m.dev1)
            return m.lm_head(m.text_model.hyper_connection_mixer(stream_h))[:, -1, :]

        s_0 = stream_h
        s_prev = s_0
        s_penultimate = s_0
        entry_dev = next(m.workspace_entry.parameters()).device

        for p in range(1, num_passes):
            if p == num_passes - 1:
                s_penultimate = s_prev
            p_eff, r_eff = m.loop_cfg.pass_indices(p, num_passes)
            h_cur = m.workspace_entry(anchor_h.to(entry_dev), s_prev.to(entry_dev), p_eff, r_eff)
            next_taps: Dict[int, torch.Tensor] = {}
            ecache = extra_caches[p - 1]
            for lid in range(m.loop_cfg.core_start, m.loop_cfg.core_end):
                if lid in mixer_set:
                    mix_mod = m.cross_pass_mixers[str(lid)]
                    m_dev = next(mix_mod.parameters()).device
                    m_prev = (s_prev if is_core_exit else prev_taps[lid]).to(m_dev)
                    if not is_core_exit and p < num_passes - 1:
                        next_taps[lid] = h_cur
                    h_cur = mix_mod(h_cur.to(m_dev), m_prev, p_eff, r_eff)
                h_cur = m._run_layer(lid, h_cur, cmm, cm, pe0, pe1, cache=ecache)
            prev_taps = next_taps
            s_prev = h_cur

        coda_in = s_prev
        if loop_cd_omega != 0.0 and num_passes >= 2:
            ref_s = (s_0 if loop_cd_ref == "first" else s_penultimate).to(coda_in.device)
            coda_in = apply_loop_cd_hidden(
                coda_in,
                ref_s,
                loop_cd_omega,
                hc_count=m.loop_cfg.hc_count,
                rms_match_streams=m.loop_cfg.loop_cd_rms_match,
                rms_mode=m.loop_cfg.loop_cd_rms_mode,
            )

        h_coda = coda_in
        for lid in range(m.loop_cfg.core_end, n_layers):
            h_coda = m._run_layer(lid, h_coda, cmm, cm, pe0, pe1, cache=base_cache)
        if h_coda.device != m.dev1:
            h_coda = h_coda.to(m.dev1)
        return m.lm_head(m.text_model.hyper_connection_mixer(h_coda))[:, -1, :]

    @torch.no_grad()
    def generate_batch(
        self,
        prompt_ids_list: List[List[int]],
        *,
        num_passes: Optional[int] = None,
        loop_cd_omega: Optional[float] = None,
        loop_cd_ref: Optional[str] = None,
        max_new_tokens: int = 4096,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: int = 42,
    ) -> List[GeneratedSample]:
        from transformers import DynamicCache

        self.model.eval()
        T = int(num_passes if num_passes is not None else self.model.loop_cfg.num_passes)
        omega = float(self.model.loop_cfg.loop_cd_omega if loop_cd_omega is None else loop_cd_omega)
        cd_ref = str(self.model.loop_cfg.loop_cd_ref if loop_cd_ref is None else loop_cd_ref)

        bsz = len(prompt_ids_list)
        if bsz == 0:
            return []
        max_p = max(len(p) for p in prompt_ids_list)
        pad_lens = [max_p - len(p) for p in prompt_ids_list]

        input_ids = torch.full((bsz, max_p), self.pad_token_id, dtype=torch.long)
        attn_mask = torch.zeros((bsz, max_p), dtype=torch.long)
        pos_1d = torch.zeros((bsz, max_p), dtype=torch.long)
        for i, (pids, pl) in enumerate(zip(prompt_ids_list, pad_lens)):
            L = len(pids)
            input_ids[i, pl:] = torch.tensor(pids, dtype=torch.long)
            attn_mask[i, pl:] = 1
            pos_1d[i, pl:] = torch.arange(L, dtype=torch.long)
        pos3 = pos_1d.unsqueeze(0).expand(3, bsz, max_p)

        base_cache = DynamicCache(config=self.model.config)
        extra_caches = [DynamicCache(config=self.model.config) for _ in range(max(0, T - 1))]

        sample_dev = self.model.dev1
        gen_rng = torch.Generator(device=sample_dev).manual_seed(int(seed))
        eos_set = set(self.eos_token_ids)
        finished = [False] * bsz
        active_idx = list(range(bsz))
        out_tokens: List[List[int]] = [[] for _ in range(bsz)]

        logits = self._step_forward(
            input_ids,
            attn_mask,
            pos3,
            base_cache,
            extra_caches,
            num_passes=T,
            loop_cd_omega=omega,
            loop_cd_ref=cd_ref,
        )

        cur_pos = pos_1d[:, -1:].clone()
        for _step in range(int(max_new_tokens)):
            lg = logits.float()
            if temperature <= 0.0:
                next_ids = lg.argmax(dim=-1)
            else:
                scaled = lg / float(temperature)
                if top_k > 0 and top_k < scaled.shape[-1]:
                    v, _ = torch.topk(scaled, top_k, dim=-1)
                    scaled = scaled.masked_fill(scaled < v[:, -1:], float("-inf"))
                if 0.0 < top_p < 1.0:
                    sorted_l, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                    cum_p = torch.cumsum(F.softmax(sorted_l, dim=-1), dim=-1)
                    remove = cum_p > float(top_p)
                    remove[:, 1:] = remove[:, :-1].clone()
                    remove[:, 0] = False
                    sorted_l = sorted_l.masked_fill(remove, float("-inf"))
                    scaled = torch.empty_like(scaled).scatter(-1, sorted_idx, sorted_l)
                probs = F.softmax(scaled, dim=-1)
                next_ids = torch.multinomial(probs, num_samples=1, generator=gen_rng).squeeze(-1)

            tids_cpu = next_ids.detach().to("cpu", non_blocking=False).tolist()
            keep_local: List[int] = []
            for k, orig_i in enumerate(active_idx):
                tid = int(tids_cpu[k])
                out_tokens[orig_i].append(tid)
                if tid in eos_set:
                    finished[orig_i] = True
                else:
                    keep_local.append(k)

            if not keep_local or _step == int(max_new_tokens) - 1:
                break

            if len(keep_local) < len(active_idx):
                keep_t = torch.tensor(keep_local, dtype=torch.long)
                active_idx = [active_idx[k] for k in keep_local]
                next_ids = next_ids[keep_t.to(next_ids.device)]
                attn_mask = attn_mask[keep_t]
                cur_pos = cur_pos[keep_t]
                base_cache.reorder_cache(keep_t)
                for ec in extra_caches:
                    ec.reorder_cache(keep_t)

            cur_bsz = len(active_idx)
            next_in = next_ids.detach().cpu().unsqueeze(-1)
            attn_mask = torch.cat([attn_mask, torch.ones((cur_bsz, 1), dtype=torch.long)], dim=1)
            cur_pos = cur_pos + 1
            next_pos3 = cur_pos.unsqueeze(0).expand(3, cur_bsz, 1)
            logits = self._step_forward(
                next_in,
                attn_mask,
                next_pos3,
                base_cache,
                extra_caches,
                num_passes=T,
                loop_cd_omega=omega,
                loop_cd_ref=cd_ref,
            )

        del base_cache, extra_caches
        gc.collect()
        return [
            GeneratedSample(token_ids=toks, finish_reason="stop" if fin else "length")
            for toks, fin in zip(out_tokens, finished)
        ]

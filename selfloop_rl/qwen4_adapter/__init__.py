"""Pure-recurrence Qwen4-MoE adapter & checkpoint utilities adapted from jasontitus/loopedqwen-next (MIT)."""

from .loop_math import (
    FourStreamWorkspaceEntry,
    GroupedCrossPassMixer,
    GroupedRMSNorm,
    HorizonLoRALinear,
    LoopNextConfig,
    apply_loop_cd_hidden,
    clamp_pass_slot,
    rms_match,
)
from .qwen4_moe_loop import (
    BatchedLoopedQwen4MoeGenerator,
    LoopedQwen4Moe,
    LoopedQwen4MoeOutput,
    convert_alesha_v3_state_dict,
    export_alesha_v3_state_dict,
    infer_loop_config_from_ckpt,
    is_alesha_v3_state_dict,
    load_qwen4_moe_pipeline_2gpu,
)

__all__ = [
    "BatchedLoopedQwen4MoeGenerator",
    "FourStreamWorkspaceEntry",
    "GroupedCrossPassMixer",
    "GroupedRMSNorm",
    "HorizonLoRALinear",
    "LoopNextConfig",
    "LoopedQwen4Moe",
    "LoopedQwen4MoeOutput",
    "apply_loop_cd_hidden",
    "clamp_pass_slot",
    "convert_alesha_v3_state_dict",
    "export_alesha_v3_state_dict",
    "infer_loop_config_from_ckpt",
    "is_alesha_v3_state_dict",
    "load_qwen4_moe_pipeline_2gpu",
    "rms_match",
]

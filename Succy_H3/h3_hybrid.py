"""Succy_H3_Hybrid — Succy Pack block-wise AdaLN mixer for MiniMax H3 checkpoints.

Credit: the tensor-by-tensor finding that FL2VA and REF2VA share >97% of weights and diverge mainly in
`blocks.<N>.adaln_proj.linear.*` + `final_layer.adaln_proj.linear.*` comes from Scott Mudge's MIT
ComfyUI_MinimaxH3HybridLoader (github.com/scottmudge/ComfyUI_MinimaxH3HybridLoader). The blend, the styles and
the int8 path are ours; the map of where to cut is his — credit where the good idea was found.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any

import torch

LOADER_MODES = ("Hybrid", "Single")
BLEND_STYLES = ("Smooth", "Balanced", "Voice First", "Custom Range")
WEIGHT_DTYPES = ("default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2")
COMPILER_SAFE_MODES = ("Auto", "Off")

_BLOCK_ADALN = re.compile(r"^blocks\.(\d+)\.adaln_proj\.linear\.(weight|bias)$")
_FINAL_ADALN = (
    "final_layer.adaln_proj.linear.weight",
    "final_layer.adaln_proj.linear.bias",
)


def smoothstep(t: float) -> float:
    """Cubic Hermite S-curve clamped to [0, 1]."""
    x = max(0.0, min(1.0, float(t)))
    return x * x * (3.0 - 2.0 * x)


def block_weight(
    block_idx: int | None,
    blend_style: str = "Smooth",
    block_start: int = 25,
    block_end: int = 49,
    include_final: bool = True,
    *,
    is_final: bool = False,
) -> float:
    """Return normalized [0..1] voice AdaLN weight for a transformer block or final_layer."""
    if blend_style == "Smooth":
        if is_final:
            return 1.0
        if block_idx is None or block_idx < 25 or block_idx > 49:
            return 0.0
        return smoothstep((block_idx - 25) / 24.0)

    if blend_style == "Balanced":
        if is_final:
            return 1.0
        return 1.0 if (block_idx is not None and 25 <= block_idx <= 49) else 0.0

    if blend_style == "Voice First":
        if is_final:
            return 1.0
        return 1.0 if (block_idx is not None and 0 <= block_idx <= 49) else 0.0

    if blend_style == "Custom Range":
        if is_final:
            return 1.0 if include_final else 0.0
        lo = min(int(block_start), int(block_end))
        hi = max(int(block_start), int(block_end))
        return 1.0 if (block_idx is not None and lo <= block_idx <= hi) else 0.0

    raise ValueError(f"Unknown blend_style: {blend_style!r}")


def blend_float(motion_t: torch.Tensor, voice_t: torch.Tensor, alpha: float) -> torch.Tensor:
    """Blend two floating-point tensors in float32 and cast back to motion dtype."""
    blended = (1.0 - alpha) * motion_t.float() + alpha * voice_t.float()
    return blended.to(motion_t.dtype)


def blend_int8_rowwise(
    motion_w: torch.Tensor,
    motion_scale: torch.Tensor,
    voice_w: torch.Tensor,
    voice_scale: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize per-row int8 weights, blend in float32, and re-quantize per-row."""
    m_deq = motion_w.float() * motion_scale.float()
    v_deq = voice_w.float() * voice_scale.float()
    blended = (1.0 - alpha) * m_deq + alpha * v_deq
    if blended.ndim >= 2:
        dims = tuple(range(1, blended.ndim))
        amax = blended.abs().amax(dim=dims, keepdim=True)
    else:
        amax = blended.abs().amax()
    new_scale = amax.clamp(min=1e-8) / 127.0
    quant = (blended / new_scale).round().clamp(-127, 127).to(torch.int8)
    return quant, new_scale.to(motion_scale.dtype)


def _scale_key_for(key: str, container: Any) -> str | None:
    cand1 = f"{key}_scale"
    if cand1 in container:
        return cand1
    if key.endswith(".weight"):
        cand2 = key[: -len(".weight")] + ".scale_weight"
        if cand2 in container:
            return cand2
    return None


def _check_compatible_before_alloc(motion_path: str, voice_path: str) -> None:
    """Validate matching safetensors key sets, shapes, and dtypes via header metadata before loading tensors."""
    from safetensors import safe_open

    with safe_open(motion_path, framework="pt", device="cpu") as mf, safe_open(
        voice_path, framework="pt", device="cpu"
    ) as vf:
        m_keys = set(mf.keys())
        v_keys = set(vf.keys())
        m_int8, v_int8 = (any(k.endswith(".comfy_quant") for k in keys) for keys in (m_keys, v_keys))
        if m_int8 != v_int8:
            raise RuntimeError(
                f"Succy_H3_Hybrid: motion is {'int8' if m_int8 else 'float'}, voice is {'int8' if v_int8 else 'float'}: "
                f"pick two models of the same kind (both int8 or both bf16)."
            )
        if m_keys != v_keys:
            only_m = sorted(m_keys - v_keys)[:3]
            only_v = sorted(v_keys - m_keys)[:3]
            raise RuntimeError(
                f"Succy_H3_Hybrid key mismatch between motion and voice checkpoints "
                f"(motion-only={only_m}, voice-only={only_v})."
            )
        for k in sorted(m_keys):
            ms = mf.get_slice(k)
            vs = vf.get_slice(k)
            if ms.get_shape() != vs.get_shape():
                raise RuntimeError(
                    f"Succy_H3_Hybrid shape mismatch on '{k}': "
                    f"motion={ms.get_shape()} vs voice={vs.get_shape()}."
                )
            if ms.get_dtype() != vs.get_dtype():
                raise RuntimeError(
                    f"Succy_H3_Hybrid dtype mismatch on '{k}': "
                    f"motion={ms.get_dtype()} vs voice={vs.get_dtype()}."
                )


def _target_alpha(
    key: str,
    mix: float,
    blend_style: str,
    block_start: int,
    block_end: int,
    include_final: bool,
) -> float:
    if key in _FINAL_ADALN:
        w = block_weight(None, blend_style, block_start, block_end, include_final, is_final=True)
        return mix * w
    m = _BLOCK_ADALN.match(key)
    if not m:
        return 0.0
    w = block_weight(int(m.group(1)), blend_style, block_start, block_end, include_final)
    return mix * w


def merge_safetensors(
    motion_path: str,
    voice_path: str | None = None,
    *,
    voice_mix: float = 0.65,
    blend_style: str = "Smooth",
    block_start: int = 25,
    block_end: int = 49,
    include_final: bool = True,
    mode: str = "Hybrid",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Load motion safetensors and optionally blend matching AdaLN slices from voice safetensors."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    if mode not in LOADER_MODES:
        raise ValueError(f"Unknown loader mode: {mode!r}")
    mix = max(0.0, min(1.0, float(voice_mix)))
    if blend_style not in BLEND_STYLES:
        raise ValueError(f"Unknown blend_style: {blend_style!r}")

    same_file = bool(voice_path) and os.path.realpath(motion_path) == os.path.realpath(voice_path)
    if mode == "Single" or not voice_path or same_file or mix <= 0.0:
        sd = load_file(motion_path, device="cpu")
        return sd, {
            "fast_path": True,
            "replaced": 0,
            "int8_rows": 0,
            "float_tensors": 0,
        }

    _check_compatible_before_alloc(motion_path, voice_path)
    sd = load_file(motion_path, device="cpu")

    replaced = 0
    int8_rows = 0
    float_tensors = 0

    with safe_open(voice_path, framework="pt", device="cpu") as vf:
        v_keys = set(vf.keys())
        for key in list(sd.keys()):
            alpha = _target_alpha(key, mix, blend_style, block_start, block_end, include_final)
            if alpha <= 0.0:
                continue
            vt = vf.get_tensor(key)
            mt = sd[key]
            if mt.dtype == torch.int8:
                m_sk = _scale_key_for(key, sd)
                v_sk = _scale_key_for(key, v_keys)
                if m_sk and v_sk:
                    q, ns = blend_int8_rowwise(mt, sd[m_sk], vt, vf.get_tensor(v_sk), alpha)
                    sd[key] = q
                    sd[m_sk] = ns
                    int8_rows += 1
                    replaced += 1
                    continue
            sd[key] = blend_float(mt, vt, alpha)
            float_tensors += 1
            replaced += 1

    return sd, {
        "fast_path": False,
        "replaced": replaced,
        "int8_rows": int8_rows,
        "float_tensors": float_tensors,
    }


def recipe_fingerprint(
    motion_model: str,
    voice_model: str,
    voice_mix: float,
    blend_style: str,
    block_start: int,
    block_end: int,
    include_final: bool,
    weight_dtype: str,
    mode: str = "Hybrid",
) -> str:
    """Stable short digest identifying a hybrid/single load configuration."""
    payload = {
        "mode": str(mode),
        "motion": str(motion_model),
        "voice": str(voice_model),
        "voice_mix": round(float(voice_mix), 4),
        "blend_style": str(blend_style),
        "block_start": int(block_start),
        "block_end": int(block_end),
        "include_final": bool(include_final),
        "weight_dtype": str(weight_dtype),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def needs_compiler_workaround() -> bool:
    """True on ComfyUI builds where aimdo malloc-graph crashes on patched H3 forwards."""
    try:
        import comfy.cli_args
        import comfy.model_prefetch

        cli_args = comfy.cli_args.args
        if not hasattr(cli_args, "disable_comfy_compiler"):
            return False
        aimdo = getattr(comfy.model_prefetch, "comfy_aimdo", None)
        if aimdo is None or not hasattr(aimdo, "malloc_graph"):
            return False
        return not bool(getattr(cli_args, "disable_comfy_compiler", False))
    except Exception:
        return False


def _without_comfy_compiler(executor, *args, **kwargs):
    """Temporarily disable comfy model compiler across the enclosing APPLY_MODEL call."""
    import comfy.cli_args

    cli_args = comfy.cli_args.args
    previous = bool(getattr(cli_args, "disable_comfy_compiler", False))
    cli_args.disable_comfy_compiler = True
    try:
        return executor(*args, **kwargs)
    finally:
        cli_args.disable_comfy_compiler = previous


def attach_compiler_safeguard(model: Any, compiler_safe: str = "Auto") -> bool:
    """Attach the scoped aimdo compiler workaround to APPLY_MODEL when enabled and needed."""
    if compiler_safe == "Off" or not needs_compiler_workaround():
        return False
    try:
        from comfy.patcher_extension import WrappersMP

        if hasattr(model, "add_wrapper_with_key"):
            model.add_wrapper_with_key(WrappersMP.APPLY_MODEL, "succy_h3_compiler_safe", _without_comfy_compiler)
            return True
    except Exception:
        pass
    return False


def _build_model_options(weight_dtype: str) -> dict[str, Any]:
    if weight_dtype == "fp8_e4m3fn":
        return {"dtype": torch.float8_e4m3fn}
    if weight_dtype == "fp8_e4m3fn_fast":
        return {"dtype": torch.float8_e4m3fn, "fp8_optimizations": True}
    if weight_dtype == "fp8_e5m2":
        return {"dtype": torch.float8_e5m2}
    return {}


def _motion_metadata(path, sd):
    """Motion owns the architecture and sampling grid, even in a blend.

    Comfy converts header quantization entries into .comfy_quant tensors,
    overwriting any that are already present. Keep the native per-layer
    records (which can carry more detail) and fill only missing layers.
    """
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as source:
        metadata = source.metadata() or {}
    key = "_quantization_metadata"
    if key in metadata and any(k.endswith(".comfy_quant") for k in sd):
        quant = json.loads(metadata[key])
        layers = {k: v for k, v in quant["layers"].items() if f"{k}.comfy_quant" not in sd}
        if len(layers) != len(quant["layers"]):
            metadata[key] = json.dumps({**quant, "layers": layers})
    return metadata


def load_hybrid_model(
    motion_model: str,
    voice_model: str = "",
    voice_mix: float = 0.65,
    blend_style: str = "Smooth",
    block_start: int = 25,
    block_end: int = 49,
    include_final: bool = True,
    weight_dtype: str = "default",
    mode: str = "Hybrid",
    compiler_safe: str = "Auto",
):
    """Load Single or merge Motion + Voice H3 safetensors and wrap into a ComfyUI MODEL patcher."""
    import comfy.sd
    import folder_paths

    motion_path = folder_paths.get_full_path_or_raise("diffusion_models", motion_model)
    if mode == "Single" or not voice_model:
        voice_path = None
    else:
        voice_path = folder_paths.get_full_path_or_raise("diffusion_models", voice_model)

    sd, stats = merge_safetensors(
        motion_path,
        voice_path,
        voice_mix=voice_mix,
        blend_style=blend_style,
        block_start=block_start,
        block_end=block_end,
        include_final=include_final,
        mode=mode,
    )
    model_options = _build_model_options(weight_dtype)
    model = comfy.sd.load_diffusion_model_state_dict(sd, model_options=model_options,
                                                    metadata=_motion_metadata(motion_path, sd))
    safe_active = attach_compiler_safeguard(model, compiler_safe)
    print(
        f"[Succy_H3_Hybrid] mode={mode} style={blend_style} mix={voice_mix:.2f} "
        f"fast_path={stats['fast_path']} replaced={stats['replaced']} "
        f"(int8={stats['int8_rows']}, float={stats['float_tensors']}) "
        f"compiler_safe={compiler_safe} (active={safe_active})"
    )
    if hasattr(model, "model_options") and isinstance(model.model_options, dict):
        model.model_options["succy_h3_hybrid"] = {
            "fingerprint": recipe_fingerprint(
                motion_model, voice_model, voice_mix, blend_style,
                block_start, block_end, include_final, weight_dtype, mode,
            ),
            "mode": mode,
            "motion": motion_model,
            "voice": voice_model,
            "voice_mix": float(voice_mix),
            "blend_style": blend_style,
            "compiler_safe": compiler_safe,
            "compiler_safe_active": safe_active,
        }
    return model


class Succy_H3_Hybrid:
    """Original Succy Pack AdaLN motion + voice H3 checkpoint mixer."""

    SUCCY_CACHE = "none"
    CATEGORY = "Succy Pack"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths

        models = folder_paths.get_filename_list("diffusion_models")
        return {
            "required": {
                "motion_model": (
                    models,
                    {
                        "tooltip": "Motion/base MiniMax H3 checkpoint (supplies visual motion and lower transformer blocks)."
                    },
                ),
                "voice_model": (
                    models,
                    {
                        "tooltip": "Voice/reference MiniMax H3 checkpoint (supplies upper AdaLN voice and timbre conditioning)."
                    },
                ),
                "voice_mix": (
                    "FLOAT",
                    {
                        "default": 0.65,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Master blend ratio for voice AdaLN conditioning (0.0 = pure motion fast path, 1.0 = full voice profile).",
                    },
                ),
                "blend_style": (
                    list(BLEND_STYLES),
                    {
                        "default": "Smooth",
                        "tooltip": "Succy Pack AdaLN crossover curve: Smooth (S-curve 25..49 + final), Balanced (flat 25..49 + final), Voice First (0..49 + final), or Custom Range.",
                    },
                ),
            },
            "optional": {
                "block_start": (
                    "INT",
                    {
                        "default": 25,
                        "min": 0,
                        "max": 49,
                        "step": 1,
                        "tooltip": "First transformer block (inclusive) when blend_style is Custom Range.",
                    },
                ),
                "block_end": (
                    "INT",
                    {
                        "default": 49,
                        "min": 0,
                        "max": 49,
                        "step": 1,
                        "tooltip": "Last transformer block (inclusive) when blend_style is Custom Range.",
                    },
                ),
                "include_final": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Include final_layer AdaLN projection when blend_style is Custom Range.",
                    },
                ),
                "weight_dtype": (
                    list(WEIGHT_DTYPES),
                    {
                        "default": "default",
                        "tooltip": "Target ComfyUI runtime weight dtype (keep 'default' for int8_convrot or bf16 checkpoints).",
                    },
                ),
                "mode": (
                    list(LOADER_MODES),
                    {
                        "default": "Hybrid",
                        "tooltip": "Hybrid blends Motion + Voice AdaLN layers; Single loads only the Motion checkpoint with zero merge overhead.",
                    },
                ),
                "compiler_safe": (
                    list(COMPILER_SAFE_MODES),
                    {
                        "default": "Auto",
                        "tooltip": "Bypass ComfyUI's aimdo malloc-graph compiler during H3 forwards so patched H3 models can run even with VDN turned off.",
                    },
                ),
            },
        }

    def load(
        self,
        motion_model,
        voice_model,
        voice_mix=0.65,
        blend_style="Smooth",
        block_start=25,
        block_end=49,
        include_final=True,
        weight_dtype="default",
        mode="Hybrid",
        compiler_safe="Auto",
    ):
        model = load_hybrid_model(
            motion_model=motion_model,
            voice_model=voice_model,
            voice_mix=voice_mix,
            blend_style=blend_style,
            block_start=block_start,
            block_end=block_end,
            include_final=include_final,
            weight_dtype=weight_dtype,
            mode=mode,
            compiler_safe=compiler_safe,
        )
        return (model,)

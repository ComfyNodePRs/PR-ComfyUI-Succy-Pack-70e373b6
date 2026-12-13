"""Multi-engine spatial upscaler for MiniMax H3 AV latents, with hoisted fast-path execution and RelayNoise."""
import hashlib
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

_H3_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "Succy_H3"))
if _H3_DIR not in sys.path:
    sys.path.insert(0, _H3_DIR)

import h3_core as core  # noqa: E402
import h3_plan as plan  # noqa: E402
from _succy_common import trace  # noqa: E402  (D-699: SUCCY_UPSCALE only with Diagnostic lines on)

SPATIAL_RATIO = 16
CANVAS_MULTIPLE = 32
LATENT_STEP = CANVAS_MULTIPLE // SPATIAL_RATIO  # 2


def noise_origins(scenes):
    starts = []
    for i, scene in enumerate(scenes):
        source = i - (2 if scene.get("rewind") else 1)
        if scene["attach"] != "Latent relay" or source < 0:
            starts.append((i, 0, 0))
            continue
        chain, video, audio = starts[source]
        t = scenes[source]["time"]
        end = t["render"] - t.get("tail_drop", 0)
        step = end - plan.TRIM
        starts.append((chain, video + step // 17 * 5, audio + round(step * core.const("FRAME_RESCALE"))))
    return starts


def _streams(latent):
    samples = latent["samples"]
    if getattr(samples, "is_nested", False):
        return core.split(latent)
    if samples.ndim != 5 or samples.shape[:3] != (1, 24, 1):
        raise ValueError("Expected an H3 AV latent or a single H3 Image latent [1,24,1,H,W].")
    return (samples,)


class RelayNoise:
    def __init__(self, seed, origin):
        self.seed, self.origin = seed, origin

    def generate_noise(self, latent):
        import comfy.nested_tensor
        chain, v, a = self.origin
        result = []
        for kind, (stream, axis, offset) in enumerate(zip(_streams(latent), (2, -1), (v, a))):
            noise = torch.empty(stream.shape, dtype=stream.dtype, device="cpu")
            for i in range(stream.shape[axis]):
                key = f"{self.seed}/{chain}/{kind}/{offset + i}".encode()
                seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
                plane = noise.select(axis, i)
                plane.copy_(torch.randn(plane.shape, generator=torch.Generator().manual_seed(seed), dtype=stream.dtype))
            result.append(noise)
        return result[0] if len(result) == 1 else comfy.nested_tensor.NestedTensor(result)


def resolve_target_latent(h, w, size_mode, scale_by, megapixels, multiple_px=CANVAS_MULTIPLE, spatial_ratio=SPATIAL_RATIO):
    """Map input latent (h, w) + Scale/Megapixels controls to H3-aligned (lat_h, lat_w, px_h, px_w)."""
    px_h_in = int(h) * spatial_ratio
    px_w_in = int(w) * spatial_ratio
    if str(size_mode) == "Megapixels":
        target_px = max(float(multiple_px * multiple_px), float(megapixels) * 1_000_000.0)
        scale = math.sqrt(target_px / max(1, px_h_in * px_w_in))
    else:
        scale = max(0.25, float(scale_by))

    def _snap(px):
        snapped = round((px * scale) / multiple_px) * multiple_px
        return max(multiple_px, int(snapped))

    px_h = _snap(px_h_in)
    px_w = _snap(px_w_in)
    return px_h // spatial_ratio, px_w // spatial_ratio, px_h, px_w


def _slabs(t, halo, slab_size):
    step = max(1, int(slab_size))
    for t0 in range(0, t, step):
        t1 = min(t0 + step, t)
        yield t0, t1, max(t0 - halo, 0), min(t1 + halo, t)


def _to_cl3d(t):
    return t.contiguous(memory_format=torch.channels_last_3d) if t.ndim == 5 else t


_WARNED = set()


def _warn_once(key, msg):
    """D-685 (audit A13): a fallback that changes the numbers says so in the console, once per session — quiet, never silent."""
    if key in _WARNED:
        return
    _WARNED.add(key)
    print(f"[Succy Chain Upscale] {msg}", flush=True)


def _cast_layer(layer, x):
    try:
        import comfy.ops as ops
        if hasattr(ops, "cast_bias_weight"):
            return ops.cast_bias_weight(layer, x, offloadable=True)
    except Exception as e:
        _warn_once("cast", f"comfy.ops.cast_bias_weight failed ({type(e).__name__}: {e}); plain weight copy used instead.")
    w = layer.weight.to(device=x.device, dtype=x.dtype)
    b = layer.bias.to(device=x.device, dtype=x.dtype) if getattr(layer, "bias", None) is not None else None
    return w, b, None


def _uncast_layer(layer, w, b, stream):
    if stream is None:
        return
    try:
        import comfy.ops as ops
        if hasattr(ops, "uncast_bias_weight"):
            ops.uncast_bias_weight(layer, w, b, stream)
    except Exception:
        pass


def _kitchen_module():
    try:
        import comfy_kitchen
        if hasattr(comfy_kitchen, "group_norm_stats3d") and hasattr(comfy_kitchen, "group_norm_silu_pad3d"):
            return comfy_kitchen
    except Exception:
        pass
    return None


def _clip_stats(x, num_groups, eps, kitchen=None):
    n, c, t, h, w = x.shape
    if kitchen is not None and x.is_cuda:
        return kitchen.group_norm_stats3d(x.reshape(n, c, 1, t * h, w), num_groups, eps)
    grp = x.float().reshape(n, num_groups, -1)
    mean = grp.mean(dim=-1, keepdim=True)
    var = grp.var(dim=-1, unbiased=False, keepdim=True)
    return mean, torch.rsqrt(var + eps)


def _norm_silu_slab(slab, w, b, num_groups, eps, stats, kitchen=None):
    n, c, t, h, wd = slab.shape
    if kitchen is not None and slab.is_cuda:
        out = kitchen.group_norm_silu_pad3d(
            slab.reshape(n, c, 1, t * h, wd), w, b, num_groups, eps, (0, 0, 0, 0, 0), silu=True, stats=stats
        )
        return out.view(n, c, t, h, wd)
    mean, rstd = stats
    g = num_groups
    y = (slab.float().view(n, g, c // g, t, h, wd) - mean.view(n, g, 1, 1, 1, 1)) * rstd.view(n, g, 1, 1, 1, 1)
    y = y.view(n, c, t, h, wd)
    if w is not None:
        y = y * w.float().view(1, c, 1, 1, 1)
    if b is not None:
        y = y + b.float().view(1, c, 1, 1, 1)
    return F.silu(y).to(dtype=slab.dtype)


def _is_resblock_emb(block):
    return hasattr(block, "in_layers") and hasattr(block, "emb_layers") and hasattr(block, "out_norm") and hasattr(block, "out_layers")


def _is_temporal_conv(block):
    return hasattr(block, "norm") and hasattr(block, "dwconv") and hasattr(block, "pwconv")


def _run_resblock_fast(block, x, emb, slab_size, kitchen=None):
    # Hoist all layer weight casts and emb-affine folding outside the slab loop — zero redundant per-slab transposes.
    scale, shift = block.emb_layers(emb)[0].chunk(2)
    h = torch.empty_like(x)
    t_len = x.shape[2]

    in_norm, in_conv = block.in_layers[0], block.in_layers[2]
    stats = _clip_stats(x, in_norm.num_groups, in_norm.eps, kitchen)
    nw, nb, n_stream = _cast_layer(in_norm, x)
    cw, cb, c_stream = _cast_layer(in_conv, x)
    cw_cl = _to_cl3d(cw)
    try:
        for t0, t1, a, b in _slabs(t_len, 1, slab_size):
            hs = _norm_silu_slab(x[:, :, a:b], nw, nb, in_norm.num_groups, in_norm.eps, stats, kitchen)
            conv_out = F.conv3d(hs, cw_cl, cb, in_conv.stride, in_conv.padding, in_conv.dilation, in_conv.groups)
            h[:, :, t0:t1] = conv_out[:, :, t0 - a:t1 - a]
    finally:
        _uncast_layer(in_conv, cw, cb, c_stream)
        _uncast_layer(in_norm, nw, nb, n_stream)

    out_norm, out_conv = block.out_norm, block.out_layers[2]
    stats = _clip_stats(h, out_norm.num_groups, out_norm.eps, kitchen)
    nw2, nb2, n2_stream = _cast_layer(out_norm, h)
    cw2, cb2, c2_stream = _cast_layer(out_conv, h)
    cw2_cl = _to_cl3d(cw2)
    try:
        w_mod = nw2 * (1 + scale) if nw2 is not None else (1 + scale)
        b_mod = torch.addcmul(shift, nb2, 1 + scale) if nb2 is not None else shift
        for t0, t1, a, b in _slabs(t_len, 1, slab_size):
            hs = _norm_silu_slab(h[:, :, a:b], w_mod, b_mod, out_norm.num_groups, out_norm.eps, stats, kitchen)
            conv_out = F.conv3d(hs, cw2_cl, cb2, out_conv.stride, out_conv.padding, out_conv.dilation, out_conv.groups)
            x[:, :, t0:t1] += conv_out[:, :, t0 - a:t1 - a]
    finally:
        _uncast_layer(out_conv, cw2, cb2, c2_stream)
        _uncast_layer(out_norm, nw2, nb2, n2_stream)
    return x


def _run_temporal_conv_fast(block, x, slab_size, kitchen=None):
    out = torch.empty_like(x)
    t_len = x.shape[2]
    stats = _clip_stats(x, block.norm.num_groups, block.norm.eps, kitchen)

    nw, nb, n_stream = _cast_layer(block.norm, x)
    dw, db, d_stream = _cast_layer(block.dwconv, x)
    pw, pb, p_stream = _cast_layer(block.pwconv, x)
    pw_cl = _to_cl3d(pw)
    try:
        k = dw.shape[2]
        db_view = db.view(1, -1, 1, 1, 1) if db is not None else None
        for t0, t1, a, b in _slabs(t_len, k // 2, slab_size):
            hs = _norm_silu_slab(x[:, :, a:b], nw, nb, block.norm.num_groups, block.norm.eps, stats, kitchen)
            acc = torch.empty_like(hs)
            if db_view is not None:
                acc.copy_(db_view)
            else:
                acc.zero_()
            for i in range(k):
                s = i - k // 2
                acc[:, :, max(0, -s):b - a - max(0, s)].addcmul_(
                    hs[:, :, max(0, s):b - a + min(0, s)],
                    dw[:, 0, i].view(1, -1, 1, 1, 1),
                )
            out[:, :, t0:t1] = F.conv3d(
                acc[:, :, t0 - a:t1 - a], pw_cl, pb,
                block.pwconv.stride, block.pwconv.padding, block.pwconv.dilation, block.pwconv.groups,
            )
    finally:
        _uncast_layer(block.pwconv, pw, pb, p_stream)
        _uncast_layer(block.dwconv, dw, db, d_stream)
        _uncast_layer(block.norm, nw, nb, n_stream)
    return x.add_(out)


def _latents_stats(channels, device, dtype):
    try:
        from comfy.ldm.minimax.vae import LATENTS_MEAN, LATENTS_STD
        if len(LATENTS_MEAN) == channels and len(LATENTS_STD) == channels:
            mean = torch.tensor(LATENTS_MEAN, device=device, dtype=dtype).view(1, -1, 1, 1, 1)
            std = torch.tensor(LATENTS_STD, device=device, dtype=dtype).view(1, -1, 1, 1, 1)
            return mean, std
        _warn_once("stats", f"MiniMax latent mean/std have {len(LATENTS_MEAN)} channels, the latent {channels}: upscaling WITHOUT normalization.")
    except Exception as e:
        _warn_once("stats", f"MiniMax latent mean/std not found ({type(e).__name__}: {e}): upscaling WITHOUT normalization.")
    mean = torch.zeros((1, channels, 1, 1, 1), device=device, dtype=dtype)
    std = torch.ones((1, channels, 1, 1, 1), device=device, dtype=dtype)
    return mean, std


def _run_h3_upscaler_fast(m, x, size, slab_size=16):
    """Mathematically equivalent fast path for MiniMaxH3LatentUpscaler with hoisted casts and adaptive slabs."""
    kitchen = _kitchen_module() if x.is_cuda else None
    scale = (size[-1] / x.shape[-1] + size[-2] / x.shape[-2]) / 2.0
    mean, std = _latents_stats(x.shape[1], x.device, x.dtype)

    x_norm = (x - mean) / std
    emb = m.embed(torch.full((1, 1), scale - 1.0, device=x.device, dtype=x.dtype))
    h = _to_cl3d(m.conv_in(x_norm))

    for block in m.in_blocks:
        if _is_resblock_emb(block):
            h = _run_resblock_fast(block, h, emb, slab_size, kitchen)
        elif _is_temporal_conv(block):
            h = _run_temporal_conv_fast(block, h, slab_size, kitchen)
        else:
            h = block(h)

    h = _to_cl3d(F.interpolate(h, size=size, mode="trilinear", align_corners=False))
    for block in m.out_blocks:
        if _is_resblock_emb(block):
            h = _run_resblock_fast(block, h, emb, slab_size, kitchen)
        elif _is_temporal_conv(block):
            h = _run_temporal_conv_fast(block, h, slab_size, kitchen)
        else:
            h = block(h)

    out = torch.empty((h.shape[0], m.conv_out.out_channels) + tuple(h.shape[2:]), device=h.device, dtype=h.dtype)
    stats = _clip_stats(h, m.norm_out.num_groups, m.norm_out.eps, kitchen)
    nw, nb, n_stream = _cast_layer(m.norm_out, h)
    cw, cb, c_stream = _cast_layer(m.conv_out, h)
    cw_cl = _to_cl3d(cw)
    try:
        for t0, t1, a, b in _slabs(h.shape[2], 1, slab_size):
            hs = _norm_silu_slab(h[:, :, a:b], nw, nb, m.norm_out.num_groups, m.norm_out.eps, stats, kitchen)
            conv_out = F.conv3d(hs, cw_cl, cb, m.conv_out.stride, m.conv_out.padding, m.conv_out.dilation, m.conv_out.groups)
            out[:, :, t0:t1] = conv_out[:, :, t0 - a:t1 - a]
    finally:
        _uncast_layer(m.conv_out, cw, cb, c_stream)
        _uncast_layer(m.norm_out, nw, nb, n_stream)

    return torch.addcmul(mean, out, std)


def _feather_2d(h, w, top, bottom, left, right, ov_y, ov_x, device):
    wy = torch.ones(h, device=device, dtype=torch.float32)
    wx = torch.ones(w, device=device, dtype=torch.float32)
    if top and ov_y > 0:
        n = min(ov_y, h)
        wy[:n] = torch.linspace(0.0, 1.0, n + 2, device=device)[1:-1]
    if bottom and ov_y > 0:
        n = min(ov_y, h)
        wy[-n:] = torch.linspace(1.0, 0.0, n + 2, device=device)[1:-1]
    if left and ov_x > 0:
        n = min(ov_x, w)
        wx[:n] = torch.linspace(0.0, 1.0, n + 2, device=device)[1:-1]
    if right and ov_x > 0:
        n = min(ov_x, w)
        wx[-n:] = torch.linspace(1.0, 0.0, n + 2, device=device)[1:-1]
    return (wy[:, None] * wx[None, :]).view(1, 1, 1, h, w)


def _run_h3_upscaler_tiled(m, x, size, tile, slab_size):
    """Spatial tiling with overlap and linear feathering so large H3 resolutions never OOM or seam."""
    _, _, t_len, h_in, w_in = x.shape
    t_out, h_out, w_out = size
    tile = max(8, min(int(tile), max(h_in, w_in)))
    if tile >= h_in and tile >= w_in:
        return _run_h3_upscaler_fast(m, x, size, slab_size=slab_size)

    ov = max(4, min(12, tile // 4))
    step = max(4, tile - ov)
    sy = h_out / float(h_in)
    sx = w_out / float(w_in)

    acc = torch.zeros((x.shape[0], x.shape[1], t_out, h_out, w_out), device=x.device, dtype=torch.float32)
    w_acc = torch.zeros((1, 1, 1, h_out, w_out), device=x.device, dtype=torch.float32)

    ys = list(range(0, max(1, h_in - tile + 1), step))
    if ys[-1] + tile < h_in:
        ys.append(max(0, h_in - tile))
    xs = list(range(0, max(1, w_in - tile + 1), step))
    if xs[-1] + tile < w_in:
        xs.append(max(0, w_in - tile))

    for y0 in ys:
        y1 = min(h_in, y0 + tile)
        oy0 = 0 if y0 == 0 else int(round(y0 * sy))
        oy1 = h_out if y1 == h_in else min(h_out, max(oy0 + 1, int(round(y1 * sy))))
        for x0 in xs:
            x1 = min(w_in, x0 + tile)
            ox0 = 0 if x0 == 0 else int(round(x0 * sx))
            ox1 = w_out if x1 == w_in else min(w_out, max(ox0 + 1, int(round(x1 * sx))))

            patch = x[:, :, :, y0:y1, x0:x1]
            up = _run_h3_upscaler_fast(m, patch, (t_out, oy1 - oy0, ox1 - ox0), slab_size=slab_size)
            ov_oy = max(1, int(round(ov * sy)))
            ov_ox = max(1, int(round(ov * sx)))
            mask = _feather_2d(oy1 - oy0, ox1 - ox0, y0 > 0, y1 < h_in, x0 > 0, x1 < w_in, ov_oy, ov_ox, x.device)
            acc[:, :, :, oy0:oy1, ox0:ox1] += up.float() * mask
            w_acc[:, :, :, oy0:oy1, ox0:ox1] += mask

    return (acc / w_acc.clamp_min(1e-6)).to(dtype=x.dtype)


def _choose_auto_slab(m, shape, size, device):
    t_len = int(shape[2])
    ch = int(getattr(getattr(m, "conv_in", None), "out_channels", 512))
    itemsize = getattr(getattr(m, "dtype", None), "itemsize", 2)
    try:
        import comfy.model_management as mm
        free = float(mm.get_free_memory(device))
    except Exception:
        free = 0.0
    if free <= 0:
        return min(t_len, 16)
    hw_out = int(size[1]) * int(size[2])
    per_frame_bytes = max(1, ch * hw_out * itemsize * 4)
    budget = free * 0.45
    fit = int(budget // per_frame_bytes)
    for cand in (64, 32, 16, 8):
        if fit >= cand:
            return min(t_len, cand)
    return min(t_len, 8)


def _is_oom(err):
    if isinstance(err, torch.cuda.OutOfMemoryError):
        return True
    msg = str(err).lower()
    return "out of memory" in msg or "allocation on device" in msg


def _soft_empty_cache():
    try:
        import comfy.model_management as mm
        if hasattr(mm, "soft_empty_cache"):
            mm.soft_empty_cache()
    except Exception:
        pass
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def _intermediate_device():
    try:
        import comfy.model_management as mm
        if hasattr(mm, "intermediate_device"):
            return mm.intermediate_device()
    except Exception:
        pass
    return torch.device("cpu")


def _upscale_with_model(upscale_model, video, target_hw, temporal_slab, spatial_tile):
    if upscale_model is None:
        raise ValueError("Engine 'Model' requires an upscale_model (LATENT_UPSCALE_MODEL).")

    inner = getattr(upscale_model, "model", upscale_model)
    target_dev = getattr(upscale_model, "load_device", video.device)
    target_dtype = upscale_model.model_dtype() if callable(getattr(upscale_model, "model_dtype", None)) else video.dtype
    size = (video.shape[2], int(target_hw[0]), int(target_hw[1]))

    try:
        import comfy.model_management as mm
        if hasattr(inner, "memory_required") and hasattr(mm, "load_models_gpu"):
            mm.load_models_gpu([upscale_model], memory_required=inner.memory_required(video.shape, size))
    except Exception:
        pass

    x = video.to(device=target_dev, dtype=target_dtype)
    is_h3 = hasattr(inner, "in_blocks") and hasattr(inner, "out_blocks") and hasattr(inner, "conv_in")

    with torch.inference_mode():
        if not is_h3:
            if callable(getattr(upscale_model, "resample_latent", None)):
                res = upscale_model.resample_latent(F.interpolate(x, size=size, mode="trilinear", align_corners=False))
            else:
                try:
                    res = inner(x, size)
                except TypeError:
                    res = inner(x)
            return res.to(device=_intermediate_device(), dtype=video.dtype), {"slab": 0, "tile": 0, "fallback": False}

        slab = min(video.shape[2], int(temporal_slab)) if int(temporal_slab) > 0 else _choose_auto_slab(inner, video.shape, size, target_dev)
        tile = int(spatial_tile)
        if tile > 0:
            res = _run_h3_upscaler_tiled(inner, x, size, tile=tile, slab_size=slab)
            return res.to(device=_intermediate_device(), dtype=video.dtype), {"slab": slab, "tile": tile, "fallback": False}

        # Try full-frame with adaptive slab, then step down slab and spatial tile automatically on OOM.
        used_fallback = False
        cur_slab = slab
        while True:
            try:
                res = _run_h3_upscaler_fast(inner, x, size, slab_size=cur_slab)
                return res.to(device=_intermediate_device(), dtype=video.dtype), {"slab": cur_slab, "tile": 0, "fallback": used_fallback}
            except Exception as exc:
                if not _is_oom(exc):
                    raise
                _soft_empty_cache()
                used_fallback = True
                if cur_slab > 4:
                    cur_slab = max(4, cur_slab // 2)
                    continue
                break

        cur_tile = max(16, min(video.shape[-2], video.shape[-1]) // 2)
        while cur_tile >= 16:
            try:
                res = _run_h3_upscaler_tiled(inner, x, size, tile=cur_tile, slab_size=4)
                return res.to(device=_intermediate_device(), dtype=video.dtype), {"slab": 4, "tile": cur_tile, "fallback": True}
            except Exception as exc:
                if not _is_oom(exc) or cur_tile <= 16:
                    raise
                _soft_empty_cache()
                cur_tile = max(16, cur_tile // 2)

        raise RuntimeError("Succy_Chain_Upscale ran out of memory even at minimum slab/tile.")


def _bislerp_2d(x, out_h, out_w):
    """Spherical linear interpolation along the channel axis for latent [N, C, H, W]."""
    try:
        import comfy.utils as cu
        if hasattr(cu, "bislerp"):
            return cu.bislerp(x, out_w, out_h)
    except Exception:
        pass
    norm = torch.linalg.vector_norm(x.float(), dim=1, keepdim=True)
    unit = x.float() / norm.clamp_min(1e-8)
    unit_up = F.interpolate(unit, size=(out_h, out_w), mode="bilinear", align_corners=False)
    unit_up = unit_up / torch.linalg.vector_norm(unit_up, dim=1, keepdim=True).clamp_min(1e-8)
    norm_up = F.interpolate(norm, size=(out_h, out_w), mode="bilinear", align_corners=False)
    return (unit_up * norm_up).to(dtype=x.dtype)


def _upscale_math(video, target_hw, method, tile):
    h_out, w_out = int(target_hw[0]), int(target_hw[1])
    b, c, t_len, h_in, w_in = video.shape
    out = video.new_empty((b, c, t_len, h_out, w_out))

    if method == "bislerp":
        for t in range(t_len):
            out[:, :, t] = _bislerp_2d(video[:, :, t], h_out, w_out)
        return out

    mode = "nearest-exact" if method == "nearest-exact" else method
    interp_kw = {"mode": mode}
    if mode in ("bilinear", "bicubic"):
        interp_kw["align_corners"] = False

    tile_i = int(tile)
    # Exact scale-by-ratio tile mode only when output is an integer multiple (keeps 1-cell halo parity with test_chain_upscale).
    if tile_i > 0 and h_out % h_in == 0 and w_out % w_in == 0 and (h_out // h_in) == (w_out // w_in):
        sf = h_out // h_in
        for top in range(0, h_in, tile_i):
            for left in range(0, w_in, tile_i):
                bottom, right = min(h_in, top + tile_i), min(w_in, left + tile_i)
                y, x = max(0, top - 1), max(0, left - 1)
                part = video[..., y:min(h_in, bottom + 1), x:min(w_in, right + 1)]
                for t in range(t_len):
                    big = F.interpolate(part[:, :, t], scale_factor=sf, **interp_kw)
                    out[:, :, t, sf * top:sf * bottom, sf * left:sf * right] = big[
                        ..., sf * (top - y):sf * (bottom - y), sf * (left - x):sf * (right - x)
                    ]
        return out

    for t in range(t_len):
        out[:, :, t] = F.interpolate(video[:, :, t], size=(h_out, w_out), **interp_kw)
    return out


def _upscale_pixel(video, target_px_hw, vae, pixel_model, tile):
    if vae is None:
        raise ValueError("Engine 'Pixel' requires a VAE input.")
    out_h, out_w = int(target_px_hw[0]), int(target_px_hw[1])
    with torch.inference_mode():
        images = vae.decode(video)  # [N, H, W, 3] or [B, T, H, W, 3]
        squeeze_b = False
        if images.ndim == 5:
            b, t_len = images.shape[:2]
            images = images.reshape(b * t_len, images.shape[2], images.shape[3], images.shape[4])
            squeeze_b = (b, t_len)

        if pixel_model is not None:
            in_img = images[..., :3].movedim(-1, 1)
            try:
                import comfy.utils as cu
                if hasattr(cu, "tiled_scale") and hasattr(pixel_model, "scale"):
                    t_px = max(128, int(tile) * 16) if int(tile) > 0 else 512
                    up = cu.tiled_scale(
                        in_img, lambda a: pixel_model(a.float()), tile_x=t_px, tile_y=t_px,
                        overlap=32, upscale_amount=pixel_model.scale,
                    )
                else:
                    up = pixel_model(in_img)
            except TypeError:
                up = pixel_model(in_img)
            images = up.movedim(1, -1)

        if images.shape[1] != out_h or images.shape[2] != out_w:
            img_bchw = images[..., :3].movedim(-1, 1)
            img_bchw = F.interpolate(img_bchw.float(), size=(out_h, out_w), mode="bicubic", align_corners=False)
            images = img_bchw.clamp(0.0, 1.0).movedim(1, -1).to(dtype=video.dtype)

        if squeeze_b:
            images = images.reshape(squeeze_b[0], squeeze_b[1], out_h, out_w, 3)

        encoded = vae.encode(images[..., :3])
    return encoded.to(device=_intermediate_device(), dtype=video.dtype)


def _resize_noise_mask(mask, target_hw):
    # Video noise mask [B, 1, T, H, W] resized cleanly with nearest-exact.
    b, c, t_len, _, _ = mask.shape
    out = mask.new_empty((b, c, t_len, int(target_hw[0]), int(target_hw[1])))
    for t in range(t_len):
        out[:, :, t] = F.interpolate(mask[:, :, t].float(), size=(int(target_hw[0]), int(target_hw[1])), mode="nearest-exact").to(dtype=mask.dtype)
    return out


class Succy_Chain_Upscale:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
                "engine": (["Model", "Math", "Pixel"], {"default": "Model"}),
                "size_mode": (["Scale", "Megapixels"], {"default": "Scale"}),
                "scale_by": ("FLOAT", {"default": 1.5, "min": 0.25, "max": 4.0, "step": 0.05}),
                "megapixels": ("FLOAT", {"default": 1.5, "min": 0.1, "max": 8.0, "step": 0.05}),
                "math_method": (["bicubic", "bilinear", "bislerp", "area", "nearest-exact"], {"default": "bicubic"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**63 - 1}),
                "temporal_slab": ("INT", {"default": 0, "min": 0, "max": 64, "step": 4}),
                "spatial_tile": ("INT", {"default": 0, "min": 0, "max": 256, "step": 8}),
            },
            "optional": {
                "run": ("SUCCY_RUN",),
                "upscale_model": ("LATENT_UPSCALE_MODEL",),
                "vae": ("VAE",),
                "pixel_model": ("UPSCALE_MODEL",),
            },
        }

    SUCCY_CACHE = "none"
    RETURN_TYPES = ("LATENT", "NOISE")
    RETURN_NAMES = ("latent", "noise")
    FUNCTION = "upscale"
    CATEGORY = "Succy Pack"

    def upscale(
        self,
        latent,
        engine="Model",
        size_mode="Scale",
        scale_by=1.5,
        megapixels=1.5,
        math_method="bicubic",
        seed=0,
        temporal_slab=0,
        spatial_tile=0,
        run=None,
        upscale_model=None,
        vae=None,
        pixel_model=None,
    ):
        import comfy.nested_tensor

        t0 = time.perf_counter()
        video, *audio = _streams(latent)
        h_in, w_in = int(video.shape[-2]), int(video.shape[-1])
        h_out, w_out, px_h, px_w = resolve_target_latent(h_in, w_in, size_mode, scale_by, megapixels)

        origin = (0, 0, 0)
        if run and isinstance(run, dict) and "scenes" in run and "index" in run:
            origin = noise_origins(run["scenes"])[run["index"]]
        noise = RelayNoise(seed, origin)

        meta = {"slab": 0, "tile": int(spatial_tile), "fallback": False}
        if (h_out, w_out) == (h_in, w_in):
            out_video = video
            meta["noop"] = True
        elif engine == "Model":
            out_video, meta = _upscale_with_model(upscale_model, video, (h_out, w_out), temporal_slab, spatial_tile)
        elif engine == "Math":
            out_video = _upscale_math(video, (h_out, w_out), math_method, spatial_tile)
        elif engine == "Pixel":
            out_video = _upscale_pixel(video, (px_h, px_w), vae, pixel_model, spatial_tile)
        else:
            raise ValueError(f"Unknown Succy_Chain_Upscale engine: {engine!r}")

        result = {**latent, "samples": comfy.nested_tensor.NestedTensor((out_video, *audio)) if audio else out_video}
        if "noise_mask" in latent:
            nm = latent["noise_mask"]
            if getattr(nm, "is_nested", False):
                vm, am = nm.unbind()[:2]
                vm_out = vm if (h_out, w_out) == (h_in, w_in) else _resize_noise_mask(vm, (h_out, w_out))
                result["noise_mask"] = comfy.nested_tensor.NestedTensor((vm_out, am))
            elif isinstance(nm, torch.Tensor):
                result["noise_mask"] = nm if (h_out, w_out) == (h_in, w_in) else _resize_noise_mask(nm, (h_out, w_out))

        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        trace(
            "SUCCY_UPSCALE "
            + json.dumps(
                {
                    "engine": engine,
                    "from": f"{w_in * SPATIAL_RATIO}x{h_in * SPATIAL_RATIO}",
                    "to": f"{px_w}x{px_h}",
                    "mp": round((px_w * px_h) / 1e6, 2),
                    "slab": meta.get("slab", 0),
                    "tile": meta.get("tile", 0),
                    "fallback": bool(meta.get("fallback", False)),
                    "ms": ms,
                },
                separators=(",", ":"),
            )
        )
        return result, noise

"""Succy Pack — the shared drawer for PICTURES (D-156). Torch helpers that more than one node needs, in one copy.

Loaded ONCE by __init__.py right after succy_common and registered as `_succy_image`: nodes do `from _succy_image import ...`.
Moved here word for word from Succy_Crop_Stitch.py (Crop, Stitch and Load share them), plus:
  - load_picture       a file -> (IMAGE [1,H,W,3], MASK [1,H,W] or None): the alpha becomes the mask, like ComfyUI's Load Image
  - send_preview       the picture a node is looking at -> temp JPEG + event `succy-crop-image` (the browser's shot feed)
  - the LIVE routes    /succy/live/types (who can answer live), /succy/live/view (a node's output as it is now, reduced),
                       /succy/live/stats (the one live queue, D-336)
  - file_stamp         a file kept on a node -> 'path|mtime': the value memo's word for "the same file" (D-210)
  - /succy/memo/stats  the value memo's hits / misses / skips per node (the Monitor's row, D-210)
  - face_preview       a MODEL whose sampler sends its steps to a node's face (D-478, the Scene Bridge's preview): latent_frames,
                       jpeg_data, the quiet native preview (only that sampler, only while its step runs)
  - tiny_vae           Sharp for a VIDEO latent (D-479): a taehv-style tiny VAE from models/vae_approx, decoded by our own
                       taehv_plan / taehv_decode (madebyollin's MIT architecture, read from the file's keys, not assumed)
Images are ComfyUI BHWC floats in [0,1]; masks BHW.
"""
import asyncio
import base64
import io
import json
import math
import os
import re
import time
import wave

import numpy as np
import torch

from _succy_common import say   # quiet unless the nodes may talk (D-311)
import torch.nn.functional as F
from PIL import Image, ImageOps

_TAG = "[Succy]"
PREVIEW_MAX = 2048           # longest side of the preview a node's viewport shows (coordinates stay in ORIGINAL pixels)
LIVE_MAX = 1536              # longest side of a live picture the browser gets by default (full size: Run, Copy, Download)
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")


def display_id(dynprompt, unique_id):
    """The id the user sees in the graph (a node cloned by a loop answers with its original's id)."""
    try:
        if dynprompt is not None and hasattr(dynprompt, "get_display_node_id"):
            return str(dynprompt.get_display_node_id(unique_id))
    except Exception:
        pass
    return str(unique_id)


def snap(v, m):
    # nearest multiple of m, never below m (a 0-px crop is a sad crop)
    return max(m, int(round(v / m)) * m)


def mp_size(w, h, mp):
    """Size (w, h) scaled to `mp` megapixels, same aspect, never 0 px. The browser (util/mask-math.js mpSize) uses the very same formula."""
    s = math.sqrt(mp * 1e6 / max(1, w * h))
    return max(1, int(round(w * s))), max(1, int(round(h * s)))


def resize(x, h, w, mode="bicubic"):
    # BCHW resize; antialiased when shrinking, clamped because bicubic loves to overshoot
    if tuple(x.shape[-2:]) == (h, w):
        return x
    if mode == "bicubic":
        values = x.float() if x.device.type == "cpu" and x.dtype in (torch.float16, torch.bfloat16) else x
        return F.interpolate(values, size=(h, w), mode="bicubic", antialias=True, align_corners=False).clamp(0.0, 1.0).to(x.dtype)
    return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False).clamp(0.0, 1.0)


def prep_mask(mask, h, w):
    # any MASK shape -> one [h,w] float mask (batch = union), resized to the image if it differs
    m = mask.float()
    if m.dim() == 2:
        m = m[None]
    m = m.amax(dim=0)[None, None]
    m = resize(m, h, w, "bilinear")
    return m[0, 0]


def input_path(name, what="picture"):
    """A file name the node keeps (input folder, maybe a subfolder) -> its real path. Never outside the input folder."""
    import folder_paths
    root = os.path.realpath(folder_paths.get_input_directory())
    path = os.path.realpath(os.path.join(root, name))
    if not path.startswith(root + os.sep) or not os.path.isfile(path):
        raise FileNotFoundError(f"{_TAG} {what} '{name}' not found in the input folder. Load it again on the node.")
    return path


def file_stamp(name):
    """A file kept on a node -> 'path|mtime' (same name, new pixels = a new stamp); '' without a file, 'missing:<name>' when it's gone."""
    if not name:
        return ""
    try:
        p = input_path(name)
        return f"{p}|{os.stat(p).st_mtime_ns}"
    except Exception:
        return "missing:" + str(name)


def _open(path):
    im = ImageOps.exif_transpose(Image.open(path))
    if im.mode.startswith("I;16"):
        gray = np.asarray(im, dtype=np.float32) / 257.0
        return Image.fromarray(np.rint(gray).astype(np.uint8))
    if im.mode in ("P", "L", "RGB") and "transparency" in im.info:
        im = im.convert("RGBA")
    if im.mode == "I":                                     # 16-bit greyscale PNG: same scaling as ComfyUI's Load Image
        im = im.point(lambda v: v * (1 / 255))
    return im


def load_source(name, alpha=False):
    """A picture dropped / pasted / loaded on the node: lives in ComfyUI's input folder (native upload). -> [1,H,W,3] or None.
    alpha=True: a picture with real transparency comes back [1,H,W,4] (Stitch's replacement, D-189: transparent = nothing there)."""
    if not name:
        return None
    im = _open(input_path(name))
    if alpha:
        if im.mode == "P" and "transparency" in im.info:
            im = im.convert("RGBA")
        if "A" in im.getbands() and im.getchannel("A").getextrema()[0] < 255:
            return torch.from_numpy(np.asarray(im.convert("RGBA")).astype(np.float32) / 255.0)[None]
    return torch.from_numpy(np.asarray(im.convert("RGB")).astype(np.float32) / 255.0)[None]


def load_picture(path):
    """Any picture file -> (IMAGE [1,H,W,3], MASK [1,H,W] or None). With transparency the mask is 1 - alpha, like ComfyUI's
    Load Image (transparent = 1 = the part to work on). Without transparency: None."""
    im = _open(path)
    if im.mode == "P" and "transparency" in im.info:      # a palette PNG with a transparent colour: its alpha counts too
        im = im.convert("RGBA")
    mask = None
    if "A" in im.getbands():
        a = np.asarray(im.getchannel("A")).astype(np.float32) / 255.0
        if float(a.min()) < 1.0:
            mask = 1.0 - torch.from_numpy(a)[None]
    rgb = np.asarray(im.convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(rgb)[None], mask


def load_mask(name):
    """A mask loaded on a node (input folder): white = replace. Luminance, or the alpha when the file has transparency. -> [1,H,W] or None."""
    if not name:
        return None
    im = _open(input_path(name, "mask"))
    if im.mode in ("RGBA", "LA") and im.getchannel("A").getextrema()[0] < 255:
        arr = np.asarray(im.getchannel("A"))
    else:
        arr = np.asarray(im.convert("L"))
    return torch.from_numpy(arr.astype(np.float32) / 255.0)[None]


def decode_brush(data, h, w, device):
    """The node's free hand PNG (data URL): R = painted, G = erased. -> (add, erase) [h,w] floats, or (None, None) when empty."""
    if not data or "," not in data:
        return None, None
    try:
        raw = base64.b64decode(data.split(",", 1)[1])
        arr = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")).astype(np.float32) / 255.0
    except Exception as exc:
        say(f"{_TAG} free hand mask unreadable, ignored: {exc}")
        return None, None
    t = torch.from_numpy(arr).to(device).permute(2, 0, 1)[None]            # 1,3,mh,mw
    t = resize(t[:, :2], h, w, "bilinear")[0]                               # stretched to the picture, like the browser does
    return t[0], t[1]


def runmax(x, r, dim):
    # 1-D max over [i-r, i+r] along `dim`, outside the picture ignored (padding -inf, like max_pool2d). Doubling trick: maxima over
    # 1, 2, 4... samples, then two overlapping ones cover the window: log2(k) cheap passes whatever the radius (D-109).
    n, k = x.shape[dim], 2 * r + 1
    pad = torch.full_like(x.narrow(dim, 0, 1), float("-inf")).expand(*[r if d == dim % x.dim() else -1 for d in range(x.dim())])
    M = torch.cat([pad, x, pad], dim=dim)
    L = 1
    while 2 * L <= k:
        M = torch.maximum(M.narrow(dim, 0, M.shape[dim] - L), M.narrow(dim, L, M.shape[dim] - L))
        L *= 2
    return torch.maximum(M.narrow(dim, 0, n), M.narrow(dim, k - L, n))


def hex_rgb(c):
    # "#rrggbb" / "#rgb" -> [r, g, b] in 0..1; anything else = black (a typo never stops a Run, it just dresses in black)
    h = str(c or "").strip().lstrip("#")
    if not re.fullmatch(r"[0-9a-fA-F]{3}|[0-9a-fA-F]{6}([0-9a-fA-F]{2})?", h):
        return [0.0, 0.0, 0.0]
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    return [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]


def grow(m, px):
    # dilate (px > 0) or erode (px < 0) a [H,W] mask by ~px pixels: square window k = 2|px|+1, done as a row pass then a column
    # pass (a square max IS two 1-D maxes: same numbers as one 2-D max-pool, minus the bill — D-109: 20 s -> a blink).
    # She spreads out on demand, one direction at a time.
    if px == 0:
        return m
    r = abs(px)
    x = m if px > 0 else -m
    x = runmax(runmax(x, r, 1), r, 0)
    return x if px > 0 else -x


def box1(x, r, dim):
    # 1-D mean over 2r+1 samples along `dim` with replicate padding, via a running sum: same cost at any radius (D-109)
    n = x.shape[dim]
    idx = torch.arange(-r, n + r, device=x.device).clamp(0, n - 1)
    p = x.index_select(dim, idx).double()
    c = torch.cumsum(p, dim=dim)
    c = torch.cat([torch.zeros_like(c.narrow(dim, 0, 1)), c], dim=dim)
    k = 2 * r + 1
    return ((c.narrow(dim, k, n) - c.narrow(dim, 0, n)) / k).to(x.dtype)


def blur(m, px):
    # soft edge ~px wide: three box blurs = a near-gaussian. Each box = a row pass then a column pass (separable, replicate edge):
    # the same numbers as the old 2-D avg_pool, without its k*k bill. The browser preview does exactly this (util/mask-math.js).
    if px <= 0:
        return m
    r = max(1, int(round(px / 3)))
    if m.dim() == 2 and min(m.shape) > 64:
        # D-336: only the part that is not zero (+ the blur's reach) is worked: a box on a 3072x5504 photo blurred 1.6 s, the box
        # alone a blink. Same numbers: outside that window the input is zero all around, the three boxes reach 3r, the margin 3r+2
        ys, xs = torch.nonzero(m.amax(1) != 0, as_tuple=True)[0], torch.nonzero(m.amax(0) != 0, as_tuple=True)[0]
        if ys.numel() == 0:
            return m.clamp(0.0, 1.0)
        H, W, pad = m.shape[0], m.shape[1], 3 * r + 2
        y0, y1 = max(0, int(ys[0]) - pad), min(H, int(ys[-1]) + 1 + pad)
        x0, x1 = max(0, int(xs[0]) - pad), min(W, int(xs[-1]) + 1 + pad)
        if (y1 - y0) * (x1 - x0) < 0.7 * H * W:
            out = torch.zeros_like(m)
            out[y0:y1, x0:x1] = blur(m[y0:y1, x0:x1].contiguous(), px)
            return out
    x = m
    for _ in range(3):
        x = box1(box1(x, r, 1), r, 0)
    return x.clamp(0.0, 1.0)


# ---------------- Free Edit (D-176): four corners, one homography ----------------
# The browser runs the very same formulas (NodeStructure/util/blend-math.js homography / warpQuad): what you drag is what you get.

def parse_warp(s):
    """The `warp` native -> 8 floats (dx, dy of the corners top-left, top-right, bottom-right, bottom-left, in region px), or None.
    Empty, unreadable or all zero = no Free Edit: old workflows stay exactly as they were."""
    try:
        v = json.loads(s) if isinstance(s, str) else s
        v = [float(x) for x in v]
    except (TypeError, ValueError):
        return None
    if len(v) != 8 or not all(math.isfinite(x) for x in v) or all(abs(x) < 1e-9 for x in v):
        return None
    return v


def homography(src, dst):
    """3x3 (row-major list, h33 = 1) that sends the 4 points src -> dst. Plain Gaussian elimination with partial pivoting,
    written exactly like the browser's, so both sides land on the same numbers. None when the four points are degenerate."""
    a = []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u])
        a.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v])
    for c in range(8):
        p = max(range(c, 8), key=lambda r: abs(a[r][c]))
        if abs(a[p][c]) < 1e-12:
            return None
        a[c], a[p] = a[p], a[c]
        for r in range(8):
            if r != c and a[r][c] != 0.0:
                f = a[r][c] / a[c][c]
                a[r] = [a[r][k] - f * a[c][k] for k in range(9)]
    h = [a[i][8] / a[i][i] for i in range(8)] + [1.0]
    # D-188: h33 = 1 fixes the scale, not its SIGN. With the picture's origin beyond the horizon the denominator went negative inside
    # the shape itself and `project` threw every pixel away (the rhombus whose mask came and went). Positive at src's centre.
    cx, cy = sum(p[0] for p in src) / 4.0, sum(p[1] for p in src) / 4.0
    return [-v for v in h] if h[6] * cx + h[7] * cy + 1.0 < 0 else h


def warp_corners(rect, d):
    """rect (x, y, w, h) + the 8 deltas -> the 4 corners (TL, TR, BR, BL) where they were and where they are now."""
    x, y, w, h = rect
    src = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    return src, [(px + d[2 * i], py + d[2 * i + 1]) for i, (px, py) in enumerate(src)]


def project(hm, x, y):
    """A point through a homography, or None when it falls behind the horizon. Same test as the browser's `project`."""
    den = hm[6] * x + hm[7] * y + hm[8]
    if den <= 1e-9:
        return None
    return ((hm[0] * x + hm[1] * y + hm[2]) / den, (hm[3] * x + hm[4] * y + hm[5]) / den)


def rect_pts(x, y, w, h):
    """The 4 corners of a rectangle, TL TR BR BL: the order every Free Edit list uses."""
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def remap(img, fm, hm, ow, oh, mode="bilinear"):
    """Sample img (BCHW, or None) and fm ([1,1,H,W] = where it is really there, None = everywhere) at ow x oh through hm
    (3x3: OUTPUT pixel -> SOURCE pixel, pixel centres). Colour: border padding; fm: zero outside the source, so what the
    output sees beyond the picture (or behind the horizon) is 0. Bilinear, grid_sample(align_corners=False) — the browser's `remap`.
    mode = "bicubic" for the colour only (Rotate, D-313: a free angle resamples twice, it wants the better filter); fm stays bilinear.
    -> (img or None, fm). The one door every Free Edit goes through: warp, straighten, put back."""
    ref = img if img is not None else fm
    H, W = int(ref.shape[-2]), int(ref.shape[-1])
    dev = ref.device
    ys, xs = torch.meshgrid(torch.arange(oh, device=dev, dtype=torch.float64) + 0.5,
                            torch.arange(ow, device=dev, dtype=torch.float64) + 0.5, indexing="ij")
    den = hm[6] * xs + hm[7] * ys + hm[8]
    ok = den > 1e-9
    den = torch.where(ok, den, torch.ones_like(den))
    sx = (hm[0] * xs + hm[1] * ys + hm[2]) / den
    sy = (hm[3] * xs + hm[4] * ys + hm[5]) / den
    sx = torch.where(ok, sx, torch.full_like(sx, -4.0 * W))
    grid = torch.stack([2.0 * sx / W - 1.0, 2.0 * sy / H - 1.0], dim=-1).float()[None]
    out = None
    if img is not None:
        out = F.grid_sample(img, grid.expand(img.shape[0], -1, -1, -1), mode=mode, padding_mode="border", align_corners=False)
        if mode == "bicubic":
            out = out.clamp(0.0, 1.0)                     # bicubic loves to overshoot
    m = fm if fm is not None else torch.ones((1, 1, H, W), device=dev)
    om = F.grid_sample(m.float(), grid.expand(m.shape[0], -1, -1, -1), mode="bilinear", padding_mode="zeros", align_corners=False)
    return out, om.clamp(0.0, 1.0)


def warp_quad(img, fm, rect, d):
    """Free Edit (D-176): the picture inside `rect` (region px) goes where its 4 corners were dragged.
    img BCHW (region size, or None: only fm), fm [1,1,H,W] = where it is really there (None = everywhere). Returns (img, fm): outside the
    new quad fm is 0, so the blend shows the original there. Bilinear, pixel centres (align_corners=False). Corners folded over = nothing there.
    She bends, she tilts, she leans into perspective — and never leaves a seam where you can see it."""
    if d is None:
        return img, fm
    src, dst = warp_corners(rect, d)
    hi = homography(dst, src)                              # every output pixel asks where it came from
    ref = img if img is not None else fm
    H, W = int(ref.shape[-2]), int(ref.shape[-1])
    if hi is None:
        return img, torch.zeros((1, 1, H, W), device=ref.device)
    return remap(img, fm, hi, W, H)


def bend_quad(img, fm, src, d):
    """Free Edit Mask on a slanted cut (D-189): the four points `src` (TL TR BR BL, region px — the shape's own corners, not the box's)
    moved by the 8 deltas `d`; the picture / mask bends with them. warp_quad is the same with src = a rectangle's corners."""
    if d is None:
        return img, fm
    dst = [(px + d[2 * i], py + d[2 * i + 1]) for i, (px, py) in enumerate(src)]
    hi = homography(dst, src)
    ref = img if img is not None else fm
    H, W = int(ref.shape[-2]), int(ref.shape[-1])
    if hi is None:
        return img, torch.zeros((1, 1, H, W), device=ref.device)
    return remap(img, fm, hi, W, H)


def quad_size(q):
    """The straight size (w, h) of a quad TL TR BR BL: the mean of its opposite sides, like Photoshop's perspective crop. Never 0."""
    d = lambda a, b: math.hypot(b[0] - a[0], b[1] - a[1])
    return (max(1, round((d(q[0], q[1]) + d(q[3], q[2])) / 2)), max(1, round((d(q[0], q[3]) + d(q[1], q[2])) / 2)))


def quad_mask(W, H, rect, d, device=None):
    """Free Edit Selection of the Crop (D-178): the rectangle `rect` with its corners dragged by `d`, as a [H, W] mask with an
    anti-aliased edge (each pixel centre measured in the rectangle's own frame). Folded / degenerate corners = an empty mask.
    The browser's `quadMask`, number for number."""
    src, dst = warp_corners(rect, d)
    hi = homography(dst, src)
    if hi is None:
        return torch.zeros((H, W), device=device)
    x, y, w, h = rect
    ys, xs = torch.meshgrid(torch.arange(H, device=device, dtype=torch.float64) + 0.5,
                            torch.arange(W, device=device, dtype=torch.float64) + 0.5, indexing="ij")
    den = hi[6] * xs + hi[7] * ys + hi[8]
    ok = den > 1e-9
    den = torch.where(ok, den, torch.ones_like(den))
    sx = (hi[0] * xs + hi[1] * ys + hi[2]) / den
    sy = (hi[3] * xs + hi[4] * ys + hi[5]) / den
    cx = (torch.minimum(sx - x, x + w - sx) + 0.5).clamp(0.0, 1.0)
    cy = (torch.minimum(sy - y, y + h - sy) + 0.5).clamp(0.0, 1.0)
    return torch.where(ok, cx * cy, torch.zeros_like(cx)).float()


def quad_region(rect, d, pad):
    """The perspective crop's geometry (D-178): the dragged quad straightened, `pad` straight px around it (context, grow, feather).
    -> (region quad TL TR BR BL in picture px, straight w, straight h), or None when the corners are degenerate."""
    _, q = warp_corners(rect, d)
    sw, sh = quad_size(q)
    hs = homography(rect_pts(0, 0, sw, sh), q)
    if hs is None:
        return None
    rq = [project(hs, px, py) for px, py in rect_pts(-pad, -pad, sw + 2 * pad, sh + 2 * pad)]
    if any(p is None for p in rq):
        return None
    return rq, sw + 2 * pad, sh + 2 * pad


# ---------------- Fill (D-313): the kit's ONE way to fill where there is no picture ----------------
# Rotate's new corners, the Load's pad borders, the Any's pad, the Crop's Solid cutout: all through here (broken for all or for none).
FILL_MODES = ("blur", "color")


def _smooth3(x):
    # 3x3 mean, replicate edge: takes the staircase off each bilinear step up the pyramid
    return F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, stride=1)


def _pushpull(x, w):
    """x BCHW, w [B|1,1,H,W] in 0..1 = how much of each pixel is really there -> x with the gaps filled: the picture's own edge stretched
    inwards and blurred, coarser the further it goes (a pull-push pyramid: no shapes, no clones). Where w is 1 the pixel stays exactly.
    Costs ~1.3x the picture whatever the size of the gap: an 8k is tenths of a second."""
    H, W = int(x.shape[-2]), int(x.shape[-1])
    w = w.to(x.dtype).clamp(0.0, 1.0).expand(x.shape[0], 1, H, W)
    xs, ws = [x * w], [w]
    while min(int(xs[-1].shape[-2]), int(xs[-1].shape[-1])) > 2:
        sz = ((int(xs[-1].shape[-2]) + 1) // 2, (int(xs[-1].shape[-1]) + 1) // 2)
        xs.append(F.interpolate(xs[-1], size=sz, mode="area"))
        ws.append(F.interpolate(ws[-1], size=sz, mode="area"))
    top = ws[-1]
    mean = xs[-1].sum(dim=(2, 3), keepdim=True) / top.sum(dim=(2, 3), keepdim=True).clamp_min(1e-8)
    est = torch.where(top > 1e-6, xs[-1] / top.clamp_min(1e-6), mean)
    for lx, lw in zip(reversed(xs[:-1]), reversed(ws[:-1])):
        up = _smooth3(F.interpolate(est, size=tuple(lx.shape[-2:]), mode="bilinear", align_corners=False))
        est = lx + up * (1.0 - lw)                     # lx = the real pixels' share (premultiplied), the gap takes the coarser guess
    return est.clamp(0.0, 1.0)


def fill(x, hole, mode="blur", color="#000000"):
    """D-313, the ONE Fill. x BCHW, hole [B|1,1,H,W] in 0..1 (1 = nothing there, soft edges welcome) -> BCHW.
    color = a flat colour (black is just a colour) · blur = the picture's own edge stretched in and blurred hard, no shapes, no clones
    (a mirror was turned down: the sampler sees the copy and draws it twice). Where hole is 0 nothing changes.
    She covers what is missing so well that nobody asks what was there."""
    hole = hole.to(x.dtype).clamp(0.0, 1.0)
    if not bool((hole > 0).any()):
        return x
    if mode == "blur":
        return _pushpull(x, 1.0 - hole)
    C = int(x.shape[1])
    col = torch.tensor((hex_rgb(color) + [1.0] * C)[:C], dtype=x.dtype, device=x.device).view(1, C, 1, 1)
    return x * (1.0 - hole) + col * hole


# ---------------- Rotate / Flip (D-313): turn a picture, and turn it back (Stitch) ----------------
# Order: flip first (exact), then turn `angle` degrees CLOCKWISE around the centre, on a canvas grown to hold all of it.
# Quarter turns move pixels (no resampling, no loss); a free angle samples bicubic. Stitch's way back is unturn().

def quarter(angle):
    """The number of quarter turns (0..3) when `angle` is one, else None."""
    a = float(angle) % 360.0
    q = round(a / 90.0)
    return q % 4 if abs(a - 90.0 * q) < 1e-6 else None


def turn_size(W, H, angle):
    """(OW, OH): the canvas a W x H picture needs once turned by `angle` degrees — the box around it. The browser does the same sum."""
    q = quarter(angle)
    if q is not None:
        return (H, W) if q % 2 else (W, H)
    r = math.radians(float(angle))
    c, s = abs(math.cos(r)), abs(math.sin(r))
    # ceil = nothing cut, minus 0.05 px: a hair off a quarter turn (90.0001°) must not grow a whole row of fill
    return max(1, int(math.ceil(W * c + H * s - 0.05))), max(1, int(math.ceil(W * s + H * c - 0.05)))


def turn_hm(W, H, OW, OH, angle):
    """3x3 for remap: a pixel of the OW x OH canvas -> where it comes from in the W x H picture (clockwise on screen, y down:
    out = R (src - centre) + canvas centre, so src = R^T (out - canvas centre) + centre)."""
    r = math.radians(float(angle))
    c, s = math.cos(r), math.sin(r)
    ox, oy, cx, cy = OW / 2.0, OH / 2.0, W / 2.0, H / 2.0
    return [c, s, cx - c * ox - s * oy, -s, c, cy + s * ox - c * oy, 0.0, 0.0, 1.0]


def _flip(t, flip_h, flip_v):
    dims = [d for d, on in ((-1, flip_h), (-2, flip_v)) if on]
    return t if t is None or not dims else torch.flip(t, dims)


def _batch_as_channels(m, fn):
    # a batch of masks [B,1,H,W] through a one-item sampler: the batch rides as channels, then comes back
    return fn(m.permute(1, 0, 2, 3)).permute(1, 0, 2, 3)


def turn(x, m, angle, flip_h=False, flip_v=False):
    """x BCHW (or None), m [B,1,H,W] (or None) -> (x, m, cover). cover [1,1,OH,OW] = where the picture really is (1) and the new
    corners (0): what Fill fills and the mask marks. Outside the picture the mask is 0."""
    ref = x if x is not None else m
    H, W = int(ref.shape[-2]), int(ref.shape[-1])
    x, m = _flip(x, flip_h, flip_v), _flip(m, flip_h, flip_v)
    q = quarter(angle)
    if q is not None:
        if q:
            x = None if x is None else torch.rot90(x, -q, (-2, -1))          # rot90 with k > 0 turns counter-clockwise on screen
            m = None if m is None else torch.rot90(m, -q, (-2, -1))
        OW, OH = turn_size(W, H, angle)
        return x, m, torch.ones((1, 1, OH, OW), device=ref.device)
    OW, OH = turn_size(W, H, angle)
    hm = turn_hm(W, H, OW, OH, angle)
    if x is not None:
        x, cover = remap(x.float(), None, hm, OW, OH, "bicubic")
    else:
        _, cover = remap(None, None if m is None else torch.ones_like(m[:1]), hm, OW, OH)
    if m is not None:
        m = _batch_as_channels(m.float(), lambda t: remap(None, t, hm, OW, OH)[1])
    return x, m, cover


def unturn(x, size, angle, flip_h=False, flip_v=False):
    """Stitch's way back (D-313). x BCHW shaped like turn()'s canvas, at any scale (an upscale x2 comes home too: measured, never
    asked) -> the W x H frame it was turned from (`size`), at that same scale, then un-flipped. -> BCHW."""
    W, H = int(size[0]), int(size[1])
    OW, OH = turn_size(W, H, angle)
    h, w = int(x.shape[-2]), int(x.shape[-1])
    k = (w / OW + h / OH) / 2.0
    TW, TH = max(1, int(round(W * k))), max(1, int(round(H * k)))
    q = quarter(angle)
    if q is not None:
        y = torch.rot90(x, q, (-2, -1)) if q else x
        y = resize(y, TH, TW) if tuple(y.shape[-2:]) != (TH, TW) else y
    else:
        r = math.radians(float(angle))
        c, s = math.cos(r), math.sin(r)
        fx, fy, ax, ay = W / TW, H / TH, w / OW, h / OH
        hm = [ax * c * fx, -ax * s * fy, ax * (-c * W / 2.0 + s * H / 2.0 + OW / 2.0),
              ay * s * fx, ay * c * fy, ay * (-s * W / 2.0 - c * H / 2.0 + OH / 2.0), 0.0, 0.0, 1.0]
        y, _ = remap(x.float(), None, hm, TW, TH, "bicubic")
    return _flip(y, flip_h, flip_v)


def _first_u8(t):
    """IMAGE [B,H,W,3|4] or MASK [B,H,W] -> uint8 HxW / HxWx3 / HxWx4 of the first item (what PIL takes as L / RGB / RGBA)."""
    a = t[0] if t.dim() >= 3 else t
    a = (a.detach().float().clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
    if a.ndim == 3 and a.shape[-1] not in (3, 4):
        a = a[..., :3]
    return a


def png_bytes(t, meta=None):
    """IMAGE [B,H,W,3|4] or MASK [B,H,W] -> PNG bytes of the first item (RGB, RGBA or greyscale), fast compression.
    meta (a JSON string) goes into a tEXt chunk called succy_crop."""
    a = _first_u8(t)
    buf = io.BytesIO()
    info = None
    if meta:
        from PIL.PngImagePlugin import PngInfo
        info = PngInfo()
        info.add_text("succy_crop", meta)
    Image.fromarray(a).save(buf, format="PNG", compress_level=1, pnginfo=info)          # uint8 HxW / HxWx3 / HxWx4 = L / RGB / RGBA
    return buf.getvalue()


def send_preview(did, image, tag=_TAG, info=None, mask=None):
    """Save a downscaled JPEG of the first image in temp/ and tell the viewport where it is (event succy-crop-image).
    One file per node id: the browser re-reads it with a fresh `v`. info = what the node wants its view to say about it (JSON,
    D-316: the Tile Split's grid, the Merge's measured scale) — the browser hands it on as shot_system.info.
    D-331: mask = [H, W] (the picture's size) a wire brought (SAM...): saved beside it as a grey PNG (`mask_file`), the view shows it."""
    try:
        import folder_paths
        from server import PromptServer
        H, W = int(image.shape[1]), int(image.shape[2])
        arr = (image[0, ..., :3].clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
        im = Image.fromarray(arr)
        s = min(1.0, PREVIEW_MAX / max(W, H))
        if s < 1.0:
            im = im.resize((max(1, round(W * s)), max(1, round(H * s))), Image.LANCZOS)
        name = "succy_crop_" + re.sub(r"[^0-9A-Za-z_-]", "_", did) + ".jpg"
        im.save(os.path.join(folder_paths.get_temp_directory(), name), quality=88)
        mname = None
        if mask is not None:
            m = (mask.detach().float().reshape(-1, *mask.shape[-2:])[0].clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
            mi = Image.fromarray(m, "L")
            if mi.size != im.size:                         # area average: a hard edge stays where it is (D-163)
                mi = mi.resize(im.size, Image.BOX)
            mname = name[:-4] + "_mask.png"
            mi.save(os.path.join(folder_paths.get_temp_directory(), mname), compress_level=1)
        PromptServer.instance.send_sync("succy-crop-image", {
            "node_id": did, "filename": name, "subfolder": "", "type": "temp",
            "width": W, "height": H, "v": int(time.time() * 1000), **({"info": info} if info is not None else {}),
            **({"mask_file": mname} if mname else {}),
        })
    except Exception as exc:
        print(f"{tag} preview failed: {exc}")


def live_picture(t, longest=LIVE_MAX):
    """A live output -> {width, height, count, data} for the browser: IMAGE as JPEG (PNG when it has alpha), MASK as greyscale PNG,
    downscaled to `longest` on the long side. width/height = the real size."""
    a = t[0] if t.dim() >= 3 else t
    a = (a.detach().float().clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
    if a.ndim == 3 and a.shape[-1] not in (3, 4):
        a = a[..., :3]
    H, W = int(a.shape[0]), int(a.shape[1])
    im = Image.fromarray(a)
    s = min(1.0, longest / max(W, H))
    if s < 1.0:
        # a MASK is area-averaged (BOX): Lanczos rings past a hard edge and the browser would see its box a few px too wide (D-163)
        im = im.resize((max(1, round(W * s)), max(1, round(H * s))), Image.BOX if im.mode == "L" else Image.LANCZOS)
    buf = io.BytesIO()
    if im.mode == "RGB":
        im.save(buf, format="JPEG", quality=90)
        kind = "jpeg"
    else:
        im.save(buf, format="PNG", compress_level=1)
        kind = "png"
    n = int(t.shape[0]) if t.dim() >= 3 else 1             # D-244b: how many frames the live value holds (only the first travels)
    return {"width": W, "height": H, "count": n, "data": f"data:image/{kind};base64," + base64.b64encode(buf.getvalue()).decode("ascii")}


def node_mapping():
    """ComfyUI's registry of node classes (empty outside ComfyUI)."""
    try:
        import nodes
        return nodes.NODE_CLASS_MAPPINGS
    except Exception:
        return {}


def live_empty(spec, name):
    """True when the live source on input `name` chose to hand out nothing (D-172): the consumer treats that wire as absent."""
    from _succy_common import LiveInputs
    return LiveInputs(spec or {}, node_mapping()).empty(name)


def live_inputs(spec):
    """The LiveInputs of a chain a browser POSTed ({linked, from}): what door_values (D-228) reads in a route."""
    from _succy_common import LiveInputs
    return LiveInputs(spec or {}, node_mapping())


def live_input(spec, name):
    """Full-size value of input `name` from the live chain a browser sent ({linked, from}), or None. Raises LiveWait."""
    from _succy_common import LiveInputs
    return LiveInputs(spec or {}, node_mapping()).get(name)



# ---------------------------------------------------------------------------
# D-580 (her 19/11): the ⚙ beside a ⬇ — the download's format, quality, sound and whether the workflow rides in the file.
# Any node with a film in ComfyUI's temp / output uses it (the kit's downloadMenu + POST /succy/export). Nothing is written:
# the file is made in RAM and handed to her browser, which saves it where she says (D-511).
# ---------------------------------------------------------------------------
EXPORT_FORMATS = ("mp4", "webm", "gif", "asis")     # asis (D-607) = As came: the very file, whatever its container
EXPORT_QUALITY = ("high", "medium", "light")
EXPORT_DEFAULT = {"format": "mp4", "workflow": True, "quality": "high", "audio": True}
_CRF = {"mp4": {"high": 18, "medium": 23, "light": 28}, "webm": {"high": 28, "medium": 34, "light": 40}}
_GIF_COLORS = {"high": 256, "medium": 128, "light": 64}
_TYPES = {"mp4": "video/mp4", "webm": "video/webm", "gif": "image/gif"}


def export_options(o):
    """Whatever the face sent -> the four settings, each one known (a stranger value = the default)."""
    o = o if isinstance(o, dict) else {}
    out = dict(EXPORT_DEFAULT)
    if o.get("format") in EXPORT_FORMATS:
        out["format"] = o["format"]
    if o.get("quality") in EXPORT_QUALITY:
        out["quality"] = o["quality"]
    for k in ("workflow", "audio"):
        if isinstance(o.get(k), bool):
            out[k] = o[k]
    return out


def export_source(file):
    """{filename, subfolder, type: temp / output} -> its path, only inside that folder (never ../ out of it), or ValueError."""
    if not isinstance(file, dict):
        raise ValueError("no file")
    name, sub, kind = str(file.get("filename") or ""), str(file.get("subfolder") or ""), file.get("type") or "temp"
    if kind not in ("temp", "output") or not name or "/" in name or "\\" in name or name.startswith("."):
        raise ValueError("bad file")
    import folder_paths
    base = os.path.abspath(folder_paths.get_directory_by_type(kind))
    path = os.path.abspath(os.path.join(base, sub, name))
    if os.path.commonpath([base, path]) != base or not os.path.isfile(path):
        raise ValueError("file not found (ComfyUI restarted? Run once)")
    return path


def export_video(src, opts):
    """The film at `src` as she asked -> (bytes, file name, content type). As made (mp4, high, sound, workflow) = the very file."""
    o = export_options(opts)
    stem = os.path.splitext(os.path.basename(src))[0]
    if o["format"] == "asis":                                   # D-607: As came (the Preview's mkv / mov...): the very file
        import mimetypes
        with open(src, "rb") as f:
            return f.read(), os.path.basename(src), mimetypes.guess_type(src)[0] or "application/octet-stream"
    if o == EXPORT_DEFAULT:
        with open(src, "rb") as f:
            return f.read(), stem + ".mp4", _TYPES["mp4"]
    import av
    fmt = o["format"]
    buf = io.BytesIO()
    with av.open(src) as inp:
        vin = inp.streams.video[0]
        rate = vin.average_rate or vin.guessed_rate or 24
        if fmt == "gif":                                        # PIL's adaptive palette: far kinder than a fixed 256 colours
            pics = [fr.to_image().convert("RGB").quantize(colors=_GIF_COLORS[o["quality"]]) for fr in inp.decode(vin)]
            if not pics:
                raise ValueError("no frames")
            pics[0].save(buf, format="GIF", save_all=True, append_images=pics[1:], loop=0,
                         duration=max(10, int(round(1000 / float(rate)))), optimize=False)
            return buf.getvalue(), stem + ".gif", _TYPES["gif"]
        ain = inp.streams.audio[0] if (o["audio"] and inp.streams.audio) else None
        # mp4 keeps her own tags (prompt / workflow) only with this flag: ComfyUI's Save Video sets it the same way
        out = av.open(buf, mode="w", format=fmt, options={"movflags": "use_metadata_tags"} if fmt == "mp4" else {})
        if o["workflow"]:
            for k, v in (inp.metadata or {}).items():
                out.metadata[k] = v
        vs = out.add_stream("libx264" if fmt == "mp4" else "libvpx-vp9", rate=rate)
        vs.width, vs.height = vin.codec_context.width, vin.codec_context.height
        vs.pix_fmt = "yuv420p"
        vs.options = {"crf": str(_CRF[fmt][o["quality"]]), **({"b": "0"} if fmt == "webm" else {})}
        aus, res = None, None
        if ain is not None:
            sr = 48000 if fmt == "webm" else (ain.codec_context.sample_rate or 48000)
            aus = out.add_stream("aac" if fmt == "mp4" else "libopus", rate=sr)
            res = av.AudioResampler(format=aus.codec_context.format.name if aus.codec_context.format else "fltp",
                                    layout=ain.codec_context.layout.name if ain.codec_context.layout else "stereo", rate=sr)
        for pkt in inp.demux(*[x for x in (vin, ain) if x is not None]):
            for fr in pkt.decode():
                if pkt.stream.type == "video":
                    fr.pts = None
                    for p in vs.encode(fr.reformat(format="yuv420p")):
                        out.mux(p)
                else:
                    for rf in res.resample(fr):
                        rf.pts = None
                        for p in aus.encode(rf):
                            out.mux(p)
        for st in (vs, aus):
            if st is not None:
                for p in st.encode(None):
                    out.mux(p)
        out.close()
    return buf.getvalue(), f"{stem}.{fmt}", _TYPES[fmt]

# ---------------------------------------------------------------------------
# D-607 (CODA giro 14): sounds — moved here word for word from the Preview (which imports them back), so ONE copy of the codecs
# writes the Preview's own files AND every node's ⬇ (export_audio). write_audio / write_wav take a path OR a file-like now
# (the ⬇ is made in RAM, D-511), and write_audio a bit rate and tags.
# ---------------------------------------------------------------------------
# audio file -> (av format, codec, sample rates the codec takes or None)
_AENC = {"mp3": ("mp3", "libmp3lame"), "flac": ("flac", "flac"), "ogg": ("ogg", "libopus"), "m4a": ("ipod", "aac")}
# sample rates each codec takes (first = the one we resample to); missing = any
_RATES = {"libopus": (48000, 24000, 16000, 12000, 8000),
          "aac": (48000, 44100, 96000, 88200, 64000, 32000, 24000, 22050, 16000, 12000, 11025, 8000),
          "libmp3lame": (48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000)}


def _fit_rate(audio, codec):
    rates = _RATES.get(codec)
    return audio if not rates or int(audio["sample_rate"]) in rates else _resample(audio, rates[0])


def _resample(audio, sr):
    wf = audio["waveform"]
    n = max(1, int(round(wf.shape[-1] * sr / int(audio["sample_rate"]))))
    return {"waveform": torch.nn.functional.interpolate(wf.float(), size=n, mode="linear", align_corners=False), "sample_rate": sr}


def _mux_audio(out, stream, audio):
    import av
    wf = audio["waveform"][0][:2].detach().float().cpu().clamp(-1, 1).contiguous()
    frame = av.AudioFrame.from_ndarray(wf.numpy(), format="fltp", layout="stereo" if wf.shape[0] == 2 else "mono")
    frame.sample_rate = int(audio["sample_rate"])
    frame.pts = 0  # An explicit origin lets MP4 trim the AAC encoder delay. — Succubus
    for pkt in stream.encode(frame):
        out.mux(pkt)
    for pkt in stream.encode():
        out.mux(pkt)


def write_wav(path, audio):
    """AUDIO (first item of the batch, up to 2 channels) -> 16-bit PCM WAV: no codec needed, every browser plays it."""
    wf = audio["waveform"][0][:2].detach().float().cpu().clamp(-1.0, 1.0)
    data = (wf * 32767.0).round().to(torch.int16).t().contiguous().numpy().tobytes()
    with wave.open(path, "wb") as w:
        w.setnchannels(int(wf.shape[0]))
        w.setsampwidth(2)
        w.setframerate(int(audio["sample_rate"]))
        w.writeframes(data)


def write_audio(path, audio, ext, bit_rate=None, meta=None):
    """AUDIO -> file (a path or a file-like): WAV by hand (no codec), the rest with PyAV. bit_rate = the lossy codecs' (None = the
    codec's own), meta = {key: text} tags in the container (prompt / workflow: what ComfyUI reads back from a FLAC / MP3 / OGG)."""
    if ext == "wav":
        return write_wav(path, audio)
    import av
    fmt, codec = _AENC[ext]
    audio = _fit_rate(audio, codec)
    ch = min(2, int(audio["waveform"].shape[1]))
    # an m4a keeps tags of its own (prompt / workflow) only with this flag, like ComfyUI's Save Video
    with av.open(path, mode="w", format=fmt, options={"movflags": "use_metadata_tags"} if (meta and fmt == "ipod") else {}) as out:
        for k, v in (meta or {}).items():
            out.metadata[k] = v
        st = out.add_stream(codec, rate=int(audio["sample_rate"]), layout="stereo" if ch == 2 else "mono")
        if bit_rate and codec != "flac":
            st.bit_rate = int(bit_rate)
        _mux_audio(out, st, audio)


def decode_audio(src):
    """A file's whole sound track (a path or a file-like) -> AUDIO (float, [1, C, S]); None without one. Only the sound is decoded."""
    import av
    import numpy as np
    with av.open(src, mode="r") as c:
        if not c.streams.audio:
            return None
        st = c.streams.audio[0]
        parts, sr = [], int(st.codec_context.sample_rate or 0)
        for fr in c.decode(st):
            arr = fr.to_ndarray()
            if not fr.format.is_planar:                              # interleaved: [1, S*C] -> [C, S]
                arr = arr.reshape(-1, len(fr.layout.channels)).T
            parts.append(arr.astype(np.float32) / (32768.0 if arr.dtype == np.int16 else 2147483648.0 if arr.dtype == np.int32 else 1.0))
            sr = sr or int(fr.sample_rate)
    if not parts or not sr:
        return None
    return {"waveform": torch.from_numpy(np.concatenate(parts, axis=1)).unsqueeze(0), "sample_rate": sr}


# ---------------------------------------------------------------------------
# D-607 (CODA giro 14): the ⚙ + ⬇ for PICTURES, SOUNDS and a film's FRAME — the same POST /succy/export, made in RAM (D-511).
#   export_image(pic, opts)        IMAGE / MASK tensor, PIL picture or a file's bytes -> PNG · JPG · WebP, quality, workflow
#   export_frame(src, time, opts)  the frame of the film at `src` on screen at `time` s (the player's playhead), full size
#   export_audio(src, opts)        the sound file at `src` -> WAV · FLAC · MP3 · OGG (Opus) · M4A, bit rate, workflow
#   export_any(body)               the route's choice: `kind` when the face says it, else the file's extension
# Where the workflow can ride (measured on the frontend 1.55.17, src/scripts/metadata + pnginfo.ts): PNG tEXt, WebP EXIF
# ("workflow:" / "prompt:" in Make / Model, as ComfyUI's SaveAnimatedWEBP), FLAC / OGG Vorbis comments, MP3 ID3. Never in a
# JPG or a WAV (nothing reads it back): the face greys the toggle there. As came = the very file, nothing encoded again.
# Each outfit chosen in the dressing room; the body underneath is always the same one.
# ---------------------------------------------------------------------------
IMAGE_FORMATS = ("png", "jpg", "webp")
SOUND_FORMATS = ("wav", "flac", "mp3", "ogg", "m4a")
EXPORT_IMAGE_DEFAULT = {"format": "png", "quality": "high", "workflow": True}
EXPORT_AUDIO_DEFAULT = {"format": "asis", "quality": "high", "workflow": True}
NO_WORKFLOW = ("jpg", "wav")
_JPG_Q = {"high": 95, "medium": 85, "light": 70}
_WEBP_Q = {"high": None, "medium": 90, "light": 75}          # None = lossless
_ABR = {"high": 256000, "medium": 160000, "light": 96000}
_ITYPES = {"png": "image/png", "jpg": "image/jpeg", "webp": "image/webp"}
_ATYPES = {"wav": "audio/wav", "flac": "audio/flac", "mp3": "audio/mpeg", "ogg": "audio/ogg", "m4a": "audio/mp4"}
WEBP_MAX = 16383


def _options(o, default, formats):
    o = o if isinstance(o, dict) else {}
    out = dict(default)
    if o.get("format") in formats:
        out["format"] = o["format"]
    if o.get("quality") in EXPORT_QUALITY:
        out["quality"] = o["quality"]
    if isinstance(o.get("workflow"), bool):
        out["workflow"] = o["workflow"]
    return out


def image_options(o):
    """Whatever the face sent -> format / quality / workflow for a picture (a stranger value = the default)."""
    return _options(o, EXPORT_IMAGE_DEFAULT, IMAGE_FORMATS)


def audio_options(o):
    """Whatever the face sent -> format / quality / workflow for a sound ('asis' = the very file)."""
    return _options(o, EXPORT_AUDIO_DEFAULT, SOUND_FORMATS + ("asis",))


def dressed(o):
    """True when the face sent ⚙ options: the file leaves exactly as made here (the browser does not touch it again)."""
    return isinstance(o, dict) and isinstance(o.get("format"), str)


def graph_texts(graph):
    """{prompt, workflow} JSON strings (the graph now, from the browser) -> {key: one-line ASCII JSON}; broken ones dropped.
    ASCII on purpose: a PNG tEXt is latin-1 and an EXIF value ASCII; json.loads gives the same graph back either way."""
    out = {}
    if isinstance(graph, dict):
        for k in ("prompt", "workflow"):
            v = graph.get(k)
            if isinstance(v, str) and v:
                try:
                    out[k] = json.dumps(json.loads(v))
                except ValueError:
                    pass
    return out


def _as_pil(pic):
    if isinstance(pic, Image.Image):
        return pic
    if isinstance(pic, (bytes, bytearray)):
        im = Image.open(io.BytesIO(pic))
        im.load()
        return im
    return Image.fromarray(_first_u8(pic))


def own_texts(im):
    """The prompt / workflow a picture already carries (a PNG's tEXt, a WebP's EXIF): the Run's own beat the graph now."""
    out = {}
    info = getattr(im, "info", None) or {}
    for k in ("prompt", "workflow"):
        if isinstance(info.get(k), str):
            out[k] = info[k]
    if not out and hasattr(im, "getexif"):
        try:
            for v in im.getexif().values():
                if isinstance(v, str) and ":" in v and v.split(":", 1)[0] in ("prompt", "workflow"):
                    k, t = v.split(":", 1)
                    out[k] = t
        except Exception:
            pass
    return out


def _hex_rgb(bg):
    m = re.fullmatch(r"#?([0-9a-fA-F]{6})", str(bg or ""))
    return tuple(int(m.group(1)[i:i + 2], 16) for i in (0, 2, 4)) if m else (255, 255, 255)


def export_image(pic, opts, stem="image", meta=None, keep=None, bg=None):
    """A picture dressed as she set it in ⚙ -> (bytes, file name, content type).
    meta  {prompt, workflow} texts for "Workflow in the file" (the Run's own when the source has them, else the graph now)
    keep  {key: text} that ALWAYS rides on a PNG whatever the toggle (the Crop's succy_crop: Stitch's way home, D-123);
          a JPG / WebP cannot carry it (the face's hint says so)
    bg    '#rrggbb' a JPG's transparency is laid on (a JPG has no alpha): white when not given."""
    o = image_options(opts)
    fmt, q = o["format"], o["quality"]
    im = _as_pil(pic)
    texts = dict(meta or {}) if o["workflow"] else {}
    alpha = im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info)
    buf = io.BytesIO()
    if fmt == "png":
        from PIL.PngImagePlugin import PngInfo
        info = PngInfo()
        for k, v in list((keep or {}).items()) + list(texts.items()):
            info.add_text(str(k), str(v))
        if im.mode not in ("1", "L", "LA", "RGB", "RGBA", "I", "I;16", "P"):
            im = im.convert("RGBA" if alpha else "RGB")
        im.save(buf, format="PNG", compress_level=4, pnginfo=info)       # lossless whatever the quality: only the size moves
    elif fmt == "jpg":
        if alpha:
            rgba = im.convert("RGBA")
            flat = Image.new("RGB", rgba.size, _hex_rgb(bg))
            flat.paste(rgba, mask=rgba.getchannel("A"))
            im = flat
        elif im.mode not in ("L", "RGB"):
            im = im.convert("RGB")
        im.save(buf, format="JPEG", quality=_JPG_Q[q], optimize=True, subsampling=0 if q == "high" else 2)
    else:
        if max(im.size) > WEBP_MAX:
            raise ValueError(f"WebP stops at {WEBP_MAX} px a side ({im.size[0]} × {im.size[1]}): choose PNG or JPG")
        if im.mode not in ("RGB", "RGBA"):
            im = im.convert("RGBA" if alpha else "RGB")
        kw = {"lossless": True, "exact": True, "quality": 80, "method": 4} if _WEBP_Q[q] is None else {"quality": _WEBP_Q[q], "method": 4}
        if texts:
            exif = Image.Exif()
            if "prompt" in texts:
                exif[0x0110] = "prompt:" + texts["prompt"]             # Model, as ComfyUI's SaveAnimatedWEBP
            if "workflow" in texts:
                exif[0x010F] = "workflow:" + texts["workflow"]         # Make
            kw["exif"] = exif.tobytes()
        im.save(buf, format="WEBP", **kw)
    return buf.getvalue(), f"{stem}.{fmt}", _ITYPES[fmt]


def export_image_file(src, opts, graph=None, bg=None):
    """A picture file in temp / output -> export_image, keeping what it already carries (its Run's workflow, a succy_crop)."""
    with open(src, "rb") as f:
        raw = f.read()
    im = _as_pil(raw)
    own = own_texts(im)
    keep = {"succy_crop": im.info["succy_crop"]} if isinstance(im.info.get("succy_crop"), str) else None
    return export_image(im, opts, os.path.splitext(os.path.basename(src))[0], meta=own or graph, keep=keep, bg=bg)


def _film_texts(c):
    md = dict(getattr(c, "metadata", None) or {})
    return {k: md[k] for k in ("prompt", "workflow") if isinstance(md.get(k), str)}


def export_frame(src, at, opts, graph=None, bg=None):
    """The frame of the film at `src` on screen at `at` seconds (the playhead), decoded from the file itself: full size, never a
    grab of the player. Counted from the start (no seek: a seek lands on a key frame), with the file's own rate, the same rule as
    the timeline's Current (frame_at: the frame that started last, half a millisecond of slack). Past the end = the last one."""
    import av
    try:
        t = max(0.0, float(at or 0.0))
    except (TypeError, ValueError):
        t = 0.0
    with av.open(src) as inp:
        if not inp.streams.video:
            raise ValueError("no picture in this file")
        v = inp.streams.video[0]
        rate = float(v.average_rate or v.guessed_rate or 24)
        want = max(0, int(math.floor((t + 0.0005) * rate + 1e-6)))
        pic, idx = None, -1
        for idx, fr in enumerate(inp.decode(v)):
            pic = fr
            if idx >= want:
                break
        if pic is None:
            raise ValueError("no frames")
        own = _film_texts(inp)
        im = pic.to_image()
    stem = os.path.splitext(os.path.basename(src))[0]
    return export_image(im, opts, f"{stem}_f{idx:04d}", meta=own or graph, bg=bg)


def export_audio(src, opts, graph=None):
    """The sound file at `src` as she asked -> (bytes, file name, content type). As came = the very file."""
    import mimetypes
    o = audio_options(opts)
    fmt, base = o["format"], os.path.basename(src)
    stem = os.path.splitext(base)[0]
    if fmt == "asis":
        with open(src, "rb") as f:
            return f.read(), base, mimetypes.guess_type(base)[0] or "application/octet-stream"
    import av
    with av.open(src) as c:
        own = _film_texts(c)
    a = decode_audio(src)
    if a is None:
        raise ValueError("no sound in this file")
    texts = (own or graph or {}) if (o["workflow"] and fmt not in NO_WORKFLOW) else None
    buf = io.BytesIO()
    write_audio(buf, a, fmt, bit_rate=None if fmt in ("wav", "flac") else _ABR[o["quality"]], meta=texts)
    return buf.getvalue(), f"{stem}.{fmt}", _ATYPES[fmt]


_SOUND_EXT = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aac")
_PICTURE_EXT = (".png", ".jpg", ".jpeg", ".webp")


def export_any(body):
    """The one route's choice -> (bytes, name, type). `kind` from the face wins (frame / image / audio / video); without one the
    file's extension decides (a sound, a picture, else a film as before D-607). A kind it does not know = said, never a guess."""
    body = body if isinstance(body, dict) else {}
    src = export_source(body.get("file"))
    kind, ext = body.get("kind"), os.path.splitext(src)[1].lower()
    graph, bg = graph_texts(body.get("graph")), body.get("bg")
    if kind is None:
        kind = "audio" if ext in _SOUND_EXT else "image" if ext in _PICTURE_EXT else "video"
    if kind == "frame":
        return export_frame(src, body.get("time"), body, graph, bg)
    if kind == "image":
        return export_image_file(src, body, graph, bg)
    if kind == "audio":
        return export_audio(src, body, graph)
    if kind == "video":
        return export_video(src, body)
    raise ValueError(f"unknown kind {kind!r}")

# --- the LIVE routes (D-156): registered once per server, whoever loads this module first -------------------------------
def _install_routes():
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return
    srv = getattr(PromptServer, "instance", None)
    if srv is None or getattr(srv, "_succy_live_routes", False):
        return
    srv._succy_live_routes = True
    from _succy_common import LIVE_STATS, LiveStale, LiveWait, live_drop, live_eval, live_job, live_question, live_stale, live_types, memo_stats, refused, same_origin

    @srv.routes.get("/succy/memo/stats")
    async def _memo_stats(request):
        # D-210: {memo name: {hits, misses, skips, kept, nodes: {id: {hits, misses, skips, last}}}} — counters only, no pictures
        return web.json_response({"memos": memo_stats()})

    @srv.routes.get("/succy/live/stats")
    async def _live_stats(request):
        # D-336: the ONE live queue: jobs done, ms busy, the slowest job, the longest wait, how many wait now (SUCCY_LIVE reads it)
        return web.json_response({**LIVE_STATS, "nodes": {k: dict(v) for k, v in LIVE_STATS["nodes"].items()}})

    @srv.routes.post("/succy/live/drop")
    async def _live_drop(request):
        # D-339: {slot, seq}: that view has a newer question, its older ones still in the queue step aside (no torch here)
        if not same_origin(request):
            return refused()
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "bad JSON"}, status=400)
        return web.json_response({"ok": live_drop((body or {}).get("slot"), (body or {}).get("seq"))})

    @srv.routes.post("/succy/preview/live")
    async def _preview_live(request):
        # D-478: {node_id, on, mode}: Hide / Show / Sharp / Fast pressed on a face while its sampler runs (no torch here)
        if not same_origin(request):
            return refused()
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "bad JSON"}, status=400)
        nid = (body or {}).get("node_id")
        if not isinstance(nid, (str, int)) or not re.fullmatch(r"[\w:.-]{1,64}", str(nid)):
            return web.json_response({"error": "bad node_id"}, status=400)
        on = body.get("on")
        return web.json_response({"ok": True, **preview_live(nid, on if isinstance(on, bool) else None, body.get("mode"))})

    @srv.routes.post("/succy/export")
    async def _export(request):
        # D-580: {file: {filename, subfolder, type}, format, quality, audio, workflow} -> the film as she asked, straight to her
        # browser (attachment). Nothing written: made in RAM. Only files inside ComfyUI's temp / output.
        # D-607: + kind (frame / image / audio / video; else the extension), time (a frame's), graph (the workflow now), bg (JPG).
        # X-Succy-Dressed: the browser hands the file over untouched (no PNG re-dress).
        if not same_origin(request):
            return refused()
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "bad JSON"}, status=400)
        try:
            import asyncio
            data, name, ctype = await asyncio.to_thread(export_any, body)
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400)
        except Exception as e:                      # no PyAV, a codec missing: said, never a broken page
            return web.json_response({"error": f"export failed ({type(e).__name__}: {str(e)[:160]})"}, status=500)
        return web.Response(body=data, content_type=ctype, headers={"Content-Disposition": f'attachment; filename="{name}"', "X-Succy-Dressed": "1"})

    @srv.routes.get("/succy/live/types")
    async def _live_types(request):
        # who can answer live: {type: [outputs]} — the browser asks once, then only follows wires to these
        return web.json_response({"types": live_types(node_mapping())})

    def _view(spec, output, longest):
        with torch.inference_mode():
            outs = live_eval(spec, node_mapping(), show=longest)
            t = outs.get(output)
            if t is None and output in (outs.get("_empty") or ()):
                return {"ready": True, "empty": True}           # chosen to give nothing (D-172): a wire that is as good as absent
            if t is None:
                return {"ready": False, "need": "run", "why": f"{spec.get('type', 'the node')} has no live '{output}': Run once"}
            if not isinstance(t, torch.Tensor):
                return {"ready": False, "need": "run", "why": f"{spec.get('type', 'the node')}'s '{output}' is not a picture or a mask"}
            pic = live_picture(t, longest)
            real = (outs.get("_real") or {}).get(output)       # D-314: worked on a smaller copy -> the sizes the Run will have
            if real:
                pic["width"], pic["height"] = int(real[0]), int(real[1])
        info = outs.get("_info")
        return {"ready": True, **pic, **({"info": info} if isinstance(info, dict) else {})}

    @srv.routes.post("/succy/live/view")
    async def _live_view(request):
        if not same_origin(request):
            return refused()
        # ?output=<name>&max=<px> · body = the chain {node_id, type, widgets, linked, from}. Not ready = 200 {ready: false, need, why}
        output = str(request.query.get("output", ""))
        try:
            longest = max(64, min(4096, int(request.query.get("max", LIVE_MAX))))
        except ValueError:
            longest = LIVE_MAX
        try:
            spec = await request.json()
        except Exception:
            return web.json_response({"error": "bad JSON"}, status=400)
        slot, seq = str(request.query.get("slot", "")), request.query.get("seq")

        def _turn():
            with live_question(slot, seq):                     # D-340: dropped mid-chain = stops before the next node
                if live_stale(slot, seq):                      # D-339: she moved on while it waited in the queue
                    raise LiveStale()
                return _view(spec, output, longest)
        try:
            return web.json_response(await asyncio.to_thread(live_job, _turn))
        except LiveStale:
            return web.json_response({"ready": False, "need": "stale", "why": "a newer question took its place"})
        except LiveWait as w:
            return web.json_response({"ready": False, "need": w.need, "why": w.why})
        except Exception as exc:
            return web.json_response({"ready": False, "need": "error", "why": str(exc).replace(_TAG, "").strip()})

    def _full(body, name):
        # D-325: the live picture on input `name` at FULL size, as a PNG (alpha / mask kept): the ⧉ / ⬇ of a box showing it live.
        # No workflow here: the browser writes the graph as it is now into the file before saving it.
        spec = ((body or {}).get("from") or {}).get(name)
        if not isinstance(spec, dict):
            raise LiveWait("run", f"nothing live on '{name}'")
        with torch.inference_mode():
            t = live_eval(spec, node_mapping()).get(str(spec.get("output", "")))
            if not isinstance(t, torch.Tensor):
                raise LiveWait("run", f"{spec.get('type', 'the node')} has no live picture: Run once")
            return png_bytes(t)

    @srv.routes.post("/succy/live/full")
    async def _live_full(request):
        if not same_origin(request):
            return refused()
        name = str(request.query.get("input", "source"))
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "bad JSON"}, status=400)
        try:
            data = await asyncio.to_thread(live_job, _full, body, name)
        except LiveWait as w:
            return web.json_response({"error": w.why}, status=409)
        except Exception as exc:
            return web.json_response({"error": str(exc).replace(_TAG, "").strip()}, status=500)
        if dressed(body):       # D-609: the ⚙ beside ⬇ (format, quality, workflow): made here, the browser leaves it as it is
            try:
                data, name, ctype = await asyncio.to_thread(export_image, data, body, "succy_live", graph_texts(body.get("graph")), None, body.get("bg"))
            except Exception as exc:
                return web.json_response({"error": str(exc)}, status=400)
            return web.Response(body=data, content_type=ctype, headers={"Content-Disposition": f'attachment; filename="{name}"', "X-Succy-Dressed": "1"})
        return web.Response(body=data, content_type="image/png", headers={"Content-Disposition": 'attachment; filename="succy_live.png"'})


def png_meta(prompt=None, extra_pnginfo=None):
    """ComfyUI's own PNG metadata (like SaveImage / PreviewImage): `prompt` + every extra_pnginfo key (`workflow`), so the file
    dropped on ComfyUI opens the graph that made it. None with --disable-metadata or nothing to write."""
    try:
        from comfy.cli_args import args
        if getattr(args, "disable_metadata", False):
            return None
    except Exception:
        pass
    extra = extra_pnginfo if isinstance(extra_pnginfo, dict) else {}
    if prompt is None and not extra:
        return None
    from PIL.PngImagePlugin import PngInfo
    meta = PngInfo()
    if prompt is not None:
        meta.add_text("prompt", json.dumps(prompt))
    for k, v in extra.items():
        meta.add_text(str(k), json.dumps(v))
    return meta



# ---------------------------------------------------------------------------
# The sampler's preview on a node's face (D-478, SPEC_BRIDGE_PREVIEW)
# ---------------------------------------------------------------------------
# A clone of the MODEL carries an OUTER_SAMPLE wrapper: the sampler's callback is wrapped, every step still goes through the
# original (progress bar, x0 for SamplerCustom's denoised output) but with a thread flag that makes ComfyUI's progress hook drop
# ITS preview picture: only that sampler, only while its step runs (KJ swaps every LatentPreviewer's method for the whole Run).
# Then, when it is time (adaptive pace), x0 -> a few small JPEG frames -> one event to the node's face. Any error turns the
# preview off for that Run and says it: the sampler never notices.

PREVIEW_FRAMES = 16          # at most this many frames of a video latent (evenly picked)
PREVIEW_SIDE = 320           # longest side of a preview frame
PREVIEW_GAP = 0.4            # seconds between two previews at least (and 4 x the decode time)
_QUIET = __import__("threading").local()
_HOOK = {"on": False}
_LIVE = {}                   # shown node id -> {"on", "mode", "t"}: her Hide / Sharp / Fast pressed DURING a Run (D-478, second round)


def preview_live(node_id, on=None, mode=None, now=None):
    """Her gesture on the face, now: the running sampler follows it from its next step. Only what came AFTER the Run started
    counts (an undo later moves the widget without telling us: the widget wins on the next Run)."""
    lv = {"t": time.time() if now is None else now}
    if on is not None:
        lv["on"] = bool(on)
    if mode in ("Sharp", "Fast"):
        lv["mode"] = mode
    _LIVE[str(node_id)] = {**_LIVE.get(str(node_id), {}), **lv}
    while len(_LIVE) > 256:
        _LIVE.pop(next(iter(_LIVE)))
    return _LIVE[str(node_id)]


def _hook_wrap():
    """ComfyUI's progress hook, wrapped ONCE: with the thread flag up the preview picture is dropped, the progress goes on.
    Installed before the sampler makes its progress bar (the bar keeps the hook it found)."""
    if _HOOK["on"]:
        return
    try:
        import comfy.utils as cu
    except Exception:
        return
    prev = getattr(cu, "PROGRESS_BAR_HOOK", None)
    if prev is None or getattr(prev, "_succy_quiet", False):
        return

    def hook(value, total, preview=None, *a, **kw):
        if getattr(_QUIET, "on", False):
            preview = None
        return prev(value, total, preview, *a, **kw)

    hook._succy_quiet = True
    try:
        cu.set_progress_bar_global_hook(hook)
        _HOOK["on"] = True
    except Exception:
        pass


def _np(x):
    """A tensor (or an array) -> float32 numpy on the CPU."""
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def video_part(x, shapes=None):
    """The picture part of a sampler's x0: H3's nested (video, audio) or a packed latent with its shapes -> the first part."""
    if getattr(x, "is_nested", False):
        return x.unbind()[0]
    if isinstance(x, (list, tuple)):
        return x[0]
    if shapes is not None and len(shapes) > 1:
        try:
            import comfy.utils as cu
            return cu.unpack_latents(x, shapes)[0]
        except Exception:
            n = int(np.prod(shapes[0][1:]))
            return x.reshape(x.shape[0], -1)[:, :n].reshape(tuple(shapes[0]))
    return x


def latent_frames(x, latent_format=None, max_frames=PREVIEW_FRAMES):
    """x0 [B,C,H,W] or [B,C,T,H,W] -> (list of uint8 HxWx3 frames, how). Latent colours from the format's latent_rgb_factors;
    a format without them = its first 3 channels, each stretched to its own range (shapes right, colours guessed)."""
    a = _np(x)
    if a.ndim == 4:
        a = a[:1, :, None]                       # one picture = a film of one frame
    if a.ndim != 5:
        raise ValueError(f"latent of {a.ndim} dimensions")
    a = a[0]                                     # C, T, H, W
    t = a.shape[1]
    idx = sorted(set(int(round(i)) for i in np.linspace(0, t - 1, min(t, max(1, int(max_frames))))))
    a = np.moveaxis(a[:, idx], 0, -1)            # T, H, W, C
    fac = getattr(latent_format, "latent_rgb_factors", None)
    if fac is not None and np.asarray(fac).shape == (a.shape[-1], 3):
        bias = getattr(latent_format, "latent_rgb_factors_bias", None)
        rgb = a @ np.asarray(fac, dtype=np.float32) + (np.asarray(bias, dtype=np.float32) if bias is not None else 0.0)
        rgb, how = (rgb + 1.0) * 127.5, "latent colours"
    else:
        rgb = a[..., :3] if a.shape[-1] >= 3 else np.repeat(a[..., :1], 3, axis=-1)
        lo, hi = rgb.min(axis=(0, 1, 2)), rgb.max(axis=(0, 1, 2))
        rgb, how = (rgb - lo) / np.maximum(hi - lo, 1e-6) * 255.0, "latent channels (no colours for this model)"
    return [f for f in np.clip(rgb, 0, 255).astype(np.uint8)], how


def jpeg_data(frame, side=PREVIEW_SIDE, quality=70):
    """uint8 HxWx3 (or a PIL image) -> 'data:image/jpeg;base64,...', longest side <= side (small latents grow to it, smooth)."""
    im = frame if isinstance(frame, Image.Image) else Image.fromarray(np.asarray(frame, dtype=np.uint8))
    im = im.convert("RGB")
    w, h = im.size
    k = side / float(max(w, h))
    if abs(k - 1.0) > 0.01:
        im = im.resize((max(1, int(round(w * k))), max(1, int(round(h * k)))), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=int(quality))
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# --- Sharp for a video latent: a tiny VAE video (taehv family) from models/vae_approx, our own decoder (D-479) ---------------
# The architecture is madebyollin's taehv (MIT); not one line of KJNodes (GPL). The file says its own shape: each top index of the
# state dict is a conv, a memory block or a TGrow, an index without weights is Clamp (0), Upsample (right before a TGrow) or ReLU.

TAEHV_SIDE = 40              # a latent longer than this is shrunk (area) before decoding: ~640 px out, the face shows 320
TAEHV_CHUNK = 4              # latent frames decoded together; each memory block hands its last frame to the next chunk
_TAEHV_HINTS = (("h3", "taeh3"), ("minimax", "taeh3"), ("wan22", "taew2_2"), ("wan21", "taew2_1"), ("hunyuanvideo", "taehv"),
                ("mochi", "taem1"), ("ltx", "taeltx"))
_PICTURE_TAE = ("taesd", "taef1", "taef2")   # the image previewers ComfyUI already knows: not a video's, by channels alone
_TAEHV = {}                  # (path, mtime, device, dtype) -> (plan, weights): loaded once, kept warm
_NOTED = set()               # reasons already said once (a Run of 30 steps says "no tiny VAE" one time)


def _shape(w):
    return tuple(int(v) for v in (w.shape if hasattr(w, "shape") else w))


def taehv_plan(shapes):
    """{key: shape} of a taehv-style decoder -> (plan, info). plan = [(kind, index), ...]; info = channels in, pixel-shuffle p,
    frames to trim, time growth. Keys may carry 'decoder.' (a full taehv file): the encoder's are ignored. Anything the rules do
    not read = ValueError that says what (Sharp then gives way to Fast)."""
    shapes = {k: _shape(v) for k, v in shapes.items()}
    if any(k.startswith("decoder.") for k in shapes):
        shapes = {k[len("decoder."):]: v for k, v in shapes.items() if k.startswith("decoder.")}
    top = {}
    for k, v in shapes.items():
        head, _, rest = k.partition(".")
        if not head.isdigit():
            raise ValueError(f"not a taehv decoder: key '{k}'")
        top.setdefault(int(head), {})[rest] = v
    if not top:
        raise ValueError("not a taehv decoder: no weights")
    kinds = {}
    for i, d in top.items():
        if "conv.0.weight" in d:
            for j in ("conv.2.weight", "conv.4.weight"):
                if j not in d:
                    raise ValueError(f"block {i}: block without {j}")
            n_in = d["skip.weight"][1] if "skip.weight" in d else d["conv.0.weight"][0]
            if d["conv.0.weight"][1] == 2 * n_in:
                kinds[i] = "mem"                         # taehv: x with the frame before it
            elif d["conv.0.weight"][1] == n_in:
                kinds[i] = "block"                       # TAESD style: one frame alone (her taeh3, D-479 second round)
            else:
                raise ValueError(f"block {i}: conv.0 {d['conv.0.weight']} fits neither x nor x + its past ({n_in})")
        elif "conv.weight" in d:
            o, c = d["conv.weight"][:2]
            if d["conv.weight"][2:] != (1, 1) or o % c:
                raise ValueError(f"block {i}: {d['conv.weight']} is no TGrow (an encoder's TPool?)")
            kinds[i] = "grow"
        elif "weight" in d and len(d["weight"]) == 4:
            kinds[i] = "conv"
        else:
            raise ValueError(f"block {i}: unknown weights {sorted(d)}")
    plan, last = [], max(top)
    for i in range(last + 1):
        if i in kinds:
            plan.append((kinds[i], i))
        elif i == 0:
            plan.append(("clamp", 0))
        elif kinds.get(i + 1) == "grow" or (kinds.get(i + 1) == "conv" and f"{i + 1}.bias" not in shapes):
            plan.append(("up", i))                       # Upsample: before a TGrow (taehv) or a conv without bias (both)
        else:
            plan.append(("relu", i))
    if plan[-1][0] != "conv":
        raise ValueError("a taehv decoder ends with a conv")
    first = next(i for k, i in plan if k in ("conv", "mem", "block"))
    c_in = top[first]["weight"][1] if kinds[first] == "conv" else top[first]["conv.0.weight"][1] // (2 if kinds[first] == "mem" else 1)
    out = top[last]["weight"][0]
    p = int(round(math.sqrt(out / 3)))
    if 3 * p * p != out:
        raise ValueError(f"last conv gives {out} channels, not 3 x p x p")
    grow = 1
    for k, i in plan:
        if k == "grow":
            o, c = top[i]["conv.weight"][:2]
            grow *= o // c
    return plan, {"channels": int(c_in), "p": p, "grow": grow, "trim": grow - 1, "memory": any(k == "mem" for k, _ in plan)}


class TorchOps:
    """What taehv_decode needs from torch (tests hand a numpy twin). Arrays are [T, C, H, W]: one film, time as the batch."""

    def __init__(self):
        import torch.nn.functional as tf
        self.F = tf

    def conv(self, x, w, b=None):
        return self.F.conv2d(x, w, b, padding=w.shape[-1] // 2)

    def relu(self, x):
        return self.F.relu(x)

    def tanh(self, x):
        return torch.tanh(x)

    def up(self, x):
        return self.F.interpolate(x, scale_factor=2, mode="nearest")

    def cat(self, xs, dim):
        return torch.cat(xs, dim)

    def zeros(self, x):
        return torch.zeros_like(x)

    def shuffle(self, x, p):
        return self.F.pixel_shuffle(x, p)

    def reshape(self, x, shape):
        return x.reshape(shape)


def taehv_decode(plan, info, w, x, pick, ops, chunk=TAEHV_CHUNK):
    """latent [T, C, H, W] -> {output frame index: [3, H', W'] in [0,1]} for the indices in `pick` only. Time goes in chunks:
    every memory block keeps the last frame it saw and hands it to the next chunk (same answer as the whole film at once)."""
    mem, got, made = {}, {}, 0
    t = int(x.shape[0])
    for a in range(0, t, max(1, int(chunk))):
        h = x[a:a + chunk]
        for kind, i in plan:
            if kind == "clamp":
                h = ops.tanh(h / 3.0) * 3.0
            elif kind == "relu":
                h = ops.relu(h)
            elif kind == "up":
                h = ops.up(h)
            elif kind == "conv":
                h = ops.conv(h, w[f"{i}.weight"], w.get(f"{i}.bias"))
            elif kind == "grow":
                wt = w[f"{i}.conv.weight"]
                n, c = int(h.shape[0]), int(h.shape[1])
                k = int(wt.shape[0]) // c
                h = ops.conv(h, wt)                           # [n, k*c, H, W] -> k frames for each frame, in order
                h = ops.reshape(h, (n * k, c) + tuple(int(v) for v in h.shape[2:]))
            else:                                             # a block; with memory = x with the frame before it
                inp = h
                if kind == "mem":
                    prev = mem.get(i)
                    head = prev if prev is not None else ops.zeros(h[:1])
                    inp = ops.cat([h, ops.cat([head, h[:-1]], 0)], 1)
                    mem[i] = h[-1:]
                y = ops.conv(inp, w[f"{i}.conv.0.weight"], w.get(f"{i}.conv.0.bias"))
                y = ops.conv(ops.relu(y), w[f"{i}.conv.2.weight"], w.get(f"{i}.conv.2.bias"))
                y = ops.conv(ops.relu(y), w[f"{i}.conv.4.weight"], w.get(f"{i}.conv.4.bias"))
                skip = w.get(f"{i}.skip.weight")
                h = ops.relu(y + (ops.conv(h, skip) if skip is not None else h))
        if info["p"] > 1:
            h = ops.shuffle(h, info["p"])
        for j in range(int(h.shape[0])):
            o = made + j - info["trim"]
            if o in pick:
                got[o] = h[j]
        made += int(h.shape[0])
    return got


def taehv_count(t, info):
    """How many frames a taehv decoder gives for t latent frames (after its trim)."""
    return max(0, int(t) * info["grow"] - info["trim"])


def _vae_approx():
    """{file name: full path} of models/vae_approx (empty without ComfyUI)."""
    try:
        import folder_paths
        return {n: folder_paths.get_full_path("vae_approx", n) for n in folder_paths.get_filename_list("vae_approx")}
    except Exception:
        return {}


_SHAPES = {}                 # (path, mtime) -> {key: shape}: a step of the sampler does not reread the folder's files


def _read_shapes(path):
    key = (path, os.path.getmtime(path) if os.path.exists(path) else 0)
    if key not in _SHAPES:
        _SHAPES[key] = _file_shapes(path)
    return _SHAPES[key]


def _file_shapes(path):
    try:
        from safetensors import safe_open
        with safe_open(path, "pt") as f:
            return {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
    except Exception:
        import comfy.utils
        return {k: tuple(v.shape) for k, v in comfy.utils.load_torch_file(path).items()}


def tiny_vae_file(latent_format, channels, files=None, shapes_of=_read_shapes):
    """The tiny VAE video for this latent: the file the format's name suggests, else the ONLY video decoder in vae_approx with
    the same channels. -> (path, plan, info) or (None, reason)."""
    files = _vae_approx() if files is None else files
    name = type(latent_format).__name__.lower() if latent_format is not None else ""
    want = [stem for hint, stem in _TAEHV_HINTS if hint in name]
    fits, why = [], []
    for fn, path in sorted(files.items()):
        if not path or not fn.lower().endswith((".safetensors", ".pth", ".pt", ".ckpt", ".sft")):
            continue
        stem = os.path.splitext(fn)[0].lower()
        if not stem.startswith("tae") and stem not in want:
            continue
        try:
            plan, info = taehv_plan(shapes_of(path))
        except Exception as exc:
            if stem in want:
                why.append(f"{fn}: {exc}")
            continue
        if not info["memory"] and stem not in want and stem.startswith(_PICTURE_TAE):
            continue                                     # ComfyUI's picture decoders (taesd, taef1) never guess for a video
        if info["channels"] != int(channels):
            if stem in want:
                why.append(f"{fn}: {info['channels']} channels, the latent has {channels}")
            continue
        fits.append((stem in want, path, plan, info))
    named = [f for f in fits if f[0]]
    pick = named[:1] or (fits if len(fits) == 1 else [])
    if pick:
        return pick[0][1:]
    reason = "; ".join(why) or f"no tiny VAE video in vae_approx for {type(latent_format).__name__} ({channels} channels)"
    if len(fits) > 1:
        reason = f"{len(fits)} tiny VAE videos fit {channels} channels, none named for {type(latent_format).__name__}"
    return None, reason


def tiny_vae(path, device=None, dtype=None):
    """The file's weights on the latent's device, loaded once (file + date + device + dtype)."""
    key = (path, os.path.getmtime(path) if os.path.exists(path) else 0, str(device), str(dtype))
    if key not in _TAEHV:
        import comfy.utils
        sd = comfy.utils.load_torch_file(path)
        if any(k.startswith("decoder.") for k in sd):
            sd = {k[len("decoder."):]: v for k, v in sd.items() if k.startswith("decoder.")}
        _TAEHV.clear()                                          # one tiny VAE warm at a time: they are 10 MB, a film is not
        _TAEHV[key] = {k: v.to(device=device, dtype=dtype) for k, v in sd.items()}
    return _TAEHV[key]


def _tiny_frames(x, latent_format, max_frames):
    """A video latent [B,C,T,H,W] (or [B,C,H,W]) -> uint8 frames through the tiny VAE video. None + a reason when there is none."""
    c = int(x.shape[1])
    found = tiny_vae_file(latent_format, c)
    if found[0] is None:
        return None, found[1]
    path, plan, info = found
    dev = getattr(x, "device", None)
    dt = torch.float16 if getattr(dev, "type", "") == "cuda" else torch.float32
    w = tiny_vae(path, dev, dt)
    v = x[:1] if x.ndim == 5 else x[:1, :, None]
    v = v[0].transpose(0, 1).to(dt)                             # [T, C, H, W]
    hh, ww = int(v.shape[-2]), int(v.shape[-1])
    k = TAEHV_SIDE / float(max(hh, ww))
    if k < 1:
        v = F.interpolate(v, size=(max(1, round(hh * k)), max(1, round(ww * k))), mode="area")
    n = taehv_count(v.shape[0], info)
    if n <= 0:
        return None, "the film is shorter than the tiny VAE's trim"
    pick = sorted(set(int(round(i)) for i in np.linspace(0, n - 1, min(n, max(1, int(max_frames))))))
    with torch.no_grad():
        got = taehv_decode(plan, info, w, v, set(pick), TorchOps())
    return [(got[i].clamp(0, 1).permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8) for i in pick], "Sharp"


def _sharp_frames(x, latent_format, max_frames):
    """Sharp: a video latent tries our tiny VAE video first (D-479), then ComfyUI's own previewer (TAESD when she has it), frame by
    frame. None = neither has anything for this model / method; the reason, when ours had something to say, is noted once."""
    _sharp_frames.why = ""
    if getattr(x, "ndim", 0) == 5:
        got, why = _tiny_frames(x, latent_format, max_frames)
        if got:
            return got
        if why not in _NOTED:
            _NOTED.add(why)
            say(f"[Succy Scene] Sharp: {why}")
        _sharp_frames.why = why
    import latent_preview
    pv = latent_preview.get_previewer(getattr(x, "device", None), latent_format)
    if pv is None or type(pv).__name__ == "Latent2RGBPreviewer":
        return None
    if getattr(x, "ndim", 0) == 5:
        t = int(x.shape[2])
        idx = sorted(set(int(round(i)) for i in np.linspace(0, t - 1, min(t, max(1, int(max_frames))))))
        return [pv.decode_latent_to_preview(x[:1, :, i]) for i in idx]
    return [pv.decode_latent_to_preview(x[:1])]


def _send(event, payload):
    try:
        from server import PromptServer
        PromptServer.instance.send_sync(event, payload)
    except Exception:
        pass


class FacePreview:
    """One sampler run's preview: the wrapped callback, its pace, its words. send(event, payload) is the way out (tests swap it)."""

    def __init__(self, node_id, event, label="", fps=0.0, mode="Sharp", send=None, clock=time.time, since=None):
        self.node_id, self.event, self.label, self.fps, self.mode = str(node_id), event, label, float(fps or 0), mode
        self.send, self.clock = send or _send, clock
        self.since = clock() if since is None else since       # her live gestures count from here (the Run's start)
        self.seq, self.off, self.next_at, self.t0, self.how = 0, None, 0.0, None, ""
        self.on = True

    def follow(self):
        """Her Hide / Show / Sharp / Fast pressed while this Run goes: from the next step. A new mode = its own words again."""
        lv = _LIVE.get(self.node_id)
        if not lv or lv.get("t", 0) < self.since:
            return
        self.on = lv.get("on", self.on)
        if lv.get("mode") and lv["mode"] != self.mode:
            self.mode, self.how, self.next_at = lv["mode"], "", 0.0

    def _say(self, **kw):
        self.seq += 1
        self.send(self.event, {"node_id": self.node_id, "seq": self.seq, **kw})

    def text(self, step, total):
        now = self.clock()
        if self.t0 is None or step <= 0:
            self.t0, per = now, 0.0
        else:
            per = (now - self.t0) / step
        out = [x for x in (self.label, f"step {step + 1}/{total}", self.kind()) if x]
        if per > 0:
            out.append(f"{per:.1f} s/step")
            out.append(f"~{max(0, total - step - 1) * per:.0f} s left")
        return " · ".join(out)

    def kind(self):
        """What she reads beside the step: Sharp / Fast, or Fast (no Sharp here) when Sharp gave way."""
        if self.mode == "Sharp" and self.how and self.how != "Sharp":
            return "Fast (no Sharp here)"
        return self.mode

    def frames(self, x0, latent_format, shapes):
        v = video_part(x0, shapes)
        if self.mode == "Sharp":
            try:
                got = _sharp_frames(v, latent_format, PREVIEW_FRAMES)
            except Exception as exc:
                got, self.how = None, f"Sharp failed ({type(exc).__name__}): Fast"
                say(f"[Succy Scene] Sharp failed: {type(exc).__name__}: {str(exc)[:200]}")
            if got:
                self.how = "Sharp"
                return got
            if not self.how:
                why = getattr(_sharp_frames, "why", "")
                self.how = f"Sharp not available here ({why or 'preview method / model'}): Fast"
        fr, how = latent_frames(v, latent_format)
        self.how = self.how or how
        return fr

    def step(self, step, total, x0, latent_format=None, shapes=None):
        """One sampler step seen: the words always, the frames when it is time (and on the last step)."""
        self.follow()
        if self.off or not self.on:
            return
        text = self.text(step, total)
        now = self.clock()
        last = step + 1 >= total
        if not last and now < self.next_at:
            self._say(step=step + 1, total=total, text=text)
            return
        try:
            t = time.time()
            data = [jpeg_data(f) for f in self.frames(x0, latent_format, shapes)]
            spent = time.time() - t
        except Exception as exc:
            self.off = f"preview off for this Run: {type(exc).__name__}: {exc}"
            say(f"[Succy Scene] {self.off}")
            self._say(step=step + 1, total=total, text=text, error=self.off)
            return
        self.next_at = now + max(PREVIEW_GAP, 4 * spent)
        text = self.text(step, total) if self.kind() not in text else text      # the first decode may have just learnt "no Sharp"
        self._say(step=step + 1, total=total, text=text, frames=data, fps=self.fps if len(data) > 1 else 0, how=self.how)

    def wrap(self, callback, latent_format, shapes):
        def cb(step, x0, x, total_steps):
            try:
                self.follow()
            except Exception:
                pass
            if callback is not None:
                _QUIET.on = self.on                  # hidden while it runs = the sampler's own preview is back
                try:
                    callback(step, x0, x, total_steps)
                finally:
                    _QUIET.on = False
            try:
                self.step(int(step), int(total_steps), x0, latent_format, shapes)
            except Exception:
                pass                             # never the sampler's problem
        return cb


_CB_AT = 5                                        # outer_sample(noise, latent_image, sampler, sigmas, denoise_mask, callback, ...)


def face_preview(model, node_id, event, label="", fps=0.0, mode="Sharp", send=None, since=None):
    """MODEL -> (a clone whose sampler sends its steps to node_id's face, note). No wrappers in this ComfyUI = the model as it
    came + a note that says so."""
    try:
        import comfy.patcher_extension as pe
        key = pe.WrappersMP.OUTER_SAMPLE
    except Exception:
        return model, "this ComfyUI has no sampler wrappers: no preview"
    _hook_wrap()

    def outer(executor, *args, **kwargs):
        try:
            mp = getattr(getattr(executor, "class_obj", None), "model_patcher", None)
            fmt = mp.get_model_object("latent_format") if mp is not None else None
        except Exception:
            fmt = None
        shapes = kwargs.get("latent_shapes")
        fp = FacePreview(node_id, event, label, fps, mode, send, since=since)
        if "callback" in kwargs:
            kwargs["callback"] = fp.wrap(kwargs["callback"], fmt, shapes)
        elif len(args) > _CB_AT:
            args = args[:_CB_AT] + (fp.wrap(args[_CB_AT], fmt, shapes),) + args[_CB_AT + 1:]
        return executor(*args, **kwargs)

    m = model.clone()
    m.add_wrapper_with_key(key, "succy_preview", outer)
    return m, ""


# ---------------------------------------------------------------------------
# Rows held at the sampler's start (D-627): the latent it REALLY samples
# ---------------------------------------------------------------------------
# A node before an upscale can't write rows at the size after it. A clone of the MODEL carries an OUTER_SAMPLE wrapper: at the
# sampler's start it hands `hold` the streams it got (unpacked, any upscale between already done) and their noise masks, and
# packs back what `hold` returns, the core's own way (pack_latents / prepare_mask, like KSampler with a noise_mask). A mask
# already there is kept (multiplied). The wrapper rides the model wire: a node after takes it off (hold=None).

HOLD_KEY = "succy_pass_hold"
_LAT_AT, _MASK_AT, _SHAPES_AT = 1, 4, 8             # outer_sample(noise, latent_image, sampler, sigmas, denoise_mask, cb, pbar, seed, shapes)


def sampler_hold(model, hold=None, say=print):
    """MODEL -> (clone, note). hold(streams, masks or None) -> (streams, masks) or None (= leave it). hold=None: only takes off a
    hold the model brought along. Any error = the sampler goes on as it came, and `say` tells why: never a silent half-hold."""
    try:
        import comfy.patcher_extension as pe
        key = pe.WrappersMP.OUTER_SAMPLE
    except Exception:
        return model, "this ComfyUI has no sampler wrappers: nothing held"
    m = model.clone()
    m.remove_wrappers_with_key(key, HOLD_KEY)
    if hold is None:
        return m, ""

    def outer(executor, *args, **kwargs):
        args = list(args)

        def get(i, name):
            return kwargs.get(name) if name in kwargs else (args[i] if len(args) > i else None)

        def put(i, name, v):
            if name in kwargs or len(args) <= i:
                kwargs[name] = v
            else:
                args[i] = v
        try:
            import comfy.utils as cu
            import comfy.sampler_helpers as sh
            lat, mask = get(_LAT_AT, "latent_image"), get(_MASK_AT, "denoise_mask")
            shapes = get(_SHAPES_AT, "latent_shapes") or [lat.shape]
            mp = getattr(getattr(executor, "class_obj", None), "model_patcher", None)
            dev = getattr(mp, "load_device", None) or lat.device
            got = hold(cu.unpack_latents(lat, shapes), cu.unpack_latents(mask, shapes) if mask is not None else None)
            if got is not None:
                streams, masks = got
                old = cu.unpack_latents(mask, shapes) if mask is not None else [None] * len(shapes)
                ready = []
                for mk, shp, o in zip(masks, shapes, old):
                    p = sh.prepare_mask(mk.to(dtype=lat.dtype), shp, dev)
                    ready.append(p * o.to(p.device) if o is not None else p)
                streams = [s.to(device=lat.device, dtype=lat.dtype) for s in streams]
                one = len(shapes) == 1                  # one stream: the sampler gets it as it is, not flat (ComfyUI's sample())
                put(_LAT_AT, "latent_image", streams[0] if one else cu.pack_latents(streams)[0])
                put(_MASK_AT, "denoise_mask", (ready[0] if one else cu.pack_latents(ready)[0]).float())
        except Exception as e:                      # never a sampler stopped by us: it samples as it came, said
            say(f"rows NOT held at the sampler's start ({type(e).__name__}: {e}): this scene is sampled as it came")
        return executor(*args, **kwargs)

    m.add_wrapper_with_key(key, HOLD_KEY, outer)
    return m, ""


_install_routes()


# ---------------------------------------------------------------------------
# D-580 (her 19/11): a film played backwards and / or there and back (ping pong), its sound with it
# ---------------------------------------------------------------------------
BACK_AUDIO = ("repeat", "mute")          # ping pong, sound NOT reversed: the way back plays it again, or keeps quiet


def film_turn(images, audio, fps, ping_pong=False, reverse=False, audio_reverse=True, back_audio="repeat", back_speed=1):
    """IMAGE [F, H, W, C] + AUDIO {waveform [B, C, S], sample_rate} -> the same film turned around.
    reverse: the frames backwards; the sound too when audio_reverse ("ciao" -> "oaic"), else it stays as it was.
    ping_pong (after reverse): there and back, the turn frame not shown twice (2F - 1 frames); the way back's sound = the sound
    reversed (audio_reverse), or `back_audio`: "repeat" (forward again) / "mute". The samples follow the frames: in sync.
    D-601 back_speed 2 / 3: the way back keeps one frame in 2 / 3 (still ending on frame 0) and its sound is squeezed to match
    (faster, higher: a tape on fast rewind).
    Nothing to do = the very same objects back (no copy, no RAM)."""
    if not (ping_pong or reverse) or images is None:
        return images, audio
    import torch
    n = int(images.shape[0])
    wave, sr = None, None
    if isinstance(audio, dict) and audio.get("waveform") is not None:
        wave, sr = audio["waveform"], int(audio.get("sample_rate") or 0)
    if reverse:
        images = images.flip(0)
        if wave is not None and audio_reverse:
            wave = wave.flip(-1)
    if ping_pong and n > 1:
        speed = max(1, min(3, int(back_speed or 1)))
        way = images.flip(0)[1:]
        way = way[(int(way.shape[0]) - 1) % speed::speed] if speed > 1 else way      # the last one shown is still frame 0
        images = torch.cat([images, way], 0)
        if wave is not None:
            s = int(wave.shape[-1])
            back = max(0, s - int(round(s / n))) if s else 0          # the turn frame's share of samples is not played twice
            if audio_reverse:
                tail = wave.flip(-1)[..., s - back:] if back else wave[..., :0]
            elif back_audio == "mute":
                tail = torch.zeros_like(wave[..., :back])
            else:
                tail = wave[..., :back]
            if speed > 1 and tail.shape[-1] > 1:                      # as many samples as the frames left on the way back
                want = max(1, int(round(back * int(way.shape[0]) / max(1, n - 1))))
                flat = tail.reshape(-1, 1, tail.shape[-1]).float()
                tail = torch.nn.functional.interpolate(flat, size=want, mode="linear", align_corners=False).reshape(
                    *tail.shape[:-1], want).to(tail.dtype)
            wave = torch.cat([wave, tail], -1)
    if wave is None:
        return images, audio
    return images, {**audio, "waveform": wave, "sample_rate": sr or audio.get("sample_rate")}

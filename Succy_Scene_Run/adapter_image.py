"""Scene Bridge / Collect adapter for any IMAGE model (D-461 prototype, kept as the plain family, D-462).

Same contract as adapter_h3 (read its docstring). Scenes = the Director's final prompts; every
scene is `frames` pictures from ComfyUI's own empty latent and CLIP encode; no relay (an image latent has no keyframe), but the
scenes stay CHAINED as in the prototype (her test of 13/11: change scene 2 = 2 and 3 redone), so the loop's chain is tried with
any checkpoint. The film = every take decoded and glued.
Plain, darling. Some nights that's all she wants.
"""
from __future__ import annotations

NAME = "image"
HAS_AUDIO = False
TUNES = ()


def fps():
    return 8.0


def scenes(wire):
    if not (isinstance(wire, dict) and isinstance(wire.get("prompts"), list) and wire["prompts"]):
        raise RuntimeError("Scene Bridge: `run` carries no prompts yet. Wire it from the Director's `run` output "
                           "(the Director writes the prompts).")
    prompts, source = [str(p or "").strip() for p in wire["prompts"]], "Director"
    prompts = [p for p in prompts if p]
    return [{"n": i, "prompt": p, "key": p, "attach": "New shot", "chained": True, "source": source}
            for i, p in enumerate(prompts, 1)]


def check_model(model):
    return


def prepare(scene, ctx):
    import nodes                                 # ComfyUI's own encode and empty latent (D-387: reuse)
    positive = nodes.CLIPTextEncode().encode(ctx["clip"], scene["prompt"])[0]
    negative = nodes.CLIPTextEncode().encode(ctx["clip"], "")[0]
    latent = nodes.EmptyLatentImage().generate(int(ctx["width"]), int(ctx["height"]), int(ctx["frames"]))[0]
    return positive, negative, latent


def after(scene, latent):
    return {}


def film(scene_list, takes, ctx):
    """Every take decoded (ctx["decoded"]: the Collect's kept decodes, in RAM or on her disk, D-501) and glued."""
    import torch
    memo = ctx.get("decoded")
    done = ctx.setdefault("decoded_n", [])
    films = []
    for i, take in enumerate(takes):
        def make(take=take, n=i + 1):
            done.append(n)
            img = ctx["vae"].decode(take["latent"]["samples"])
            if img.ndim == 5:                    # video VAEs: [batch, frames, h, w, c] -> frames
                img = img.reshape(-1, *img.shape[-3:])
            return img, None
        img, _au = memo(i, make) if memo else make()
        films.append(img)
    ctx["scene_cuts"] = [int(f.shape[0]) for f in films]
    return torch.cat(films, dim=0), None

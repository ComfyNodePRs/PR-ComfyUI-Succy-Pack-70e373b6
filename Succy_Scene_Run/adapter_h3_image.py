"""One H3 Image sampler call per scene. No AV latent, carry or temporal hold."""
import adapter_h3 as H3
import h3_core as core
import h3_image_profile as profile
import h3_render

NAME = profile.NAME
CAPS = profile.CAPS
HAS_AUDIO = CAPS["audio"]
LATER_HOLD = False
TUNES = ()
kept_clip = H3.kept_clip


def fps():
    return 1.0


def check_model(model):
    H3.check_model(model, expected="minimax_h3_image")


def scenes(wire, canvas=None):
    project = (wire or {}).get("project")
    if not project or not project.get("segments"):
        raise RuntimeError("Scene Bridge: wire the Director's run with at least one scene.")
    prompts = wire.get("prompts") or []
    result, unwritten = [], []
    plans = profile.scenes(project, {"canvas": canvas if wire.get("match_edit_enabled", True) else None})
    film = plans[0].get("canvas")
    for note in (film or {}).get("notes", ()):
        if note["level"] == "block":
            raise RuntimeError(f"Scene Bridge: {note['rule']} {note['text']}")
    for i, plan in enumerate(plans):
        text = (prompts[i] if i < len(prompts) else "") or plan["prompt"]
        if plan["values"]["prompt_source"] == "LLM" and not str(text).strip():
            unwritten.append(plan["n"])
        result.append({"n": plan["n"], "plan": plan, "prompt": text, "attach": "New shot",
                       "chained": False, "key": dict(plan["recipe"])})
        if film:
            result[-1]["canvas"] = film
    if unwritten:                       # audit 03: an LLM scene with no words is never sampled (a Text scene is hers: it goes)
        raise RuntimeError(f"Scene Bridge: LLM scene(s) {', '.join(map(str, unwritten))} have no prompt written for their request as "
                           "it is now. Run the Director with Write all (or scene N on each), or write it in the Scene Inspector.")
    return result


def _pictures(scene, ctx):
    refs = scene["plan"]["refs"]
    if not refs:
        return {}
    backend = ctx.get("backend") or h3_render.Backend(None, None, None, None, ctx["project"])
    return {f"image_{i}": backend.image(r["ref"], r.get("k")) for i, r in enumerate(refs, 1)}


def _prompts(scene, ctx):
    yield scene["prompt"]
    if ctx.get("need_negative"):
        yield scene["plan"]["values"].get("negative") or ""


def texts_ahead(todo, ctx, store, encoding=None):
    rep = {"encoded": 0, "ahead": [], "later": []}
    if not todo or ctx.get("clip") is None:
        return rep
    clip = core.TextAhead(ctx["clip"], store, encoding)
    w, h = H3._size(ctx)
    for scene in todo:
        try:
            pictures = _pictures(scene, ctx)
            for prompt in _prompts(scene, ctx):
                try:
                    core.image_conditioning(clip, prompt, w, h, None, pictures)
                except core.Ahead:
                    continue
                raise core.Foreign("the core encoded no words")
            rep["ahead"].append(scene["n"])
        except (core.Foreign, OSError, ValueError, RuntimeError) as err:
            rep["later"].append((scene["n"], str(err)[:160]))
    rep["encoded"] = clip.encoded
    return rep


def prepare(scene, ctx):
    w, h = H3._size(ctx)
    pictures = _pictures(scene, ctx)
    vae = None if ctx.get("mute_images") else ctx["vae"]
    encoded = [core.image_conditioning(ctx["clip"], text, w, h, vae, pictures) for text in _prompts(scene, ctx)]
    positive, latent = encoded[0]
    return positive, encoded[-1][0], latent


def after(scene, latent):
    return {}


def film(scene_list, takes, ctx):
    """Decode 5D or 4D output. Only one RGB image belongs to each scene."""
    import torch

    memo = ctx.get("decoded")
    done = ctx.setdefault("decoded_n", [])
    images = []
    for i, take in enumerate(takes):
        def decode(take=take, n=i + 1):
            decoded = ctx["vae"].decode(take["latent"]["samples"])
            if decoded.ndim == 5:
                decoded = decoded.reshape(-1, *decoded.shape[-3:])
            if decoded.ndim != 4 or decoded.shape[0] != 1 or decoded.shape[-1] < 3:
                raise RuntimeError(f"Scene Collect: expected one RGB image for scene {n}. Check the H3 Image VAE.")
            done.append(n)
            return decoded[..., :3], None

        image, _ = memo(i, decode) if memo else decode()
        images.append(image)
    ctx["scene_cuts"] = [1] * len(images)
    return torch.cat(images, dim=0), None

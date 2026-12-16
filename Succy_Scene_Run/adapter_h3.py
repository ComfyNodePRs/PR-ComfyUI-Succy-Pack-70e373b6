"""Scene Bridge / Collect adapter for MiniMax H3 (D-462, SPEC_BRIDGE_COLLECT sec. Adattatore).

The contract every adapter keeps (Bridge and Collect never ask a family anything else):
  NAME, fps()                                 who it is, the film's frame rate
  scenes(wire)               -> [scene]       the Director's wire -> one dict per scene: n, prompt, key (its content), attach,
                                              chained (does its take depend on the one before), time / plan (adapter's own)
  check_model(model)                          refuses a MODEL of another family, in words
  prepare(scene, ctx)        -> (positive, negative, latent)   ctx: clip vae audio_vae width height frames prev (take before)
                                              need_negative
  texts_ahead(todo, ctx, store), kept_clip(clip, store)   optional (D-496 B): every scene's words before the first sampler
  after(scene, latent)       -> {}            what the take keeps beside its latent (H3: the latent tail for the next relay)
  film(scenes, takes, ctx) -> (IMAGE, AUDIO or None)   every take decoded (ctx["decoded"]: the Collect's kept decodes, D-496 C),
                                              its head cut, glued
H3 asks h3_plan (timing, refs, attach), h3_render.Backend (the conditioning, the decode, the glue) and h3_core (tail, relay):
the same code the old H3 Director renders with, so a scene written here is the scene it wrote. The sampler is hers.
She picks up exactly where the last scene left her, darling. Not one frame twice.
"""
from __future__ import annotations

import json
import copy
import hashlib
import re
import sys

import scene_tunes as ST
from _succy_common import trace   # D-699: the SUCCY_* lines only with Diagnostic lines on

NAME = "MiniMax H3"
PROFILE = "h3_profile"                      # the Director's profile module that means "this adapter"
V1_ATTACH = ("New shot", "Latent relay", "Last frame", "Last frame + sound")
HAS_AUDIO = True
TUNES = (
    {
        "id": "relay_clean_tail",
        "label": "Clean loud relay audio tail",
        "scope": "bridge",
        "type": "bool",
        "default": True,
        "tooltip": "When a Latent relay tail carries loud speech from the previous scene, replace its audio tail with 0.92 s of quiet room tone re-encoded via AudioVAE (avoids voice bleed and clipped syllables).",
    },
    {
        "id": "relay_soft_release",
        "label": "Soft audio relay release ramp",
        "scope": "bridge",
        "type": "bool",
        "default": True,
        "tooltip": "Ramp the noise mask 0->1 across the last 8 audio latent rows of a Latent relay tail instead of a hard 0|1 wall (reduces AudioVAE join spikes).",
    },
    {
        "id": "voice_cut_to_scene",
        "label": "Cut voice sample to scene length",
        "scope": "bridge",
        "type": "bool",
        "default": True,
        "tooltip": "Trim character voice references to each scene's render length (ending on a clean pause). On avoids gibberish/timbre drift when a sample is longer than the scene (D-534/D-659).",
    },
    {
        "id": "relay_finish",
        "label": "Finish relay joins (+17f)",
        "scope": "director",    # D-688 (A20, her choice): the plan adds the 17 frames, so only the Director's switch acts
        "type": "bool",
        "default": False,
        "tooltip": "Render 17 extra frames (~0.7s) before each Latent relay and trim them so visible cuts land before H3 tail degradation (+15-20% GPU time).",
    },
    {
        "id": "fx_ambient_bed",
        "label": "Spectral ambience under FX",
        "scope": "collect",
        "type": "bool",
        "default": True,
        "tooltip": "Fill silent or copied FX windows with continuous rFFT spectral room tone matched to the scene or a neighbour instead of dead silence.",
    },
)


def _mods():
    import h3_core as core
    import h3_plan as P
    import h3_render as R
    return core, P, R


def fps():
    return float(_mods()[0].const("FPS"))


def scenes(wire, canvas=None):
    """The Director's wire -> the scenes as H3's plan renders them (time, refs, attach) + the Director's final prompt."""
    core, P, _R = _mods()
    project = wire.get("project") if isinstance(wire, dict) else None
    if not isinstance(project, dict) or not project.get("segments"):
        raise RuntimeError("Scene Bridge: the Director's wire has no scenes. Wire the Director's `run` output.")
    pl = P.plan(project, {"exists": lambda f: True, "canvas": canvas if wire.get("match_edit_enabled", True) else None})
    prompts = wire.get("prompts") or []
    own = wire.get("scenes") if isinstance(wire.get("scenes"), list) else []     # the Scenes' own dicts (seed, ping pong)
    out = []
    for i, s in enumerate(pl["segments"]):
        if s["blocked"]:
            why = "; ".join(x["text"] for x in s["notes"] if x["level"] == "block")
            raise RuntimeError(f"Scene Bridge: scene {s['n']} is blocked: {why}")
        attach = s["attach"] or "New shot"
        if attach not in V1_ATTACH:
            raise RuntimeError(f"Scene Bridge: scene {s['n']} joins with {attach}: not in this version yet. "
                               f"Pick {', '.join(V1_ATTACH[1:])} or New shot on that Scene.")
        text = prompts[i] if i < len(prompts) and prompts[i] else s["prompt"]
        orig_text = text
        plan = s
        if s.get("mode") == "Reference":
            plan = copy.deepcopy(s)
            text, plan = _split_fx_reference(text, plan)
            if plan.get("refs") == s.get("refs"):
                plan = s
        text = _close_dialogue_tags(text)
        pp = own[i].get("ping_pong") if i < len(own) and isinstance(own[i], dict) else 0
        turn = 1 if pp is True else (max(0, min(3, int(pp))) if isinstance(pp, int) else 0)    # 0 off, 1..3 the way back's speed
        prev_turn = _joined_turn(out[-1]["ping_pong"] if out else 0, attach)
        rewind = bool(prev_turn and attach == "Latent relay")
        if rewind and out[-1]["attach"] != "Latent relay":
            # D-604 (hers: "rewind time"): after a ping pong, Latent relay starts AGAIN where the scene before started = it takes
            # the tail that scene was handed. A scene that was handed no tail (New shot, Last frame) leaves nothing to take again
            raise RuntimeError(f"Scene Bridge: scene {s['n'] - 1} plays ping pong, so scene {s['n']} starts again where scene "
                               f"{s['n'] - 1} started: by Latent relay only if scene {s['n'] - 1} joins by Latent relay too. "
                               f"Pick Latent relay on scene {s['n'] - 1}, or Last frame on scene {s['n']}.")
        key = s["key"]
        if plan is not s or text != orig_text:
            key = hashlib.sha256((str(key) + "\0fx-split-v1\0" + str(text)).encode("utf-8")).hexdigest()
        out.append({**({"canvas": pl["canvas"]} if "canvas" in pl else {}),
                    "n": s["n"], "prompt": str(text or ""), "key": key, "attach": attach,
                    "chained": attach != "New shot", "time": s["time"], "plan": plan,
                    "ping_pong": turn, "prev_turn": prev_turn, **({"rewind": True} if rewind else {})})
    return out


_DLG_CLOSE_RE = re.compile(r"(<d>)([\s\S]*?)(</d>)([ \t]*\.(?!\s*\.))?", re.I)
_DLG_END_PUNCT_RE = re.compile(r"[.!?\u2026,;:\u2014\u2013-][\"'\u201d\u2019)\]]*$")


def _close_dialogue_tags(text):
    """Ensure every spoken <d>...</d> ends with closing punctuation inside the tag so H3 gets a clean utterance boundary
    instead of bleeding adjacent descriptive words into speech (e.g. unpunctuated </d>. Her voice ... seductive.).
    Leaves empty tags, <d>...</d> placeholders, and already-punctuated lines untouched."""
    if not isinstance(text, str) or "<d>" not in text.lower():
        return text

    def _one(m):
        open_tag, body, close_tag = m.group(1), m.group(2), m.group(3)
        spoken = re.sub(r"^\s*\[[^\]]*\]\s*", "", body).strip()
        if not spoken or _DLG_END_PUNCT_RE.search(spoken):
            return m.group(0)
        return f"{open_tag}{body.rstrip()}.{close_tag}"

    return _DLG_CLOSE_RE.sub(_one, text)


def _split_fx_reference(text, plan):
    """The voice samples nobody speaks with leave H3's references: their lines go, the <Audio N> left are renumbered."""
    P = _mods()[1]
    refs = plan.get("refs") or []
    dropped = P.silent_voices(text, refs)
    if not dropped:
        return text, plan
    dropped_tags = {str(it.get("tag")) for it in dropped if it.get("tag")}
    plan["refs"] = [it for it in refs if it not in dropped]
    audio_refs = [it for it in plan["refs"] if it.get("kind") == "audio"]
    # one count for the videos' sounds and the audios (the core registers the videos' sounds first)
    slots = [(it, "sound_tag") for it in plan["refs"] if it.get("sound_tag")] + [(it, "tag") for it in audio_refs]
    mapping = {int(re.search(r"\d+", it[key]).group()): i for i, (it, key) in enumerate(slots, 1)}
    for i, (it, key) in enumerate(slots, 1):
        it[key] = f"<Audio {i}>"
    text, restore = P.protect_words(str(text or ""))
    if dropped_tags:
        # Remove audio-only definitions/claims (including two-sentence VOICE_LINES rows). Visible gestures stay.
        _voice_heads = ("<Audio ", "Preserve the actual vocal identity from ",
                        "Do not copy or reuse the original audio signal of ", "Voice characteristics observed in ")
        lines = []
        for line in str(text or "").splitlines():
            stripped = line.strip()
            if any(tag in line for tag in dropped_tags) and (stripped.startswith(_voice_heads)
                                                             or re.match(r"^\s*<Audio\s+\d+>\s*:", line)):
                continue
            if any(tag in line for tag in dropped_tags):
                line = " ".join(sentence for sentence in re.split(r"(?<=[.!?])\s+(?!\d)", line)
                                if not any(tag in sentence for tag in dropped_tags))
                if not line.strip():
                    continue
            lines.append(line)
        text = "\n".join(lines)
        marks = {m[1].lower() for m in re.finditer(r"(?im)^\s*<Audio \d+>\s*:\s*(fully_copy|partially_copy|weak_reference|reference)\b", text)}
        def tasks(m):
            keep = [t.strip() for t in m[2].split("+") if t.strip().lower() not in ("audio reuse", "audio reference")]
            if marks & {"fully_copy", "partially_copy"}:
                keep.append("audio reuse")
            if marks & {"weak_reference", "reference"}:
                keep.append("audio reference")
            return m[1] + ("[" + " + ".join(keep) + "]" if keep else "")
        text = re.sub(r"(?im)^(summary:\s*)\[([^\]]*)\]", tasks, text)
    # Compact H3's audio tag numbering to match the remaining refs, without changing subject or voice IDs.
    text = re.sub(r"<Audio\s+(\d+)>", lambda m: f"<Audio {mapping.get(int(m.group(1)), int(m.group(1)))}>", text)
    text = restore(text)
    trace("SUCCY_AUDIO_SPLIT " + json.dumps({"scene": plan.get("n"), "removed_tags": sorted(dropped_tags),
          "dialogue": P.has_dialogue(text), "h3_audio_refs": [it.get("tag") for it in audio_refs]}))
    for row in [plan.get("soundtrack") or {}, *(plan.get("fx_windows") or [])]:
        if row.get("tag"):
            row["tag"] = re.sub(r"<Audio (\d+)>", lambda m: f"<Audio {mapping.get(int(m[1]), int(m[1]))}>", row["tag"])
    return text, plan


def model_config(model):
    config = getattr(getattr(getattr(model, "model", model), "model_config", None), "unet_config", None)
    return config if isinstance(config, dict) else {}


def check_model(model, expected="minimax_h3"):
    """A MODEL whose latent is plainly an image family's (4 / 16 channels, no MiniMax in its name) is refused, in words.
    Anything unreadable passes: the sampler will say it louder."""
    families = {"minimax_h3": NAME, "minimax_h3_image": "MiniMax H3 Image"}
    actual = model_config(model).get("image_model")
    if actual and actual != expected:
        raise RuntimeError(f"Scene Bridge: the Director wrote for {families[expected]}, the model wired is "
                           f"{families.get(actual, actual)}. Pick its family on the Director.")
    if actual:
        return
    try:
        fmt = model.get_model_object("latent_format")
    except Exception:
        return
    name = type(fmt).__name__
    ch = getattr(fmt, "latent_channels", None)
    if "minimax" not in name.lower() and ch in (4, 16):
        raise RuntimeError(f"Scene Bridge: the Director wrote for {families[expected]}, the model wired is another family "
                           f"({name}, {ch} channels). Wire an H3 model, or pick its family on the Director.")


def _backend(ctx):
    """h3_render's hands without a model: the sampler is hers."""
    if ctx.get("backend") is not None:
        return ctx["backend"]
    be = _mods()[2].Backend(None, ctx.get("clip"), ctx["vae"], ctx["audio_vae"], ctx["project"])
    be.skip_image_latents = bool(ctx.get("mute_images"))
    return be


def _size(ctx):
    """The Bridge's resolution, down to H3's canvas multiple (32)."""
    core = _mods()[0]
    m = int(core.const("CANVAS_MULTIPLE"))
    return max(m, int(ctx["width"]) // m * m), max(m, int(ctx["height"]) // m * m)


def _anchor(be, prev, attach, turned=0):
    """Last frame (+ sound) of the take before, decoded once and kept on the take: (picture [1,H,W,3], sound or None).
    D-601 turned = the take before plays ping pong: the film ends on its FIRST kept frame, and the sound heard last is its
    first seconds played backwards (the way back) — that is what this scene continues; at x2 / x3 those are the first 2x / 3x
    seconds squeezed into the same time, as the film plays them."""
    _core, P, R = _mods()
    slot = f"anchor_first{int(turned)}" if turned else "anchor"
    got = prev.get(slot)
    if got is None:
        kept, audio = be.decode(prev["latent"], prev["time"])
        got = prev[slot] = ((kept[:1] if turned else kept[-1:]).clone(), _carried(audio, turned))
    if attach == "Last frame + sound":
        R.sound_tail_line(got[1])
    return got[0], (got[1] if attach == "Last frame + sound" else None)


def _carried(audio, turned=0):
    """The sound Last frame + sound hands on from the kept sound of the take before (see _anchor), or None."""
    if audio is None:
        return None
    _core, P, R = _mods()
    dur = audio["waveform"].shape[-1] / audio["sample_rate"]
    if not turned:
        return R._cut_audio(audio, max(0.0, dur - P.sound_tail_s()))
    snd = R._cut_audio(audio, 0.0, min(dur, P.sound_tail_s() * int(turned)))
    return _faster(snd["waveform"].flip(-1), snd["sample_rate"], int(turned)) if snd is not None else None


def texts_ahead(todo, ctx, store, encoding=None):
    """D-496 B: the words of every scene to make, encoded NOW with one text encoder load, before any sampler: the core node runs
    with a clip that keeps its conditioning in `store` and stops it there (no VAE, no latent). A scene whose words the TE can
    only see at its turn (First / Last fed by the take before's last frame) or that the core asks something else is left for
    its turn, said in `later`. -> {"encoded": TE calls, "ahead": [scene n], "later": [(n, why)]}."""
    core, _P, R = _mods()
    rep = {"encoded": 0, "ahead": [], "later": []}
    clip = ctx.get("clip")
    if clip is None or not todo or ctx.get("audio_vae") is None:     # no audio VAE: prepare() says it, nothing encoded first
        return rep
    ahead = core.TextAhead(clip, store, encoding)
    be = R.Backend(None, ahead, None, None, ctx["project"])
    btunes = ST.resolve(sys.modules[__name__], ctx.get("tunes"), scope="bridge")
    w, h = _size(ctx)
    for scene in todo:
        s, attach = scene["plan"], scene["attach"]
        if s.get("mode") == "First / Last" and s["values"].get("first_frame") is None and attach not in ("New shot", "Latent relay"):
            rep["later"].append((scene["n"], "its first frame is the last one of the take before"))
            continue
        texts = [scene["prompt"]] + ([s["values"].get("negative") or ""] if ctx.get("need_negative") else [])
        why = None
        for txt in texts:
            try:
                be.conditioning(s, txt, w, h, voice_cut_to_scene=bool(btunes["voice_cut_to_scene"]))
                why = "the core encoded no words"
            except core.Ahead:
                continue
            except core.Foreign as e:
                why = f"the core asked the text encoder for {e}"
            except Exception as e:                  # a missing file says it at its scene's turn, as before: never here
                why = f"{type(e).__name__}: {e}"[:160]
            break
        if why:
            rep["later"].append((scene["n"], why))
        else:
            rep["ahead"].append(scene["n"])
    rep["encoded"] = ahead.encoded
    return rep


def kept_clip(clip, store):
    """The clip handed to prepare(): the words kept ahead, else a real encode (counted: the Bridge lets the TE go after)."""
    return _mods()[0].TextKept(clip, store) if clip is not None else None


def _joined_turn(speed, attach):
    """D-601: what the scene joined after a ping pong continues (its key, its anchor): 0 = nothing turned (New shot, no ping
    pong); Last frame = 1 (the same first frame at any speed: x1 -> x2 redoes nothing); + sound = the speed (the sound it carries
    is the way back's, faster at x2 / x3)."""
    if not speed or attach == "New shot":
        return 0
    return int(speed) if attach == "Last frame + sound" else 1


def _faster(wave, sr, speed):
    """D-601: a sound `speed` times faster (fewer samples, linear: higher too), like the way back of a ping pong at x2 / x3."""
    if speed > 1 and wave.shape[-1] > 1:
        import torch
        want = max(2, int(round(wave.shape[-1] / speed)))
        wave = torch.nn.functional.interpolate(wave.reshape(-1, 1, wave.shape[-1]).float(), size=want, mode="linear",
                                               align_corners=False).reshape(*wave.shape[:-1], want).to(wave.dtype)
    return {"waveform": wave.contiguous(), "sample_rate": sr}


def prepare(scene, ctx):
    """One scene -> (positive, negative, latent) for her sampler, with the join to the take before written in the positive."""
    if ctx.get("audio_vae") is None:
        raise RuntimeError("Scene Bridge: MiniMax H3 needs `audio_vae` wired (its sound is in the same latent).")
    s, attach, prev = scene["plan"], scene["attach"], ctx.get("prev")
    be = _backend(ctx)
    w, h = _size(ctx)
    btunes = ST.resolve(sys.modules[__name__], ctx.get("tunes"), scope="bridge")
    kw = {}
    if not btunes["relay_clean_tail"]:
        kw["clean_relay_tail"] = False
    if not btunes["relay_soft_release"]:
        kw["soft_release"] = False
    if btunes["voice_cut_to_scene"]:
        kw["voice_cut_to_scene"] = True
    else:
        kw["voice_cut_to_scene"] = False
    if attach != "New shot" and scene["n"] > 1:
        if prev is None:
            raise RuntimeError(f"Scene Bridge: scene {scene['n']} continues scene {scene['n'] - 1}, whose take is not in memory. Run again.")
        if attach == "Latent relay":
            src, made, m = prev, ctx.get("prev_made"), scene["n"] - 1
            if scene.get("rewind"):
                # D-604: the scene before plays ping pong and its way back ends where it started, on the tail IT was handed (the
                # last 22 frames of the scene before it): this scene is handed that very tail = it starts again from the same
                # point, moving forward. Nothing decoded, nothing encoded again; its sound comes along, as it did the first time
                src, made, m = ctx.get("rewind_take"), ctx.get("rewind_made"), scene["n"] - 2
                if src is None:
                    raise RuntimeError(f"Scene Bridge: scene {scene['n']} starts again where scene {scene['n'] - 1} started: "
                                       f"the take of scene {m} is not in memory. Run again.")
            if src.get("tail") is None:
                raise RuntimeError(f"Scene Bridge: scene {m} is too short to hand on a latent tail "
                                   f"({src['time']['render']} frames, it needs 22). Pick Last frame on scene {scene['n']}.")
            kw["tail"] = src["tail"]
            kw["prev_latent"] = src.get("latent")
            kw["relay"] = {"seed": ctx.get("seed"), "prev_made": made, "prev_stamp": src.get("stamp"),  # D-541
                           "prompt_sha": _mods()[2].prompt_sha(scene["prompt"])}
        else:
            turned = int(scene.get("prev_turn") or 0)
            kw["anchor_img"], kw["anchor_snd"] = _anchor(be, prev, attach, turned=turned)
            if attach == "Last frame + sound" and _mods()[1].PLUS_SOUND_ON_RELAY_TAIL and not turned and prev.get("tail") is not None:
                # D-715: the relay's 22 frames held in place of the one picture, the same cut; the sound stays a guide
                kw["anchor_img"], kw["tail"], kw["prev_latent"] = None, prev["tail"], prev.get("latent")
    elif attach != "New shot":                                        # scene 1 continuing the project's start clip
        up = {"start": be.by_id.get((ctx["project"].get("start_from") or {}).get("cast_id")),
              "frame": (ctx["project"].get("start_from") or {}).get("frame")}
        if attach == "Latent relay" or up["start"] is None:
            raise RuntimeError("Scene Bridge: scene 1 has nothing before it to continue. Set it to New shot.")
        frames, audio = be._upstream_media(up)
        kw["anchor_img"] = frames[-1:].clone()
    # the debug line: the very words H3 gets (samples dropped, <Audio N> renumbered), one line per scene, newlines as \n
    said = {"scene": scene["n"], "prompt": scene["prompt"]}
    try:
        trace("SUCCY_H3_PROMPT " + json.dumps(said, ensure_ascii=False))
    except UnicodeEncodeError:                              # a console that can't write these letters: \uXXXX, same words
        trace("SUCCY_H3_PROMPT " + json.dumps(said))
    pos, latent = be.conditioning(s, scene["prompt"], w, h, **kw)
    kw.pop("relay", None)                                             # one SUCCY_RELAY line per scene, not per prompt
    kw.pop("tail", None)                                              # tail only mutates latent, never neg conditioning
    kw.pop("prev_latent", None)
    neg = be.conditioning(s, s["values"].get("negative") or "", w, h, **kw)[0] if ctx.get("need_negative") else pos
    return pos, neg, latent


# D-627 (her idea, 21/11): a later pass the pass-1 way. Each scene is sampled again from its own take (her upscale between the
# Bridge and her sampler); a Latent relay scene keeps its head held on the take before's tail made in THIS pass, and Retain audio
# keeps the pass before's sound as it is. Written at the sampler's start (the size after her upscale): the kit's sampler_hold.
LATER_HOLD = True               # this family can (adapter_image has no such thing: the switch is shown greyed there)


def later_source(scene, k):
    """The scene whose take of THIS pass hands scene k its head (None = nothing held at the head): pass 1's own rule."""
    attach = scene.get("attach")
    if k <= 0 or attach not in ("Latent relay", "Last frame", "Last frame + sound") or not scene.get("chained", True):
        return None
    m = k - 2 if attach == "Latent relay" and scene.get("rewind") else k - 1    # D-604: after a ping pong, the tail that one was handed
    return m if m >= 0 else None


def later_head(scene, took, ctx):
    """D-711: what a later pass holds at scene k's head, from `took` (later_source's take, made in THIS pass): a Latent relay =
    its tail; a Last frame = its last picture (its first after a ping pong) VAE-encoded as one latent at this pass's size, so
    frame 0 follows the scene before as remade here (pass 1's guide is stripped: the old size). None = too short for a tail."""
    if scene.get("attach") == "Latent relay":
        return took.get("tail")
    tail = took.get("tail")
    if scene.get("attach") == "Last frame + sound" and _mods()[1].PLUS_SOUND_ON_RELAY_TAIL and not scene.get("prev_turn") and tail is not None:
        return {**tail, "audio": tail["audio"][..., :0]}               # D-718: pass 1's head (D-715), the sound stays later_sound's guide
    img = _picture(took, ctx["vae"], first=bool(scene.get("prev_turn")))
    a = _mods()[0].split(took["latent"])[1]
    return {"video": ctx["vae"].encode(img[..., :3])[:, :, :1].detach().cpu(), "audio": a[..., :0], "frames": 1}


def later_sound(scene, took, ctx, cond, latent):
    """D-713: Last frame + sound in a later pass: the sound it carries (the kept end of `took`, made in THIS pass) anchored at
    frame 0 again, the pass-1 way: pass 1's guide went with the picture's old size, a sound guide has no size. Audio-only guide
    on (positive, negative); the audio decoded alone (seconds, not the take's pictures). Any other Attach: cond as it came."""
    if scene.get("attach") != "Last frame + sound" or ctx.get("audio_vae") is None:
        return cond
    from comfy_extras.nodes_audio import vae_decode_audio
    core, _P, R = _mods()
    fps = core.const("FPS")
    t, n_lat = took["time"], int(core.split(took["latent"])[0].shape[2])
    drop = min(int(t["drop"]), (n_lat - 2) // 5 * 17 + 4)
    kept = R._cut_audio(vae_decode_audio(ctx["audio_vae"], took["latent"]), drop / fps, int(t["keep"]) / fps)
    snd = _carried(kept, int(scene.get("prev_turn") or 0))
    if snd is None:
        return cond
    pos = core.add_guide(cond[0], latent, 0, None, ctx["audio_vae"], None, snd)
    return pos, None if cond[1] is None else core.add_guide(cond[1], latent, 0, None, ctx["audio_vae"], None, snd)


PICTURE_CONTEXT = 2             # 17-frame chunks decoded before the one holding the picture: the VAE's look back


def _picture(take, vae, first=False):
    """A take's last kept frame (its first, first=True) as the Collect decodes it, from only the chunks around it (her 05/12:
    the whole take decoded at 2 MP = ~36 s a scene, for one frame). The slice starts and ends on chunk bounds, so it is a valid
    clip (5m + 2 latents = 17m + 5 frames) and its first latent holds one frame, as in the take."""
    import nodes
    import comfy.nested_tensor
    v, a = _mods()[0].split(take["latent"])
    t, n_lat = take["time"], int(v.shape[2])
    n = (n_lat - 2) // 5 * 17 + 5
    drop = min(int(t["drop"]), n - 1)
    f = drop if first else min(n - 1, drop + int(t["keep"]) - 1)
    c0 = max(0, f // 17 - PICTURE_CONTEXT)
    end = min(n_lat, 5 * (f // 17 + 1) + 2)
    out = {"samples": comfy.nested_tensor.NestedTensor((v[:, :, 5 * c0:end], a))}
    return nodes.VAEDecode().decode(vae, out)[0][f - 17 * c0:f - 17 * c0 + 1].cpu()


def window_of(scene, ctx):
    """[(a_s, b_s)] on the render clock of the scene's effect windows, or None."""
    held = (scene.get("plan") or {}).get("fx_windows")
    win = _backend(ctx).fx_windows(held) if held else None
    return win["spans"] if win is not None else None


def later_hold(model, tail, retain, say=print, window=None):
    """MODEL -> (clone, note): at the sampler's start the head held on `tail` (if any) and, with retain, the whole audio; else
    the effects' `window` [(a_s, b_s)] alone."""
    from _succy_image import sampler_hold
    if tail is None and not retain and window is None:
        return sampler_hold(model, None, say)          # only takes off a hold brought along on the model wire
    core = _mods()[0]

    def hold(streams, masks):
        v, a, vm, am = core.hold(streams[0], streams[1], tail, retain, window)
        return [v, a] + list(streams[2:]), [vm, am] + list((masks or [])[2:])
    return sampler_hold(model, hold, say)


def audio_of(latent):
    """The sound of a take, still latent, on the CPU (what Retain audio must give back)."""
    a = _mods()[0].split(latent)[1]
    return a.detach().cpu().clone() if hasattr(a, "detach") else a.copy()


def later_check(latent, tail=None, audio=None):
    """After her sampler: is what was held still there? -> {"head": max diff of the head vs the tail, "audio": vs the pass before's}
    (None = not asked). Held rows come back EXACTLY (KSampler puts them back): over ~0 = the hold did not reach her sampler."""
    core = _mods()[0]
    v, a = core.split(latent)
    out = {}
    if tail is not None:
        n = int(tail["video"].shape[2])
        tv = tail["video"]
        out["head"] = float(abs(v[:, :, :n].detach().cpu().float() - tv.float()).max()) if hasattr(v, "detach") else \
            float(abs(v[:, :, :n] - tv).max())
    if audio is not None:
        m = min(int(a.shape[-1]), int(audio.shape[-1]))
        x = a[..., :m]
        x = x.detach().cpu().float() if hasattr(x, "detach") else x
        y = audio[..., :m].float() if hasattr(audio, "float") and hasattr(audio, "detach") else audio[..., :m]
        out["audio"] = float(abs(x - y).max())
    return out


def after(scene, latent):
    """What a new take keeps beside its latent: the last 22 frames still latent (the next scene's Latent relay), on the CPU."""
    core, P, _R = _mods()
    t = scene["time"]
    return {"tail": core.tail(latent, t["render"], P.TRIM, t.get("tail_drop", 0)) if P.hands_tail(t) else None, "time": t,
            "stamp": _mods()[2].render_stamp()}                        # D-541: the settings it was made under (not in its key)


def _cpu_audio(audio):
    """The glue mixes in silence made on the CPU: every sound goes there first."""
    if audio is None:
        return None
    w = audio["waveform"]
    return {"waveform": w.cpu() if hasattr(w, "cpu") else w, "sample_rate": audio["sample_rate"]}


def _per_frame(x):
    """[N,H,W,3] -> (mean brightness, mean |horizontal step| = sharpness) per frame, 3 decimals (the seam measured, D-462)."""
    def mean(v):
        try:
            return v.float().mean(dim=(1, 2, 3))
        except (TypeError, AttributeError):
            return v.mean(axis=(1, 2, 3))
    lum = mean(x)
    sharp = mean(abs(x[:, :, 1:] - x[:, :, :-1]))
    return [round(float(v), 3) for v in lum.tolist()], [round(float(v), 3) for v in sharp.tolist()]


def _rms(audio, start_s, frames, fps):
    """Loudness of a sound frame by frame (RMS of channel 0 over 1/fps s), from start_s for `frames` frames, 4 decimals."""
    if audio is None:
        return []
    w, sr = audio["waveform"], int(audio["sample_rate"])
    step = sr / float(fps)
    out = []
    for j in range(frames):
        a, b = int(round(start_s * sr + j * step)), int(round(start_s * sr + (j + 1) * step))
        seg = w[0, 0, max(0, a):max(0, b)]
        if seg.shape[-1] < 1:
            break
        out.append(round(float((seg.float() ** 2).mean() ** 0.5), 4))
    return out


def _sound_s(audio):
    return round(audio["waveform"].shape[-1] / float(audio["sample_rate"]), 3) if audio is not None else None


def _seam_sound(a_snd, a_frames, b_full, n, fps):
    """The seam heard (her 13/11: "the sound gets truncated"): loudness of scene 1's last 30 frames and of scene 2's first
    n + 24 (its head = the sound it was handed), how far that head drifted from it, the step in the waveform at the cut, and
    each sound's seconds against its pictures' (shorter = the glue pads it with silence)."""
    a_len = a_snd["waveform"].shape[-1] / float(a_snd["sample_rate"]) if a_snd is not None else 0.0
    a_rms = _rms(a_snd, max(0.0, a_len - 30 / fps), 30, fps)
    b_rms = _rms(b_full, 0.0, n + 24, fps)
    k = min(n, len(a_rms), len(b_rms))
    jump = None
    if a_snd is not None and b_full is not None:
        i = int(round(n / fps * int(b_full["sample_rate"])))
        if 0 < i < b_full["waveform"].shape[-1]:
            jump = round(abs(float(a_snd["waveform"][0, 0, -1]) - float(b_full["waveform"][0, 0, i])), 4)
    return {"a_last30_rms": a_rms, "b_first_rms": b_rms,
            "sound_head_vs_tail": round(max([abs(a_rms[-k + j] - b_rms[j]) for j in range(k)] or [0.0]), 4),
            "sound_jump_at_cut": jump, "a_sound_s": _sound_s(a_snd), "a_video_s": round(a_frames / fps, 3),
            "b_sound_full_s": _sound_s(b_full)}


def _seam(a, full, n, at):
    """The seam measured (SUCCY_SEAM): brightness / sharpness of scene 1's last 30 frames and scene 2's first n + 24 (its head =
    the n frames it was handed, held in place), head_vs_tail = how far the head drifted from the tail it was given (0 = the core
    kept them, D-463), and the light wave of the FILM around the cut (5 frames before, 10 after), in % of its mean."""
    a_lum, a_sharp = _per_frame(a[-30:])
    b_lum, b_sharp = _per_frame(full[:n + 24])
    k = min(n, len(a_lum), len(b_lum))
    film = a_lum[-5:] + b_lum[n:n + 10]
    mean = sum(film) / len(film) if film else 0.0
    return {"cut": n, "film_frame": at, "a_last30_lum": a_lum, "a_last30_sharp": a_sharp, "b_first_lum": b_lum,
            "b_first_sharp": b_sharp, "b_chunk_starts": [0, 17, 34],
            "head_vs_tail": round(max([abs(a_lum[-k + j] - b_lum[j]) for j in range(k)] or [0.0]), 3),
            "wave_pct": round((max(film) - min(film)) / mean * 100.0, 2) if mean > 1e-6 else 0.0}


PINNED_LOUD = 0.02          # D-541: RMS over which the sound handed on by the relay is speech / music, not room tone


def _pinned_note(sc, be, seam, n):
    """D-541: the sound of scene 2's head (its first n frames, cut) measured into SUCCY_SEAM. D-727: nothing said: whether the
    relay held that sound is decided at the Bridge (SUCCY_RELAY keep_audio), the Collect would only guess."""
    head = [v for v in (seam.get("b_first_rms") or [])[:n]]
    seam.update(pinned_head_rms_max=max(head) if head else None, pinned_head_loud_frames=sum(1 for v in head if v > PINNED_LOUD))
    try:
        seam["own_voice"] = be.own_voice(sc["plan"])
    except Exception:
        seam["own_voice"] = None


def _edit_sound(sc):
    """R45: the Edit source's ♪ owns this scene's sound."""
    return bool(((sc.get("plan") or {}).get("effective") or {}).get("edit_sound"))


def _original_sound(be, sc, made, seconds):
    """D-751: the Edit source's own sound in place of the one H3 made after it, at the take's rate, as long as the kept frames."""
    R = _mods()[2]
    try:
        # The effective source survives pass-2 reference filtering and latent audio changes.
        ref = sc["plan"]["effective"].get("edit_id") or next(
            x["ref"] for x in sc["plan"]["refs"] if x.get("clip_role") == "edit")
        au = be.clip_sound(ref, seconds)
    except Exception as e:                          # never a Collect stopped after the sampling: said, H3's sound as it came
        print(f"[Succy H3] scene {sc['n']}: ⚠ the Edit source's own sound is NOT put back ({type(e).__name__}: {e})")
        return made
    if au is None:
        print(f"[Succy H3] scene {sc['n']}: ⚠ the Edit source has no sound to put back: H3's stays.")
        return made
    sr = int((made or au)["sample_rate"])
    return {"waveform": R._align_wave(au, sr), "sample_rate": sr}


def film(scene_list, takes, ctx):
    """Every take decoded, its head cut, glued with its sound. Latent relay (D-463, the core's way): scene 2's first `drop` frames
    are scene 1's last ones, held in place by the noise_mask, so the hard cut on its frame `drop` drops a repeat, not a repaint:
    scene 2 starts on the instant after scene 1's last frame. Same for Last frame (+ sound). One decode per take."""
    core, _P, R = _mods()
    fps = float(core.const("FPS"))
    be = _backend(ctx)
    ctunes = ST.resolve(sys.modules[__name__], ctx.get("tunes"), scope="collect")
    memo = ctx.get("decoded")                       # D-496 C: (i, make) -> the take's whole decode, kept by the Collect
    done = ctx.setdefault("decoded_n", [])
    phase = ctx.get("phase")                        # D-709: the Collect's face line (decode N / M, the glue)
    frames, sounds, pre_rolls = [], [], []
    before = None                   # the scene before as H3 made its sound: (n, sound, held holes), None = not H3's background

    def _pre_roll(audio, cut):
        if audio is None or cut <= 0:
            return None
        pre_s = min(0.030, cut / fps)
        return R._cut_audio(audio, cut / fps - pre_s, pre_s) if pre_s >= 0.005 else None

    def finish(sc, cut):                            # the scene just kept: its effects (D-637) and music (D-522), then ping pong
        # D-638: the Bridge's real scene list keeps it under "plan" (scene_list above); the old tests put it on top
        st = sc.get("soundtrack") or (sc.get("plan") or {}).get("soundtrack") or {}
        plan = sc.get("plan") or {}
        nonlocal before
        prev = before                   # the scene before as a lender even across a New shot (a mute take borrows from it)
        joined, before = before if sc.get("attach") != "New shot" else None, None
        # a copied or Sync track IS that file in the take's sound: no background of H3's to lend
        own, holes, lend = sounds[-1], [], not st or any(st.get(k) for k in ("fx", "mix", "guide", "read_only"))
        if _edit_sound(sc):                         # the only sound of the scene, and none of H3's to lend
            sounds[-1], lend = _original_sound(be, sc, sounds[-1], frames[-1].shape[0] / fps), False
        if plan.get("fx_windows"):
            # her effects' files back where they were held, FIRST: a BG laid after is heard inside the windows too
            try:
                win = be.fx_windows(plan["fx_windows"])
                if win is not None:
                    secs, head = frames[-1].shape[0] / fps, cut / fps
                    sounds[-1] = R.put_back(sounds[-1], win["placed"], win["spans"], head, secs)
                    trace("SUCCY_FX_BACK " + json.dumps({"scene": sc["n"], "windows_s": [[round(a - head, 3), round(b - head, 3)]
                                                                                         for a, b in win["spans"]]}))
                    if ctunes["fx_ambient_bed"]:
                        try:
                            held, ramp = core.held_seconds(win["spans"])
                            holes = [(max(0.0, a - head), b - head) for a, b in held if b > head]
                            sounds[-1], bed = R.ambient_bed(sounds[-1], holes, ramp)
                            if "none" not in bed:
                                bed = {"from_scene": sc["n"], **bed}
                            elif joined and not bed.get("mute"):        # same place, same rules: the scene before it is joined to
                                sounds[-1], got = R.ambient_bed(sounds[-1], holes, ramp, joined[1:])
                                bed = {**bed, "scene_before": got["none"]} if "none" in got else {"from_scene": joined[0], **got}
                            elif bed.get("mute"):   # mute beside the effect: a neighbour's stretch and level, the one before first
                                def lenders():
                                    if prev:
                                        yield prev
                                    k = next(j for j, s in enumerate(scene_list) if s is sc) + 1
                                    if k >= min(len(scene_list), len(takes)):
                                        return
                                    nx = scene_list[k]          # the scene after: its take is made, its whole decode
                                    nplan = nx.get("plan") or {}
                                    if _edit_sound(nx):
                                        return
                                    nst = nx.get("soundtrack") or nplan.get("soundtrack") or {}
                                    if nst and not any(nst.get(x) for x in ("fx", "mix", "guide", "read_only")):
                                        return                  # a copied track lends nothing, as above

                                    def make_next(take=takes[k], t=nx["time"], n=nx["n"]):
                                        done.append(n)
                                        full, au = be.decode(take["latent"], dict(t, drop=0, keep=t["render"]))
                                        return full, _cpu_audio(au)
                                    _full, au = memo(k, make_next) if memo else make_next()
                                    nwin = be.fx_windows(nplan["fx_windows"]) if nplan.get("fx_windows") else None
                                    if au is not None:
                                        yield nx["n"], au, core.held_seconds(nwin["spans"])[0] if nwin is not None else []
                                tried = []
                                for lender in lenders():
                                    laid, got = R.ambient_bed(sounds[-1], holes, ramp, lender[1:])
                                    if "none" not in got:
                                        sounds[-1], bed = laid, {"from_scene": lender[0], **got}
                                        break
                                    tried.append({"scene": lender[0], "none": got["none"],
                                                  **({"mute": True} if got.get("mute") else {})})
                                    if got.get("mute"):     # digital silence here: no neighbour would change that
                                        break
                                if "from_scene" not in bed and tried:
                                    bed = {**bed, "neighbours": tried}
                            trace("SUCCY_FX_BED " + json.dumps({"scene": sc["n"], "under_s": [[round(a, 3), round(b, 3)] for a, b in holes],
                                                                **bed}))
                        except Exception as e:  # her files are back already: only the bed is missing
                            print(f"[Succy H3] scene {sc['n']}: ⚠ no ambience laid under the effects ({type(e).__name__}: {e})")
            except Exception as e:                  # never a Collect stopped after the sampling: said, H3's sound as it came
                lend = False                        # where its effects are held is unknown
                print(f"[Succy H3] scene {sc['n']}: ⚠ her effect files NOT put back ({type(e).__name__}: {e})")
        if lend:
            before = (sc["n"], own, holes)
        if st.get("mix") and not _track_lays(ctx, sc, st):   # ours, under the kept frames (H3 never got it); D-683: the Audio Track lays its own
            secs = frames[-1].shape[0] / fps
            sounds[-1] = R.mix_under(sounds[-1], be.sound(st["ref"], float(st.get("start") or 0.0), secs, loop=True), secs)
        if sc.get("ping_pong"):                     # there and back, the sound backwards on the way back: it ends on frame 0
            frames[-1], sounds[-1] = turn_scene(frames[-1], sounds[-1], fps, int(sc["ping_pong"]))
    # D-720 (her 05/12, 4 h of Pass 2 lost at the glue: 30 decodes in float32 + 86.7 GB asked for the film): the film is
    # allocated once, at the first scene (no room = an error before 29 more decodes), and each scene goes into its place when
    # finished; frames[k] is its view there. Room for every keep and every ping pong's way back (a short decode keeps less).
    room = sum(int(sc["time"]["keep"]) + ((int(sc["time"]["keep"]) + int(sc["ping_pong"]) - 2) // int(sc["ping_pong"])
                                          if sc.get("ping_pong") else 0) for sc, _t in zip(scene_list, takes))
    film, at = None, 0
    pack = ctx.get("pack")              # D-724: nobody reads IMAGE: each scene packed to uint8 (a quarter of the RAM) into its place

    def place():
        nonlocal film, at
        f = frames[-1]
        if film is None:
            film = R.film_room(room, f, packed=bool(pack))
        b = at + int(f.shape[0])
        if pack:                        # the scene before goes to its packed place; this one stays float for the next seam / join
            film[at:b] = pack(f)
            if len(frames) > 1:
                a = at - int(frames[-2].shape[0])
                frames[-2] = film[a:at]
        else:
            film[at:b] = f
            frames[-1] = film[at:b]
        at = b
    for i, (sc, take) in enumerate(zip(scene_list, takes)):
        t = sc["time"]
        if phase:
            phase(f"Decoding {i + 1} / {len(takes)}")

        def make(take=take, t=t, n=sc["n"]):        # every frame the take rendered and its whole sound: one decode
            done.append(n)
            full, au = be.decode(take["latent"], dict(t, drop=0, keep=t["render"]))
            return full, _cpu_audio(au)
        full, audio = memo(i, make) if memo else make()
        n = int(t["drop"])
        if not (sc["attach"] == "Latent relay" and frames and n > 0):
            d = min(n, full.shape[0] - 1)           # the head after an anchor cut, as decode(t) cuts it
            kept = full[d:d + int(t["keep"])]
            if frames and sc["attach"] in ("Last frame", "Last frame + sound"):     # D-601: the Last frame seam measured too
                ctx.setdefault("seam", []).append({"scene": sc["n"], "attach": sc["attach"],
                                                   **_seam(frames[-1], full, d, sum(int(f.shape[0]) for f in frames))})
            frames.append(kept)
            sounds.append(R.tame_edges(R._cut_audio(audio, d / fps, kept.shape[0] / fps)))   # before her effects go back
            pre_rolls.append(None)                  # D-727: the head here is H3's start pop, not sound going on: 20 ms micro-fade
            finish(sc, d)
            place()
            continue
        n = min(n, full.shape[0] - 1)
        kept = full[n:n + int(t["keep"])]
        seam = _seam(frames[-1], full, n, sum(int(f.shape[0]) for f in frames))
        seam.update(_seam_sound(sounds[-1], frames[-1].shape[0], audio, n, fps))
        if scene_list[i-1]["time"].get("tail_drop"):
            kept = R.level_join(frames[-1], kept)
        frames.append(kept)
        sounds.append(R._cut_audio(audio, n / fps, kept.shape[0] / fps))
        pre_rolls.append(_pre_roll(audio, n))
        seam.update(b_sound_s=_sound_s(sounds[-1]), b_video_s=round(kept.shape[0] / fps, 3))
        _pinned_note(sc, be, seam, n)
        ctx.setdefault("seam", []).append({"scene": sc["n"], **seam, **({"rewind": True} if sc.get("rewind") else {})})
        finish(sc, n)
        place()
    if pack and frames:
        frames[-1] = film[at - int(frames[-1].shape[0]):at]
    ctx["scene_cuts"] = [int(f.shape[0]) for f in frames]
    if phase:
        phase("Gluing the film")
    fade = False
    if len(frames) > 1:
        bus_gain = float(ctunes["continuous_bed_bus"])
        if bus_gain > 0.0 and hasattr(R, "continuous_bed_bus") and not any(
                (sc.get("soundtrack") or (sc.get("plan") or {}).get("soundtrack") or {}).get(k)
                for sc in scene_list for k in ("lock", "mix")) and not any(_edit_sound(sc) for sc in scene_list):
            sounds = R.continuous_bed_bus(sounds, [sc.get("attach") or "New shot" for sc in scene_list], gain=bus_gain)
        fade = bool(ctunes["cut_crossfade"])
    film_audio = R.glue_audio(ctx["scene_cuts"], sounds, fade=fade, pre_rolls=pre_rolls if fade else None)
    return film[:at], _apply_original_track(frames, film_audio, scene_list, ctx, fps)


def _track_of(ctx):
    proj = ctx.get("project") if isinstance(ctx.get("project"), dict) else {}
    at = proj.get("audio_track")
    return at if isinstance(at, dict) else None


def _track_lays(ctx, sc, st):
    """D-683: True when the Audio Track lays this scene's soundtrack `st` in _apply_original_track: st IS this scene's Under
    (Shared) cut of the master, so the per-scene mix_under stays out or the piece would be heard twice. Audit 05: another
    soundtrack of the scene (her rain, BG Over) is mixed as before, the master under it."""
    at = _track_of(ctx)
    if not at or at.get("original_audio") is False:
        return False
    proj = ctx.get("project") if isinstance(ctx.get("project"), dict) else {}
    item = next((c for c in proj.get("cast") or () if c.get("id") == st.get("ref")), None)
    if not item or not item.get("from_track"):
        return False
    n = int(sc.get("n") or 0)
    return any(int(sl.get("scene_n") or 0) == n and sl.get("mode") == "Shared" and int(sl.get("index") or 0) == item.get("track_idx")
               for sl in at.get("slices") or ())


def _fit_channels(w, ch):
    return w[:, :ch] if w.shape[1] >= ch else w.repeat(1, ch, 1)[:, :ch]


def sample_of(frame_idx, sr, fps):
    """The sample a frame starts at: the one rounding of the film's time grid (scene boundaries and master reads alike)."""
    return round(frame_idx * sr / fps)


def _apply_original_track(frames, film_audio, scene_list, ctx, fps):
    """Lay the pristine master audio over the assembled film (D-680, D-683): Guide pieces REPLACE the take's sound, Under
    pieces go under it at their gain. D-693: every piece is read from its own cut's frame (start_f, snapped by the Director to
    the model's grid), so the film and the master never drift; fades only around skipped scenes; one peak check for the film."""
    atrack = _track_of(ctx)
    if not atrack or atrack.get("original_audio") is False or film_audio is None:
        return film_audio
    master_w = atrack.get("waveform")
    if master_w is None:
        return film_audio
    if not atrack.get("slices"):
        print("[Succy H3] ⚠ the master track is not laid: it has no cuts assigned (✂ Cut here on the Audio Track, then run again).")
        return film_audio
    here = {int(sc.get("n") or 0) for sc in scene_list}
    if abs(float(atrack.get("grid_fps") or 0.0) - fps) > 1e-6 or any(
            "start_f" not in sl for sl in atrack.get("slices") or () if sl.get("mode") != "Skip" and int(sl.get("scene_n") or 0) in here):
        print("[Succy H3] ⚠ the master track is not laid: its cuts are not on this film's frame grid (run the Director again).")
        return film_audio
    import torch
    out_sr = int(film_audio["sample_rate"])
    master_sr = int(atrack.get("sample_rate") or out_sr)
    out_w = film_audio["waveform"].clone()
    by_scene = {int(sl.get("scene_n") or 0): sl for sl in (atrack.get("slices") or ())}

    mw = master_w.float().cpu()
    while mw.ndim < 3:
        mw = mw.unsqueeze(0)
    mw = mw[:1]
    if master_sr != out_sr:
        try:
            import comfy.audio
            mw = comfy.audio.resample(mw, master_sr, out_sr)
        except Exception:
            n_new = max(1, int(round(mw.shape[-1] * out_sr / float(master_sr))))
            mw = torch.nn.functional.interpolate(mw, size=n_new, mode="linear", align_corners=False)
    mw = _fit_channels(mw, out_w.shape[1])

    a_origin = round(float(atrack["grid_origin_s"]) * out_sr)
    frame_end = 0
    for sc, fr in zip(scene_list, frames):
        a_out = sample_of(frame_end, out_sr, fps)
        frame_end += int(fr.shape[0])
        b_out = min(out_w.shape[-1], sample_of(frame_end, out_sr, fps))
        sl = by_scene.get(int(sc.get("n") or 0))
        if not sl or sl.get("mode") == "Skip" or b_out <= a_out or _edit_sound(sc):      # R45: no Under below the Edit's own sound
            continue
        want = b_out - a_out
        if int(fr.shape[0]) != sl["end_f"] - sl["start_f"]:
            print(f"[Succy H3] scene {sc.get('n')}: ⚠ the film has {int(fr.shape[0])} frames, its cut was snapped to "
                  f"{sl['end_f'] - sl['start_f']}: the master track is read from the cut's own start")
        a_src = a_origin + sample_of(sl["start_f"], out_sr, fps)     # from the cut's own frame: a scene never inherits another's error
        piece = mw[:, :, a_src:a_src + want].to(device=out_w.device, dtype=out_w.dtype)
        if piece.shape[-1] < want:
            piece = torch.nn.functional.pad(piece, (0, want - piece.shape[-1]))
        f_in = min(want, int(round(float(sl.get("fade_in_s") or 0.0) * out_sr)))
        f_out = min(want, int(round(float(sl.get("fade_out_s") or 0.0) * out_sr)))
        if f_in > 1 or f_out > 1:
            env = torch.ones(want, dtype=piece.dtype, device=piece.device)
            if f_in > 1:
                env[:f_in] = torch.linspace(0.0, 1.0, f_in, dtype=piece.dtype, device=piece.device)
            if f_out > 1:
                env[want - f_out:] = torch.minimum(env[want - f_out:], torch.linspace(1.0, 0.0, f_out, dtype=piece.dtype,
                                                                                      device=piece.device))
            piece = piece * env
        if sl.get("mode") == "Shared":
            out_w[:, :, a_out:b_out] = out_w[:, :, a_out:b_out] + piece * float(sl.get("gain", 0.5))
        else:
            out_w[:, :, a_out:b_out] = piece

    peak = float(out_w.abs().max()) if out_w.numel() else 0.0
    if peak > 1.0:
        out_w = out_w / peak
    return {"waveform": out_w, "sample_rate": out_sr}


def turn_scene(frames, sound, fps, speed=1):
    """D-601: one scene there and back (succy_image.film_turn: the turn frame once, the sound backwards on the way back, the
    way back at x1 / x2 / x3)."""
    from _succy_image import film_turn
    return film_turn(frames, sound, fps, ping_pong=True, audio_reverse=True, back_speed=speed)

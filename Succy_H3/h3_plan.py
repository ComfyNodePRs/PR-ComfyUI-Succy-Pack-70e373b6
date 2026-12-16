# ====================================================================== #
#  h3_plan.py — the H3 Director's brain, no ComfyUI inside (S4, D-391)   #
#  SPEC_H3 sec. 2-3 as pure functions over a JSON project:               #
#    resolve()  inherit / own (Succy_Director/director_project.py) over  #
#               H3's field table: slots, sampling, attach               #
#    timing()   seconds -> 17k+5 frames, the 22 transition frames        #
#    refs()     compact slots, the reserved Carry slot, the voice        #
#    compile()  @Name -> <Picture i> / <Video k> / <Audio j>             #
#    recipe()   everything that changes the result -> the take key       #
#    plan()     all of it + the REGOLE R1-R36 + the Preflight lines      #
#  The Run (S5) and the UI (S6) read the SAME plan: what you see is      #
#  what renders. Frame grid and slot limits come from h3_core only.      #
#  She remembers every take, darling, and exactly how she got it.       #
# ====================================================================== #
import hashlib                              # noqa: F401  (kept for the callers of P.hashlib)
import json
import math
import os
import re
import sys

try:                                        # imported by the node file (S5) or by the tests
    import h3_core as core
except ImportError:                         # pragma: no cover
    from . import h3_core as core           # type: ignore

# The neutral half (D-401, SPEC_DIRECTOR D2): the project, inherit / own, the take key. Same names as before, so h3_run /
# h3_ui / h3_takes / the tests keep reading them from here (P.new_project, P.canonical...).
_DIRECTOR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Succy_Director")
if _DIRECTOR not in sys.path:
    sys.path.insert(0, _DIRECTOR)
import director_project as project_mod      # noqa: E402
from director_project import (              # noqa: E402,F401
    VERSION, SOURCES, CAST_KINDS, NAME, HANDLE, _uid, new_project, add_cast, add_segment, set_own, set_inherit,
    cast_index, canonical, take_key, clip_role)
_ref, _note, _plural = project_mod.ref_of, project_mod.note, project_mod.plural
_media, _bare, _files, _find_take = project_mod.media, project_mod.bare, project_mod.files_of, project_mod.find_take

TRIM = 22                   # transition frames thrown away after an anchor (Stubelius, measured), SPEC 1.4 / H
LAST_FRAME_CUT = 1          # D-601 (hers): Last frame = the picture IS frame 0, only that twin is cut (TRIM = the old way, 22)
SOUND_TAIL_S = 2.0          # Last frame + sound: this much of seg n-1's sound anchored at frame 0
FX_GAP_S = 0.3   # D-572: a breath between the last line before an effect and the effect (director_llm.FX_GAP_S, same value)
FX_TAIL_S = 0.6  # D-572: an effect starts at least this long before the video ends
SOUND_TAIL_MATCH_CUT = True  # D-714 (her 05/12: Last frame + sound only, voices + echo as in D-554). D-574: fixed, NOT a knob for her (she asked them gone). D-553: True = the carried sound lasts exactly the cut (TRIM frames): nothing of seg n-1 is heard twice
PLUS_SOUND_ON_RELAY_TAIL = True  # D-715 ON for her run D (05/12 sera). (her test, one Run each way): True = Last frame + sound holds the relay's 22-frame VIDEO tail (not one picture) + the cut's sound as a guide (D-554's way, never pinned)
CARRY_FRAMES = 48           # Carry clip: seg n-1's last frames as the reserved Video 1
TRAINED_MAX = 362           # frames: past this H3 is "untested" (R29)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "limits.json"), encoding="utf-8") as _f:
    FAMILY_LIMITS = json.load(_f)
LIMITS = FAMILY_LIMITS["MiniMax H3"]      # the one table, also bundled into the Scene's face (dev/src/lib/cast-model.js)
def caps_of(family):
    """Unknown and legacy graphs keep the original video capabilities."""
    return FAMILY_LIMITS.get(family, LIMITS)["caps"] if isinstance(family, str) else LIMITS["caps"]


AUDIO_REF_MAX_S = LIMITS["audio_total_s"]   # D-573: official MiniMax-H3 README (Ref2VA): at most 3 audios, each 2-15 s, 15 s in all (R37)
AUDIO_REF_MIN_S = LIMITS["audio_min_s"]
_VOCAL_SOUND = re.compile(r"\b(?:" + LIMITS["vocal_sounds"] + r")\b", re.I)
TAKES_CAP = 12              # takes per segment (the chosen one never leaves), D-390 F
TURBO_STEPS = 6

MODES = ("Reference", "First / Last", "Text only")
ATTACHES = ("New shot", "Last frame", "Last frame + sound", "Carry clip", "Latent relay")
ANCHORED = ("Last frame", "Last frame + sound", "Latent relay")
SOUNDED = ("Last frame + sound", "Latent relay")
FALLBACK_ATTACH = "Last frame + sound"      # D-390 B: where an Attach that can't work here falls back (and says so)
SLOT = {"image": "pic", "video": "vid", "audio": "snd"}
EDIT_WHY = "an Edit source clip starts the video on its own first frame (Reference, New shot, no First / Last frames)."
EDIT_SOUND_WHY = "the Edit source's ♪ is this scene's only sound. Switch its ♪ off to use the others."
TRACK_SOUND_WHY = "the Audio Track (Exclusive) is this scene's only sound, the Edit source's ♪ is not used."

# Every field of a segment: (where an inherited value comes from, default). prev = the segment before (seg 1: the project
# defaults), project = the project itself, seed = base + n, flow = the segment before but carried on (the soundtrack's next
# slice), None = never inherited (it belongs to that segment). Slot fields (pic1.., vid1.., snd1..) are added by _fields().
BASE_FIELDS = {
    "mode": ("prev", "Reference"), "attach": ("prev", "Latent relay"), "prompt_source": ("prev", "Text"),
    "prompt": ("prev", ""), "negative": ("prev", ""), "ref_size": ("prev", "match"),
    "first_frame": (None, None), "last_frame": (None, None),
    "voice": ("prev", None), "soundtrack": ("flow", None), "duration": ("prev", 5.0), "size": ("project", None),
    "model": ("prev", ""), "loras": ("prev", []), "turbo": ("prev", ""),
    "steps": ("prev", 20), "cfg": ("prev", 1.0), "sampler": ("prev", "res_multistep"), "scheduler": ("prev", "simple"),
    "shift_video": ("prev", 12.0), "shift_audio": ("prev", 3.0), "seed": ("seed", None),
    "label": (None, ""), "note": (None, ""),
}
TAG = re.compile(r"<(Picture|Video|Audio) (\d+)>")
VISUAL_RELATION = r"(?:fully_preserved|partially_preserved|attribute_transfer|weak_reference)\b"
NOUN = {"Picture": "picture", "Video": "video", "Audio": "sound"}


# ---------------------------------------------------------------- H3's field table ---------------------------------------------

TRACK_MIX = False   # D-524 (hers): the track goes to H3 as <Audio N> (D-466). True = D-522, the Collect mixes it (off)

def _fields(c=None):
    c = c or core.contract()
    out = dict(BASE_FIELDS)
    for kind, pre in SLOT.items():
        for i in range(1, c["slots"][kind] + 1):
            out[f"{pre}{i}"] = ("prev", None)
    return out


# ---------------------------------------------------------------- inherit / own ----------------------------------------------
def resolve(project, c=None):
    """Every segment's effective values over H3's field table (director_project.resolve does the inheriting)."""
    return project_mod.resolve(project, _fields(c))


# ---------------------------------------------------------------- time ------------------------------------------------------
def timing(duration, anchored, cut=None):
    """The seconds she wants to SEE -> what is rendered. keep = her seconds in frames. Everything cut goes from the HEAD, so a
    take always ends on its last rendered frame (the next segment continues from exactly what she sees), D-392.
    After an anchor (Last frame, Latent relay) the first TRIM frames repeat / settle what came before and are cut: EXACTLY
    those, nothing more, or the join skips frames (D-394, seen live: 4 s cut 28 frames, 6 too many). So an anchored keep is
    rounded to a multiple of 17: TRIM + 17k = a valid H3 length (22 + 17k = 17(k+1) + 5).
    D-601: `cut` = the frames thrown away after the anchor (TRIM by default; Last frame = LAST_FRAME_CUT, the picture's twin):
    keep is rounded so that cut + keep is a valid H3 length, then exactly `cut` frames go."""
    fps = core.const("FPS")
    keep = max(1, int(round(float(duration) * fps)))
    overlap = (TRIM if cut is None else int(cut)) if anchored else 0
    if anchored:
        r = (5 - overlap) % 17                      # keep + overlap = 17k + 5
        keep = r + 17 * max(0 if r else 1, int(round((keep - r) / 17.0)))
        keep = keep if keep >= 4 else keep + 17
    render = core.align_frame_count(max(5, keep + overlap))
    return {"keep": keep, "render": render, "overlap": overlap, "drop": render - keep, "keep_s": keep / fps,
            "render_s": render / fps}


def edit_timing(video_s):
    """D-749: a scene with an Edit source lasts as long as the clip -> (timing, why not). keep = the clip's own frames at 24 fps,
    render = the next 17k + 5, nothing cut from the head: frame 0 of the take is frame 0 of the clip. The frames past the clip
    (tail_drop: the clip's last picture held, h3_render.edit_clip) are cut from the end. video_s = the clip's seconds after its
    trim (director_media.video_length), None = not readable. why = the block's words when H3 cannot make it."""
    fps = core.const("FPS")
    if video_s is None:
        return None, "its length cannot be read, so the scene has no duration. Use another file, or set it to Ref."
    keep = int(round(float(video_s) * fps))
    if keep < 5:
        return None, f"too short: {_plural(keep, 'frame')} at {fps:g} fps, H3 needs at least 5."
    render = core.align_frame_count(keep)
    if render > TRAINED_MAX:
        return None, f"too long: {float(video_s):.2f} s, H3 takes {TRAINED_MAX / fps:.2f} s at most. Trim the clip."
    return {"keep": keep, "render": render, "overlap": 0, "drop": 0, "keep_s": keep / fps, "render_s": render / fps, "edit": True,
            **({"tail_drop": render - keep} if render > keep else {})}, None


def hands_tail(t):
    """Can this take hand its last kept frames on still latent (the next scene's Latent relay)? They must end on H3's 17k + 5
    grid: an Edit source ends where the clip ends, so only when no held frame was added (D-749)."""
    return t["render"] >= TRIM and not (t.get("edit") and t.get("tail_drop"))


def longest_s(attach, limit_s):
    """The most seconds a scene can ask without RENDERING past limit_s (and past the reference audio budget): the highest valid
    frame count inside it (core.trim_clip, 17k + 5), less the head an anchored Attach holds. attach = "New shot" when nothing is
    before the scene."""
    fps = core.const("FPS")
    held = (LAST_FRAME_CUT if attach == "Last frame" else TRIM) if attach in ANCHORED else 0
    return (core.trim_clip(int(min(limit_s, AUDIO_REF_MAX_S) * fps)) - held) / fps


def sound_tail_s():
    """D-553: seconds of seg n-1's sound anchored at frame 0 by Last frame + sound. 2.0 s against a 0.92 s cut left ~1.1 s of the
    scene before INSIDE the kept scene (her Run: the echo of "short", Succubus mouthing huudis's "perfect skin"). With the switch
    on, the borrowed sound ends where the cut ends: what came before is felt, never heard again."""
    return TRIM / core.const("FPS") if SOUND_TAIL_MATCH_CUT else SOUND_TAIL_S


def _s(x):
    return f"{x:.1f}"


# ---------------------------------------------------------------- slots and tags -------------------------------------------
def _video_sound(v, item):
    want = v.get("sound", True) if isinstance(v, dict) else True
    return bool(want and item and item.get("has_sound"))


def edit_slots(vals, c):
    """The video slots of a segment set to Edit source (R38: one at most)."""
    return [i for i in range(1, c["slots"]["video"] + 1) if _ref(vals.get(f"vid{i}")) and clip_role(vals.get(f"vid{i}")) == "edit"]


def refs(vals, by_id, mode, attach, c=None, prev_n=None, *, sync=False, edit_sound=False):
    """The references of a segment in the core's tag order -> [{kind, tag, ref, k, sound_tag?, carry?}] + counts.
    Slots are compact (an emptied slot makes the next ones move up, as the core does). Carry clip = reserved Video 1;
    the voice = the first standalone sound. Not in Reference mode = no references at all (R7 / R8).
    edit_sound (R45) = the Edit source's own sound is the only one."""
    c = c or core.contract()
    items, n_audio = [], 0
    if mode != "Reference":
        return items, {"image": 0, "video": 0, "audio": 0, "audio_tags": 0}
    pics = [(_ref(vals.get(f"pic{i}")), None) for i in range(1, c["slots"]["image"] + 1)]
    vids = [(_ref(vals.get(f"vid{i}")), vals.get(f"vid{i}")) for i in range(1, c["slots"]["video"] + 1)]
    snds = [_ref(vals.get(f"snd{i}")) for i in range(1, c["slots"]["audio"] + 1)]
    for i, (r, _) in enumerate([p for p in pics if p[0]], 1):
        items.append({"kind": "image", "tag": f"<Picture {i}>", "ref": r[0], "k": r[1]})
    videos = [{"carry": True}] if attach == "Carry clip" else []
    videos += [{"ref": r[0], "k": r[1], "raw": raw} for r, raw in vids if r]
    for i, v in enumerate(videos, 1):
        it = {"kind": "video", "tag": f"<Video {i}>"}
        if v.get("carry"):
            it.update(carry=True, ref=None, k=None, upstream_n=prev_n)
            sound = True
        else:
            it.update(ref=v["ref"], k=v["k"])
            raw = v["raw"] if isinstance(v["raw"], dict) else {}
            if raw.get("origin") == "cast":
                it["origin"] = "cast"
            if clip_role(raw) == "edit":
                it["clip_role"] = "edit"
            elif raw.get("intent"):
                it["intent"] = raw["intent"]
            sound = not sync and _video_sound(v["raw"], by_id.get(v["ref"])) and (not edit_sound or it.get("clip_role") == "edit")
        if sound:
            n_audio += 1
            it["sound_tag"] = f"<Audio {n_audio}>"
        items.append(it)
    sounds = [r for r in snds if r]
    voice = _ref(vals.get("voice"))
    if voice:
        vitem = by_id.get(voice[0])
        if vitem and vitem.get("kind") == "person" and vitem.get("voice"):     # a person's voice = her sound item
            voice = (vitem["voice"], None)
        sounds = [voice] + [s for s in sounds if s[0] != voice[0]]
    if edit_sound:
        sounds = []
    cast_voices = {p["voice"] for p in by_id.values() if project_mod.actor(p) and p.get("voice")}   # D-740: a thing's sound is no voice
    for r in sounds:
        n_audio += 1
        items.append({"kind": "audio", "tag": f"<Audio {n_audio}>", "ref": r[0], "k": r[1], "voice": r[0] in cast_voices,
                      **({"fx": True} if (by_id.get(r[0]) or {}).get("fx") else {}),
                      **({"inspired": True} if (by_id.get(r[0]) or {}).get("inspired") else {})})
    counts = {"image": sum(i["kind"] == "image" for i in items), "video": sum(i["kind"] == "video" for i in items),
              "audio": sum(i["kind"] == "audio" for i in items), "audio_tags": n_audio}
    return items, counts


def frames_tags(vals, anchor=False):
    """First / Last mode: first = <Picture 1>, last = <Picture 2> (or <Picture 1> when there is no first), as the core writes.
    anchor = the Attach puts seg n-1's last frame in as the first frame (R10, Last frame / + sound with no first frame of her
    own): the core then HAS a first, so the last frame is <Picture 2> (D-401: before this the plan called it <Picture 1>)."""
    out, i = [], 0
    for f in ("first_frame", "last_frame"):
        if vals.get(f) is not None:
            i += 1
            out.append({"kind": "image", "tag": f"<Picture {i}>", "ref": (_ref(vals[f]) or (None, None))[0],
                        "k": (_ref(vals[f]) or (None, None))[1], "frame": f})
        elif f == "first_frame" and anchor:
            i += 1
            out.append({"kind": "image", "tag": "<Picture 1>", "ref": None, "k": None, "frame": f, "anchor": True})
    return out


def has_dialogue(text):
    """A <d> with words in it (the guide's own <d>...</d> is not a line)."""
    return any(re.sub(r"(?:\.{2,}|…+)", "", re.sub(r"\[[^\]]+\]", "", body)).strip()
               for body in re.findall(r"<d>(.*?)</d>", str(text or ""), re.S | re.I))


def first_line_untimed(text):
    """D-727: the first <d> with words has no "At MM:SS" before it in its shot = it starts at the scene's head."""
    text = str(text or "")
    for m in re.finditer(r"<d>(.*?)</d>", text, re.S | re.I):
        if re.sub(r"(?:\.{2,}|…+)", "", re.sub(r"\[[^\]]+\]", "", m.group(1))).strip():
            before = text[:m.start()]
            shot = max(before.rfind("[Shot "), before.rfind("detailed_description:"))
            # her Run 10/12, scene 7: "<Subject 1> (S1) says <d>...</d> at 00:01.400, her voice soft" is timed too
            return not (re.search(r"\bAt\s+\d+:\d", before[max(0, shot):], re.I)
                        or re.match(r"\s*,?\s*at\s+\d+:\d", text[m.end():], re.I))
    return False


def silent_voices(text, refs):
    """The voice samples a written prompt leaves silent -> those refs. The Bridge takes them out of H3, R37 does not count them.
    A voice sample is only a timbre cue, but H3 can play it as scene audio: keep the samples of the people who have a line.
    The definition line "<Audio N> is the voice-timbre reference for <Subject M> (Sk)" names the owner; a line is theirs when its
    sentence names <Subject M> or (Sk)."""
    text = str(text or "")
    owners = {m.group(1): {g for g in m.groups()[1:] if g} for m in re.finditer(r"(<Audio\s+\d+>) is the voice-timbre reference for (<Subject\s+\d+>)(?: \((S\d+)\))?", text)}
    speakers, unnamed = set(), False
    for m in re.finditer(r"<d>(.*?)</d>", text, re.S | re.I):
        if re.sub(r"(?:\.{2,}|…+)", "", re.sub(r"\[[^\]]+\]", "", m.group(1))).strip():
            sentence = re.split(r"(?<=[.!?])\s+|\n|</d>", text[:m.start()])[-1]
            # the (Sk) mark is the speaker; the other <Subject M> of the sentence may only be looked at (07/12, her scene 1)
            named = re.findall(r"\(S\d+\)", sentence) or re.findall(r"<Subject\s+\d+>", sentence)
            speakers.update(named)
            unnamed = unnamed or not named
    # D-730 (her scene 10, 07/12): a moan is his when the sentence marks him (Sk), even if it ends in her hands; the summary
    # retells the whole scene and names everybody, so it moans for nobody. Follow-up pronoun sentences ("His lips part and
    # he moans") inside detailed_description resolve via matching gender or sole preceding <Subject N>.
    sub_sex = {}
    for m in re.finditer(r"^\s*(<Subject\s+\d+>)\s+is\b(.*)$", text, re.I | re.M):
        desc = m.group(2)
        has_m = bool(re.search(r"\b(?:male|man|boy)\b", desc, re.I))
        has_f = bool(re.search(r"\b(?:female|woman|girl)\b", desc, re.I))
        if has_m and not has_f:
            sub_sex[m.group(1)] = "m"
        elif has_f and not has_m:
            sub_sex[m.group(1)] = "f"
    sec, prev_subs, last_by_sex = "", [], {}
    sec_hdr = re.compile(r"^\s*(subject_definitions|summary|retention_analysis|detailed_description|"
                         r"integrated_multimodal_description|overall_soundscape|non_diegetic_music)\s*:", re.I)
    def_line = re.compile(r"^\s*(?:<(?:Subject|Audio)\s+\d+>\s*(?:is\b|:)|Preserve\b|Do not copy\b|Voice characteristics\b)")
    for raw_line in text.splitlines():
        hm = sec_hdr.match(raw_line)
        if hm:
            sec = hm.group(1).lower()
        elif sec == "summary" and re.match(r"\s*\[Shot\s+\d+\]", raw_line):
            sec = ""                    # a text with no detailed_description: header: its shots are the story, not the summary
        if sec == "summary" or def_line.match(raw_line):
            continue
        in_story = sec in ("", "detailed_description", "integrated_multimodal_description")
        # a line's words are no sound and its </d> ends the sentence: "(S1) says <d>Hi.</d> A laugh escapes from <Subject 2>"
        for sentence in re.split(r"(?<=[.!?])\s+|(?<=</d>)", re.sub(r"<d>.*?</d>", "<d></d>", raw_line, flags=re.I)):
            if not sentence.strip():
                continue
            cur_subs = re.findall(r"<Subject\s+\d+>", sentence)
            if in_story:
                speakers.update(re.findall(r"\(S\d+\)", sentence))       # D-742: the compiler marks only a vocal event (S): it is hers
            if _VOCAL_SOUND.search(sentence):
                direct = re.findall(r"\(S\d+\)", sentence) or cur_subs
                if direct:
                    speakers.update(direct)
                elif in_story:
                    has_m = bool(re.search(r"\b(?:he|him|his|himself)\b", sentence, re.I))
                    has_f = bool(re.search(r"\b(?:she|her|hers|herself)\b", sentence, re.I))
                    want_g = "m" if (has_m and not has_f) else ("f" if (has_f and not has_m) else None)
                    picked = None
                    if want_g:
                        for sub in reversed(prev_subs):
                            if sub_sex.get(sub) == want_g:
                                picked = sub
                                break
                        if picked is None:
                            picked = last_by_sex.get(want_g)
                    elif len(set(prev_subs)) == 1:
                        picked = prev_subs[0]
                    if picked:
                        speakers.add(picked)
                    elif want_g:
                        # the definitions say no sex, or both are one sex: the people of the sentence before keep their
                        # voices (a sample too many is a timbre cue; one too few gives the moan to nobody)
                        speakers.update(sub for sub in prev_subs if sub not in sub_sex)
            if in_story and cur_subs:
                prev_subs = cur_subs
                for sub in cur_subs:
                    if sub in sub_sex:
                        last_by_sex[sub_sex[sub]] = sub
    speakers = {s.strip("()") for s in speakers}
    nobody = not has_dialogue(text) and not speakers
    # a text that already binds its voices but never names this one: it would reach H3 nameless and lend its timbre to
    # whoever shouts, so out it goes
    unbound = bool(owners)
    return [it for it in refs if it.get("kind") == "audio" and ((it.get("voice") and (nobody or unbound and it.get("tag") not in text))
            or (it.get("tag") in owners and not unnamed and not owners[it["tag"]] & speakers))]


def audio_seconds(item, track, scene_s):
    """The seconds of one audio reference H3 gets (h3_render.conditioning), None = the file's length is unknown. The track is
    looped (BG) or padded with silence (FX) to the whole render; any other sound is its own window, cut to the render."""
    dur = item.get("dur_s", item.get("row_s"))
    if dur is None:
        return None
    if track:
        return scene_s
    end = item.get("out_s")
    return min(scene_s, float(dur if end is None else end) - float(item.get("in_s") or 0.0))


def audio_budget(lengths):
    """D-573: the seconds of each audio reference H3 gets -> None, or (rule, text) when the official Ref2VA budget is broken
    (each 2-15 s, 15 s in all). lengths = audio_seconds of each: 3 long files on a 6 s scene = 18 s. Measured and said, nothing cut:
    whether H3 minds it is her Run's question."""
    ls = [float(x) for x in lengths if x is not None]
    over = sum(ls) > AUDIO_REF_MAX_S + 0.01
    short = [x for x in ls if x < AUDIO_REF_MIN_S - 0.01]
    if not over and not short:
        return None
    bits = ([f"{sum(ls):.1f} s in all (H3 takes {AUDIO_REF_MAX_S:g} s at most)"] if over else []) + \
           ([f"{len(short)} under {AUDIO_REF_MIN_S:g} s ({', '.join(f'{x:.1f}' for x in short)} s)"] if short else [])
    advice = (["Fewer voices in this scene, or a shorter scene."] if over else []) + (["Use a longer file or scene."] if short else [])
    return "R37", "Reference audio: " + "; ".join(bits) + ". " + " ".join(advice)


def protect_words(text):
    """Hold literal dialogue and displayed text outside tag substitutions. — Succubus"""
    saved = []
    prefix = "\ue000"
    while prefix in text:
        prefix += "\ue000"
    def hold(m):
        saved.append(m[0])
        return f"{prefix}{len(saved)-1}\ue001"
    masked = re.sub(r'(?is)<d>.*?</d>|"[^"]*"|“[^”]*”|«[^»]*»', hold, text)
    def restore(value):
        return re.sub(re.escape(prefix) + r"(\d+)\ue001", lambda m: saved[int(m[1])], value)
    return masked, restore


def compile_prompt(text, items, by_name, by_id, mode, depth=0):
    """@Name -> the tag of what this segment loaded. -> (compiled text, notices). @@ = a literal @. A raw <Picture 3> is kept
    as written (always allowed) and only checked. @Anna = Anna's 1st image, @Anna.2 = her 2nd, @Anna.voice = her voice,
    @Clip.sound = the clip's own soundtrack, @Saved = a saved prompt's text."""
    notes = []
    text, restore = protect_words(text or "")
    text = text.replace("@@", "\x00")
    pics = {(i["ref"], i.get("k")): i["tag"] for i in items if i["kind"] == "image" and i.get("ref")}
    vids = {i["ref"]: i for i in items if i["kind"] == "video" and i.get("ref")}
    auds = {i["ref"]: i["tag"] for i in items if i["kind"] == "audio"}

    aliases = project_mod.video_aliases(items, by_id)

    def swap(m):
        name, suffix = m.group(1), m.group(2)
        alias = "@" + name.lower()
        if alias in aliases:
            if suffix != "sound":
                return aliases[alias]
            sound = next((r.get("sound_tag") for r in vids.values() if r["tag"] == aliases[alias]), None)
            if sound:
                return sound
        item = by_name.get(name.lower())
        if item is None and alias.removesuffix("_audio") in aliases:        # a clip that is here with its pictures only (♪ off, R45, Sync)
            notes.append(_note("R17", "warn", "prompt", f"@{name}: that clip's sound is not used in this segment; written as plain text."))
            return name
        if item is None:
            notes.append(_note("R17", "block", "prompt", f"@{name} is not in the Cast."))
            return m.group(0)
        kind, uid, tag = item["kind"], item["id"], None
        if kind == "prompt":
            if depth >= 3:
                notes.append(_note("R17", "warn", "prompt", f"@{name}: saved prompts nest 3 deep at most."))
                return ""
            sub, more = compile_prompt(item.get("text", ""), items, by_name, by_id, mode, depth + 1)
            notes.extend(more)
            return sub.replace("@", "\x00")
        if kind == "look":
            notes.append(_note("R17", "warn", "prompt", f"@{name} is a look: it works without being named."))
            return item["name"]
        if kind == "person" and suffix == "voice":
            tag = auds.get(item.get("voice"))
        elif kind == "person":
            k = int(suffix) if suffix and suffix.isdigit() else 1
            tag = pics.get((uid, k)) or (pics.get((uid, None)) if k == 1 else None)
        elif kind == "image":
            tag = pics.get((uid, None))
        elif kind == "clip" and suffix == "sound":
            tag = (vids.get(uid) or {}).get("sound_tag")
        elif kind == "clip":
            tag = (vids.get(uid) or {}).get("tag") or pics.get((uid, None))
        elif kind == "sound":
            tag = auds.get(uid)
        if tag is None:
            where = "this segment uses no references" if mode == "Text only" else "it is not loaded in this segment"
            notes.append(_note("R17", "warn", "prompt", f"@{m.group(0)[1:]}: {where}; written as plain text."))
            return item["name"]
        return tag

    out = HANDLE.sub(swap, text).replace("\x00", "@")
    if depth == 0:
        have = {"Picture": sum(i["kind"] == "image" for i in items), "Video": sum(i["kind"] == "video" for i in items),
                "Audio": sum(1 for i in items if i["kind"] == "audio" or i.get("sound_tag"))}
        for t, num in sorted({(m.group(1), int(m.group(2))) for m in TAG.finditer(out)}):
            if num > have[t]:
                notes.append(_note("R17", "warn", "prompt",
                                   f"The prompt names <{t} {num}>, this segment has {_plural(have[t], NOUN[t])}."))
        named = set(TAG.findall(out))
        for i in items:
            for key in ("tag", "sound_tag"):
                tag = i.get(key)
                if tag and i.get("frame") is None and tuple(TAG.match(tag).groups()) not in named:
                    notes.append(_note("R18", "info", "prompt", f"{tag} is loaded but the prompt never names it."))
    return restore(out), notes


# ---------------------------------------------------------------- the take key ----------------------------------------------
def recipe(r, vals, eff, items, compiled, by_id, upstream, wired=""):
    """EVERYTHING that changes the result, nothing that doesn't (label, note, names). Same recipe = same take = no new Run."""
    refs_out = []
    for i in items:
        if i.get("carry"):
            refs_out.append({"kind": "video", "carry": upstream, "sound": True})
        elif i.get("anchor"):                   # seg n-1's last frame: the upstream key already says which one
            refs_out.append({"kind": "image", "frame": i["frame"], "anchor": True})
        else:
            m = _media(by_id.get(i["ref"]), i.get("k"), by_id) or {"hash": f"missing:{i['ref']}"}
            refs_out.append({"kind": i["kind"], **m, **({"sound": True} if i.get("sound_tag") else {}),
                             **({"frame": i["frame"]} if i.get("frame") else {}),
                             **({"clip_role": "edit"} if i.get("clip_role") == "edit" else {})})
    sz = vals["size"]
    rec = {"v": VERSION, "node": eff["node"], "mode": eff["mode"], "model": vals["model"],
           "loras": [[str(a), float(b)] for a, b in (vals.get("loras") or [])], "turbo": vals.get("turbo") or "",
           "prompt": compiled, "negative": vals["negative"] if eff["cfg"] > 1 else "",
           "refs": refs_out, "ref_size": vals["ref_size"] if eff["mode"] == "Reference" else "",
           "guides": [], "soundtrack": _bare(eff["soundtrack"]),     # `guides` always empty: the keys of her kept takes stay
           "size": [int(sz["w"]), int(sz["h"])], "frames": eff["time"]["render"], "keep": eff["time"]["keep"],
           "overlap": eff["time"]["overlap"], "steps": eff["steps"], "cfg": eff["cfg"], "sampler": vals["sampler"],
           "scheduler": vals["scheduler"], "shift": [float(vals["shift_video"]), float(vals["shift_audio"])],
           "seed": int(vals["seed"]), "attach": eff["attach"], "upstream": upstream}
    if eff["time"].get("edit"):                  # D-749: cut from the tail, the clip held to the render: never a take made before
        rec["edit_frames"] = eff["time"]["keep"]
    if eff.get("fx_windows"):
        rec["fx_windows"] = [_bare(w) for w in eff["fx_windows"]]
    if wired:                                   # the models on the wires (h3_render.fingerprint): a new UNET = new takes
        rec["wired"] = wired
    return rec


def _fx_follow(windows, t, drop_s, notes):
    """Several effects of one story: one with lines between it and an earlier one waits until that one's window is over, then
    for those lines (counted from the earlier effect's end, not as if it took no time: D-572 again)."""
    done = []
    for w in sorted((w for w in windows if w.get("in_story") and w.get("hit_s") is not None),
                    key=lambda w: (w["lead"], w["hit_s"])):
        before = [p for p in done if p["lead"] < w["lead"]]
        if before:
            p = max(before, key=lambda p: p["hit_s"] + p["end"] - p["onset"])
            over = p["hit_s"] + max(0.0, p["end"] - p["onset"]) + core.FX_AFTER_S + core.FX_RAMP_S
            w["after_s"] = round(over, 3)
            floor = over + w["lead"] - p["lead"] + FX_GAP_S
            if floor > w["hit_s"] + 1e-3:
                frm, pad, hit = _fx_place(w["start"], w["onset"], w["lead"], t, drop_s, notes, floor)
                w.update({"from": round(frm, 4), "pad": round(pad, 4), "len": round(t["render_s"] - pad, 4), "hit_s": hit})
        done.append(w)


def _fx_place(start, onset, lead, t, drop_s, notes, floor=0.0):
    """Where an effect goes on the render clock -> (read the file from, silence before it, the second it is heard).
    D-572 (her scene 2, 18/11: the file's fart at 1.25 s landed at 2.17 s, over huudis' line, and H3 made a second one where
    the text put the push): the effect lands after the lines before its `#`, plus a breath, never EARLIER than the file
    itself would put it (a `#` with no line before it keeps the file's moment)."""
    own = drop_s + max(0.0, float(onset) - float(start))
    hit = max(own, drop_s + float(lead) + FX_GAP_S, floor) if float(lead) > 0 else own
    end = t["keep_s"] if t.get("edit") else t["render_s"]     # D-749: an Edit scene is seen up to the clip's end
    last = end - FX_TAIL_S
    if float(lead) > 0 and hit > last:    # the file's own moment is never moved
        notes.append(_note("fit", "warn", "soundtrack", f"the sound effect should start at {hit:.2f} s (after the lines before "
                                                         f"it) but the video ends at {end:.2f} s: it starts at "
                                                         f"{max(drop_s, last):.2f} s. Make the scene longer."))
        hit = max(drop_s, last)
    shift = hit - (float(onset) - float(start))     # the file is read from `start`
    return start + max(0.0, -shift), max(0.0, shift), round(hit, 3)


# ---------------------------------------------------------------- the plan ---------------------------------------------------
def _model_kind(model):
    m = (model or "").lower()
    fl, ref, hyb = "fl2va" in m, "ref2va" in m, "hybrid" in m
    if hyb or (fl and ref):
        return "hybrid"
    return "fl2va" if fl else ("ref2va" if ref else "")


def _state(states, key, on=True, show=True, why=None, value=None, rule=None):
    states[key] = {"show": show, "on": on, "why": why, "value": value, "rule": rule}


def edit_canvas(sources, budget):
    """D-757. One pass-1 canvas for Collect. MP off uses the first measured Edit's area.
    The Bridge supplies its ordinary, already snapped manual size. Mirror in scene-preflight.js.
    """
    if not sources or budget.get("enabled") is False:
        return None
    match = not budget.get("override")
    size = budget.get("manual")
    area = (budget.get("megapixels") or 0) * 1_000_000
    scale = budget.get("scale_by") or 1
    notes, first = [], None
    for n, src in sources:
        w, h = src.get("w", src.get("width")), src.get("h", src.get("height"))
        if not all(type(d) in (float, int) and 1 <= d <= 2**31 for d in (w, h)):
            if budget.get("measured"):
                notes.append(_note("R42", "warn", "size", f"Scene {n}: unreadable Edit dimensions. Using the film size."))
            continue
        if not match:
            if size and w * size["h"] != h * size["w"]:
                medium = "picture" if src.get("kind") == "image" else "clip"
                ratio = math.floor(w / h * 100 + 0.5) / 100
                notes.append(_note("R43", "warn", "size",
                                   f"Scene {n}: {medium} {ratio:.2f}:1 → render {size['w']}×{size['h']}. H3 will reframe/crop."))
            continue
        area = area or w * h
        factor = math.sqrt(area / (w * h)) * scale
        cw, ch = (max(1, math.floor(d * factor / 32 + 0.5)) * 32 for d in (w, h))
        if first is None:
            size, first = {"w": cw, "h": ch}, n
        elif size != {"w": cw, "h": ch}:
            notes.append(_note("R44", "block", "size",
                               f"Match Edit needs one film size. Scene {first} needs {size['w']}×{size['h']}, "
                               f"scene {n} needs {cw}×{ch}. Choose a common preset or Custom on the Bridge."))
    return {"match": match, "size": size if first or not match or budget.get("measured") else None, "notes": notes}


def preflight(facts, c=None):
    """D-755. Resolve ordered VideoUses before assigning slots. Only facts, no files, project or model calls.
    Missing video_s = not yet measured. Explicit None = measured but unreadable.
    """
    cap = (c or core.FALLBACK)["slots"]["video"]
    n = facts.get("n", 1)
    prev = facts.get("has_prev", n > 1)
    pn = n - 1
    states, notes = {}, []
    media = facts.get("media") or {}
    videos = [v for v in facts.get("videos") or [] if v.get("send", True)]
    edits = [v for v in videos if v["role"] == "edit"]
    edit = edits[0] if edits else None
    eid = edit["media_id"] if edit else None
    src = media.get(eid) or {}
    if len(edits) > 1:
        notes.append(_note("R38", "block", "refs", f"{len(edits)} clips are Edit source: a scene edits one video. "
                                                   "Set the others to Reference."))
    elif edit and len(videos) > cap:
        notes.append(_note("R12", "block", "refs", f"Edit source with {len(videos)} videos exceeds the {cap} slots. Switch off a clip."))

    want = facts.get("attach")
    attach = want if prev and want in ATTACHES else "New shot"
    first, last = facts.get("first_frame"), facts.get("last_frame")
    # Keep the historical auto selection in fields, even when R39 masks it.
    if attach in ANCHORED and not edit:
        first = None
    origin = facts.get("track_origin", "none")
    allow_flow = not edit and origin != "skip"
    sync = bool(facts.get("sync") and (origin != "flow" or allow_flow))
    mode = facts.get("mode") or "auto"
    if mode == "auto":
        mode = ("First / Last" if first or last else "Reference" if videos or sync or facts.get("has_other_refs")
                else "Text only")
    field_mode = mode
    if sync:
        mode = "First / Last" if first else "Reference"
    if edit:
        for option in MODES[1:]:
            _state(states, "mode:" + option, False, why=EDIT_WHY, value="Reference", rule="R39")
        if field_mode != "Reference":
            notes.append(_note("R39", "info", "mode", f"{field_mode} is kept for later: {EDIT_WHY}"))
        mode = "Reference"
    mk = _model_kind(facts.get("model"))
    if mk == "fl2va":
        _state(states, "mode:Reference", False, why="This model is First / Last only. Pick a ref2va or hybrid model.",
               value=mode, rule="R23")
    elif mk == "ref2va":
        _state(states, "mode:First / Last", False, why="This model has no First / Last. Pick an fl2va or hybrid model.",
               value=mode, rule="R24")
    conflict = states.get("mode:" + mode)
    if conflict:
        notes.append(_note(conflict["rule"], "block", "mode", conflict["why"]))

    off = {}
    if not prev:
        _state(states, "attach", show=False, value="New shot", rule="R1")
    elif edit:
        off = {a: ("R39", EDIT_WHY) for a in ATTACHES[1:]}
        _state(states, "attach", False, why=EDIT_WHY, value="New shot", rule="R39")
        if attach != "New shot":
            notes.append(_note("R39", "info", "attach", f"{want} is kept for later: {EDIT_WHY}"))
        attach = "New shot"
    else:
        ps, size = facts.get("prev_size"), facts.get("size")
        if facts.get("start_from"):
            off["Latent relay"] = ("R3", "The start clip has no saved latent tail. Pick Last frame.")
        elif ps and size and (ps["w"], ps["h"]) != (size["w"], size["h"]):
            off["Latent relay"] = ("R2", f"Latent relay needs the same size as seg {pn} ({ps['w']}×{ps['h']}). "
                                         "Pick Last frame, or match the size.")
        elif facts.get("prev_has_tail") is False:
            off["Latent relay"] = ("R3", f"Seg {pn}'s take has no saved latent tail. Re-run seg {pn}, or pick Last frame.")
        if mode != "Reference":
            off["Carry clip"] = ("R4", "Carry clip rides on a reference video: only in Reference mode.")
        elif len(videos) >= cap:
            off["Carry clip"] = ("R5", f"All {cap} video slots are taken. Free one, or pick another Attach.")
        if attach in off:
            rule, why = off[attach]
            attach = FALLBACK_ATTACH
            notes.append(_note(rule, "warn", "attach", f"{why} Using {attach} for now."))
    for opt, (rule, why) in off.items():
        _state(states, "attach:" + opt, False, why=why, value=attach, rule=rule)
    previous = facts.get("prev_time")
    if attach == "Latent relay" and previous and previous.get("edit") and not hands_tail(previous):
        why = (f"Latent relay can't continue seg {pn}: it lasts as long as its Edit source, {previous['keep']} frames, and the latent "
               + (f"tail needs {TRIM}" if previous["keep"] < TRIM else "tail only ends on H3's frame grid (17k + 5)")
               + ". Pick Last frame or Last frame + sound.")
        _state(states, "attach:Latent relay", False, why=why, value=attach, rule="R41")
        notes.append(_note("R41", "block", "attach", why))
    if facts.get("prev_turn") and facts.get("prev_attach") != "Latent relay" and "Latent relay" not in off:
        why = (f"Seg {pn} plays ping pong and has no incoming latent tail to rewind to. "
               f"Pick Last frame on seg {n} or turn off ping pong on seg {pn}.")
        _state(states, "attach:Latent relay", False, why=why, value=attach, rule="R47")
        if attach == "Latent relay":
            notes.append(_note("R47", "block", "attach", why))
    anchored = attach in ANCHORED
    if mode == "Text only":
        _state(states, "refs", False, why="Text only uses no references. Switch to Reference to use them.", rule="R7")
    elif mode == "First / Last":
        _state(states, "refs", False, why="First / Last takes no references (core fl2va). "
               "Use Reference mode with Guides at 0 s and at the end.", rule="R8")
    if mode != "First / Last":
        first = last = None
        for key in ("first_frame", "last_frame"):
            if edit:
                _state(states, key, False, why=EDIT_WHY, rule="R39")
            else:
                _state(states, key, show=False, rule="R9")
    elif anchored:
        first = None
        _state(states, "first_frame", False, why=f"Set by Attach: the last frame of seg {pn}.", rule="R10")
    carry = int(attach == "Carry clip")
    if carry:
        _state(states, "vid:reserved", False, why=f"Reserved: carries the end of seg {pn}.", rule="R6")
    admitted = videos[:cap - carry] if mode == "Reference" else []
    if len(admitted) + carry >= cap:
        _state(states, "add:video", False, why=f"{cap} / {cap} videos: H3 takes {cap} at most.", rule="R12")
    for i, v in enumerate(videos[:cap], 1):
        m = media.get(v["media_id"]) or {}
        if m.get("has_sound") is False:
            _state(states, f"vid{v.get('slot', i)}:sound", show=False, value=False, rule="R14")
        if i <= len(admitted) and v["role"] != "edit":
            nf = _clip_frames(m)
            if nf is not None and nf < 5:
                name = m.get("name") or v["media_id"]
                notes.append(_note("R15", "block", "refs", f"<Video {i + carry}> @{name}: Too short: H3 needs at least 5 frames."))

    duration = float(facts.get("duration") or 5.0)
    timed = None
    if edit:
        if "video_s" in src or src.get("dur_s") is not None:
            timed, why = edit_timing(src.get("video_s", src.get("dur_s")))
            if why:
                notes.append(_note("R40", "block", "duration", f"Edit source {src.get('tag') or ''}: {why}".replace(" :", ":")))
            else:
                duration = round(timed["keep_s"], 4)
        for key, value in (("duration", duration), ("fit", "cut to the scene"), ("speech_fit", False)):
            _state(states, key, False, why=EDIT_WHY, value=value, rule="R39")
    elif facts.get("track_s") is not None:
        duration = float(facts["track_s"])
    else:
        left = facts.get("audio_left")
        if facts.get("fit") == "scene = audio length" and left is not None and left >= 0.2:
            duration = round(min(longest_s(attach, 15), left), 3)
        elif facts.get("speech_fit") and not sync and facts.get("speech_need"):
            duration = max(duration, min(round(longest_s(attach, 15), 3), facts["speech_need"]))
    # One owner of the scene's sound: Track Exclusive > Edit ♪ > Sync > the scene's own mix. The others only grey.
    exclusive = origin == "exclusive"
    has_edit_sound = bool(edit and edit in admitted and edit.get("sound") and src.get("has_sound") is not False)
    edit_sound = has_edit_sound and not exclusive
    if edit_sound:
        for key in ("soundtrack", "voice", "snd"):
            _state(states, key, False, why=EDIT_SOUND_WHY, rule="R45")
        for i, v in enumerate(admitted, 1):
            if v is not edit and (media.get(v["media_id"]) or {}).get("has_sound") is not False:
                _state(states, f"vid{v.get('slot', i)}:sound", False, why=EDIT_SOUND_WHY, value=False, rule="R45")
        notes.append(_note("R45", "info", "sound", ("Sync is kept for later: " if sync else "") + EDIT_SOUND_WHY))
        sync = False
    elif has_edit_sound:
        _state(states, f"vid{edit.get('slot', videos.index(edit) + 1)}:sound", False, why=TRACK_SOUND_WHY, value=False, rule="R46")
        notes.append(_note("R46", "info", "sound", TRACK_SOUND_WHY))
    effective = {"mode": mode, "attach": attach, "chained": attach != "New shot", "anchored": anchored,
                 "first_frame": first, "last_frame": last, "duration": duration, "edit_id": eid,
                 "edit_sound": edit_sound, "audio_owner": "track" if exclusive else "edit" if edit_sound else "sync" if sync else "scene",
                 "sync": sync, "allow_flow": allow_flow, "video_ids": [v["media_id"] for v in admitted]}
    canvas = facts.get("film_canvas")
    if not canvas and edit and "canvas" in facts:
        canvas = edit_canvas(facts.get("canvas_sources") or [(n, src)], facts["canvas"])
    if canvas and edit:
        effective["canvas"] = canvas
        if canvas["match"]:
            _state(states, "size", False, why="Match Edit", value=canvas["size"], rule="R42")
        if not facts.get("film_canvas") or facts.get("announce_canvas"):
            notes.extend(canvas["notes"])
    return {"version": 1, "effective": effective, "field_mode": field_mode, "edit_time": timed, "states": states,
            "notes": notes, "blocked": any(x["level"] == "block" for x in notes)}


def _node(mode, model):
    """Which core node renders this mode. Text only = ImageToVideo with no frames (the core's t2va), unless the model is
    ref2va only: then ReferenceToVideo with no references."""
    if mode == "Reference":
        return "MiniMaxH3ReferenceToVideo"
    if mode == "Text only" and _model_kind(model) == "ref2va":
        return "MiniMaxH3ReferenceToVideo"
    return "MiniMaxH3ImageToVideo"


def _clip_frames(item):
    fps = core.const("FPS")
    if item.get("frames") is not None and item.get("dur_s") is not None:
        # Measured packets already exclude the part before an open-ended trim.
        return int(round(float(item["dur_s"]) * fps))
    a, b = item.get("in_s"), item.get("out_s") if item.get("out_s") is not None else item.get("dur_s")
    if b is None:
        return None
    return int(round((float(b) - float(a or 0.0)) * fps))


def plan(project, ctx=None):
    """The whole project, ready to render -> {contract, segments[...], blocks, lines[]}. Pure: reads the project (takes
    included), never touches a model. ctx: running (seg n or None), exists(path) -> bool, prampt(value) -> text."""
    ctx = ctx or {}
    c = core.contract()
    exists = ctx.get("exists") or os.path.isfile
    by_id, by_name = cast_index(project)
    resolved = resolve(project, c)
    # Director/Inspector work before the budget exists. Only the Bridge can arbitrate
    # multiple Edits, after Inspector exclusions, before R2, relay_finish and recipe().
    canvas, sources = None, []
    if ctx.get("canvas") is not None:
        for row in resolved:
            vals = row["values"]
            for i in edit_slots(vals, c)[:1]:
                sources.append((row["n"], by_id.get(_ref(vals[f"vid{i}"])[0]) or {}))
        canvas = edit_canvas(sources, ctx["canvas"])
        if canvas and canvas["size"]:
            for row in resolved:
                row["values"]["size"] = canvas["size"]
    segs = {s["uid"]: s for s in project["segments"]}
    chosen = project.get("chosen") or {}
    out, prev, prev_key, muted = [], None, None, False
    if project.get("start_from"):
        sf = project["start_from"]
        prev_key = "start:" + ((_media(by_id.get(sf.get("cast_id"))) or {}).get("hash", "?")) + f"@{sf.get('frame')}"
    for r in resolved:
        n, vals, seg = r["n"], r["values"], segs[r["uid"]]
        pn = prev["n"] if prev else None
        up_take = _find_take(segs[prev["uid"]], prev_key) if prev and prev_key else None
        sv = vals.get("soundtrack")
        videos = []
        for i in range(1, c["slots"]["video"] + 1):
            v = vals.get(f"vid{i}")
            if _ref(v):
                slot = v if isinstance(v, dict) else {}
                videos.append({"media_id": _ref(v)[0], "origin": slot.get("origin", "scene"), "role": clip_role(v), "slot": i,
                               "sound": slot.get("sound", True), "send": True, "intent": slot.get("intent", "")})
        videos.extend(seg.get("video_overflow") or [])
        media = {v["media_id"]: by_id.get(v["media_id"]) or {} for v in videos}
        for v in videos:
            item = media[v["media_id"]]
            if "has_sound" not in item:
                item = media[v["media_id"]] = {**item, "has_sound": False}
            if v["role"] == "edit" and "video_s" not in item and "dur_s" not in item:
                media[v["media_id"]] = {**item, "video_s": None}
        has_prev = bool(prev or project.get("start_from"))
        flowed = r["src"].get("soundtrack") != "own"
        if flowed and muted:                     # R45: the track an Edit source's ♪ greys does not start in the scene after
            sv = None
        origin = "flow" if flowed else "local"
        if not flowed and isinstance(sv, dict) and (by_id.get(sv.get("ref")) or {}).get("from_track"):
            origin = "exclusive" if sv.get("sing") else "shared"
        pf = preflight({**vals, "n": n, "has_prev": has_prev, "start_from": not prev and has_prev,
                        "videos": videos, "media": media, "track_origin": origin,
                        "sync": isinstance(sv, dict) and sv.get("sing") and sv.get("send"),
                        "film_canvas": canvas, "announce_canvas": bool(canvas and n == sources[0][0]),
                        "prev_size": prev["values"]["size"] if prev else None,
                        "prev_time": out[-1]["time"] if out else None,
                        "prev_turn": segs[prev["uid"]].get("ping_pong") if prev else None,
                        "prev_attach": out[-1]["attach"] if out else None,
                        "prev_has_tail": None if up_take is None else "tail.latent" in (up_take.get("files") or [])}, c)
        notes, states, effective = pf["notes"], pf["states"], pf["effective"]

        def state(key, on=True, show=True, why=None, rule=None, value=None):
            _state(states, key, on, show, why, vals.get(key) if value is None else value, rule)

        muted = effective["edit_sound"] or (flowed and muted)
        mode, anchored = effective["mode"], effective["anchored"]
        attach = effective["attach"] if has_prev else None
        edits = effective["edit_id"] is not None
        t = pf["edit_time"] or timing(vals["duration"], anchored, LAST_FRAME_CUT if attach == "Last frame" else None)
        if effective["edit_sound"] or (flowed and not effective["allow_flow"]):
            sv = None
        locked = bool(effective["first_frame"] is not None and effective["sync"])
        if locked and not anchored:              # nothing cut from the head: frame 0 is her picture
            t = {**t, "keep": t["render"], "drop": 0, "keep_s": t["render_s"], "locked": True}
        if (project.get("relay_finish") and not edits and t["render"] >= TRIM and n < len(resolved)
                and resolved[n]["values"]["attach"] == "Latent relay" and not edit_slots(resolved[n]["values"], c)
                and resolved[n]["values"]["size"] == vals["size"]):
            # A spare H3 chunk places the visible cut before the degraded tail (Geiru / Motion Context). — Succubus
            render = t["render"] + 17
            t = {**t, "render": render, "render_s": render / core.const("FPS"), "tail_drop": 17}
        items, counts = refs(vals, by_id, mode, attach, c, pn, sync=effective["sync"], edit_sound=effective["edit_sound"])
        if mode == "First / Last":
            items = frames_tags(effective, anchor=attach in ("Last frame", "Last frame + sound"))
        st = None
        if isinstance(sv, dict) and sv.get("ref"):
            item = by_id.get(sv["ref"])
            if item is None:
                notes.append(_note("cast", "block", "soundtrack", "The soundtrack's Cast item was removed."))
            else:
                start = float(sv.get("start", 0.0))
                # D-464: the same track goes on where seg n-1 stopped — flowed (no audio of her own here) or hers again on an
                # attached segment with start 0 (her 13/11: the song restarted at 0.9 s). Counted on the seconds seg n-1 really
                # KEEPS (an anchored segment keeps 17k frames, not her duration).
                before = out[-1] if out else None
                bst = (before or {}).get("soundtrack")
                same = bool(bst and bst.get("hash") == (_media(item, None, by_id) or {}).get("hash"))
                track_relay = bool(same and item.get("from_track") and attach not in (None, "New shot"))
                goes_on = same and not item.get("from_track") and (flowed or (attach not in (None, "New shot") and start <= 1e-6))
                if goes_on:
                    start = round(bst["start"] + before["time"]["keep_s"], 4)
                    if not flowed:
                        notes.append(_note("sound", "info", "soundtrack", f"Continues the track where seg {pn} stopped "
                                                                          f"({start:.2f} s)."))
                length = item.get("dur_s")
                avail = float(length) - float(item.get("in_s") or 0) if length is not None else None
                if goes_on and avail and avail > 0 and start >= avail:
                    # D-521 (her film: the same 5 s loop on scenes 4-8 = music only in the FIRST of them, the next got 0.04 s,
                    # then "over"): a track that ends goes round again — a loop is a loop, a song starts over, never silence
                    start = round(start % avail, 4)
                    notes.append(_note("sound", "info", "soundtrack", f"@{item['name']} ended: it starts over (loop) at "
                                                                      f"{start:.2f} s."))
                if length is not None and start >= avail:
                    notes.append(_note("soundtrack", "info", "soundtrack", f"@{item['name']} is over: nothing left for this segment."))
                else:
                    st = {**_media(item, None, by_id), "ref": item["id"], "start": round(start, 4),
                          "len": round(t["keep_s"], 4), "frame_idx": t["drop"], **({"send": True} if sv.get("send") else {}), **({"fx": True} if sv.get("fx") else {}), **({"mix": True} if sv.get("mix") else {}), **({"guide": True} if sv.get("guide") else {}),
                          **({"sing": True, "song_s": item.get("dur_s", item.get("row_s"))} if sv.get("sing") else {}),
                          **{k: sv[k] for k in ("onset", "lead", "end", "in_story", "no_slot") if sv.get("fx") and sv.get(k) is not None}}
                    if goes_on or track_relay:
                        st["continues"] = pn                  # the writer is told: the music goes on, it does not start again
                    if attach in SOUNDED and not (goes_on or track_relay):     # the same track carried on: the held head IS its last seconds
                        notes.append(_note("R26", "warn", "soundtrack", f"Attach already carries seg {pn}'s sound at the start; "
                                                                         "the soundtrack starts after it."))
        # D-466 (her rule: H3 uses a resource only if the prompt names it): the Director's track (send) is a reference sound with
        # its own <Audio N> after the others, cut by us (the core encodes the whole file): from where the RENDER starts — on a
        # segment that goes on with the same track that is `start - drop`, so the held head has its own music under it
        if st and st.get("send") and TRACK_MIX:
            # D-522 (measured 17/11, her SUCCY_AUDIO_SLOTS: the track reached ref_audio at RMS 0.17 in scenes 1, 2, 3, 7, 8 and
            # was heard ONLY in scene 4, the one without voices and lines): H3 drops a copied track under speech. The music is
            # ours: the Collect lays the scene's slice under the kept frames (`mix`); H3 gets no track and writes no music.
            st = {**st, "mix": True}
        if st and locked:                        # no reference sound, no <Audio N>: the slice from where the render starts
            drop_s = t["drop"] / core.const("FPS")
            frm = st["start"] - drop_s if st.get("continues") else st["start"]
            pad = drop_s if not st.get("continues") else max(0.0, -frm)
            st = {**st, "lock": True, "from": round(max(0.0, frm), 4), "pad": round(pad, 4), "len": round(t["render_s"] - pad, 4)}
        elif st and st.get("send") and not st.get("mix"):
            fps_ = core.const("FPS")
            drop_s = t["drop"] / fps_
            if mode != "Reference" and not st.get("fx"):
                st = {**st, "read_only": True}
                notes.append(_note("send", "warn", "soundtrack", f"{mode} has no reference sound: the track cannot be named with "
                                                                 "a tag, so the sampler does not get it (the writer reads it). "
                                                                 "Mode = Reference to send it."))
            else:
                frm = st["start"] - drop_s if st.get("continues") else st["start"]
                pad = drop_s if not st.get("continues") else max(0.0, -frm)
                if st.get("fx") and st.get("onset") is not None and st.get("lead") is not None:
                    frm, pad, hit = _fx_place(st["start"], st["onset"], st["lead"], t, drop_s, notes)
                    st = {**st, "hit_s": hit}
                # D-527 (her 17/11 night: track as <Audio 1> = heard, twice; voice <Audio 1> + track <Audio 2> = H3 copied
                # the VOICE sample as the music and invented her voice; the film: the song only in scene 4, the one with no
                # voice): H3's own examples put the copied audio first. The track = the FIRST standalone <Audio N> (after the
                # videos' own sounds, as the core numbers them); the voices slide one up. The render follows this order.
                st = {**st, "from": round(max(0.0, frm), 4), "pad": round(pad, 4), "len": round(t["render_s"] - pad, 4),
                      **({"window": True} if st.get("fx") else {}),     # an effect: locked where it sounds, in every mode
                      **({"lock": True} if st.get("sing") and mode == "Reference" else {})}    # Sync: named AND locked
                if mode == "Reference" and not st.get("no_slot"):
                    n_aud = sum(1 for x in items if x.get("sound_tag")) + 1
                    st = {**st, "tag": f"<Audio {n_aud}>"}
                    at = next((i for i, x in enumerate(items) if x["kind"] == "audio"), len(items))
                    for x in items[at:]:
                        if x["kind"] == "audio":
                            x["tag"] = f"<Audio {int(x['tag'].split()[1].rstrip('>')) + 1}>"
                    items.insert(at, {"kind": "audio", "tag": st["tag"], "ref": st["ref"], "k": None, "voice": False, "track": True})
                    counts = {**counts, "audio": counts["audio"] + 1, "audio_tags": counts["audio_tags"] + 1}

        # her copied effects, each held where its own file sounds (h3_core.lock_window): the Scene's effect and the others.
        # Not beside a Sync track: the whole sound is that file's.
        windows = [st] if st and st.get("window") else []
        if not effective["edit_sound"] and not (isinstance(sv, dict) and sv.get("sing") and sv.get("send")):
            drop_s = t["drop"] / core.const("FPS")
            for x in seg.get("fx_more") or []:
                item = by_id.get(x["ref"])
                if item is None:
                    notes.append(_note("cast", "block", "soundtrack", "A sound effect's Cast item was removed."))
                    continue
                frm, pad, hit = 0.0, drop_s, None
                if x.get("onset") is not None:
                    frm, pad, hit = _fx_place(0.0, x["onset"], x.get("lead") or 0.0, t, drop_s, notes)
                tag = next((i["tag"] for i in items if i["kind"] == "audio" and i.get("ref") == x["ref"]), None)
                windows.append({**_media(item, None, by_id), "ref": item["id"], "from": round(frm, 4), "pad": round(pad, 4),
                                "len": round(t["render_s"] - pad, 4), "hit_s": hit, "lead": x.get("lead") or 0.0, "start": 0.0,
                                **{k: x[k] for k in ("onset", "end", "in_story") if x.get(k) is not None},
                                **({"tag": tag} if tag else {})})
            _fx_follow(windows, t, drop_s, notes)

        mx = c["slots"]
        if counts["image"] >= mx["image"]:
            state("add:picture", on=False, rule="R11", why=f"{mx['image']} / {mx['image']} pictures: H3 takes {mx['image']} at most.")   # R11
        if counts["audio"] >= mx["audio"]:
            state("add:sound", on=False, rule="R13", why=f"{mx['audio']} / {mx['audio']} sounds: H3 takes {mx['audio']} at most "
                                             "(a video's own sound doesn't count).")                             # R13
        if counts["audio"] > mx["audio"]:
            notes.append(_note("R13", "block", "refs", f"{counts['audio']} / {mx['audio']} sounds: the voice takes a sound slot too."))
        for it in items:
            item = by_id.get(it.get("ref")) if it.get("ref") else None
            if it.get("ref") and item is None:
                notes.append(_note("cast", "block", "refs", f"{it['tag']}: its Cast item was removed."))
                continue
            if it["kind"] == "video" and item is not None and it.get("clip_role") != "edit":     # an Edit source: R40
                nf = _clip_frames(item)
                if nf is not None and (nf > t["render"] or nf > TRAINED_MAX):
                    notes.append(_note("R16", "warn", "refs", f"{it['tag']} @{item['name']}: Cut to this segment's {_s(t['render_s'])} s."))
            if item is not None:
                for f in _files(item, by_id):
                    if not exists(f):
                        notes.append(_note("file", "block", "refs", f"@{item['name']}: file not found ({os.path.basename(f)})."))

        # ---- prompt
        src = vals["prompt_source"] if vals["prompt_source"] in SOURCES else "Text"
        llm = (project.get("settings") or {}).get("llm")
        written = seg.get("llm") or {}          # D-405: what a Succy LLM Request wrote for THIS segment (never inherited)
        if not llm and not written.get("text"):
            state("prompt_source:LLM", on=False, why="No LLM set. Add one in Project ▸ Settings.")              # R19
        if src == "LLM" and written.get("text"):
            raw = written["text"]
            state("prompt", on=False, why="Written by the LLM Request. Switch to Text to edit it by hand.")
            if written.get("red"):
                why = [f"{x.get('rule', '')} {x.get('text', '')}".strip() for x in written.get("notes") or [] if x.get("level") == "block"]
                notes.append(_note("R19", "warn", "prompt", "The LLM's prompt has red notes: fix it by hand (Text) or write it again"
                                   + (" (" + " | ".join(w[:120] for w in why[:3]) + ")." if why else ".")))
        elif src == "LLM":
            notes.append(_note("R19", "block", "prompt", "No LLM set. Add one in Project ▸ Settings." if not llm
                               else "Not written yet: run a Succy LLM Request on this project."))
            raw = ""
        elif src == "Prampt":
            v = vals["prompt"]
            raw = ctx["prampt"](v) if ctx.get("prampt") else (v.get("text", "") if isinstance(v, dict) else str(v or ""))
            state("prompt", on=False, why="Written by Prampt. Switch to Text to edit it by hand.")              # R20
        else:
            raw = vals["prompt"] if isinstance(vals["prompt"], str) else (vals["prompt"] or {}).get("text", "")
        compiled, pnotes = compile_prompt(raw, items, by_name, by_id, mode)
        notes += pnotes
        if src == "Text":
            for it in items:
                if not it.get("intent"):
                    continue
                tag = it["tag"]
                if re.search(r"(?im)^\s*" + re.escape(tag) + r"[^\n]*:\s*" + VISUAL_RELATION, compiled):
                    continue  # Keep & edit: an explicit relation in her prompt wins.
                intent, more = compile_prompt(it["intent"], items, by_name, by_id, mode)
                notes += more
                compiled = (compiled.rstrip() + f"\n{tag}: attribute_transfer - {intent}").strip()
        if attach == "Carry clip":
            compiled = (compiled.rstrip() + " Continue seamlessly from <Video 1>.").strip()
        quiet = silent_voices(compiled, items) if raw and mode == "Reference" else []    # nothing written yet = nobody left out
        lens = [audio_seconds(by_id.get(x["ref"]) or {}, x.get("track"), t["render_s"])
                for x in items if x["kind"] == "audio" and x.get("ref") and x not in quiet]
        over = audio_budget(lens)
        if over:
            notes.append(_note(over[0], "warn", "refs", over[1]))                                                # R37

        # ---- sampling (R21, R22)
        turbo = bool(vals.get("turbo"))
        cfg = 1.0 if turbo else float(vals["cfg"])
        steps = int(vals["steps"]) if (r["src"]["steps"] == "own" or not turbo) else TURBO_STEPS
        if turbo:
            state("cfg", on=False, why="Turbo LoRA runs at CFG 1.")                                              # R22
            if r["src"]["steps"] != "own":
                state("steps", why=f"Turbo: {TURBO_STEPS} steps.")
        if cfg <= 1.0:
            state("negative", on=False, why="CFG 1 ignores the negative prompt.")                                # R21

        # ---- voice, soundtrack
        if mode != "Reference":
            state("voice", on=False, why="Voice rides on a reference sound: only in Reference mode.")  # R25

        # ---- duration (R29, R30, R31, R36)
        if t["keep"] > TRAINED_MAX:
            notes.append(_note("R29", "warn", "duration", "Past H3's trained range (~15 s): it may drift."))
        state("duration", on=not edits, value=effective["duration"], rule="R39" if edits else "R30", why=(f"as long as the Edit source · {t['keep_s']:.2f} s" if t.get("edit") else
                                             f"{_s(vals['duration'])} s → {t['render']} frames · renders {_s(t['render_s'])} s · "
                                             f"keeps {_s(t['keep_s'])} s"))                                       # R30
        if vals["ref_size"] == "max" and mode == "Reference":
            state("ref_size", why="Best likeness, several times slower.")                                        # R31
        if r["src"]["seed"] != "own":
            state("seed", why=f"{project.get('seed_base', 1)} + {n} = {vals['seed']}")                           # R36
        if ctx.get("running"):
            state("run", on=False, why=f"Running seg {ctx['running']}… Stop it first.")                          # R34

        eff = {"mode": mode, "node": _node(mode, vals["model"]), "attach": attach or "New shot", "time": t,
               "cfg": cfg, "steps": steps, "soundtrack": st, "fx_windows": windows}
        upstream = prev_key if attach not in (None, "New shot") else None
        rec = recipe(r, vals, eff, items, compiled, by_id, upstream, ctx.get("wired", ""))
        key = take_key(rec)

        # ---- takes: cached / chosen / stale (R33, R35)
        ch = chosen.get(r["uid"])
        ch_take = _find_take(seg, ch, ok_only=False) if ch else None
        stale = False
        if ch_take is not None and prev is not None and ch_take.get("upstream") is not None:
            prev_ch = chosen.get(prev["uid"])
            if ch_take["upstream"] != prev_ch and (project.get("keep") or {}).get(r["uid"]) != ch:
                stale = True
                notes.append(_note("R35", "warn", "takes", f"Seg {pn} changed: this take continues an older one."))
        old_up = ch_take.get("upstream") if ch_take else None
        if not (stale and prev is not None and _find_take(segs[prev["uid"]], old_up)):
            state("take:old", show=False)                                                                         # R33
        cached = _find_take(seg, key) is not None

        blocks = [x for x in notes if x["level"] == "block"]
        if mode == "Reference":
            cnt = _counts_text(counts)
        elif mode == "First / Last":
            cnt = " + ".join(i["frame"].split("_")[0] for i in items) or "no frames"
        else:
            cnt = "no refs"
        line = (f"seg {n} · {mode} · {cnt} · {_s(t['render_s'])} s → keeps {_s(t['keep_s'])} s · "
                + ("BLOCKED" if blocks else ("take cached ✓" if cached else "new")))
        out.append({"uid": r["uid"], "n": n, "values": vals, "src": r["src"], "mode": mode, "node": eff["node"],
                    "attach": attach, "time": t, "refs": items, "counts": counts, "prompt": compiled,
                    "soundtrack": st, "fx_windows": windows, "steps": steps, "cfg": cfg, "recipe": rec, "key": key,
                    "upstream": upstream,
                    **({"media_changed": True} if src == "LLM" and "bound_refs" in written
                       and written["bound_refs"] != rec["refs"] else {}),
                    "cached": cached, "chosen": ch, "changed": bool(ch and ch != key), "stale": stale,
                    "effective": effective, "states": states, "notes": notes, "blocked": bool(blocks), "line": line})
        prev, prev_key = r, key
    total = sum(1 for s in out if s["blocked"])
    lines = [s["line"] for s in out]
    if not c["ok"]:
        lines.insert(0, core.contract_text(c))
    return {**({"canvas": canvas} if canvas else {}), "contract": c, "segments": out, "blocks": total + (0 if c["ok"] else 1), "lines": lines}


def _counts_text(counts):
    parts = [f"{counts['image']} pic{'s' if counts['image'] != 1 else ''}" if counts["image"] else "",
             _plural(counts["video"], "video") if counts["video"] else "",
             _plural(counts["audio"], "sound") if counts["audio"] else ""]
    return " ".join(p for p in parts if p) or "no refs"


def to_run(p):
    """Resume after a crash / a Stop (SPEC 2.2): the segments the Run still has to render, in order (blocked ones stop it)."""
    out = []
    for s in p["segments"]:
        if s["blocked"]:
            break
        if not s["cached"]:
            out.append(s["uid"])
    return out

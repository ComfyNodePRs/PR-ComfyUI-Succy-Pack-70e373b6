# ====================================================================== #
#  director_scene.py — WHAT happens in one scene (SPEC_DIRECTOR sez. 4.1, #
#  D-424). Pure, no ComfyUI: the Succy Scene node hands it files that    #
#  are already on disk.                                                  #
#    SPACES / PORTS / OPTIONS  the four drawers (first frame, last       #
#                              frame, references, audio), their sockets  #
#                              and the packed widget (= Succy_Scene.js)  #
#    mentions()                the @Names of the story = who is in it    #
#    scene()                   one Scene -> a dict (story, source,       #
#                              duration, attach, who, mode, media)       #
#    enhance_media()           ✨ of the Scene's own engines: what a     #
#                              picture / a sound shows, cached           #
#    own_text() / kept_text()  D-429: her words instead of the ✨ (🔒 or  #
#                              ✨ off), "@tag: ..." lines per file       #
#    add_scene() / chain_of()  the SCENE wire: the scenes before + this  #
#  The SCENE wire = {"version", "scenes": [scene]}. The Director turns   #
#  it into the project's segments (director_run.build_project).          #
#  Each scene knows her part. The Director knows the film.               #
# ====================================================================== #
import hashlib
import json
import math
import os
import re
import sys

_H3 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Succy_H3")
if _H3 not in sys.path:
    sys.path.insert(0, _H3)
import director_media as M                              # noqa: E402
import h3_plan                                          # noqa: E402  (the family's frame grid: how long a take can be)
from director_project import NAME, canonical

VERSION = 2
MAX_STACK_SLOTS = 32
SOURCES = ("LLM", "Text")
MODES = ("auto", "Reference", "First / Last", "Text only")
ATTACHES = ("Latent relay", "Last frame + sound", "Last frame", "Carry clip", "New shot")   # h3_plan.ATTACHES, her usual first
MENU_ATTACHES = tuple(a for a in ATTACHES if a != "Carry clip")   # D-601: the Scene's menu; Carry clip waits for a Scene Bridge way
FITS = ("cut to the scene", "scene = audio length")
# D-573 (her scene 2, 18/11 late: 3.0 s for a 7-word line + a fart = huudis rushed, or said nothing): a scene with
# `#Name ["line"]` lines is made long enough to say them, a breath before, the effect after, ~1 s of closed lips at the end.
# Never shorter than she set. D-574: it is the Scene's [A] button (option `speech_fit`, default OFF since D-590: the voices broke on pronouns, not on length); off = her number as it
# is (still told when it is under H3's 4 s).
SPEECH_WORDS_PER_S = 3.0   # director_llm.FX_WORDS_PER_S: an acted line (MiniMax-H3 issue #17 measured ~0.36 s a word)
SPEECH_LEAD_S = 0.5        # before the first line
SPEECH_TAIL_S = 1.0        # after the last line / effect: lips closed, quiet
FX_ROOM_S = 1.3            # an effect after the lines: director_llm.FX_GAP_S 0.3 + about a second of it
H3_MIN_S = 4.0             # official MiniMax-H3 README: videos of 4-15 s
H3_MAX_S = 15.0
GRID_S = 17 / 24.0         # an anchored scene keeps a multiple of 17 frames (h3_plan.timing): the need is rounded UP to it
_HASH_BLOCK = re.compile(r"#[\w.-]+\s*\[((?:\"[^\"]*\"|\u201c[^\u201d]*\u201d|[^\]])*)\]", re.S)
_HASH_LINE = re.compile(r"\"([^\"]*)\"|\u201c([^\u201d]*)\u201d")
# the four spaces: (key, the role its files get, the kinds it takes, how many rows: 0 = many)
SPACES = (("first", "first frame", ("image",), 1), ("last", "last frame", ("image",), 1),
          ("refs", "reference", ("image", "clip"), 0), ("audio", "soundtrack", ("voice",), 3))      # each audio row is FX or BG (row.bg): the BG, or else the first FX, is the soundtrack; the others are plain sounds
MAX_REF_IMAGES, MAX_REF_VIDEOS = 6, 3
# sockets: name -> (ComfyUI type, space, row kind)
PORTS = {"first_frame": ("IMAGE", "first", "image"), "last_frame": ("IMAGE", "last", "image"),
         **{f"ref_image_{i}": ("IMAGE", "refs", "image") for i in range(1, MAX_REF_IMAGES + 1)},
         **{f"ref_video_{i}": ("VIDEO", "refs", "clip") for i in range(1, MAX_REF_VIDEOS + 1)},
         "audio": ("AUDIO", "audio", "voice")}

# the packed widget `options` (same keys and defaults as Succy_Scene.js OPTIONS; a test compares them)
OPTIONS = {"first_items": [], "last_items": [], "refs_items": [],
           "audio_items": [], "fold": {}, "fit": FITS[0], "start": 0.0, "mode": "auto", "image_mode": "",
           "speech_fit": False,               # D-574: [A] next to Sec: a scene with lines is made long enough to say them (D-573). D-590 (her 19/11): OFF by default
           "ping_pong": 0,                    # D-601: ⇄ on the top row: 0 off; 1 / 2 / 3 = there and back, the way back at x1 / x2 / x3
           "pics_on": True, "audio_on": True,
           # D-429: ✨ off = her own words per block
           "pics_text": "", "audio_text": "",
           "system": "",                     # D-437: the ✨ system ("" / ours = our question alone; else her .md)
           "cast": [],                       # D-485: the scene's CAST [{name, off: [Anna_img_2...]}] ([] = the scene before's)
           "cast_hold": []}                  # Audit 07: hidden tile switches and D-756 overrides for inherited/story Subjects

QUESTIONS = {
    "image": "Describe this picture for a video model: who or what is in it, pose, framing, light, place. Only what is visible.",
    "voice": "Describe this audio for a video model: music, voice or sounds; mood, tempo, instruments, changes. Not the words.",
}
# D-746: the ✨ blocks of the Scene and the kinds of file each one reads (the Scene node, the Director, her own words): the
# pictures' block reads the References' clips too, by their frames
BLOCK_KINDS = {"pics": ("image", "clip"), "audio": ("sound",)}
# A clip's frames follow its length (D-747): the cadence H3's text encoder sees a reference clip at — nodes_minimax_h3
# ReferenceToVideo samples every FPS // 2 frames from frame 0 = 2 fps — plus the last frame H3 reads. Her cost stays hers: the
# Succy LLM's frames_per_video x image_mp = the megapixels of ONE clip, shared by its frames; under CLIP_MIN_MP a frame, fewer
# frames (spread, first and last kept), never smaller ones. The pictures are not touched.
CLIP_SEE_FPS = 2.0
CLIP_FRAMES, CLIP_MP = 4, 1.0     # the budget when the engine says none (the Succy LLM's defaults, D-435b)
CLIP_MIN_MP = 0.25                # the least megapixels of one frame (about 512 x 512)
CLIP_WORDS_PER_S, CLIP_WORDS_MIN = 40, 80    # a clip's word cap grows with the seconds H3 reads (D-747)


def clip_words(used_s):
    """D-747: at most this many words for a clip H3 reads for used_s seconds."""
    return max(CLIP_WORDS_MIN, int(round(CLIP_WORDS_PER_S * float(used_s))))


# D-429 (a principle, no example, no closed list): what the ✨ says of a clip it sees as frames with their moments
CLIP_RULE = ("A video clip comes as frames taken through it, each with its moment in the clip as MM:SS.mmm from the clip's "
             "first frame. Compare the frames with one another, the distant ones too: a slow change does not show between two "
             "neighbours. This holds at every scale, from the whole framing to a face, and for everyone who is in view or comes "
             "into it. Describe a clip as time that passes: every change in what is seen, each with its moment, saying "
             "who or what changes, where it goes and what it has with it, and how the framing moves or changes, also with "
             "its moment. Stillness is a finding: say, once, that something does not move or change only when the comparison "
             "shows it, otherwise say nothing about it. A clip also has a state, said once: the light of the place "
             "(where it comes from, its colour, how hard it is) and how it falls on the people and the things, and the "
             "rendering of the image (colour, contrast, depth of field, grain); this state describes the image, never who is"
             " in it. For a change of framing, say whether it is a hard cut or a continuous camera move when the frames show"
             " it, otherwise say that it is uncertain. Describe only what is visible. Copy any text on screen word for word,"
             " with when it appears and when it disappears. Never say who a person is, which work the clip comes from or "
             "what it means. Describe each person by look and place in the frame, without a name. Whatever else the frames do "
             "not show stays uncertain: say that it is uncertain, never fill it in.")
# D-772: the clip she edits reaches the video model whole. A blink caught by one frame in twelve became "her eyes close".
EDIT_CLIP = (" The video model keeps this recording and repeats its performance by itself. Where a head is turned, its tilt, the gaze, "
             "the eyelids, the mouth and the expression change faster than these frames can tell. Leave them out for everybody, at every "
             "moment. Tell how hands, arms and bodies move, where they go and what they touch, each change with its moment.")
_MENTION = re.compile(r"(?<![\w@<])@([A-Za-z_][\w-]*)")
SCENE_TAG = re.compile(r"^(img_\d+|ref_clip_\d+|first_frame|last_frame|audio_\d+)$", re.I)   # D-424b: the scene's own files


def tag_of(key, kind, n):
    """The @tag of a scene file: @first_frame, @last_frame, @audio_1, @img_2, @ref_clip_1 (the row's number: the lowest free one when it came)."""
    return {"first": "@first_frame", "last": "@last_frame", "audio": f"@audio_{n}"}.get(key) or (f"@img_{n}" if kind == "image" else f"@ref_clip_{n}")


def options_of(raw):
    """The packed JSON -> every key, typed like the default (unknown keys dropped, bad values = the default)."""
    try:
        d = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
    except Exception:
        d = {}
    out = {k: (type(v)() if isinstance(v, (list, dict)) else v) for k, v in OPTIONS.items()}
    for k, dv in OPTIONS.items():
        if k not in d:
            continue
        v = d[k]
        if isinstance(dv, bool):
            out[k] = v is True or str(v).lower() in ("true", "1", "on")
        elif isinstance(dv, (list, dict)):
            out[k] = v if isinstance(v, type(dv)) else type(dv)()
        elif isinstance(dv, int):           # D-601 ping_pong: 0..3
            try:
                out[k] = max(0, min(3, int(v)))
            except (TypeError, ValueError):
                pass
        elif isinstance(dv, float):
            try:
                out[k] = max(0.0, float(v))
            except (TypeError, ValueError):
                pass
        elif k in ("mode", "image_mode"):
            out[k] = v if v in MODES else dv
        elif k == "fit":
            out[k] = v if v in FITS else dv
        else:
            out[k] = str(v if v is not None else "").strip()
    return out


_TAG_OK = re.compile(r"^[A-Za-z_][\w-]{0,39}_(img|clip|voice)_\d+$")


def cast_rows(raw):
    """D-485: the packed CAST -> [{name, off: [tag]}] (a bad row dropped, a name twice = its first row; tags without the @)."""
    out, seen = [], set()
    for r in raw if isinstance(raw, list) else []:
        name = str((r or {}).get("name") or "").strip() if isinstance(r, dict) else ""
        if not NAME.match(name) or name.lower() in seen:
            continue
        seen.add(name.lower())
        off = [str(t).lstrip("@") for t in (r.get("off") or []) if isinstance(t, str) and _TAG_OK.match(str(t).lstrip("@"))]
        row = {"name": name, "off": sorted(set(off))}
        role = r.get("clip_role", r.get("role"))
        if role in ("reference", "edit"):
            row["clip_role"] = role
        if isinstance(r.get("sound"), bool):
            row["sound"] = r["sound"]
        if isinstance(r.get("intent"), str) and r["intent"].strip():
            row["intent"] = r["intent"].strip()
        out.append(row)
    return out


def cast_nobody(raw):
    """Her ✕ on the only inherited person: the packed CAST [{"nobody": true}] = nobody on purpose, nothing is inherited."""
    return not cast_rows(raw) and isinstance(raw, list) and any(isinstance(r, dict) and r.get("nobody") is True for r in raw)


def mentions(story):
    """The @Names of the story, in the order they first appear (case does not count): who is in the scene (D-424).
    '@Anna_img_1' style tags come out too: the Director keeps only the Characters of the Cast and says the rest."""
    out = []
    for m in _MENTION.finditer(str(story or "")):
        w = m.group(1).rstrip("-")
        if SCENE_TAG.match(w):                                   # the scene's own files are not people
            continue
        if NAME.match(w) and w.lower() not in (x.lower() for x in out):
            out.append(w)
    return out


def chained(prev_n, attach):
    """Scene 2+ joined to the one before (anything but New shot): its first frame is the scene before's last."""
    return prev_n > 0 and attach in ATTACHES and attach != "New shot"


def speech_need(story, fx=False):
    """D-573: the seconds a scene needs to say the quoted lines of its `#Name [..]` blocks (a quote elsewhere in the story is
    not a line to say) -> None when it has none. Lead + every line at SPEECH_WORDS_PER_S (half a second at least) + the
    effect + the closed-lips tail, never under H3_MIN_S, rounded UP to the anchored 17-frame grid (the rounding of a held
    head would eat it back otherwise)."""
    lines = [(q.group(1) or q.group(2) or "") for m in _HASH_BLOCK.finditer(str(story or ""))
             for q in _HASH_LINE.finditer(m.group(1))]
    words = [n for n in (len(re.findall(r"[^\W_]+(?:'[^\W_]+)?", x)) for x in lines) if n]
    if not words:
        return None
    need = SPEECH_LEAD_S + sum(max(0.5, n / SPEECH_WORDS_PER_S) for n in words) + (FX_ROOM_S if fx else 0.0) + SPEECH_TAIL_S
    need = max(H3_MIN_S, need)
    if need > H3_MAX_S:                      # more lines than H3 can say in one take: its 15 s, the scene note says to split
        return round(math.floor(H3_MAX_S / GRID_S) * GRID_S, 3)
    return round(math.ceil(need / GRID_S - 1e-6) * GRID_S, 3)


def scene(story="", source="LLM", duration=5.0, attach=ATTACHES[0], opts=None, spaces=None, node_id="", prev_n=0, seed=-1):
    """One Scene -> (a dict, [notes]). spaces = {space: [entries]} from director_cast.drawer (file, hash, n, note, sound?,
    dur_s?, kind). prev_n = how many scenes come before (0 = scene 1). Every file gets the role of its space. The audio's Fit can set
    the duration."""
    o = options_of(opts)
    notes, items, audio = [], [], []
    duration = max(0.2, float(duration or 5.0))
    for key, role, _kinds, _max in SPACES:
        got = list((spaces or {}).get(key) or [])
        if _max and len(got) > _max:
            got = got[:_max]
        for m in got:
            kind = m.get("kind") or "image"
            r = "sound" if key == "audio" else role
            if key == "refs" and kind == "clip":
                r = "reference + sound" if m.get("sound", True) is not False else "reference"
            it = {"port": f"{key}_{kind}{m.get('n') or 1}", "k": m.get("j") or 1, "kind": {"voice": "sound"}.get(kind, kind),
                  "role": r, "file": m["file"], "hash": m["hash"], "note": str(m.get("note") or "").strip(),
                  "tag": tag_of(key, kind, m.get("n") or 1)}
            mode = (m.get("mode") or "copy") if key == "audio" else None
            if mode == "sing" and not m.get("bg"):                  # Sync (saved "sing") is the BG's only
                mode = "copy"
            if mode:
                audio.append((it, bool(m.get("bg")), mode))
            for f in ("dur_s", "row_s", "seen", "focus", "has_sound"):
                if m.get(f) not in (None, ""):
                    it[f] = m[f]
            if key == "refs" and kind == "image" and m.get("image_role") == "edit" and m.get("send") is not False:
                it["image_role"] = "edit"
                it.update({f: m[f] for f in ("w", "h") if m.get(f) is not None})
            if key == "refs" and kind == "clip":
                if m.get("intent"):
                    it["intent"] = str(m["intent"]).strip()
                edit = m.get("clip_role") == "edit"
                trim = {f: m[f] for f in ("in_s", "out_s") if edit and m.get(f) is not None}
                meta = {f: m[f] for f in ("frames", "fps", "w", "h", "has_sound", "dur_s") if m.get(f) is not None}
                if trim or ("frames" not in meta and "video_s" not in m):
                    meta.update(M.video_metadata(m["file"], **trim))
                it.update(meta)
                if edit:
                    it.update(clip_role="edit", **trim)
                    length = m.get("video_s", meta.get("dur_s"))
                    it["video_s"] = round(float(length), 6) if length is not None else None
                elif "dur_s" not in it and m.get("video_s") is not None:
                    it["dur_s"] = m["video_s"]
            if mode == "llm" if mode else m.get("send") is False:      # D-466: 📖 LLM only — described to the writer, never sent
                it["send"] = False
            items.append(it)
    have = {i["tag"].lower() for i in items}
    for m in _MENTION.finditer(str(story or "")):
        w = m.group(1).rstrip("-")
        if SCENE_TAG.match(w) and "@" + w.lower() not in have:
            notes.append(f"@{w} is not in this scene's drawers.")
    bgs = [i for i, bg, _mode in audio if bg]
    if len(bgs) > 1:
        notes.append(f"Audio: one BG per scene: {bgs[-1]['tag']} is the BG, {', '.join(i['tag'] for i in bgs[:-1])} are FX.")
    track = bgs[-1] if bgs else next((i for i, _bg, mode in audio if mode != "reference"), None)   # an FX "reference" is a sound like a voice
    track_mode = next((mode for i, _bg, mode in audio if i is track), None)
    if bgs and track_mode == "copy":                         # the BG has no copy: absent (or saved) = reference
        track_mode = "reference"
    if track:
        track["role"] = "soundtrack"
        if track_mode == "sing":
            track["sing"] = True
    is_bg = bool(bgs)
    fx_items = [i["tag"] for i, _bg, mode in audio if i is not track and mode != "reference"]
    for i, _bg, mode in audio:
        if i is not track and mode == "reference":
            i["inspired"] = True
    if track and not is_bg:
        track["fx"] = True                                       # D-571: FX = fit / start are muted: from its start, cut to the scene, no flow
    elif track:
        track["start"] = o["start"]
        track["bg"] = True                                       # her row says BG: a # block naming it does not make it an effect (director_run)
        track["mix"] = track_mode == "over"
        if track_mode == "reference":                            # a BG reference: H3 makes its own sound after it, nothing is laid
            track["guide"] = True
    sc = {"story": str(story or "").strip(), "source": source if source in SOURCES else SOURCES[0], "duration": duration,
          "attach": attach if attach in ATTACHES else ATTACHES[0], "who": mentions(story), "mode": o["mode"], "media": items,
          "node_id": str(node_id or ""), "cast": cast_rows(o["cast"])}
    sc["requested"] = {"duration": duration, "attach": sc["attach"], "mode": o["mode"], "fit": o["fit"],
                       "start": o["start"], "speech_fit": o["speech_fit"]}
    if o["image_mode"]:
        sc["image_mode"] = o["image_mode"]
    held = [r for r in cast_rows(o["cast_hold"]) if any(k in r for k in ("clip_role", "sound", "intent"))]
    if held:
        sc["cast_hold"] = held
    if cast_nobody(o["cast"]):
        sc["cast_nobody"] = True         # the Director: no one here, and no CAST taken from the scene before
    if fx_items:                         # the other audios: FX of this scene (each its own tag in the story)
        sc["fx_items"] = fx_items
    if o["ping_pong"]:                   # D-601: read by the Bridge / Collect (the glue, the next scene's join), never by the writer
        sc["ping_pong"] = o["ping_pong"]                 # 1 / 2 / 3 = the way back's speed
    s = seed_of(seed)
    if s is not None:                    # D-470: the Bridge reads it; never the project (the writer's key does not see it)
        sc["seed"] = s
    sc, more = resolve_scene(sc, n=prev_n + 1)
    return sc, notes + more


def media_id(n, item):
    return f"scene{n}_{item['port']}_{item['k']}".replace(".", "_")


def video_uses(items, n):
    return [{"media_id": media_id(n, m), "origin": "scene", "role": m.get("clip_role", "reference"),
             "sound": m["role"] == "reference + sound", "send": m.get("send") is not False, "intent": m.get("intent", "")}
            for m in items if m["kind"] == "clip"]


def all_media(sc):
    """Inactive frames stay on the wire. Prefer a live row (including any manual description)."""
    items = sc.get("media") or []
    frames = {m["role"]: m for m in (sc.get("requested") or {}).get("frames", [])}
    frames.update({m["role"]: m for m in items if m["role"] in ("first frame", "last frame")})
    return [frames[r] for r in ("first frame", "last frame") if r in frames] + [m for m in items if m["role"] not in frames]


def previous_join(sc):
    pf = sc.get("preflight") or {}
    return {"prev_time": pf.get("edit_time"), "prev_turn": sc.get("ping_pong"),
            "prev_attach": (pf.get("effective") or {}).get("attach", sc.get("attach"))}


def resolve_scene(sc, *, n, context=None):
    """Re-evaluate from her original choices in the final position, including Track overlays on the copy."""
    ctx = context or {}
    items = all_media(sc)
    frames = [m for m in items if m["role"] in ("first frame", "last frame")]
    o = dict(sc.get("requested") or {k: sc.get(k) for k in ("duration", "attach", "mode", "fit", "speech_fit")})
    o["frames"] = frames
    notes = []
    track = next((m for m in items if m["role"] == "soundtrack"), None)
    cut = next((m for m in items if m.get("from_track")), None)
    origin = ("exclusive" if cut.get("sing") else "shared") if cut else (
        "local" if track else "skip" if sc.get("track_skip") else "none")
    start = o.setdefault("start", (track or {}).get("start", 0))
    bg = track if track and track.get("bg") and not cut else None
    length = bg.get("dur_s", bg.get("row_s")) if bg else None
    left = length - start if length is not None else None
    need = speech_need(sc.get("story"), fx=bool(track and track.get("fx")))
    media = {**ctx.get("cast_media", {}), **{media_id(n, m): m for m in items}}
    other = any(m.get("send") is not False and m not in frames and m["kind"] != "clip" for m in items)
    facts = {**o, "n": n, "has_prev": n > 1, "media": media, "videos": video_uses(items, n) + ctx.get("cast_videos", []),
             "has_other_refs": other or ctx.get("cast_refs", bool(sc.get("cast") or sc.get("who"))),
             "sync": bool(track and track.get("sing")), "track_origin": origin, "track_s": cut and cut.get("slice_s"),
             "audio_left": left, "speech_need": need, "model": ctx.get("model"), "prev_time": ctx.get("prev_time"),
             "prev_attach": ctx.get("prev_attach"), "prev_turn": ctx.get("prev_turn"),
             **{m["role"].replace(" ", "_"): media_id(n, m) for m in frames if m.get("send") is not False}}
    pf = h3_plan.preflight(facts, ctx.get("contract"))
    eff = pf["effective"]
    duration, attach = eff["duration"], eff["attach"]
    edit = media.get(eff["edit_id"])
    notes.extend(x["text"] for x in pf["notes"] if x["level"] == "block")
    if eff["anchored"] and any(m["role"] == "first frame" for m in frames):
        notes.append(f"First frame: this scene starts from the last frame of scene {n - 1} ({attach}); first_frame left out.")
    active = [m for m in items if m not in frames or eff[m["role"].replace(" ", "_")] or m.get("send") is False]
    sc = {**sc, "requested": o, "preflight": pf, "media": active, "duration": duration,
          "fit": o.get("fit") if bg and not edit else FITS[0]}
    sc.pop("fit_cut", None)
    sc.pop("edit", None)
    if edit:
        why = next((x["text"].split(": ", 1)[-1] for x in pf["notes"] if x["rule"] == "R40"), None)
        sc["edit"] = {"file": os.path.basename(edit["file"]), "tag": edit["tag"],
                      **{k: edit[k] for k in ("w", "h") if k in edit}, **({"why": why} if why else {"keep_s": duration})}
    fitted = False
    if bg:
        if sc["fit"] == FITS[1]:
            if left is None:
                notes.append("Fit: the audio's length is unknown: the duration stays as you set it.")
            elif left < 0.2:
                notes.append(f"Fit: start at {start:.2f} s is past the end of the audio ({length:.2f} s).")
            else:
                fitted = True
                if left > h3_plan.longest_s(attach, H3_MAX_S):
                    sc["fit_cut"] = round(left, 3)
                    notes.append(f"R29: the audio is {left:.1f} s, H3 takes {H3_MAX_S:g} s at most: the scene is cut at {duration:.2f} s.")
        elif left is not None and left + 0.05 < duration and not eff["edit_sound"]:
            notes.append(f"The audio is {max(0.0, left):.2f} s from its start: the last {duration - max(0.0, left):.2f} s of the "
                         f"scene are silent" + ("." if edit else " (or set Fit = scene = audio length)."))
    if eff["sync"]:
        need = None
    original = o.get("duration") or 5.0
    if o.get("speech_fit") and not fitted and not edit and not cut and need and original + 1e-6 < need:
        notes.append(f"Duration {original:.2f} s -> {duration:.2f} s: its lines need it (~{SPEECH_WORDS_PER_S:g} words a second, "
                     f"{'the effect, ' if track and track.get('fx') else ''}1 s of closed lips at the end). Shorter, H3 rushes "
                     "the line or drops it ([A] next to Sec: off = your number as it is)."
                     + (" That is H3's longest take and the lines want more: split the scene in two." if need + GRID_S > H3_MAX_S else ""))
    elif duration < H3_MIN_S:
        notes.append(f"{duration:.2f} s" + (f", as long as {edit['tag']}" if edit else "")
                     + ": H3 makes 4-15 s videos; shorter can come out rushed or silent.")
    if (fitted or edit or not o.get("speech_fit")) and need and duration + 0.25 < need:
        notes.append(f"Its lines want ~{need:.2f} s, the scene is {duration:.2f} s: they come out fast or get cut "
                     + ("(the Edit source decides)." if edit else "(Fit: the audio decides)." if fitted else "([A] next to Sec makes it long enough)."))
    return sc, notes


SEED_MAX = 0xffffffffffffffff


def seed_of(v):
    """D-470: the Scene's Seed (scene_seed: -1 = auto = the Bridge's base_seed + the scene number) -> int or None."""
    try:
        v = int(v)
    except (TypeError, ValueError):
        return None
    return v if 0 <= v <= SEED_MAX else None


# ---------------------------------------------------------------- ✨ of the Scene's own engines -------------------------------
FX_ASK = True    # D-645 (hers, 21/11: "the listener hears a jazz song in my fart"): a ticked FX is asked as ONE short sound, her
                 # label said as a label, no mood / tempo / instruments / times (they invited the song). False = the old question


def _fx_question(it, own):
    """D-645: the ✨ question for a scene's sound effect: what sound it is and how it sounds, nothing it does not have."""
    dur = it.get("dur_s")
    q = ("Listen to this short audio clip" + (f" ({float(dur):.2f} s long)" if dur else "") + ". It is a sound effect for a video "
         "(something a person or a thing in the scene makes), not a song.")
    if it.get("note"):
        q += f' Her label for it, a label and not words heard in the audio: "{it["note"].rstrip(".")}".'
    q += (" Say what sound it is and how it sounds: short or long, loud or soft, wet or dry, one hit or repeated. Describe only "
          "what you hear: if there is no music, no speech, no instrument in it, do not mention them. No times.")
    return q + (" Answer with plain text: no title, no preamble, no list, no markdown." if own else
                " Answer with one or two plain sentences, at most 40 words: no title, no preamble, no list, no markdown.")


def _mmss(s):
    s = max(0.0, float(s))
    return f"{int(s // 60):02d}:{s - 60 * int(s // 60):06.3f}"


def clip_plan(used_s, frames_per_video=None, image_mp=None, fps=24.0):
    """D-747: the frames a clip is shown by -> (moments in seconds from its first frame, megapixels of each frame; 0 = as it
    is). At CLIP_SEE_FPS over the used_s seconds H3 reads, from frame 0, the last frame read included; the budget
    frames_per_video x image_mp shared by them; under CLIP_MIN_MP each, fewer frames spread evenly (first and last kept)."""
    n = max(1, int(round(float(used_s) * fps)))
    step = max(1, int(round(fps / CLIP_SEE_FPS)))
    idx = list(range(0, n, step))
    if idx[-1] != n - 1:
        idx.append(n - 1)
    mp = (image_mp if image_mp is not None else CLIP_MP)
    if not mp:                                            # image_mp 0 = pictures as they are: no budget to share
        return [i / fps for i in idx], 0.0
    budget = float(frames_per_video or CLIP_FRAMES) * float(mp)
    most = max(1, int(budget / CLIP_MIN_MP + 1e-9))
    if len(idx) > most:
        idx = [(n - 1) // 2] if most == 1 else sorted({int(round(i * (n - 1) / (most - 1))) for i in range(most)})
    return [i / fps for i in idx], round(budget / len(idx), 4)


def clip_timeline(moments, used_s, own, first=1):
    """Frame numbers refer to the outgoing pictures. Times start at the first frame of the trim."""
    span = f"picture {first}" if len(moments) == 1 else f"pictures {first}-{first + len(moments) - 1}"
    return (f"{span}, its frames at " + ", ".join(_mmss(t) for t in moments)
            + f" of the clip (the {used_s:.2f} s of it the video model reads"
            + ("" if own else f"; at most {clip_words(used_s)} words") + ")")


def _clip_question(want, moments, used, own):
    """D-746: the pictures' block with clips in it — every file by its @tag, the pictures numbered as they are sent (a clip
    = its frames, each with its moment), her note when she wrote one (never needed), then the clip principle and the format."""
    import director_llm as L
    q = "Describe these files for a video model." + (" For a picture: who or what is in it, pose, framing, light, place; only "
                                                      "what is visible." if any(it["kind"] != "clip" for it in want) else "")
    entries, p = [], 0
    for i, it in enumerate(want, 1):
        tag = it.get("tag") or it["port"]
        if it["kind"] == "clip":
            ts = moments[it["port"]]
            a, p = p + 1, p + len(ts)
            e = f"{i}. {tag}, a video clip: " + clip_timeline(ts, used[it["port"]], own, a)
        else:
            p += 1
            e = f"{i}. {tag}, picture {p}, the {it['role']} of the scene"
        if it.get("note"):
            e += f" (she says it is: {it['note'].rstrip('.')})"
        entries.append(e)
    q += f" You get {len(want)} file{'s' if len(want) > 1 else ''} as {p} pictures, in this order: " + "; ".join(entries) + ". "
    q += CLIP_RULE
    if source := edit_clip(want):
        q += EDIT_CLIP if len(want) == 1 else f" For {source.get('tag') or source['port']} alone:{EDIT_CLIP}"
    q += (" Answer with one line per file, in the same order: the file's tag, a colon, then its description on that same line. "
          "No title, no preamble, no markdown." if own else
          " Answer with one line per file, in the same order: the file's tag, a colon, then its description on that same line: "
          + ("at most 80 words for a picture, " if any(it["kind"] != "clip" for it in want) else "")
          + "a clip at most the words given with it. No title, no preamble, no markdown.")
    for it in want:                       # a row's own focus: what is asked about that file
        f = str(it.get("focus") or "").strip()
        if f:
            q += f" For {it.get('tag') or it['port']}: " + f + ("" if f[-1] in ".!?" else ".")
            q += f" {L.HER_FOCUS}" if it is source else ""
    return q


# D-771: the people of the photograph she edits, read alone. Asked with everything else, no eye ever saw a crooked smile.
# Where they look is not asked: the photograph holds it, and what the eyes say of it ends up in the prompt.
FACES = ("For every person in this photograph write one short sentence that starts with their place in the frame. Say where their "
         "body leans, name the expression of the whole face and tell how the brows, the eyelids and the mouth make it. One reading only. "
         "What cannot be seen clearly is uncertain. Name closed eyes, or eyes nearly closed, when they are so.")


def faces_question(source):
    """FACES with her own words on that photo: they win, as everywhere."""
    import director_llm as L
    note, focus = (str(source.get(k) or "").strip() for k in ("note", "focus"))
    return (FACES + (f"\n\nWhat the photograph is, in her words: {note}" if note else "")
            + (f"\n\n{focus}\n{L.HER_FOCUS}" if focus else ""))


def edit_clip(want):
    """The clip these files are an edit of, None when there is none or its ➜ sampler is off."""
    return next((m for m in want if m["kind"] == "clip" and m.get("clip_role") == "edit" and m.get("send") is not False), None)


def edit_photo(want):
    """The Edit source among these files, None when there is none or its ➜ sampler is off."""
    return next((it for it in want if it.get("image_role") == "edit" and it.get("send") is not False), None)


def question(want, own=False, clock=None, still=False):
    """D-429b: ONE question for all the files of a block (her rule: one call for the pictures, one for the audio). Each file is
    named by its @tag, its role and her note, in the order the parts are sent; the answer = one "@tag: ..." line per file.
    own = her system is on (D-438): no word limit of ours (her .md decides how long), the format stays."""
    kind = "voice" if want[0]["kind"] == "sound" else "image"
    q = QUESTIONS[kind]
    if still and kind == "image":
        names = [it.get("tag") or it["port"] for it in want]
        q = ("Describe the visible spatial relationships from the camera's viewpoint so that each surface can be "
             "located in the same composition. Treat the labels as guidance about the intended visual role. ")
        if len(want) == 1:
            q += "Return one plain paragraph."
        else:
            q += "Return one line per file in input order. Begin each line with its supplied tag and a colon."
        base = edit_photo(want)
        if base:        # D-770: who takes somebody's place may take their clothes too, and the writer never sees the photo
            q += (f" For every person in {base.get('tag') or base['port']} also give their place in the frame, the pose of their body "
                  "and their clothing. Leave their head and their face out.")
        return q + "\n" + "\n".join(f"{name} {it.get('note') or ''} {it.get('focus') or ''}".strip()
                                    for name, it in zip(names, want))
    if FX_ASK and len(want) == 1 and want[0].get("fx") and kind == "voice":
        f = str(want[0].get("focus") or "").strip()
        return _fx_question(want[0], own) + ((" Focus: " + f + ("" if f[-1] in ".!?" else ".")) if f else "")
    if len(want) == 1:
        it = want[0]
        q += (" Answer with plain text: no title, no preamble, no list, no markdown." if own else
              " Answer with ONE plain paragraph, at most 100 words: no title, no preamble, no list, no markdown.")   # D-426
        q += f" It is the {it['role']} of the scene."
        if it.get("note"):
            q += f" She says it is: {it['note'].rstrip('.')}."
    else:
        q += (f" You get {len(want)} files, in this order: "
              + "; ".join(f"{i}. {it.get('tag') or it['port']}, " + ("a short sound effect of the scene, not a song"
                                                                    if FX_ASK and it.get("fx") else f"the {it['role']} of the scene")
                          + ((f' (her label, not words in the audio: "{it["note"].rstrip(".")}")' if FX_ASK and it.get("fx") else
                              f" (she says it is: {it['note'].rstrip('.')})") if it.get("note") else "") for i, it in enumerate(want, 1))
              + (". Answer with one line per file, in the same order: the file's tag, a colon, then its description on that same "
                 "line. No title, no preamble, no markdown." if own else
                 ". Answer with one line per file, in the same order: the file's tag, a colon, then one plain sentence group of "
                 "at most 80 words. No title, no preamble, no markdown."))
    for it in want:                       # D-467: the track is heard as the scene's part; its times are the writer's At
        c = (clock or {}).get(it["port"])
        if not c:
            continue
        tag = it.get("tag") or it["port"]
        q += (f" {tag} is the part of the track this scene uses ({c['dur']:.2f} s long)." if c["cut"] else
              f" The scene uses {tag} from {c['start']:.2f} s of the file for {c['dur']:.2f} s: count the times from "
              f"{c['start']:.2f} s of the file (that moment = 00:00.000).")
        q += (f" After its description, on the same line, give the time of its first sound and of every change, beat or accent "
              f"that matters, each as MM:SS.mmm from the start of this audio and a few words (\"00:01.250 first piano note\").")
    def dot(f):
        f = str(f or "").strip()
        return f + ("" if not f or f[-1] in ".!?" else ".")
    for it in want:                       # a row's own focus: what is asked about that file
        f = dot(it.get("focus"))
        if f:
            q += (f" For {it.get('tag') or it['port']}: " if len(want) > 1 else " Focus: ") + f
    return q


def enhance_media(items, engine, server, cache, *, kinds, read=None, log=None, ask=None, system="", scene_s=None,
                  folder=None, still=False, windows=None):
    """✨ for the scene's files of `kinds` (("image",) with the engine that sees, ("sound",) with the one that hears): ONE call for
    all of them (D-429b), cache first (key = the files' hashes + question + model). Fills item["seen"]; returns rows
    {port, tag, src, text, note}, one per file. ask(server, model, question, parts) -> text (tests pass their own).
    system = her .md's text (D-437; "" = ours: the question alone), in the cache key too.
    scene_s (D-467): the scene's length — the track is sent as the part the scene uses (from its `start`, a WAV cut into
    `folder`) and asked for its times on the scene's clock.
    D-746 / D-747: a clip (kinds with "clip") is sent as its frames at CLIP_SEE_FPS (clip_plan: the engine's frames_per_video x
    image_mp megapixels shared by them) over the seconds the video model reads of it — windows = {port: seconds from its first frame} (the profile's clip_window; absent =
    the whole clip) — each told with its moment, so the answer can give the clip's times."""
    import director_llm as L
    log = log or (lambda *_: None)
    want = [i for i in items if i["kind"] in kinds and not (still and i["kind"] == "clip")]
    rows = [{"port": it["port"], "tag": it.get("tag", ""), "src": "none", "text": "", "note": ""} for it in want]
    if not want:
        return rows
    caps = (engine or {}).get("caps") or {}
    model = (engine or {}).get("model") or ""
    sound = "sound" in kinds

    def say_all(note, src="none"):
        for r in rows:
            r.update(src=src, note=note)
        return rows
    if not engine:
        return say_all("no engine on the Director that " + ("hears: plug a Succy LLM on its 'engine_hears'" if sound else
                                                            "sees: plug a Succy LLM on its 'engine_sees'"))
    if (sound and caps.get("hears") is False) or (not sound and caps.get("sees") is False):
        return say_all("the Director's engine does not " + ("hear" if sound else "see") + ": plug one that does, or write it yourself (✨ off)")
    rd = read or (lambda x: x)
    clock, files = {}, {}
    for it in want:                                       # D-467: the part of the track the scene uses
        if ("sound" in kinds and scene_s and it.get("role") == "soundtrack"
                and (it.get("from_track") or not it.get("sing"))     # Sync: the locked track keeps its own time (Track cuts per slice)
                and not (FX_ASK and it.get("fx"))):   # D-645: an FX: no clock
            if it.get("slice_wav"):
                clock[it["port"]] = {"start": float(it.get("start") or 0.0), "dur": float(scene_s), "cut": True}
                files[it["port"]] = it["slice_wav"]
            else:
                src = rd(it["file"])
                cut = M.wav_piece(src, it.get("start") or 0.0, scene_s, folder) if (src and folder) else None
                clock[it["port"]] = {"start": float(it.get("start") or 0.0), "dur": float(scene_s), "cut": bool(cut)}
                if cut:
                    files[it["port"]] = cut
    moments, used, out, mps = {}, {}, set(), {}                    # D-746: the clips, by the frames the video model reads
    for it, r in zip(want, rows):
        if it["kind"] != "clip":
            continue
        start = float(it.get("in_s") or 0.0)
        s = (windows or {}).get(it["port"])
        if s is None:                                     # no profile window: the whole clip
            path = rd(it["file"])
            s = M.clip_seconds(path) if path else None
            s = (s - start) if s is not None else None
        if not s or s <= 0:                               # this clip stays out with its note; the others are read
            r["note"] = "the clip could not be read, or is too short for the video model (5 frames at least)"
            out.add(it["port"])
            continue
        used[it["port"]] = round(float(s), 3)
        moments[it["port"]], mps[it["port"]] = clip_plan(s, (engine or {}).get("frames_per_video"), (engine or {}).get("image_mp"))
    sysm = str(system or "").strip()                      # D-437: another system = written again ("" = the key of before)
    face = media_base_key(want, system, scene_s, kinds, still=still, windows=used)
    sett = L.settings_of(engine or {})                    # D-436: another seed = written again ("" = the key of before)
    source = edit_photo(want) if still else None

    def plan(ws):
        clips = [[it["hash"], float(it.get("in_s") or 0.0), used[it["port"]], len(moments[it["port"]]), mps[it["port"]]]
                 for it in ws if it["kind"] == "clip"]
        q = (_clip_question(ws, moments, used, own=bool(sysm)) if clips else
             question(ws, own=bool(str(system or "").strip()), clock=clock, still=still))
        key = "scn:" + hashlib.sha256(canonical([[it["hash"] for it in ws], q, model] + ([sett] if sett else [])
                                                + ([["system", sysm]] if sysm else [])
                                                + ([["clock", clock]] if clock else [])
                                                + ([["clips", clips]] if clips else [])
                                                + ([["faces", faces_question(source)]] if source else [])).encode("utf-8")).hexdigest()[:32]
        return q, key, clips
    mp = (engine or {}).get("image_mp")
    while True:                                           # again only when a clip's frames could not be read: without it
        ask_w = [it for it in want if it["port"] not in out]
        if not ask_w:
            return rows
        q, key, clips = plan(ask_w)
        hit = cache.get(key)
        if hit and hit.get("text"):
            got, src = hit["text"], "cache"
            break
        frames, lost = {}, False
        for it, r in zip(want, rows):
            if it["kind"] != "clip" or it["port"] in out:
                continue
            f = rd(it["file"])
            got_f = (L.video_frames(f, 0, max_side=0, max_mp=mps[it["port"]],
                                    at=[float(it.get("in_s") or 0.0) + t for t in moments[it["port"]]]) if f else [])
            if len(got_f) == len(moments[it["port"]]):
                frames[it["port"]] = got_f
            else:
                r["note"] = "the clip could not be read (its frames)"
                out.add(it["port"])
                lost = True
        if lost:
            continue
        parts, bad = [], []
        for it, r in zip(want, rows):
            if it["port"] in out:
                continue
            if it["kind"] == "clip":
                parts.extend(frames[it["port"]])
                continue
            f = files.get(it["port"]) or rd(it["file"])
            part = (L.sound_part(f) if it["kind"] == "sound" else L.image_part(f, max_mp=mp)) if f else None
            if part:
                parts.append(part)
            else:
                bad.append(it)
                r["note"] = "the file could not be read (a sound must be WAV or MP3)"
        if bad:
            return rows
        room = (((1024 + 768 * len(ask_w)) if sysm else 256 + 256 * len(ask_w))   # D-747: a clip's words grow with its seconds
                + sum(2 * clip_words(c[2]) for c in clips))
        def look(q, parts):
            return ask(server, model, q, parts) if ask else L.ask_with_system(
                server, model, sysm, q, parts, max_tokens=room, temperature=0.3)
        try:
            got = look(q, parts)
            faces = look(faces_question(source), [parts[ask_w.index(source)]]) if source else ""
        except L.LLMError as err:                # D-432 (her rule): the LLM said no = the workflow stops, nothing empty goes on
            raise L.LLMError(f"✨ {'audio' if sound else 'pictures'} of the scene: {err} The workflow stopped here.")
        got = "\n".join(" ".join(x.split()) for x in str(got).splitlines() if x.strip())
        if source:                                        # what the second look saw goes on that photo's own line
            seen, _notes = own_text([dict(it) for it in ask_w], kinds, got)
            for r in seen:
                if r["port"] == source["port"]:
                    r["text"] = f"{r['text']} {' '.join(str(faces).split())}".strip()
            got = kept_text(seen) if len(ask_w) > 1 else seen[0]["text"]
        cache.put(key, {"text": got, "model": model})
        cache.put(face, {"text": got, "model": model})    # D-496 A: the Scene's face, whatever model wrote it
        src = "llm"
        log(f"✨ {len(ask_w)} file(s) in one call: {model}")
        break
    mine, _notes = own_text(ask_w, kinds, got if len(ask_w) > 1 else " ".join(got.split()))
    by_port = {m["port"]: m for m in mine}
    for it, r in zip(want, rows):
        m = by_port.get(it["port"])
        if m is not None:
            r.update(src=src if m["text"] else "none", text=m["text"], note="" if m["text"] else "the answer did not name it")
    return rows


def face_windows(sc):
    """The locally knowable window. A different final render (Track, Stack, relay_finish) must miss this key."""
    pf = sc["preflight"]
    eff = pf["effective"]
    t = pf["edit_time"] or h3_plan.timing(sc["duration"], eff["anchored"],
                                         h3_plan.LAST_FRAME_CUT if eff["attach"] == "Last frame" else None)
    return clip_windows(sc["media"], t)


def clip_windows(items, timing):
    if not any(m["kind"] == "clip" for m in items):
        return {}
    from h3_profile import clip_window
    return {m["port"]: clip_window({"time": timing}, m.get("dur_s"), edit=m.get("clip_role") == "edit" and m.get("send") is not False)
            for m in items if m["kind"] == "clip"}


def media_base_key(want, system, scene_s, kinds, still=False, windows=None):
    """The face may reuse only a description of the same interval. Keep the keys of blocks without clips."""
    key = [[it["hash"] for it in want], ("faces" if edit_photo(want) else "image") if still else "", str(system or "").strip(),
           [str(it.get("focus") or "").strip() for it in want], float(scene_s or 0) if "sound" in kinds else 0.0,
           [float(it.get("start") or 0.0) for it in want if "sound" in kinds]]
    if any(m["kind"] == "clip" for m in want):
        edit = edit_clip(want)
        if windows is None:
            timed = h3_plan.edit_timing(edit.get("video_s"))[0] if edit else None
            windows = clip_windows(want, timed or h3_plan.timing(scene_s or 5, False))
        key.append([[float(m.get("in_s") or 0), round(windows.get(m["port"], 0), 3)] for m in want if m["kind"] == "clip"])
        if edit:
            key.append("edit")
    return "scnf:" + hashlib.sha256(canonical(key).encode("utf-8")).hexdigest()[:32]


def peek_media(items, cache, *, kinds, system="", scene_s=None, still=False, windows=None):
    """The face before the Run. Never fill the wire's items."""
    want = [dict(i) for i in items if i["kind"] in kinds]
    if not want:
        return []
    hit = cache.get(media_base_key(want, system, scene_s, kinds, still=still, windows=windows))
    if not (hit and hit.get("text")):
        return [{"port": it["port"], "tag": it.get("tag", ""), "src": "wait", "text": "", "note": NEEDS_RUN} for it in want]
    got = hit["text"]
    mine, _n = own_text(want, kinds, got if len(want) > 1 else " ".join(got.split()))
    return [{"port": m["port"], "tag": m["tag"], "src": "cache" if m["text"] else "none", "text": m["text"],
             "note": "" if m["text"] else "the answer did not name it"} for m in mine]


NEEDS_RUN = "✨ at the next Director Run"


# ---------------------------------------------------------------- D-429: her words instead of the ✨ ------------------------
_LINE_TAG = re.compile(r"^\s*@([A-Za-z_][\w-]*)\s*[:\-—]\s*(.*)$")


def kept_text(rows):
    """What 🔒 Keep & edit copies into her box: one "@tag: text" line per file the engine described (the rows of enhance_media)."""
    return "\n".join(f"{r.get('tag') or r['port']}: {r['text']}" for r in rows or [] if r.get("text"))


def own_text(items, kinds, text):
    """Her words for the files of `kinds` (✨ off, or 🔒 kept): "@tag: description" lines go to that file (a line without a tag
    goes on the line before); words before any tag go to the first file. Fills item["seen"]; -> (rows, notes)."""
    want = [i for i in items if i["kind"] in kinds]
    by_tag = {str(i.get("tag") or "").lower(): i for i in want}
    got, cur, loose, notes = {}, None, [], []
    for line in str(text or "").splitlines():
        m = _LINE_TAG.match(line)
        if m and ("@" + m.group(1)).lower() in by_tag:
            cur = by_tag["@" + m.group(1).lower()]
            got.setdefault(cur["port"], []).append(m.group(2).strip())
        elif m and SCENE_TAG.match(m.group(1)):
            notes.append(f"@{m.group(1)} is not a file of this block: its words are left out.")
            cur = None
        elif line.strip():
            (got.setdefault(cur["port"], []) if cur else loose).append(line.strip())
    if loose and want:
        got.setdefault(want[0]["port"], []).insert(0, " ".join(loose))
    elif loose:
        notes.append("Your words have no file to go to (this block is empty).")
    rows = []
    for it in want:
        t = " ".join(x for x in got.get(it["port"], []) if x).strip()
        if t:
            it["seen"] = t
        rows.append({"port": it["port"], "tag": it.get("tag", ""), "src": "mine" if t else "empty", "text": t,
                     "note": "" if t else "nothing written for it"})
    return rows, notes


# ---------------------------------------------------------------- the SCENE wire ---------------------------------------------
def chain_of(wire):
    """The SCENE wire (or nothing) -> a fresh list of scenes (the wire upstream is never touched)."""
    if isinstance(wire, dict) and isinstance(wire.get("scenes"), list):
        return json.loads(json.dumps(wire["scenes"]))
    return []


def add_scene(wire, sc):
    return {"version": VERSION, "scenes": chain_of(wire) + [sc]}


def normalize_chain(scenes, context=None):
    """Apply final-position rules (1..N) to an ordered list of scene dicts -> (scenes, notes)."""
    out, notes = [], []
    for idx, raw_sc in enumerate(scenes or ()):
        sc = json.loads(json.dumps(raw_sc))
        sc, more = resolve_scene(sc, n=idx + 1, context={**(context or {}),
                                                   **previous_join(out[-1] if out else {})})
        notes.extend(f"Scene {idx + 1}: {x}" for x in more)
        out.append(sc)
    return out, notes


def merge_scenes(ordered_wires):
    """Merge an ordered sequence of SUCCY_SCENE wires into one normalized SCENE wire -> (wire, notes)."""
    flat = [sc for w in (ordered_wires or ()) for sc in chain_of(w)]
    seen = {}                                    # D-688 (A8, her choice): the same Scene node twice = refused, never played twice
    for i, sc in enumerate(flat):
        nid = str(sc.get("node_id") or "")
        if nid and nid in seen:
            raise ValueError(f"Scene {seen[nid] + 1} reaches this Stack twice (the same Scene in two slots, or shared upstream): "
                             "wire it once.")
        if nid:
            seen[nid] = i
    normalized, notes = normalize_chain(flat)
    return {"version": VERSION, "scenes": normalized}, notes


def summary(sc):
    """One line for the face: what the scene holds and who is in it."""
    roles = {}
    for m in sc["media"]:
        r = m["role"] + (" (LLM only)" if m.get("send") is False else "")
        roles[r] = roles.get(r, 0) + 1
    parts = [f"{v} {k}" for k, v in roles.items()]
    if sc.get("cast_nobody"):
        return (", ".join(parts) or "no files") + " · CAST: nobody"
    if sc.get("cast"):                   # D-485: her CAST says who, with how many of their files switched off
        off = sum(len(r["off"]) for r in sc["cast"])
        return (", ".join(parts) or "no files") + " · CAST: " + ", ".join("@" + r["name"] for r in sc["cast"]) + \
            (f" ({off} off)" if off else "")
    return (", ".join(parts) or "no files") + (" · who: " + ", ".join("@" + w for w in sc["who"]) if sc["who"]
                                               else " · who: as the scene before")

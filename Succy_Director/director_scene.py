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
           "cast_hold": []}                  # Audit 07: the face's memory of the voice / clip offs of Subjects out of the CAST (never read here)

QUESTIONS = {
    "image": "Describe this picture for a video model: who or what is in it, pose, framing, light, place. Only what is visible.",
    "voice": "Describe this audio for a video model: music, voice or sounds; mood, tempo, instruments, changes. Not the words.",
}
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
        out.append({"name": name, "off": sorted(set(off))})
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
    is_chained = chained(prev_n, attach)
    for key, role, _kinds, _max in SPACES:
        got = list((spaces or {}).get(key) or [])
        if key == "first" and is_chained and got:
            notes.append(f"First frame: this scene starts from the last frame of scene {prev_n} ({attach}); yours is left out.")
            continue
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
            for f in ("dur_s", "row_s", "seen", "focus"):
                if m.get(f) not in (None, ""):
                    it[f] = m[f]
            if mode == "sing":
                it["sing"] = True
            if mode == "llm" if mode else m.get("send") is False:      # D-466: 📖 LLM only — described to the writer, never sent
                it["send"] = False
            items.append(it)
    have = {i["tag"].lower() for i in items}
    for m in _MENTION.finditer(str(story or "")):
        w = m.group(1).rstrip("-")
        if SCENE_TAG.match(w) and "@" + w.lower() not in have:
            notes.append(f"@{w} is not in this scene's drawers.")
    fitted, fit_cut = False, None
    longest = h3_plan.longest_s(attach if is_chained else "New shot", H3_MAX_S)     # where Fit and [A] stop
    bgs = [i for i, bg, _mode in audio if bg]
    if len(bgs) > 1:
        notes.append(f"Audio: one BG per scene: {bgs[-1]['tag']} is the BG, {', '.join(i['tag'] for i in bgs[:-1])} are FX.")
    track = bgs[-1] if bgs else next((i for i, _bg, mode in audio if mode != "reference"), None)   # an FX "reference" is a sound like a voice
    track_mode = next((mode for i, _bg, mode in audio if i is track), None)
    if bgs and track_mode == "copy":                         # the BG has no copy: absent (or saved) = reference
        track_mode = "reference"
    if track:
        track["role"] = "soundtrack"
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
        length = track.get("dur_s", track.get("row_s"))             # Python's own measure, else the one the browser saved on the row
        left = (length - o["start"]) if length is not None else None
        if o["fit"] == FITS[1]:
            if left is None:
                notes.append("Fit: the audio's length is unknown: the duration stays as you set it.")
            elif left < 0.2:
                notes.append(f"Fit: start at {o['start']:.2f} s is past the end of the audio ({length:.2f} s).")
            else:
                fitted, duration = True, round(min(left, longest), 3)
                if left > longest:
                    fit_cut = round(left, 3)
                    notes.append(f"R29: the audio is {left:.1f} s, H3 takes {H3_MAX_S:g} s at most: the scene is cut at {duration:.2f} s.")
        elif left is not None and left + 0.05 < duration:
            notes.append(f"The audio is {max(0.0, left):.2f} s from its start: the last {duration - max(0.0, left):.2f} s of the "
                         f"scene are silent (or set Fit = scene = audio length).")
    need = None if track and track.get("sing") else speech_need(story, fx=bool(track and track.get("fx")))   # Sync: the track times it
    if o["speech_fit"] and not fitted and need and duration + 1e-6 < need:
        notes.append(f"Duration {duration:.2f} s -> {need:.2f} s: its lines need it (~{SPEECH_WORDS_PER_S:g} words a second, "
                     f"{'the effect, ' if track and track.get('fx') else ''}1 s of closed lips at the end). Shorter, H3 rushes "
                     "the line or drops it ([A] next to Sec: off = your number as it is)."
                     + (" That is H3's longest take and the lines want more: split the scene in two." if need + GRID_S > H3_MAX_S else ""))
        duration = max(duration, min(need, round(longest, 3)))
    elif duration < H3_MIN_S:
        notes.append(f"{duration:.2f} s: H3 makes 4-15 s videos; shorter can come out rushed or silent.")
    if (fitted or not o["speech_fit"]) and need and duration + 0.25 < need:     # D-590: [A] off / Fit = the number stands; said once
        notes.append(f"Its lines want ~{need:.2f} s, the scene is {duration:.2f} s: they come out fast or get cut "
                     + ("(Fit: the audio decides)." if fitted else "([A] next to Sec makes it long enough)."))
    sc = {"story": str(story or "").strip(), "source": source if source in SOURCES else SOURCES[0], "duration": duration,
          "attach": attach if attach in ATTACHES else ATTACHES[0], "who": mentions(story), "mode": o["mode"], "media": items,
          "node_id": str(node_id or ""), "fit": o["fit"] if is_bg else FITS[0], "cast": cast_rows(o["cast"])}
    if o["image_mode"]:
        sc["image_mode"] = o["image_mode"]
    if cast_nobody(o["cast"]):
        sc["cast_nobody"] = True         # the Director: no one here, and no CAST taken from the scene before
    if fit_cut:
        sc["fit_cut"] = fit_cut          # the Director says it as R29
    if fx_items:                         # the other audios: FX of this scene (each its own tag in the story)
        sc["fx_items"] = fx_items
    if o["ping_pong"]:                   # D-601: read by the Bridge / Collect (the glue, the next scene's join), never by the writer
        sc["ping_pong"] = o["ping_pong"]                 # 1 / 2 / 3 = the way back's speed
    s = seed_of(seed)
    if s is not None:                    # D-470: the Bridge reads it; never the project (the writer's key does not see it)
        sc["seed"] = s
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
                  folder=None, still=False):
    """✨ for the scene's files of `kinds` (("image",) with the engine that sees, ("sound",) with the one that hears): ONE call for
    all of them (D-429b), cache first (key = the files' hashes + question + model). Fills item["seen"]; returns rows
    {port, tag, src, text, note}, one per file. ask(server, model, question, parts) -> text (tests pass their own).
    system = her .md's text (D-437; "" = ours: the question alone), in the cache key too.
    scene_s (D-467): the scene's length — the track is sent as the part the scene uses (from its `start`, a WAV cut into
    `folder`) and asked for its times on the scene's clock."""
    import director_llm as L
    import director_media as M
    log = log or (lambda *_: None)
    want = [i for i in items if i["kind"] in kinds]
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
    q = question(want, own=bool(str(system or "").strip()), clock=clock, still=still)
    face = media_base_key(want, system, scene_s, kinds, still=still)
    sett = L.settings_of(engine or {})                    # D-436: another seed = written again ("" = the key of before)
    sysm = str(system or "").strip()                      # D-437: another system = written again ("" = the key of before)
    key = "scn:" + hashlib.sha256(canonical([[it["hash"] for it in want], q, model] + ([sett] if sett else [])
                                            + ([["system", sysm]] if sysm else [])
                                            + ([["clock", clock]] if clock else [])).encode("utf-8")).hexdigest()[:32]
    hit = cache.get(key)
    src = "cache"
    if hit and hit.get("text"):
        got = hit["text"]
    else:
        parts, bad = [], []
        for it, r in zip(want, rows):
            f = files.get(it["port"]) or rd(it["file"])
            part = (L.sound_part(f) if it["kind"] == "sound" else L.image_part(f, max_mp=(engine or {}).get("image_mp"))) if f else None
            if part:
                parts.append(part)
            else:
                bad.append(it)
                r["note"] = "the file could not be read (a sound must be WAV or MP3)"
        if bad:
            return rows
        try:
            got = ask(server, model, q, parts) if ask else L.ask_with_system(
                server, model, sysm, q, parts, max_tokens=(1024 + 768 * len(want)) if sysm else 256 + 256 * len(want), temperature=0.3)
        except L.LLMError as err:                # D-432 (her rule): the LLM said no = the workflow stops, nothing empty goes on
            raise L.LLMError(f"✨ {'audio' if sound else 'pictures'} of the scene: {err} The workflow stopped here.")
        got = "\n".join(" ".join(x.split()) for x in str(got).splitlines() if x.strip())
        cache.put(key, {"text": got, "model": model})
        cache.put(face, {"text": got, "model": model})    # D-496 A: the Scene's face, whatever model wrote it
        src = "llm"
        log(f"✨ {len(want)} file(s) in one call: {model}")
    mine, _notes = own_text(want, kinds, got if len(want) > 1 else " ".join(got.split()))
    for r, m in zip(rows, mine):
        r.update(src=src if m["text"] else "none", text=m["text"], note="" if m["text"] else "the answer did not name it")
    return rows


def media_base_key(want, system, scene_s, kinds, still=False):
    """The Scene face's key of a ✨ (D-496 A): the same files + rows' focus + her system + the scene's length, whatever model."""
    return "scnf:" + hashlib.sha256(canonical([[it["hash"] for it in want], "image" if still else "", str(system or "").strip(),      # "" keeps its place: cached keys stay
                                               [str(it.get("focus") or "").strip() for it in want],
                                               float(scene_s or 0) if "sound" in kinds else 0.0,
                                               [float(it.get("start") or 0.0) for it in want if "sound" in kinds]]).encode("utf-8")).hexdigest()[:32]


def peek_media(items, cache, *, kinds, system="", scene_s=None, still=False):
    """D-496 A: the Scene's face before the Director's Run: the last ✨ of these files (any model) -> rows like enhance_media,
    src 'cache'; nothing known = src 'wait' with NEEDS_RUN. Never fills the wire's items (a copy is read)."""
    want = [dict(i) for i in items if i["kind"] in kinds]
    if not want:
        return []
    hit = cache.get(media_base_key(want, system, scene_s, kinds, still=still))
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


def normalize_chain(scenes):
    """Apply final-position rules (1..N) to an ordered list of scene dicts -> (scenes, notes)."""
    out, notes = [], []
    for idx, raw_sc in enumerate(scenes or ()):
        sc = json.loads(json.dumps(raw_sc))
        attach = sc.get("attach", ATTACHES[0])
        if idx > 0 and chained(idx, attach):
            media = list(sc.get("media") or ())
            dropped = [m for m in media if m.get("role") == "first frame"]
            if dropped:
                sc["media"] = [m for m in media if m.get("role") != "first frame"]
                notes.append(f"Scene {idx + 1}: starts from the last frame of scene {idx} ({attach}); first_frame left out.")
            longest = round(h3_plan.longest_s(attach, H3_MAX_S), 3)
            if sc.get("fit") == FITS[1] and float(sc.get("duration") or 0) > longest + 1e-6:
                orig_d = float(sc["duration"])
                sc["duration"] = longest
                sc["fit_cut"] = round(orig_d, 3)
                notes.append(f"Scene {idx + 1}: R29: duration trimmed to {longest:.2f} s ({attach} limit).")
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

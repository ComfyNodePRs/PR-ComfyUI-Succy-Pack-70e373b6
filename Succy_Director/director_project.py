# ====================================================================== #
#  director_project.py — the Director's project, for ANY video model     #
#  (D2 of SPEC_DIRECTOR, D-401). No ComfyUI, no model inside: a JSON     #
#  project (cast + segments), inherit / own field by field, and the      #
#  take key. What a field MEANS (slots, frames, tags) belongs to the     #
#  model's profile (Succy_H3/h3_plan.py + h3_profile.py for H3): resolve #
#  only takes the field table it is given.                               #
#    new_project / add_cast / add_segment / set_own / set_inherit         #
#    resolve(project, fields)  every segment's effective values          #
#    canonical / take_key      same recipe = same take = no new Run      #
#  She never forgets who was in the scene, or what she wore.             #
# ====================================================================== #
import copy
import hashlib
import json
import re
import uuid

VERSION = 1
SOURCES = ("Text", "Prampt", "LLM")
CAST_KINDS = ("person", "image", "clip", "sound", "look", "prompt")
NAME = re.compile(r"^[A-Za-z_][\w-]{0,39}$")
HANDLE = re.compile(r"(?<![\w@<])@([A-Za-z_][\w-]*)(?:\.(\w+))?")
# D-740: a Subject's type. Only Characters and Creatures act (presence, lines, voices, stage); a Cloth, an Item, a Background or a Style is
# worn, handled or stood in, and its audio is a sound of it, never a voice. No subject_type on the item = a Character (old Casts)
ACTORS = ("Character", "Creature")


def actor(item):
    """A Cast person who acts: a Character or a Creature."""
    return bool(item) and item.get("kind") == "person" and item.get("subject_type", "Character") in ACTORS


def video_subject(item):
    """A Cast Subject whose active media is a single video clip (D-750)."""
    return bool(item) and item.get("kind") == "person" and item.get("subject_type") == "Video"


# ---------------------------------------------------------------- the project ------------------------------------------------
def copy_project(project):
    """A deep copy of the project that SHARES the Audio Track's big arrays (waveform: a song of 4 min = ~90 MB a copy).
    Audit D-685 A12: three deepcopies per Run duplicated it; nobody writes into it, so one is plenty — Succubus."""
    memo = {}
    trk = project.get("audio_track") if isinstance(project, dict) else None
    if isinstance(trk, dict):
        for v in trk.values():
            if hasattr(v, "shape"):
                memo[id(v)] = v
    return copy.deepcopy(project, memo)


def _uid():
    return uuid.uuid4().hex[:10]


def new_project(name="Untitled", width=1344, height=768):
    return {"version": VERSION, "name": name, "size": {"w": int(width), "h": int(height)}, "start_from": None,
            "seed_base": 1, "settings": {"llm": None}, "defaults": {}, "cast": [], "segments": [], "chosen": {}, "keep": {}}


def add_cast(project, kind, name, **data):
    """A new Cast item. The name is its @handle: one word, unique (case does not count)."""
    if kind not in CAST_KINDS:
        raise ValueError(f"Unknown cast kind: {kind}")
    if not NAME.match(name or ""):
        raise ValueError("Names are one word: letters, digits, _ or - (they become @handles).")
    if any(c["name"].lower() == name.lower() for c in project["cast"]):
        raise ValueError(f"@{name} is already in the Cast.")
    item = {"id": _uid(), "name": name, "kind": kind, **data}
    project["cast"].append(item)
    return item


def add_segment(project, label="", after=None):
    seg = {"uid": _uid(), "fields": {}, "takes": []}
    if label:
        seg["fields"]["label"] = {"state": "own", "value": label}
    segs = project["segments"]
    at = next((i + 1 for i, s in enumerate(segs) if s["uid"] == after), len(segs))
    segs.insert(at, seg)
    return seg


def set_own(seg, field, value):
    seg["fields"][field] = {"state": "own", "value": copy.deepcopy(value)}


def set_inherit(seg, field):
    seg["fields"].pop(field, None)


def cast_index(project):
    names = {c["name"].lower(): c for c in project["cast"] if c.get("kind") != "person"}
    names.update({c["name"].lower(): c for c in project["cast"] if c.get("kind") == "person"})   # audit 13: @Ada_image1 = the Subject
    return {c["id"]: c for c in project["cast"]}, names


# ---------------------------------------------------------------- inherit / own ----------------------------------------------
def resolve(project, fields):
    """Every segment's effective values -> [{uid, n, values{}, src{}}]. fields = {name: (from, default)} from the profile:
    from = "prev" (the segment before; seg 1 = the defaults), "project" (the project's size), "seed" (seed_base + n),
    "flow" (the segment before, carried on: a soundtrack's next slice), None (never inherited).
    src = "own", the number of the segment that owns the value, "project" or "local" (never inherited, left empty)."""
    defaults = {k: v[1] for k, v in fields.items()}
    defaults.update(copy.deepcopy(project.get("defaults") or {}))
    out, prev = [], None
    for n, seg in enumerate(project["segments"], 1):
        own = seg.get("fields") or {}
        vals, src = {}, {}
        for name, (frm, _d) in fields.items():
            mine = own.get(name)
            if mine is not None and mine.get("state", "own") == "own":
                vals[name], src[name] = copy.deepcopy(mine.get("value")), "own"
            elif frm is None:
                vals[name], src[name] = copy.deepcopy(defaults[name]), "local"
            elif frm == "project":
                s = project["size"]
                vals[name], src[name] = {"w": s["w"], "h": s["h"]}, "project"
            elif frm == "seed":
                vals[name], src[name] = int(project.get("seed_base", 1)) + n, "project"
            elif prev is None:
                vals[name], src[name] = copy.deepcopy(defaults[name]), "project"
            else:
                vals[name] = copy.deepcopy(prev["values"][name])
                src[name] = n - 1 if prev["src"][name] == "own" else prev["src"][name]
                if frm == "flow" and isinstance(vals[name], dict):       # the soundtrack goes on where seg n-1 stopped
                    vals[name]["start"] = round(float(vals[name].get("start", 0.0)) + float(prev["values"]["duration"]), 4)
        out.append({"uid": seg["uid"], "n": n, "values": vals, "src": src})
        prev = out[-1]
    return out


# ---------------------------------------------------------------- small shared helpers ---------------------------------------
def ref_of(v):
    """A slot value -> (cast id, k). "uid" or "uid.2" (person: 2nd image); video slots may be {"ref": .., "sound": bool}."""
    if isinstance(v, dict):
        v = v.get("ref")
    if not v:
        return None
    uid, _, k = str(v).partition(".")
    return uid, (int(k) if k.isdigit() else None)


def video_aliases(refs, by_id):
    """Public handles of the admitted clips, local to this scene. Audio has its own handle."""
    out, audio = {}, {r["of"]: r["tag"] for r in refs if r.get("role") == "video_sound" and r.get("of")}
    videos = [r for r in refs if r["kind"] == "video" and r.get("ref")]

    def bind(alias, tag):
        if alias in out:
            alias += "_" + tag.strip("<>").replace(" ", "").lower()
        while alias in out:
            alias += "_"
        out[alias] = tag

    for r in videos:
        item = by_id.get(r["ref"]) or {}
        alias = item.get("video_alias") or item.get("tag")
        if alias:
            bind(alias.lower(), r["tag"])
        if r.get("sound_tag"):
            audio[r["tag"]] = r["sound_tag"]
    for alias, tag in list(out.items()):
        if tag in audio:
            bind(alias + "_audio", audio[tag])
    return out


def clip_role(v):
    """A video slot's role: "edit" = the source video the target edits, else "reference" (absent on every older slot)."""
    return "edit" if isinstance(v, dict) and v.get("clip_role") == "edit" else "reference"


def note(rule, level, field, text):
    return {"rule": rule, "level": level, "field": field, "text": text}


def plural(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"


def media(item, k=None, by_id=None):
    """What of a Cast item changes the result: its file's hash and its cut (never its name or path)."""
    if item is None:
        return None
    if item["kind"] == "person":
        if video_subject(item):
            clips = item.get("clips") or []
            clp = by_id.get(clips[(k or 1) - 1]) if by_id and 0 < (k or 1) <= len(clips) else None
            return media(clp, None, by_id)
        imgs = item.get("images") or []
        img = by_id.get(imgs[(k or 1) - 1]) if by_id and 0 < (k or 1) <= len(imgs) else None
        return media(img, None, by_id)
    out = {"hash": item.get("hash") or f"nohash:{item.get('file', '')}"}
    for key in ("in_s", "out_s", "pick_frame"):
        if item.get(key) is not None:
            out[key] = item[key]
    return out


def bare(d):
    """A soundtrack as the recipe sees it: its media, not which Cast item it came from."""
    return {k: v for k, v in d.items() if k not in ("ref", "continues", "verses", "directions")} if isinstance(d, dict) else d


def files_of(item, by_id):
    """The files on disk behind a Cast item (a person = her images' files; a Video Subject = its active clip)."""
    if item["kind"] == "person":
        if video_subject(item):
            return [f for i in (item.get("clips") or [])[:1] for f in files_of(by_id.get(i) or {"kind": "?"}, by_id)]
        return [f for i in item.get("images") or [] for f in files_of(by_id.get(i) or {"kind": "?"}, by_id)]
    return [item["file"]] if item.get("file") else []


# ---------------------------------------------------------------- the take key ----------------------------------------------
def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def take_key(recipe):
    return hashlib.sha1(canonical(recipe).encode("utf-8")).hexdigest()[:12]


def find_take(seg, key, ok_only=True):
    for t in seg.get("takes") or []:
        if t.get("key") == key and (t.get("status") == "ok" or not ok_only):
            return t
    return None

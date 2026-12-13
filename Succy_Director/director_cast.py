# ====================================================================== #
#  director_cast.py — WHO is in the film (D5 of SPEC_DIRECTOR sez. 3,    #
#  D-415). Pure, no ComfyUI, no torch: the Succy Character node hands   #
#  it files already on disk; the Director (D6) hands it its engines.     #
#    options_of / OPTIONS   the Character's packed widget (per block:   #
#                           ✨ on)                                      #
#    person()               one Character -> Cast items (pictures,       #
#                           voices, clip, the person that holds them)    #
#    add_to_cast()          the CAST wire: the Cast before + this one    #
#    question()             the automatic question per block             #
#    roles()                up to 3 engines -> writer / eyes / ears      #
#    enhance_cast()         ✨: cache first, one call per block, the     #
#                           result on the Character's face (notify)      #
#    enhance_one()          D-423: the Character's own ✨, its engine   #
#    sheet()                the Character as text (its `text` output)    #
#  The CAST wire = {"version", "cast": [items]}: the same items as the   #
#  project's Cast (director_project.add_cast), so the Director only      #
#  appends them. The ✨ text never rides the workflow: to keep it she    #
#  copies it into her box (🔒 Keep & Edit).                              #
#  She is described once, properly. Then nobody gets her wrong.          #
# ====================================================================== #
import hashlib
import json
import os
import time

import director_llm as L
from director_project import ACTORS, NAME, actor, canonical

VERSION = 1
MAX_STACK_SLOTS = 16
BLOCKS = ("images",)                             # D-423: no ✨ for the voice; D-427: no "sharper text" either (one source)
MAX_IMAGES = 8                                   # same as the JS (Succy_Character.js) and the Python node
MAX_VOICES = 4
EVENT = "succy-character-enhance"               # the Director -> the Character's face (Succy_Character.js listens)
ROLE_OF = {"images": "eyes"}

QUESTIONS = {
    "images": "Describe this person's stable look for a video model: face, hair, body, clothes, accessories. "
              "Only what is visible; no actions, no background.",
}
# D-740: the ✨ question of the other Subject types (a Character keeps QUESTIONS["images"], so its cache keys stay put)
TYPE_QUESTIONS = {
    "Creature": "Describe this creature's stable physical traits for a video model: body shape and build, skin, fur, scales or "
                "feathers, colours and markings, eyes, horns, wings, tail and other appendages, proportions. Assume no human "
                "clothes unless they are visible. Only what is visible; no actions, no background.",
    "Cloth": "Describe only this garment or outfit for a video model: its cut and fit, fabrics, patterns, colours, closures, "
             "and the shoes and accessories that go with it. Ignore the mannequin or the model wearing it, and the background.",
    "Item": "Describe only this object or prop for a video model: its shape, materials, colours, texture, scale and details. "
            "No actions, no hands holding it, no background.",
    # D-743: one photo at a time (each view of the place is described alone; a scene joins only the views it lights)
    "Background": "Describe only this view of a location for a video model: which wall or area it shows, its fixed furnishings, "
                  "materials, lighting and colour palette, and what touches the left edge and the right edge of the frame. Call "
                  "each object by a plain, stable name, the one any other view of this place would use. Ignore any person in it.",
    # all the photos in ONE call: the style they share, never what they show (their subjects must not enter the scene)
    "Style": "Describe only the visual and artistic style these pictures share, for a video model: the medium and technique, the "
             "brushwork or line, the surface texture, the colour palette and its temperature, the logic of light and contrast, "
             "and how stylised the forms are. Ignore what the pictures depict: their people, objects, poses and scenes are not "
             "part of the style.",
}
PLAIN = " Answer with ONE plain paragraph, at most 120 words: no title, no preamble, no list, no markdown."   # D-426
PLAIN_VIEW = " Answer with ONE plain paragraph, at most 70 words: no title, no preamble, no list, no markdown."  # D-743: one view
NO_EYES = "the Director's engine does not see pictures: plug one that sees on 'engine_sees', or write the look yourself (✨ off)"
NO_ENGINE = "no engine on the Director that sees: plug a Succy LLM on its 'engine_sees'"
NEEDS_RUN = "✨ at the next Director Run"          # D-496 A: the Character asks nobody, the Director does its ✨

# the packed widget `options` (same keys and defaults as the JS: Succy_Character.js OPTIONS)
OPTIONS = {
    "images_on": True,
    "items": [], "next": {}, "fold": {},
    "system": "",                                 # D-437: the ✨ system ("" / ours = our question alone; else her .md)
    "sex": "-",                                   # D-578: M / F next to the name: the writer's pronouns + the voice's key
    "subject_type": "Character",                  # D-740: Character / Creature act; Cloth / Item / Background are worn, held, stood in; Style = how it is rendered
}
SEXES = ("-", "M", "F")
SUBJECT_TYPES = ("Character", "Creature", "Cloth", "Item", "Background", "Style")
KINDS = ("image", "clip", "voice")                # what a drawer row holds (D-421)
TAG = {"image": "img", "clip": "clip", "voice": "voice"}
PORT_KIND = {"image": "image", "voice": "voice", "clip": "clip"}     # socket name prefix -> row kind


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
        else:
            out[k] = str(v if v is not None else "")
    if out["subject_type"] not in SUBJECT_TYPES:
        out["subject_type"] = "Character"
    return out


# ---------------------------------------------------------------- the Cast ----------------------------------------------
def media_id(name, kind, k):
    """Stable ids (never random): the same Character gives the same Cast, so the recipes and the caches stay put."""
    return f"{name.lower()}.{kind}{k}"


def tag_of(name, kind, n):
    """Her handle for a drawer row: @Adine_img_3. Fixed: removing img_2 never renames img_3 (D-421)."""
    return f"@{name}_{TAG.get(kind, kind)}_{n}"


def port_kind(port):
    return PORT_KIND.get(str(port or "").split("_")[0])


def drawer(rows, port_media, read_file, kinds=None):
    """The drawer (D-421) -> (images, voices, clips, notes). rows = the packed `items` ({n, kind, file | port, note, sound}),
    port_media = {socket: [entries]} (what the wired sockets brought, already on disk), read_file(rel, kind) -> entry or None.
    Every entry comes back with its row's n, note (and j for the 2nd.. picture of a batch). A wired socket with no row yet (an old
    workflow, or the face never drawn) gets the next free number, in socket order. Rows keep her order.
    kinds = {socket: kind} for sockets whose name says no kind (the Scene's first_frame, ref_video_1...)."""
    out = {"image": [], "voice": [], "clip": []}
    notes, used, taken = [], set(), {}
    good = []
    for r in rows or []:
        if not isinstance(r, dict) or r.get("kind") not in KINDS:
            continue
        try:
            n = int(r.get("n"))
        except (TypeError, ValueError):
            continue
        if n < 1 or (r["kind"], n) in taken:
            continue
        taken[(r["kind"], n)] = True
        good.append(dict(r, n=n))
    for port in port_media:                                          # sockets with no row: numbered after hers
        if port_media[port] and not any(r.get("port") == port for r in good):
            k = (kinds or {}).get(port) or port_kind(port)
            if k:
                used_n = {r["n"] for r in good if r["kind"] == k}
                n = (next(i for i in range(1, len(used_n) + 2) if i not in used_n) if kinds   # the Scene: the lowest free number
                     else max(used_n | {0}) + 1)
                good.append({"n": n, "kind": k, "port": port, "note": ""})
    for r in good:
        k, note = r["kind"], str(r.get("note") or "").strip()
        extra = {"n": r["n"], "note": note}
        if k == "clip":
            extra["sound"] = r.get("sound", True) is not False
        if k != "clip" and str(r.get("focus") or "").strip():          # a sound or a picture row: what the ✨ asks for this file
            extra["focus"] = str(r["focus"]).strip()
        if k == "voice" and isinstance(r.get("bg"), bool):             # the Scene's audio rows: BG (True) or FX (False)
            extra["bg"] = r["bg"]
        if k == "voice" and r.get("mode") in ("copy", "reference", "over", "llm", "sing"):  # the Scene's audio rows: absent = copy
            extra["mode"] = r["mode"]
        if k == "voice" and r.get("dur_s"):                            # the browser's length: R37 only (dur_s drives Fit / loop: WAV)
            extra["row_s"] = r["dur_s"]
        if r.get("send") is False:                                     # D-466: ➜ sampler off = the LLM reads it, H3 never gets it
            extra["send"] = False
        if r.get("port"):
            got = port_media.get(r["port"]) or []
            used.add(r["port"])
        elif r.get("file"):
            one = read_file(r["file"], k)
            got = [one] if one else []
            if not one:
                notes.append(f"{TAG[k]}_{r['n']}: the file {str(r['file']).split('/')[-1]} is gone (drop it again).")
        else:
            got = []
        for j, m in enumerate(got, 1):
            out[k].append({**m, **extra, **({"j": j} if j > 1 else {})})
    return out["image"], out["voice"], out["clip"], notes


def _mid(name, kind, m, k):
    """The Cast id of a drawer entry: its row's n (+ _j for the 2nd.. picture of a batch), else its place (k)."""
    n = m.get("n") or k
    return media_id(name, kind, n) + (f"_{m['j']}" if m.get("j") else "")


def person(name, description="", images=(), voices=(), clip=None, opts=None, node_id="", auto_name=False):
    """One Character -> Cast items. images / voices = [{file, hash, n?, note?, j?}] (already on disk), clip = one or a list of
    {file, hash, n?, note?, sound?}. The person holds them by id; `voice` = the first voice (what the H3 plan reads today),
    `voices` = all of them; `clip` = the first clip, `clips` = all. Each item keeps her note and her @tag (D-421).
    voice_note = the note she wrote on her first voice (D-421 / D-423: the note IS the timbre, no ✨ for voices)."""
    name = str(name or "").strip()
    if not NAME.match(name):
        raise ValueError("The name is one word: letters, digits, _ or - (it becomes @" + (name or "Name") + " in the Director).")
    o = options_of(opts)
    items, ids = [], {"image": [], "voice": [], "clip": []}
    clips = clip if isinstance(clip, (list, tuple)) else ([clip] if clip else [])
    for kind, label, cast_kind, group in (("image", "image", "image", images), ("voice", "voice", "sound", voices),
                                          ("clip", "clip", "clip", clips)):
        for k, m in enumerate(group or (), 1):
            n = m.get("n") or k
            it = {"id": _mid(name, kind, m, k), "name": f"{name}_{label}{n}" + (f"_{m['j']}" if m.get("j") else ""),
                  "kind": cast_kind, "file": m["file"], "hash": m["hash"], "tag": tag_of(name, kind, n),
                  "note": str(m.get("note") or "").strip()}
            for f in ("dur_s", "row_s"):
                if m.get(f) is not None:
                    it[f] = m[f]
            if kind == "clip":
                it["sound"] = m.get("sound", True) is not False
            if kind == "image" and m.get("focus"):          # her focus on this picture: the ✨ only (voices have none)
                it["focus"] = m["focus"]
            if m.get("send") is False:                      # D-476: ➜ sampler off on a Character's row = the LLM reads it, H3 never gets it
                it["send"] = False
            items.append(it)
            ids[kind].append(it["id"])
    enh = {b: {"on": o[b + "_on"]} for b in BLOCKS}
    # D-427: ONE source for her description — ✨ on: the engine's look, her text box is not sent;
    # ✨ off: her text box, nothing from the engine
    desc = str(description or "").strip() if not o["images_on"] else ""
    first_note = next((it["note"] for it in items if it["kind"] == "sound" and it["note"]), "")
    sysm = L.system_file(o["system"])            # D-437: her .md read now (gone = the Run stops here, with its name)
    stype = o["subject_type"]
    p = {"id": name.lower(), "name": name, "kind": "person", "images": ids["image"], "voice": ids["voice"][0] if ids["voice"] else None,
         "voices": ids["voice"], "clip": ids["clip"][0] if ids["clip"] else None, "clips": ids["clip"], "description": desc,
         "her_description": str(description or "").strip(), "look": "",
         "voice_note": first_note,
         "sex": o["sex"] if o["sex"] in SEXES[1:] and stype in ACTORS else "",
         "enhance": enh, "node_id": str(node_id or "")}
    if stype != "Character":                     # D-740: a Character's item stays as before (the writer's cache keys)
        p["subject_type"] = stype
    if sysm:
        p["system"] = sysm
    if auto_name:
        p["auto_name"] = True
    items.append(p)
    return items


def handles(items):
    """The @ menu of the Character's text (D-421): her tags with their notes."""
    return [{"h": it["tag"][1:], "note": it.get("note") or it["kind"]} for it in items if it.get("tag")]


def cast_of(wire):
    """The CAST wire (or nothing) -> a fresh list of items (the wire upstream is never touched)."""
    if isinstance(wire, dict) and isinstance(wire.get("cast"), list):
        return json.loads(json.dumps(wire["cast"]))
    return []


def add_to_cast(wire, items):
    """The Cast before + this Character. Names are @handles: unique, case does not count."""
    cast = cast_of(wire)
    me = next(i for i in items if i["kind"] == "person")
    if any(c.get("kind") == "person" and c["name"].lower() == me["name"].lower() for c in cast):
        raise ValueError(f"@{me['name']} is already in the Cast: give this Character another name.")
    return {"version": VERSION, "cast": cast + list(items)}


def auto_name(name, wire):
    """D-430: an empty name = Subject_N, N = this Character's place on the cast chain (the ones before + 1). Unisex on purpose."""
    n = str(name or "").strip()
    if n:
        return n
    # a Subject_N she typed by hand before this one is skipped, like the face does (director-graph.js nameOf) — no fighting over names
    before = people(wire)
    used = {str(p.get("name") or "").strip().lower() for p in before}
    k = len(before) + 1
    while f"subject_{k}" in used:
        k += 1
    return f"Subject_{k}"


def people(wire):
    return [c for c in cast_of(wire) if c.get("kind") == "person"]


def resolve_stack_entries(slot_names, raw_stack, present_slots):
    """Resolve declarative stack JSON [{slot, on}] against currently wired slots."""
    present = set(present_slots)
    try:
        parsed = json.loads(raw_stack) if isinstance(raw_stack, str) else list(raw_stack or [])
    except Exception:
        parsed = []
    if not isinstance(parsed, list):
        parsed = []
    entries, seen = [], set()
    for item in parsed:
        if not isinstance(item, dict):
            continue
        slot = str(item.get("slot") or "").strip()
        if slot not in present or slot in seen:
            continue
        seen.add(slot)
        entries.append({"slot": slot, "on": item.get("on", True) is not False})
    for slot in slot_names:
        if slot in present and slot not in seen:
            seen.add(slot)
            entries.append({"slot": slot, "on": True})
    return entries


def rename_person_items(items, new_name):
    """Return a fresh copy of one person's cast items renamed to `new_name`."""
    new_name = str(new_name or "").strip()
    if not NAME.match(new_name):
        raise ValueError(f"Invalid Character name '{new_name}'.")
    copied = json.loads(json.dumps(items))
    p = next((it for it in copied if it.get("kind") == "person"), None)
    if not p:
        return copied
    old_lower = str(p.get("name") or "").lower()
    kind_map = {"image": "image", "sound": "voice", "clip": "clip"}
    id_map = {}
    for it in copied:
        if it.get("kind") == "person":
            continue
        file_kind = kind_map.get(it.get("kind"))
        if not file_kind:
            continue
        old_id = str(it.get("id") or "")
        prefix = f"{old_lower}.{file_kind}"
        suffix = old_id[len(prefix):] if old_id.lower().startswith(prefix) else "1"
        n_str = suffix.split("_")[0] or "1"
        new_id = f"{new_name.lower()}.{file_kind}{suffix}"
        id_map[old_id] = new_id
        it["id"] = new_id
        it["name"] = f"{new_name}_{file_kind}{suffix}"
        it["tag"] = tag_of(new_name, file_kind, n_str)
    p["id"] = new_name.lower()
    p["name"] = new_name
    for key in ("images", "voices", "clips"):
        p[key] = [id_map.get(i, i) for i in (p.get(key) or [])]
    if p.get("voice"):
        p["voice"] = id_map.get(p["voice"], p["voice"])
    if p.get("clip"):
        p["clip"] = id_map.get(p["clip"], p["clip"])
    return copied


def merge_casts(ordered_wires):
    """Merge an ordered sequence of SUCCY_CAST wires into one deduplicated Cast.
    D-688 (A8, her choice "always refuse"): the SAME Character node reaching twice (two slots, or shared upstream) stops the Run,
    named or not; two different empty Characters still get their own Subject_N."""
    merged, used, nodes = [], set(), set()
    for wire in ordered_wires or ():
        chunks, cur = [], []
        for it in cast_of(wire):
            cur.append(it)
            if it.get("kind") == "person":
                chunks.append(cur)
                cur = []
        if cur and chunks:
            chunks[-1].extend(cur)
        for chunk in chunks:
            p = next((it for it in chunk if it.get("kind") == "person"), None)
            if not p:
                continue
            name = str(p.get("name") or "").strip()
            low = name.lower()
            nid = str(p.get("node_id") or "")
            if nid and nid in nodes:
                raise ValueError(f"@{name} reaches this Stack twice (the same Character in two slots, or shared upstream): "
                                 "wire it once.")
            if nid:
                nodes.add(nid)
            if p.get("auto_name") and low in used:
                idx = 1
                while f"subject_{idx}" in used:
                    idx += 1
                name = f"Subject_{idx}"
                low = name.lower()
                chunk = rename_person_items(chunk, name)
            elif low in used:
                raise ValueError(f"@{name} is already in the Cast: give this Character another name.")
            used.add(low)
            merged.extend(chunk)
    return {"version": VERSION, "cast": merged}


# ---------------------------------------------------------------- ✨ enhance ---------------------------------------------
PLAIN_OWN = " Answer with plain text: no title, no preamble, no list, no markdown."   # D-438: her system sets the length


SEX_ASK = {"M": " This person is male: call him he / his and never a woman or a girl, whatever the photos suggest.",
           "F": " This person is female: call her she / her and never a man or a boy, whatever the photos suggest."}
CREATURE_SEX_ASK = {"M": " This creature is male: call him he / his, whatever the photos suggest.",
                    "F": " This creature is female: call her she / her, whatever the photos suggest."}


def question(block, own=False, sex="", subject_type="Character"):
    """The automatic question of a block. own = her system is on: no word limit of ours
    (her .md decides how long), the format stays. sex = her M / F (D-605: the ✨ of huudis' photos said "a young woman").
    subject_type = D-740: what the pictures show (a Character keeps the question of before)."""
    if block == "images" and subject_type in TYPE_QUESTIONS:
        asks = CREATURE_SEX_ASK if subject_type == "Creature" else {}
        return TYPE_QUESTIONS[subject_type] + asks.get(str(sex or "").upper(), "") + (
            PLAIN_OWN if own else PLAIN_VIEW if subject_type == "Background" else PLAIN)
    return QUESTIONS[block] + SEX_ASK.get(str(sex or "").upper(), "") + (PLAIN_OWN if own else PLAIN)


def enhance_key(p, block, what):
    """(the face's key, the question) of a person's block: her files / text + the question (+ her system). D-740: a Subject that
    is not a Character also carries its type (a Character's key is the one of before)."""
    sysm = str(p.get("system") or "")
    kind = p.get("subject_type", "Character")
    if p.get("still") and block == "images":
        from director_image import visual_question
        q = visual_question(kind, p.get("sex"))
    else:
        q = question(block, own=bool(sysm), sex=p.get("sex"), subject_type=kind)
    what = what if kind == "Character" else [kind, what]
    return base_key(block, what, q + ("\n\n[system]\n" + sysm if sysm else "")), q


def block_input(p, block, by_id):
    """What a block is made of, as the cache sees it: the files' hashes (pictures / voices) or her text (description)."""
    if block == "images":
        its = [by_id[i] for i in p.get("images") or [] if i in by_id]
        if any(it.get("note") or it.get("focus") for it in its):  # D-421: her notes (and a row's focus) are part of what is described
            return [[it["hash"], it.get("note") or ""] + ([it["focus"]] if it.get("focus") else []) for it in its]
        return [it["hash"] for it in its]
    return p.get("her_description", p.get("description", ""))


def notes_text(p, block, by_id):
    """Her notes on the files, for the ✨ question: "Picture 1: her face. Picture 2: back view.", then each picture's own focus
    ("For picture 2: only the hat.") ("" when she wrote neither)."""
    if block != "images":
        return ""
    its = [by_id[i] for i in p.get("images") or [] if i in by_id]
    got = [f"Picture {k}: {it['note'].rstrip('.')}." for k, it in enumerate(its, 1) if it.get("note")]
    out = ["What each file is, in her words: " + " ".join(got)] if got else []
    out += [f"For picture {k}: {it['focus']}" + ("" if it["focus"][-1] in ".!?" else ".") for k, it in enumerate(its, 1) if it.get("focus")]
    return " ".join(out)


def base_key(block, what, q):
    """Same pictures / voices / text + same question (+ focus) = the same ✨, whatever model wrote it (the face's lookup)."""
    return "enh:" + hashlib.sha256(canonical([block, what, q]).encode("utf-8")).hexdigest()[:32]


def model_key(base, model, settings=""):
    """The Director's key: the base + the model (another model = written again) + D-436 the engine's seed / sampling ("" = none:
    the keys of before stay the same)."""
    return base + ":" + hashlib.sha256(str(model or "").encode("utf-8")).hexdigest()[:12] + (
        ":" + hashlib.sha256(settings.encode("utf-8")).hexdigest()[:12] if settings else "")


def roles(engines):
    """Up to 3 engines (SPEC 5.1b) -> {writer, eyes, ears} as indexes (None = nobody). writer = engine_1; eyes = the first that
    sees (a model never asked, caps None, is tried when nobody says yes); ears the same with hearing."""
    eng = [e for e in engines or [] if e]
    if not eng:
        return {"writer": None, "eyes": None, "ears": None}

    def first(cap):
        for want in (True, None):
            for i, e in enumerate(eng):
                if ((e.get("caps") or {}).get(cap)) is want:
                    return i
        return None
    return {"writer": 0, "eyes": first("sees"), "ears": first("hears")}


def _parts(p, block, by_id, read):
    if block == "description":
        return []
    ids = p.get("images") or []
    out = []
    for i in ids:
        it = by_id.get(i)
        part = read(it, block) if it else None
        if part:
            out.append(part)
    return out


def default_read(item, block, mp=None):
    """A Cast item's file -> a message part (a picture or a sound), None when it cannot be read. mp = the engine's Picture MP
    (D-435; None = an old wire: 1024 px on the long side, as before)."""
    f = (item or {}).get("file")
    if not f or not os.path.isfile(f):
        return None
    return L.image_part(f, max_mp=mp)


def enhance_cast(wire, engines, servers, cache, *, read=None, notify=None, log=None, only=None, blocks=BLOCKS, role_map=None):
    """✨ for every person of the Cast, block by block. engines = the SUCCY_LLM dicts (caps inside), servers = the same list as
    ready Servers (director_llm.server_of). Cache first (key = files / text + question + model); a
    block switched off passes as it is. Each result goes to the Character's face (notify(node_id, payload)).
    role_map = {writer, eyes, ears} chosen by the Director (D-416: she picks who does what), else roles(engines).
    blocks = the blocks of this pass (the Director runs the eyes, then the ears, then the writer: one model in VRAM at a time).
    Returns (the Cast with look / voice_note / description filled, [rows]) — the rows are the Director's report lines."""
    read, log = read or default_read, log or (lambda *_: None)
    notify = notify or (lambda *_: None)
    cast = cast_of(wire)
    by_id = {c["id"]: c for c in cast}
    rl = role_map or roles(engines)
    rows = []
    for p in (c for c in cast if c.get("kind") == "person"):
        if only and p["name"].lower() not in only:
            continue
        for block in blocks:
            e = (p.get("enhance") or {}).get(block) or {}
            row = {"who": p["name"], "block": block, "src": "off", "text": "", "model": "", "note": ""}
            if e.get("on"):
                what = block_input(p, block, by_id)
                if not what:
                    row.update(src="empty", note="nothing to describe")
                elif p.get("subject_type") == "Background":
                    _views(p, block, e, by_id, rl, engines, servers, cache, read, row, log)
                else:
                    _one(p, block, e, what, by_id, rl, engines, servers, cache, read, row, log)
            rows.append(row)
            if row["text"]:
                field = {"images": "look", "description": "description"}[block]
                p[field] = row["text"]
            if row["src"] != "off":
                notify(p.get("node_id"), {"block": block, **{k: row[k] for k in ("src", "text", "model", "note")},
                                          "at": time.strftime("%Y-%m-%d %H:%M")})
    return {"version": VERSION, "cast": cast}, rows


def _one(p, block, e, what, by_id, rl, engines, servers, cache, read, row, log):
    who = rl.get(ROLE_OF[block])
    if who is None:
        row.update(src="none", note=NO_ENGINE)
        return
    caps = (engines[who] or {}).get("caps") or {}
    if block == "images" and caps.get("sees") is False:
        row.update(src="none", note=NO_EYES)
        return
    model = (engines[who] or {}).get("model") or ""
    sysm = str(p.get("system") or "")
    base, q = enhance_key(p, block, what)        # D-437: another system = written again
    key = model_key(base, model, L.settings_of(engines[who] or {}))   # D-436: another seed = written again
    hit = cache.get(key)
    if hit and hit.get("text"):
        row.update(src="cache", text=hit["text"], model=model)
        return
    mp = (engines[who] or {}).get("image_mp")
    parts = _parts(p, block, by_id, (lambda it, b: default_read(it, b, mp)) if read is default_read else read)
    if block != "description" and not parts:
        row.update(src="empty", note="the files could not be read")
        return
    text = q if block != "description" else q + "\n\nDescription: " + str(what)
    told = notes_text(p, block, by_id)
    if told:
        text += "\n\n" + told
    try:
        got = L.ask_with_system(servers[who], model, sysm, text, parts, max_tokens=3072 if sysm else 1024, temperature=0.3)
    except L.LLMError as err:                    # D-432 (her rule): the LLM said no = the workflow stops, no empty description
        raise L.LLMError(f"✨ @{p.get('name', '?')} · {block}: {err} The workflow stopped here.")
    got = " ".join(str(got).split())
    rec = {"text": got, "model": model, "at": time.strftime("%Y-%m-%d %H:%M")}
    cache.put(key, rec)
    cache.put(base, rec)                         # the face's lookup: the latest, whatever model
    row.update(src="llm", text=got, model=model)
    log(f"✨ {p['name']} · {block}: {model}")


def _alone(p, i):
    """D-743: the person as if her card held this one photo (its own ✨ key, its own note and focus)."""
    return {**p, "images": [i]}


def _views(p, block, e, by_id, rl, engines, servers, cache, read, row, log):
    """D-743: a Background is described photo by photo (one ✨ per photo, cached on that photo alone): a scene that lights A+B
    or B+C joins those views in the brief, no new call. Each text stays on its picture (`view`); the row = all the views."""
    done = []
    for i in [i for i in p.get("images") or [] if i in by_id]:
        one = dict(row)
        _one(_alone(p, i), block, e, block_input(_alone(p, i), block, by_id), by_id, rl, engines, servers, cache, read, one, log)
        if not one["text"]:
            row.update(src=one["src"], note=one["note"])
            return
        by_id[i]["view"] = one["text"]
        done.append(one)
    row.update(src="llm" if any(x["src"] == "llm" for x in done) else "cache", model=done[-1]["model"],
               text=L.views_text([by_id[i] for i in p["images"] if i in by_id]))


def peek(items, cache):
    """D-496 A: the Character's face before the Director's Run — per block what is known without asking anyone:
    off, the last ✨ of these very pictures + question (the face's key, whatever model), else 'at the next Director Run'.
    The system stays on the person: the Director reads it for its ✨ and takes it off before writing (D-437)."""
    p = next(c for c in items if c["kind"] == "person")
    by_id = {c["id"]: c for c in items}
    rows = {}
    for b in BLOCKS:
        e = p["enhance"][b]
        if not e["on"]:
            rows[b] = {"src": "off", "text": "", "model": "", "note": ""}
        else:
            what = block_input(p, b, by_id)
            hit = cache.get(enhance_key(p, b, what)[0]) if what else None
            if what and p.get("subject_type") == "Background":         # D-743: its views, photo by photo
                its = [by_id[i] for i in p["images"] if i in by_id]
                hits = [cache.get(enhance_key(_alone(p, it["id"]), b, block_input(_alone(p, it["id"]), b, by_id))[0]) for it in its]
                hit = ({"text": L.views_text([{**it, "view": h["text"]} for it, h in zip(its, hits)]), "model": hits[-1].get("model", "")}
                       if all(h and h.get("text") for h in hits) else None)
            rows[b] = ({"src": "cache", "text": hit["text"], "model": hit.get("model", ""), "note": ""} if hit and hit.get("text")
                       else {"src": "wait", "text": "", "model": "", "note": NEEDS_RUN if what else "nothing to describe"})
    return rows


def enhance_one(items, engine, server, cache, *, read=None, log=None):
    """D-423: the Character's own ✨ with ITS engine (one model: it describes the pictures if it sees, sharpens the text).
    items = person() -> (items with look / description filled, {block: row}). No engine = every block on says so."""
    wire = {"version": VERSION, "cast": items}
    if not engine:
        rows = {}
        p = next(c for c in items if c["kind"] == "person")
        for b in BLOCKS:
            e = p["enhance"][b]
            rows[b] = {"src": "off", "text": ""} if not e["on"] else {"src": "none", "text": "", "note": NO_ENGINE}
        p.pop("system", None)
        return items, rows
    out, rows = enhance_cast(wire, [engine], [server], cache, read=read, log=log,
                             role_map={"writer": 0, "eyes": 0, "ears": None})
    for c in out["cast"]:
        c.pop("system", None)                    # D-437: the ✨ system stays here, never on the Cast wire (the writer's keys)
    return out["cast"], {r["block"]: {k: r[k] for k in ("src", "text", "model", "note")} for r in rows}


def sheet(items):
    """The Character as text (D-423: useful without a Director): name, look, voice, who she is, her files with their notes."""
    p = next(c for c in items if c["kind"] == "person")
    by_id = {c["id"]: c for c in items}
    out = [p["name"]]
    for label, v in (("Look", p.get("look")), ("Voice" if actor(p) else "Sound", p.get("voice_note")), ("Who", p.get("description"))):
        if str(v or "").strip():
            out.append(f"{label}: {str(v).strip()}")
    files = [by_id[i] for k in ("images", "clips", "voices") for i in p.get(k) or [] if i in by_id]
    seen, refs = set(), []
    for it in files:
        if it.get("tag") and it["tag"] not in seen:
            seen.add(it["tag"])
            refs.append(it["tag"] + (f" — {it['note']}" if it.get("note") else ""))
    if refs:
        out.append("Files: " + "; ".join(refs))
    return "\n".join(out)


def send_to_face(node_id, payload):
    """The ✨ result to the Character's face during the Director's Run (send_sync, like the pack's other live nodes). Outside
    ComfyUI: nothing."""
    if not node_id:
        return
    try:
        from server import PromptServer
        PromptServer.instance.send_sync(EVENT, {"node_id": str(node_id), **payload})
    except Exception:
        pass

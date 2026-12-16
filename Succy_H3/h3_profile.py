# ====================================================================== #
#  h3_profile.py — what the Director must know about MiniMax H3          #
#  (D2 of SPEC_DIRECTOR, D-401). The other nodes (LLM Request, Scene)    #
#  never learn H3 themselves: they ask this module. Pure, no ComfyUI.    #
#    scenes(project)       the plan's segments (= what the Run renders)  #
#    refs(scene)           attachments in the core's tag order           #
#    untagged(scene)       anchors / soundtrack (no tag)                 #
#    timing(scene)         keep / render / drop, in frames and seconds   #
#    snap_keep(scene, f)   the nearest keep the model can produce (D-693)#
#    clip_window(scene, s) the seconds of a reference clip H3 reads      #
#    prompt_format(scene)  base (3 fields) or full-ref (6), the system,  #
#                          the alignment line (I2VA / FL2VA / L2VA)      #
#    limits()              slots 9/3/3, 17k+5, the trained range         #
#  One truth: every answer is read off h3_plan.plan(), the very thing    #
#  the Run renders. She only says what she will actually do.             #
# ====================================================================== #
import os
import re

try:                                        # imported by the node files or by the tests
    import h3_core as core
    import h3_plan as P
except ImportError:                         # pragma: no cover
    from . import h3_core as core           # type: ignore
    from . import h3_plan as P              # type: ignore

NAME = "MiniMax H3"
CAPS = P.caps_of(NAME)
resolve = P.resolve
preflight = P.preflight
VERSION = 16                                # D-529: voice references tied to their lines
SYSTEMS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "systems")
FORMATS = {
    "base": ("integrated_multimodal_description", "overall_soundscape", "non_diegetic_music"),
    "full_ref": ("subject_definitions", "summary", "retention_analysis", "detailed_description", "overall_soundscape",
                 "non_diegetic_music"),
}
SYSTEM_FILE = {"base": "h3_base.md", "full_ref": "h3_full_ref.md"}
# D-419 (SPEC 3.2, from her friend's prompts): after a voice definition the code adds these, so the audio is read as the voice's
# identity and never as a sound to put in the video. {tag} = the voice's <Audio N>.
# D-535: the voice goes into the prompt the way it did when huudis spoke with her male voice (`dd794c2`, 16/11): the note is
# "Voice characteristics observed in <Audio N>: ..." (D-525 turned it into the weaker "guidance supplied"), the line carries no
# tie / bracket / summary sentence. False = the D-529 / D-532 / D-525 wording again.
VOICE_OLD_STYLE = True
VOICE_LINES = ("Preserve the actual vocal identity from {tag}. The written voice description is supplementary and must never "
               "override the audio reference.",
               "Do not copy or reuse the original audio signal of {tag}: it guides the voice timbre only; the words are the ones "
               "written in <d>...</d>.")
WORDS = {"full_ref": (350, 500)}            # detailed_description, official guide (L7)
# The official alignment lines (base guide, sec. 2.1), word for word. {s} = the GENERATED length, two decimals; {n} = the
# last [Shot N]. The code writes them, never the LLM (L6).
ALIGN = {
    "I2VA": "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.",
    "FL2VA": "How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second "
             "mark of the target video; Picture 2 (from Shot {n}) aligns with the {s}-second mark of the target video.",
    "L2VA": "How the reference pictures align with the target video — <Picture 1> (from [Shot {n}]) aligns with the "
            "{s}-second mark of the target video.",
}
_cache = {}


def scenes(project, ctx=None):
    """The project's scenes as the Run sees them (h3_plan.plan segments)."""
    return P.plan(project, ctx)["segments"]


def limits(c=None):
    c = c or core.contract()
    return {"slots": {k: c["slots"][k] for k in ("image", "video", "audio")}, "fps": core.const("FPS"),
            "frames": "17k+5", "trim": P.TRIM, "trained_max": P.TRAINED_MAX, "carry_frames": P.CARRY_FRAMES,
            "modes": list(P.MODES)}


def refs(scene):
    """What goes to the core WITH a tag, in tag order: pictures, videos, then every <Audio N> by its number (a video's own
    sound is numbered before the standalone sounds, as the core does). -> [{tag, kind, role, ref, k, of?, upstream_n?}]
    role: reference · first_frame · last_frame · anchor_first (seg n-1's last frame, R10) · carry · edit (the source video
    the target edits) · video_sound · voice ·
    track (D-466: the Scene's own audio, reused 1:1, cut to the segment)."""
    pics, vids, auds = [], [], []
    for it in scene["refs"]:
        base = {"tag": it["tag"], "kind": it["kind"], "ref": it.get("ref"), "k": it.get("k")}
        if it["kind"] == "image":
            role = ("anchor_first" if it.get("anchor") else it["frame"]) if it.get("frame") else "reference"
            pics.append({**base, "role": role})
        elif it["kind"] == "video":
            vids.append({**base, **{k: it[k] for k in ("intent", "origin") if k in it}, "role": "carry" if it.get("carry") else "edit" if it.get("clip_role") == "edit" else "reference",
                         **({"upstream_n": it.get("upstream_n")} if it.get("carry") else {})})
            if it.get("sound_tag"):
                auds.append({"tag": it["sound_tag"], "kind": "audio", "ref": it.get("ref"), "k": None,
                             "role": "video_sound", "of": it["tag"]})
        else:
            auds.append({**base, "role": "track" if it.get("track") else "voice" if it.get("voice") else "reference",
                         **({"fx": True} if it.get("fx") else {}), **({"inspired": True} if it.get("inspired") else {})})
    auds.sort(key=lambda a: int(P.TAG.match(a["tag"]).group(2)))
    return pics + vids + auds


def untagged(scene):
    """What reaches the core with NO tag (the LLM must not name it): the Attach anchor at 0, the soundtrack slice."""
    out = []
    first_is_tag = any(i.get("anchor") for i in scene["refs"])
    if scene["attach"] in ("Last frame", "Last frame + sound") and not first_is_tag:
        out.append({"role": "anchor", "at_s": 0.0, "from_n": scene["n"] - 1, "sound": scene["attach"] == "Last frame + sound"})
    elif scene["attach"] == "Latent relay":
        out.append({"role": "relay", "at_s": 0.0, "from_n": scene["n"] - 1, "sound": True})
    st = scene["soundtrack"]
    if st and not st.get("tag"):                # D-466: a named track is in refs(); read_only = the writer reads it, H3 never gets it
        out.append({"role": "soundtrack_read" if st.get("read_only") else "soundtrack", "ref": st["ref"], "start_s": st["start"],
                    "len_s": st["len"], "continues": st.get("continues"), **({"mix": True} if st.get("mix") else {}),
                    **({"window": True, "hit_s": st.get("hit_s")} if st.get("window") else {})})
    return out


def timing(scene):
    """keep = her seconds; render = what H3 GENERATES (its prompt times live on this clock); drop = the head that is cut.
    New action may start at drop_s; [Shot N] times must stay inside drop_s .. render_s (L4)."""
    t, fps = scene["time"], core.const("FPS")
    return {"fps": fps, "keep": t["keep"], "render": t["render"], "drop": t["drop"], "keep_s": round(t["keep_s"], 4),
            "render_s": round(t["render_s"], 4), "drop_s": round(t["drop"] / fps, 4), "anchored": t["overlap"] > 0,
            **({"tail_drop": int(t["tail_drop"])} if t.get("tail_drop") else {}), **({"edit": True} if t.get("edit") else {})}


def snap_keep(scene, target_keep_f, *, max_keep_f=None):
    """D-693: the kept frame count H3 can really produce for this planned scene, nearest to target_keep_f (an anchored scene
    keeps 17k + 5 less its cut, a Sync-locked one keeps its whole 17k + 5 render, a New shot any count). Over max_keep_f it
    steps down by the grid, never below the smallest valid count. The Track snaps its cuts with it: the Collect lays the master
    over the frames, so a cut that is not on the grid would drift the whole film. — Succubus"""
    t, target = scene["time"], max(1, int(target_keep_f))
    if t.get("edit"):                                     # D-749: the clip's own frames, wherever she cut the track
        return t["keep"]
    if t.get("locked"):
        lo, hi, step, floor = core.trim_clip(target), core.align_frame_count(target), 17, 5
        keep = hi if lo < 5 or hi - target < target - lo else lo
    elif t["overlap"]:
        fps = core.const("FPS")
        keep, step, floor = P.timing(target / fps, True, t["overlap"])["keep"], 17, P.timing(0.0, True, t["overlap"])["keep"]
    else:
        keep, step, floor = target, 1, 1
    if max_keep_f is not None and keep > max_keep_f:
        keep -= step * min(-(-(keep - int(max_keep_f)) // step), (keep - floor) // step)
    return keep


def clip_window(scene, clip_s=None, edit=False):
    """The seconds of a reference clip H3 really reads in this planned scene, from the clip's first frame (the Scene's ✨ looks
    at exactly these). The core (nodes_minimax_h3 ReferenceToVideo) takes the clip at 24 fps, keeps at most the frames it
    renders, then cuts down to 17k + 5. clip_s None = unknown length: as long as the render. 0.0 = under 5 frames (unusable).
    edit = this clip is the scene's Edit source: all of it (D-749), never the frames held after its end.
    She sees what H3 sees, not a frame more. — Succubus"""
    if edit and scene["time"].get("edit"):
        return scene["time"]["keep_s"]
    fps, render = core.const("FPS"), int(scene["time"]["render"])
    n = render if clip_s is None else min(render, int(round(float(clip_s) * fps)))
    return core.trim_clip(n) / fps


def _system(fmt):
    if fmt not in _cache:
        with open(os.path.join(SYSTEMS, SYSTEM_FILE[fmt]), encoding="utf-8") as f:
            _cache[fmt] = f.read()
    return _cache[fmt]


def writer_guide(scene=None):
    """The writer's name-based contract; official backend syntax is serializer documentation."""
    with open(os.path.join(SYSTEMS, "h3_writer_names.md"), encoding="utf-8") as stream:
        return stream.read().strip()


def prompt_format(scene):
    """-> {format, fields, system, task, words}. Reference = full-ref (6 fields); First / Last and Text only = base (3).
    task = T2VA / I2VA / FL2VA / L2VA from the pictures the core really gets (an Attach anchor counts as the first)."""
    fmt = "full_ref" if scene["mode"] == "Reference" else "base"
    task = None
    if fmt == "base":
        frames = {i["frame"] for i in scene["refs"] if i.get("frame")}
        task = {frozenset(): "T2VA", frozenset({"first_frame"}): "I2VA", frozenset({"last_frame"}): "L2VA"}.get(
            frozenset(frames), "FL2VA")
    return {"format": fmt, "fields": list(FORMATS[fmt]), "system": _system(fmt), "task": task, "words": WORDS.get(fmt)}


def alignment_line(scene, last_shot=1):
    """The first line of the final prompt (or "" for T2VA / full-ref), with the GENERATED length (D-398 point 3)."""
    task = prompt_format(scene)["task"]
    if task not in ALIGN:
        return ""
    return ALIGN[task].format(s=f"{timing(scene)['render_s']:.2f}", n=int(last_shot))


EDIT_MARKS = re.compile(r"\s*:\s*(fully_copy|partially_copy|weak_reference|reference)\b\s*[-:–—]?\s*(.*)$", re.I)


def reference_intent(scene, out):
    """Use the relation inferred by the writer. A requested aspect without a relation is a transfer."""
    for ref in scene.get("refs") or []:
        if not ref.get("intent") or ref.get("clip_role") == "edit":
            continue
        tag = ref["tag"]
        rows = str(out.get("retention_analysis") or "").splitlines()
        mine = [x for x in rows if x.lstrip().startswith(tag)]
        valid = next((x for x in mine if re.search(r":\s*" + P.VISUAL_RELATION, x, re.I)), None)
        line = valid or f"{tag}: attribute_transfer - {ref['intent']}"
        out = {**out, "retention_analysis": "\n".join([x for x in rows if x not in mine] + [line])}
    return out


def edit_source(scene, out):
    """The Scene's Edit source clip, written as h3_full_ref.md says (2.3, 2.5, 3, 4): its definition, the summary's opening
    sentence, its retention row (partially_preserved: the source is used and the requested change alters part of it) and, when
    its sound reaches H3, that sound reused (a copy marker, so the [task] says audio reuse). -> out itself when the scene edits
    nothing. Idempotent: a cached answer passes here again."""
    src = next((i for i in scene.get("refs") or [] if i.get("kind") == "video" and i.get("clip_role") == "edit"), None)
    if src is None or "summary" not in out:
        return out
    out, tag, snd = dict(out), src["tag"], src.get("sound_tag")

    def own_row(text, tag, row):
        rows = [ln for ln in str(text or "").splitlines() if ln.strip() and not ln.lstrip().startswith(tag)]
        return "\n".join(rows + [row])

    defs = own_row(out.get("subject_definitions"), tag, f"{tag} is the source video for the target video edit.")
    if snd:
        defs = own_row(defs, snd, f"{snd} is the synchronized audio track of {tag} and is reused in the target video.")
    out["subject_definitions"] = defs
    rows = str(out.get("retention_analysis") or "")
    mine = next((ln for ln in rows.splitlines() if ln.lstrip().startswith(tag)), "")
    why = re.sub(r"^.*?\b(?:fully_preserved|partially_preserved|attribute_transfer|weak_reference)\b\s*[-:–—]?\s*", "", mine).strip()
    rows = own_row(rows, tag, f"{tag} (source video): partially_preserved - "
                              + (why if why and why != mine.strip() else "the source recording is kept wherever the requested "
                                                                          "change does not reach."))
    if snd:
        mark = next((EDIT_MARKS.match(ln[ln.index(snd) + len(snd):]) for ln in rows.splitlines() if ln.lstrip().startswith(snd)), None)
        copy = mark.group(1).lower() if mark and mark.group(1).lower() in ("fully_copy", "partially_copy") else "partially_copy"
        rows = own_row(rows, snd, f"{snd}: {copy} - " + (mark.group(2).strip() if mark and mark.group(2).strip() and copy == mark.group(1).lower()
                                                         else f"the synchronized audio of {tag} is reused."))
    out["retention_analysis"] = rows
    opener = f"The target video is an edited version of {tag}."
    summary = str(out["summary"])
    if opener not in summary:
        m = re.match(r"^(\s*\[[^\]]*\]\s*)", summary)
        head = m.group(1) if m else ""
        out["summary"] = f"{head.rstrip()} {opener} {summary[len(head):].lstrip()}".strip()
    return out


def bind_voices(brief, out):
    """D-529 (her test: huudis, a man's voice file, spoke as a generic woman, before and after D-528): H3's own example ties
    the voice reference to the LINE, not only to the definitions ("<Subject 3> (S1) ... using the ... voice timbre referenced
    from <Audio 1>, exclaims <d>...</d>") and names it in the summary. The code writes that tie for every voiced speaker."""
    slots = {s["n"]: s for s in brief.get("slots") or [] if s.get("kind") == "person"}
    voice_of = {}
    for v in brief.get("voices") or []:
        slot = next((s for s in slots.values() if s["name"].lower() == str(v.get("who") or "").lower()), None)
        if slot:
            voice_of[slot["n"]] = v["tag"]
    if out.get("retention_analysis"):
        # D-530 (her 3-voice prompt): the writer put "<Subject 1>: fully_copy; voice timbre is reused" on a PERSON. A person is
        # preserved, never copied; the voice lives on its <Audio N> row (reference). The word fully_copy belongs to a track.
        out["retention_analysis"] = re.sub(r"(?im)^(\s*<Subject \d+>\s*:\s*)(?:fully_copy|partially_copy)\b", r"\1fully_preserved",
                                           out["retention_analysis"])
    if out.get("retention_analysis"):
        # D-536 (her huudis prompt): "<Subject 2>: reference; voice reference is used for ..." = a second row for a person who
        # already has hers. A person row is fully_preserved / changed; the voice has its own <Audio N> row. Extra rows go.
        rows, have = out["retention_analysis"].splitlines(), set()
        for r in rows:
            m = re.match(r"\s*(<Subject \d+>)\s*:\s*(?:fully_preserved|partially|changed|removed)", r, re.I)
            if m:
                have.add(m.group(1))
        out["retention_analysis"] = "\n".join(r for r in rows if not (re.match(r"\s*(<Subject \d+>)\s*:\s*(?:reference|weak_reference)\b", r, re.I)
                                                                      and re.match(r"\s*(<Subject \d+>)", r).group(1) in have))
    if not voice_of:
        return out
    if out.get("retention_analysis"):
        # D-531: a voice row says exactly what H3's guide (h3_full_ref.md 205) and the other directors say, not the writer's
        # free wording ("timbre and accent are reused for ..."): one sentence, the same for every voice.
        for tag in voice_of.values():
            out["retention_analysis"] = re.sub(
                r"(?im)^\s*" + re.escape(tag) + r"\s*:\s*(?:reference|weak_reference)\b.*$",
                f"{tag}: reference - the target speaker follows {tag}'s voice timbre and measured delivery without copying "
                "the original signal.", out["retention_analysis"])
    if VOICE_OLD_STYLE:
        return out
    for field in ("detailed_description", "integrated_multimodal_description"):
        text = out.get(field)
        if not text:
            continue

        # "<Subject 1> (S1) says <d>" -> "using the voice timbre referenced from <Audio 2>, <Subject 1> (S1) says <d>"
        out[field] = re.sub(r"(?<![\w>])(?=<Subject (\d+)>)((?:<Subject \d+>)(?:\s*\(S\d+\))?)\s+((?:says|speaks|exclaims|replies|"
                            r"responds|shouts|whispers|asks|answers|yells|sings|adds|continues)\b[^<]{0,80}<d>)",
                            lambda m: m.group(0) if "referenced from" in text[max(0, m.start() - 300):m.start()] else
                            (("Using" if re.search(r"(?:^|[.!?\]]\s*)$", text[:m.start()]) else "using")
                             + f" the voice timbre referenced from {voice_of[int(m.group(1))]}, {m.group(2)} {m.group(3)}"
                             if int(m.group(1)) in voice_of else m.group(0)), text)
    # D-532 (her huudis: a man's voice file on a woman's face, H3 gave a woman's voice): H3's own example names the voice in the
    # line itself ("using the clear youthful voice timbre referenced from <Audio 1>"). Her voice note goes there, in brackets.
    notes = {v["tag"]: str(v.get("note") or "").strip().rstrip(".") for v in brief.get("voices") or [] if v.get("note")}
    for field in ("detailed_description", "integrated_multimodal_description"):
        for tag, note in notes.items():
            if out.get(field) and note:
                out[field] = re.sub(r"(referenced from " + re.escape(tag) + r")(?=,)", lambda m: f"{m.group(1)} ({note})", out[field])
    if "summary" in out:
        add = " ".join(f"<Subject {n}> speaks with the voice timbre of {tag}." for n, tag in sorted(voice_of.items())
                       if tag not in out["summary"])
        if add:
            out["summary"] = out["summary"].rstrip() + " " + add
    return out


def audio_prompt(brief, fields):
    out = fx_more(brief, _track_prompt(brief, fields))
    locked = sorted((w for w in brief.get("fx_windows") or [] if not w.get("tag")), key=lambda w: w.get("hit_s") or 0.0)
    if locked and "overall_soundscape" in out:          # her effects with no <Audio N>: the locked parts are ours
        old = out["overall_soundscape"].strip()
        said = [f"{_fx_when(w)[2:] or 'once'}, one sound effect is heard exactly as supplied.".capitalize() for w in locked]
        out = {**out, "overall_soundscape": " ".join(([] if NONE_FIELD.match(old) else [old]) + said)}
    return out


def _brief_sound(noun):
    return noun if noun.rstrip("s") in ("sound", "noise") else f"{noun} sound"


def fx_more(brief, out):
    """The scene's 2nd / 3rd sound effect, like the first: its marker is partially_copy (never `reference`: H3 would make up its
    own sound), its tag sits in the sentence of the gesture that makes it, and the soundscape names it once."""
    windows = {w["tag"]: w for w in brief.get("fx_windows") or [] if w.get("tag")}
    for fx in brief.get("fx_more") or []:
        tag = fx["tag"]
        row = re.compile(r"^(\s*" + re.escape(tag) + r"\s*:\s*)(?:fully_copy|partially_copy|weak_reference|reference)\b", re.I)
        if "retention_analysis" in out:
            rows = out["retention_analysis"].splitlines()
            if fx.get("reference"):
                marker = reference_marker(out["retention_analysis"], tag)
                rows = [ln for ln in rows if not row.match(ln)] + [f"{tag}: {marker} - a new sound inspired by it, never a copy."]
            elif any(row.match(ln) for ln in rows):
                rows = [row.sub(r"\1partially_copy", ln) for ln in rows]
            else:
                rows.append(f"{tag}: partially_copy - the sound effect is reused once, at its moment.")
            out = {**out, "retention_analysis": "\n".join(rows)}
        desc = "detailed_description" if "detailed_description" in out else (
            "integrated_multimodal_description" if "integrated_multimodal_description" in out else None)
        if desc and tag not in out[desc]:
            words = {w for w in re.findall(r"[a-z]{4,}", fx.get("note", "").lower())}
            sents = re.split(r"(?<=[.!?])(\s+)", out[desc])
            free = [j for j in range(0, len(sents), 2) if "<d>" not in sents[j] and "<Audio" not in sents[j]
                    and re.search(r"\d\d:\d\d\.\d+", sents[j]) and _FX_NOUN.search(sents[j])]
            at = next((j for j in free if words & set(re.findall(r"[a-z]{4,}", sents[j].lower()))), free[0] if free else None)
            if at is not None:
                sents[at] = _fx_in(sents[at], re.search(r"\d\d:\d\d\.\d+", sents[at]).group(0), tag)
                out = {**out, desc: "".join(sents)}
        held = windows.get(tag)
        if desc and held and held.get("hit_s") is not None and tag not in out[desc]:
            out = {**out, desc: _fx_at(out[desc], tag, float(held["hit_s"]))}
        found = [m.group(0).lower() for m in _FX_NOUN.finditer(fx.get("note", ""))]
        noun = found[0] if found else ""
        if desc and noun and tag not in out[desc]:      # the writer left the gesture out: one sentence at the time its soundscape gives
            when = next((m.group(0) for f in ("overall_soundscape", desc) for s in re.split(r"(?<=[.!?])\s+", out.get(f, ""))
                         if noun in s.lower() and "<Audio" not in s and (m := re.search(r"\d\d:\d\d\.\d+", s))), None)
            if when:
                out = {**out, desc: out[desc].rstrip() + f" At {when}, a character makes one brief {_brief_sound(next((x for x in found if x.rstrip('s') not in ('sound', 'noise')), noun))}, {tag}."}
        if held and "overall_soundscape" in out:        # locked in its window: its sentence is ours, the rest stays
            old = out["overall_soundscape"].strip()
            keep = [] if NONE_FIELD.match(old) else [x for x in re.split(r"(?<=[.!?])\s+(?!\d)", old) if tag not in x]
            out = {**out, "overall_soundscape": " ".join(keep + [f"{tag} is directly reused once{_fx_when(held)} as a brief "
                                                                 "sound effect."])}
        if "overall_soundscape" in out and tag not in out["overall_soundscape"]:
            old = out["overall_soundscape"].strip()
            said = f"A new sound inspired by {tag} is heard once." if fx.get("reference") else f"The sound effect from {tag} is directly reused once."
            out = {**out, "overall_soundscape": said + (
                "" if NONE_FIELD.match(old) else " " + old)}
    return out


def audio_route(track):
    """Read the pass the planner actually prepared, including older saved rows."""
    if track.get("lock"):
        return "sync reference" if track.get("tag") else "sync latent"
    if track.get("window") or track.get("fx"):
        return "window"
    if track.get("mix"):
        return "overlay"
    if track.get("read_only") or not track:
        return "writer"
    return "reference" if track.get("guide") else "legacy"


def reference_marker(rows, tag):
    weak = re.search(r"^\s*" + re.escape(tag) + r"\s*:\s*weak_reference\b", rows, re.M | re.I)
    return "weak_reference" if weak else "reference"


def _track_prompt(brief, fields):
    """Normalize H3 audio relationships, preserving the writer's chosen layer and reference/copy intent.

    Reference audio is conditioning, not a post-production mixer. Do not promise bit-exact copying or force original gain.
    """
    out = bind_voices(brief, dict(fields))
    track = brief.get("track") or {}
    if track.get("sing") and track.get("route") and not track.get("lock"):
        track = {**track, "sing": False}
    if track.get("guide") and track.get("tag") and not track.get("lock"):
        # a BG reference: only an inspiration, whatever marker the writer chose; the sound field names it, nothing plays the file
        tag = track["tag"]
        rows = [ln for ln in out.get("retention_analysis", "").splitlines() if not re.match(r"^\s*" + re.escape(tag) + r"\s*:", ln)]
        out["retention_analysis"] = "\n".join(rows + [f"{tag}: {reference_marker(out.get('retention_analysis', ''), tag)} - a new sound is made like it, never a copy."])
        sound = out.get("overall_soundscape", "").strip()
        if tag not in sound:
            out["overall_soundscape"] = f"The background sound is made new, like {tag}." + ("" if NONE_FIELD.match(sound) else " " + sound)
        return out
    if track.get("mix"):
        return {**out, "non_diegetic_music": "N/A"} if "non_diegetic_music" in out else out
    tag = track.get("tag")
    if not tag:
        if track.get("sing"):                           # 🎤 locked in the video's sound: said in words, no <Audio N>
            if "overall_soundscape" in out:
                out["overall_soundscape"] = "Only the song is heard, from the first frame to the last. Nothing else is heard."
            if "non_diegetic_music" in out:
                out["non_diegetic_music"] = "N/A"
        return out
    if track.get("sing"):                               # 🎤: the song is heard in the room, sung: never an audience-only score
        desc = "detailed_description" if "detailed_description" in out else "integrated_multimodal_description"
        if tag not in out.get(desc, ""):
            line, m = f"{tag} plays from the first frame to the last. ", re.search(r"\[Shot 1\][^\S\n]*", out.get(desc, ""))
            out[desc] = out[desc][:m.end()] + line + out[desc][m.end():] if m else line + out.get(desc, "")
        out["overall_soundscape"] = f"{tag} is directly reused as it is, from the first frame to the last. Nothing else is heard."
        if "non_diegetic_music" in out:
            out["non_diegetic_music"] = "N/A"
        rows = [ln for ln in out.get("retention_analysis", "").splitlines() if not re.match(r"^\s*" + re.escape(tag) + r"\s*:", ln)]
        out["retention_analysis"] = "\n".join(rows + [f"{tag}: fully_copy - {tag} is reused 1:1 as the target video's audio track."])
        return out
    marker_re = re.compile(r"^(\s*" + re.escape(tag) + r"\s*:\s*)(fully_copy|partially_copy|reference|weak_reference)\b(.*)$", re.I)
    rows = out.get("retention_analysis", "").splitlines()
    marker = next((m.group(2).lower() for m in map(marker_re.match, rows) if m), "")
    out, marker = place_track(brief, out, tag, marker)
    if FX_NOT_TRACK and track.get("fx"):
        # her effect is held in its window (h3_core.lock_window): the code says that part, the rest stays the writer's
        old = out.get("overall_soundscape", "").strip()
        keep = [] if NONE_FIELD.match(old) else [x for x in re.split(r"(?<=[.!?])\s+(?!\d)", old) if tag not in x]
        owner = str(brief.get("fx_by") or "").lower()
        source = next((f" from <Subject {s['n']}>" for s in brief.get("slots") or []
                       if s.get("kind") == "person" and owner and str(s.get("name") or "").lower() == owner), "")
        out["overall_soundscape"] = " ".join(keep + [f"{tag} is directly reused once{_fx_when(track)} as a brief sound effect{source}."])
        rows = [ln for ln in out.get("retention_analysis", "").splitlines() if not re.match(r"^\s*" + re.escape(tag) + r"\s*:", ln)]
        out["retention_analysis"] = "\n".join(rows + [f"{tag}: partially_copy - the supplied sound is reused as it is, once, "
                                                      "at its moment."])
        if "non_diegetic_music" in out:
            out["non_diegetic_music"] = "N/A"
        return out
    layers = [f for f in ("overall_soundscape", "non_diegetic_music") if tag in out.get(f, "")]
    if marker not in ("fully_copy", "partially_copy"):
        return out  # Style/timbre reference must never become signal reuse.
    ambience = out.get("overall_soundscape", "").strip()
    added_sound = bool(ambience and not re.match(r"^(?:N/A|none|silence)\b", ambience, re.I) and tag not in ambience)
    dialogue = bool(re.search(r"<d>.*?</d>", out.get("detailed_description", ""), re.S | re.I))
    # Copying a slice or layering any new sound is partially_copy, even if nobody has a spoken line.
    if marker == "fully_copy" and (dialogue or added_sound or track.get("slice", True)):
        rows = [marker_re.sub(lambda m: m.group(1) + "partially_copy - the supplied audio is reused as a layer or timeline slice.", ln)
                if marker_re.match(ln) else ln for ln in rows]
        out["retention_analysis"] = "\n".join(rows)
    for field in layers:
        value = out[field]
        if not re.search(r"\b(?:reus\w*|cop(?:y|ied|ying)|original signal)\b", value, re.I):
            relationship = (f"{tag} is directly reused as the audience-only score. " if field == "non_diegetic_music" else
                            _fx_said(track, tag) + " " if _fx_said(track, tag) else
                            f"The corresponding ambience or sound-effects layer from {tag} is directly reused. ")
            out[field] = relationship + value
    return out


MUSIC_WORDS = re.compile(r"\b(?:music\w*|musica|song|canzone|brano|track|traccia|beat\w*|phonk|bgm|score|soundtrack|"
                         r"melod\w*|rap|trap|techno|rock|pop|jazz|piano|tune|ritmo|rhythm)\b", re.I)
NONE_FIELD = re.compile(r"^\s*(?:N/?A|none|nessuna?|silence|-)?\s*\.?\s*$", re.I)


FX_NOT_TRACK = True    # D-650: one-shot FX and generated ambience are separate; preserve the direct-reuse wording H3 uses for copied audio.
def _fx_when(track):
    """", at 00:02.500" for an effect the code placed, "" otherwise."""
    hit = (track or {}).get("hit_s")
    return f", at {int(float(hit) // 60):02d}:{float(hit) % 60:06.3f}" if hit is not None else ""


def _fx_said(track, tag):
    """D-644: the sound field's words for a ticked effect ("The sound effect from <Audio 1> is reused once, at 00:02.800."),
    "" for anything else (a track, a BG row: as before, byte for byte)."""
    if not (FX_NOT_TRACK and (track or {}).get("fx")):
        return ""
    return f"The sound effect from {tag} is directly reused once{_fx_when(track)}."


FX_TAG_IN = True   # D-647 (her Runs 21/11: the effect came out HER file when the writer wrote "<Subject 1> emits a ... fart sound,
                   # <Audio 1>", invented when the code added "<Audio 1> plays once, here." apart): the tag goes INSIDE the action
                   # sentence. False = the sentence apart (D-577)
_FX_NOUN = re.compile(r"\b(?:fart|burp|belch|sound|noise|flatulence|gas|bang|thud|crash|scream|shout|cry|laugh)s?\b", re.I)


def _fx_in(sent, stamp, tag):
    """D-647: "At 00:05.217, <Subject 3> lets out a loud, wet burp." -> "... wet burp, <Audio 1>." The tag right after the
    first sound noun after the time (else at the end of the sentence): the sound is the person's action, not a file playing."""
    at = sent.find(stamp) + len(stamp)
    m = _FX_NOUN.search(sent, at)
    if m:
        rest = sent[m.end():]
        sep = "" if re.match(r"\s*[.!?]", rest) else ","
        return sent[:m.end()] + f", {tag}" + sep + rest
    body = sent.rstrip()
    end = body[-1] if body and body[-1] in ".!?" else ""
    return (body[:-1] if end else body) + f", {tag}" + (end or ".") + sent[len(body):]


def _fx_at(text, tag, hit_s, owner=None):
    """D-577: the sentence that holds the effect's time (MM:SS.mmm, as the writer was given it) gets "<Audio N> plays once,
    here."; no such sentence = one sentence at the end. Never "from the first frame to the last".
    A tag inside an action sentence of the writer (outside <d>) stays there: a second one is a second sound in H3. A sentence
    that only says the file plays is moved to the time."""
    stamp = f"{int(hit_s // 60):02d}:{hit_s % 60:06.3f}"
    sents = re.split(r"(?<=[.!?])(\s+)", text)
    detached = [j for j in range(0, len(sents), 2)
                if re.match(r"\s*" + re.escape(tag) + r"\s+(?:plays?|is heard|is directly reused)\b", sents[j], re.I)]
    if any(tag in re.sub(r"<d>.*?</d>", "", sents[j], flags=re.S) for j in range(0, len(sents), 2) if j not in detached):
        return text
    if detached:
        owner_label = f"<Subject {owner}> " if str(owner or "").isdigit() else ""
        noun = next((_brief_sound(m.group(0).lower()) for j in detached
                     if (m := re.search(r"\b(?:fart|burp|belch|flatulence|gas|bang|thud|crash|scream|shout|cry|laugh)\b",
                                        sents[j], re.I))), "sound effect")
        sents[detached[0]] = f"At {stamp}, {owner_label or 'a character '}makes one brief {noun}, {tag}."
        for j in detached[1:]:
            sents[j] = ""
        return "".join(sents)
    timed = next((j for j in range(0, len(sents), 2) if stamp in sents[j] and "<d>" not in sents[j]), None)
    if timed is not None:
        sents[timed] =_fx_in(sents[timed], stamp, tag) if FX_TAG_IN else sents[timed] + f" {tag} plays once, here."
        return "".join(sents)
    return text.rstrip() + f" At {stamp}, {tag} plays once."


def place_track(brief, out, tag, marker):
    """D-526 (her 17/11: one scene, one phonk track, the writer forgot the tag and the music stayed silent): the code, not
    the writer, guarantees the scene's track in the H3 text: in the timeline, in its sound field, with its copy row.
    Music (her words or the track's note say so) = the audience-only score; anything else = a sound layer of the scene."""
    if marker in ("reference", "weak_reference") and (brief.get("track") or {}).get("fx") and "retention_analysis" in out:
        # D-570 (her fart, 18/11: the writer said `reference`, H3 made up its own sound): an effect she named in a # block is
        # COPIED, never "in its style". The marker row is rewritten; the rest of the text then runs the copy road below.
        rows = [re.sub(r"\b(?:weak_)?reference\b", "partially_copy", ln, count=1, flags=re.I)
                if re.match(r"^\s*" + re.escape(tag) + r"\s*:", ln) else ln for ln in out["retention_analysis"].splitlines()]
        out = {**out, "retention_analysis": "\n".join(rows)}
        marker = "partially_copy"
    if marker in ("reference", "weak_reference"):
        return out, marker                       # new sound in its style: the writer's call, nothing to copy
    desc = "detailed_description" if "detailed_description" in out else (
        "integrated_multimodal_description" if "integrated_multimodal_description" in out else None)
    hit_s = (brief.get("track") or {}).get("hit_s")
    if desc and (brief.get("track") or {}).get("fx") and hit_s is not None:
        # D-577 (her mall scene, seed 2: the writer wrote "a sound effect plays" without the tag, the line below made the fart
        # "play from the first frame to the last", and H3 dropped it): an effect is named ONCE, at its moment
        owner_slot = next((s for s in brief.get("slots") or []
                           if s.get("kind") == "person" and str(s.get("name") or "").lower() == str(brief.get("fx_by") or "").lower()), None)
        out[desc] = _fx_at(out.get(desc, ""), tag, float(hit_s), owner_slot.get("n") if owner_slot else None)
    elif desc and tag not in out.get(desc, "") and not (brief.get("track") or {}).get("fx"):   # an effect never runs the whole video
        text = out.get(desc, "")
        m = re.search(r"\[Shot 1\][^\S\n]*", text)
        line = f"{tag} plays from the first frame to the last. "
        out[desc] = (text[:m.end()] + line + text[m.end():]) if m else (line + text)
    musical = bool(MUSIC_WORDS.search(" ".join(str(x or "") for x in (
        brief.get("request"), (brief.get("track") or {}).get("note"), (brief.get("track") or {}).get("about"),
        *[a.get("words") for a in brief.get("ambient") or [] if tag in a.get("sound", []) or (brief.get("track") or {}).get("alias") in a.get("sound", [])]))))
    has_music = "non_diegetic_music" in out
    if musical and has_music and tag in out.get("non_diegetic_music", "") and tag in out.get("overall_soundscape", ""):
        # D-528: the song already is the score: not ALSO "an ambience layer" (two copies of one file, two answers for H3)
        keep = [s for s in re.split(r"(?<=[.!?])\s+", out["overall_soundscape"].strip()) if tag not in s]
        out["overall_soundscape"] = " ".join(keep) or "N/A"
    if musical and has_music and tag not in out.get("non_diegetic_music", ""):
        old = out["non_diegetic_music"]
        out["non_diegetic_music"] = f"{tag} is directly reused as the audience-only score, from the first frame to the last." + (
            "" if NONE_FIELD.match(old or "") else " " + old.strip())
        if tag in out.get("overall_soundscape", ""):   # the song is not the room's ambience: keep the other sounds only
            keep = [s for s in re.split(r"(?<=[.!?])\s+", out["overall_soundscape"].strip()) if tag not in s]
            out["overall_soundscape"] = " ".join(keep) or "N/A"
    elif not any(tag in out.get(f, "") for f in ("overall_soundscape", "non_diegetic_music")):
        field = "non_diegetic_music" if has_music and NONE_FIELD.match(out.get("non_diegetic_music") or "") is None and musical \
            else "overall_soundscape"
        out[field] = (_fx_said(brief.get("track") or {}, tag) or f"The sound of {tag} is directly reused.") + (
            "" if NONE_FIELD.match(out.get(field) or "") else " " + out[field].strip())
    if not marker and "retention_analysis" in out:
        out["retention_analysis"] = (out["retention_analysis"].rstrip() + "\n" if out["retention_analysis"].strip() else "") + \
            f"{tag}: partially_copy - " + ("the sound effect is reused once, at its moment." if _fx_said(brief.get("track") or {}, tag)
                                           else "the supplied audio is reused under the scene.")
        marker = "partially_copy"
    return out, marker


def final_errors(brief, fields):
    """Check the serialized H3 contract after normalization, independently of the writer's intermediate prose."""
    errors = []
    defined = set(re.findall(r"^\s*<Subject (\d+)>", fields.get("subject_definitions", ""), re.M))
    used = set(re.findall(r"<Subject (\d+)>", "\n".join(v for k, v in fields.items()
                                                       if k != "subject_definitions" and isinstance(v, str))))
    if used - defined:
        errors.append("Undefined final subject labels: " + ", ".join(sorted(used - defined)))
    tag = (brief.get("track") or {}).get("tag")
    if tag:
        if not re.search(r"^\s*" + re.escape(tag) + r"\s*:\s*(?:fully_copy|partially_copy|reference|weak_reference)\b",
                         fields.get("retention_analysis", ""), re.M | re.I):
            errors.append(f"{tag}: missing final audio relationship.")
        if not any(tag in fields.get(f, "") for f in ("overall_soundscape", "non_diegetic_music")):
            errors.append(f"{tag}: select its audible layer in overall_soundscape or non_diegetic_music.")
        if not (brief.get("track") or {}).get("guide") and tag not in fields.get("detailed_description", ""):
            errors.append(f"{tag}: the final timeline never uses the selected scene audio.")
    return errors


def _voice_cut(project=None):
    tunes = (project or {}).get("tunes") if isinstance(project, dict) else None
    if isinstance(tunes, dict) and "voice_cut_to_scene" in tunes:
        return bool(tunes["voice_cut_to_scene"])
    try:
        import h3_render as _R
        return bool(_R.VOICE_CUT_TO_SCENE)
    except Exception:
        return True


def audio_dump(project, scene, text=""):
    """D-520 (her renders 16-17/11: every voice wrong, the song heard only in the scene with no voice): what reaches H3's
    ref_audio sockets, measured, never assumed -> one dict per scene for the console line SUCCY_AUDIO_SLOTS. Per audio: the
    tag, role, whose, file, its length, where the cut starts / how long, the seconds really cut, the socket key and the cut's
    loudness (RMS; ~0 = silence sent). Plus the prompt's own <Audio N> lines, to read side by side."""
    import re as _re
    by_id = {c["id"]: c for c in project.get("cast") or []}
    st, t = scene.get("soundtrack") or {}, scene["time"]
    paired = [{"video": it["tag"], "audio": it["sound_tag"]} for it in scene.get("refs") or []
              if it.get("kind") == "video" and it.get("sound_tag")]
    rows, k = [], 0
    quiet = P.silent_voices(text, scene.get("refs") or []) if text and scene.get("mode") == "Reference" else []
    cut_voice = _voice_cut(project)
    for it in scene.get("refs") or []:
        if it.get("kind") != "audio":
            continue
        item = by_id.get(it.get("ref")) or {}
        if item.get("kind") == "person":
            item = by_id.get(item.get("voice")) or {}
        track = bool(it.get("track"))
        is_voice = bool(it.get("voice")) or any(P.project_mod.actor(p) and p.get("voice") == it["ref"]
                                                for p in by_id.values())
        a = float(st.get("from", 0.0)) if track else 0.0
        length = float(st.get("len", t["render_s"])) if track else None if (is_voice and not cut_voice) else float(t["render_s"])
        a += float(item.get("in_s") or 0.0)
        row = {"tag": it.get("tag"), "role": "track" if track else ("voice" if is_voice else "sound"),
               "item": item.get("name") or item.get("id"), "file": os.path.basename(str(item.get("file") or "")),
               "file_s": item.get("dur_s"), "from": round(a, 3), "len": round(length, 3) if length is not None else "source window",
               "pad": round(float(st.get("pad", 0.0)), 3) if track else 0.0,
               **({"fx_at_s": st["hit_s"]} if track and st.get("hit_s") is not None else {})}   # D-572: where the effect lands
        try:                                            # inside ComfyUI: the real file, cut as conditioning() cuts it
            import h3_render as _R
            snd = _R.Backend(None, None, None, None, project).sound(it["ref"], (st.get("from", 0.0) if track else 0.0), length,
                                                                   loop=track and not st.get("fx"))   # D-572
            if is_voice and not track and snd is not None:    # as conditioning() ends it: at its last pause
                snd = _R._cut_at_pause(snd, t["render_s"] if cut_voice else (snd["waveform"].shape[-1] / float(snd["sample_rate"]) + 1.0))
            if snd is None:
                row["cut_s"], row["rms"] = 0.0, None
            else:
                w = snd["waveform"]
                row["cut_s"] = round(w.shape[-1] / float(snd["sample_rate"]), 3)
                row["rms"] = round(float(w.float().pow(2).mean().sqrt()), 4)
        except Exception as e:                          # no torch / no file here: say why, the rest still prints
            row["cut_s"], row["err"] = None, str(e)[:120]
        if row.get("cut_s") != 0.0:
            k += 1
            try:
                row["socket"] = core.socket("audio", k)
            except Exception:
                row["socket"] = f"#{k}"
        else:
            row["socket"] = "EMPTY: dropped, the next audios slide down one tag"
        if it in quiet:
            row["left_out"] = True                      # no line: the Bridge takes it out of H3, not in total_s
        rows.append(row)
    said = [x.strip()[:160] for x in str(text or "").splitlines()
            if _re.search(r"<Audio \d+>", x) and ("is the" in x or "copy" in x or "reference" in x)]
    # D-573: the seconds H3 hears in all (official Ref2VA budget: each 2-15 s, 15 s in all)
    total = round(sum(float(r["cut_s"] if r.get("cut_s") is not None else r["len"]) for r in rows
                      if not r.get("left_out") and isinstance(r.get("cut_s") if r.get("cut_s") is not None else r["len"], (int, float))), 3)
    return {"n": scene["n"], "mode": scene.get("mode"), "attach": scene.get("attach"), "render_s": t["render_s"],
            "video_audio": paired, "video_audio_count": len(paired),
            "standalone_count": sum(not r.get("left_out") and r.get("cut_s") != 0 for r in rows),
            "drop_s": t.get("drop_s"), "audios": rows, "total_s": total, "over_budget": total > P.AUDIO_REF_MAX_S + 0.01, "prompt": said}

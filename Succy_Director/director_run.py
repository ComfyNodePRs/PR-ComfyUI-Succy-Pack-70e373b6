# ====================================================================== #
#  director_run.py — the Director's Run (D6 of SPEC_DIRECTOR sez. 5,     #
#  D-416). Pure, no ComfyUI: the Succy Director node hands it the Cast,  #
#  the scenes, the profile and up to 3 engines, and gets back the        #
#  project with the prompts written.                                     #
#    profile_of()      the PROFILE wire -> (module, settings, notes)     #
#    build_project()   Cast + scenes -> the SAME project JSON the H3     #
#                      Run reads (director_project): the scenes are the  #
#                      segments, the Characters the Cast                 #
#    direct()          the order of the Run (SPEC 5.1): L0 -> every ✨  #
#                      of the film (D-496 A, enhance_all: the engine     #
#                      that hears, then the one that sees, each loaded   #
#                      once and sent home) -> the writer (words only,    #
#                      director_llm.write) -> unload -> the prompts      #
#  What she sees live: "working for Director: scene 2/5" on the engine's #
#  face (EVENT_WORKING), the scene's row on the Director (EVENT_ROW),    #
#  the ✨ on the Character (director_cast.EVENT).                        #
#  Everybody gets a line. Only the Director gets the whole script.      #
# ====================================================================== #
import hashlib
import json
import math
import os
import re
import time

import director_cast as C
import director_llm as L
import director_project as DP
import director_scene as S
from _succy_common import trace   # D-699: the SUCCY_* lines only with Diagnostic lines on

VERSION = 1
EVENT_WORKING = "succy-llm-working"           # -> the Succy LLM's face (engine form): what it is doing for the Director
EVENT_ROW = "succy-director-row"              # -> the Director's face: one scene's row while it is written
EVENT_SCENE = "succy-scene-enhance"           # -> the Scene's face: its ✨ rows, written by the Director (D-496 A)
EVENT_TRACK = "succy-track-enhance"           # -> the Audio Track's face: its ✨ rows per cut, written by the Director
SCENE_ASK = S.BLOCK_KINDS                     # D-746: the pictures' block reads the References' clips too
STEP = re.compile(r"^scene (\d+): (\w+)")


class DirectorError(ValueError):
    """L0: the Run does not start. One sentence for her."""


# ---------------------------------------------------------------- the profile -------------------------------------------------
def profile_of(wire, default=None):
    """The PROFILE wire ({name, module, settings}) -> (module, settings, notes). Until the H3 Profile node exists (D7) a missing
    wire means H3 with the project's defaults, said in an info note (not the red L0 of the SPEC: decided in D-416)."""
    import importlib
    notes = []
    if isinstance(wire, dict) and wire.get("module"):
        try:
            mod = importlib.import_module(wire["module"])
        except ImportError as e:
            raise DirectorError(f"The profile '{wire.get('name', wire['module'])}' cannot be loaded: {e}.")
        return mod, dict(wire.get("settings") or {}), notes
    if default is None:
        raise DirectorError("Connect an H3 Profile.")
    return default, {}, notes


# ---------------------------------------------------------------- Cast + scenes -> the project --------------------------------
def _flat(i):
    """Cast ids without dots: the project reads 'id.k' as 'the k-th picture of id' (director_project.ref_of)."""
    return str(i).replace(".", "_")


def _flat_ids(cast):
    """The Cast's file ids -> their flat ids. Audit 13: a Subject's own id wins; a flattened file id that lands on it (Ada's
    ada.image1 vs the Subject Ada_image1) takes a "~", which no name can hold."""
    taken = {c["id"] for c in cast if c.get("kind") == "person"}
    flat = {}
    for c in cast:
        if c.get("kind") != "person":
            f = _flat(c["id"])
            while f in taken:
                f += "~"
            taken.add(f)
            flat[c["id"]] = f
    return flat


def _cast_items(cast_wire):
    """The CAST wire -> project Cast items (ids flattened, look -> look_note, the person's refs updated)."""
    out, cast = [], C.cast_of(cast_wire)
    flat = _flat_ids(cast)
    for c in cast:
        c = dict(c)
        c["id"] = flat[c["id"]] if c.get("kind") != "person" else c["id"]
        if c.get("kind") == "person":
            c["images"] = [flat.get(x, _flat(x)) for x in c.get("images") or []]
            c["voices"] = [flat.get(x, _flat(x)) for x in c.get("voices") or []]
            c["voice"] = flat.get(c["voice"], _flat(c["voice"])) if c.get("voice") else None
            c["clip"] = flat.get(c["clip"], _flat(c["clip"])) if c.get("clip") else None
            c["clips"] = [flat.get(x, _flat(x)) for x in c.get("clips") or []]
            c["look_note"] = c.get("look") or ""
        out.append(c)
    by_id = {c["id"]: c for c in out}
    for owner in filter(DP.video_subject, out):
        clip = by_id.get(owner.get("clip"))
        if clip:
            clip["video_alias"] = "@" + owner["name"]
            clip.setdefault("has_sound", True)
            if owner.get("look") or owner.get("description"):
                clip["seen"] = owner.get("look") or owner["description"]
    return _split_send(out)


def _split_send(cast):
    """D-476 (her switch on the Character's rows): a photo / voice with ➜ sampler OFF leaves the person's lists the H3 plan reads
    (`images`, `voices`, `voice`) and waits in `images_off` / `voices_off`: the sampler never gets it, the writer reads it
    (seg["read"], per scene). The first photo that is ON is "the first photo" (pick_pictures keeps it). Off = send false."""
    by_id = {c["id"]: c for c in cast}
    for c in cast:
        if c.get("kind") != "person":
            continue
        off = lambda i: (by_id.get(i) or {}).get("send") is False
        c["first_off"] = bool(c["images"]) and off(c["images"][0])
        c["images_off"] = [i for i in c["images"] if off(i)]
        c["voices_off"] = [i for i in c["voices"] if off(i)]
        if c["images_off"]:
            c["images"] = [i for i in c["images"] if not off(i)]
        if c["voices_off"]:
            c["voices"] = [i for i in c["voices"] if not off(i)]
            c["voice"] = c["voices"][0] if c["voices"] else None
            c["voice_note"] = next((by_id[i].get("note") for i in c["voices"] if by_id.get(i, {}).get("note")), "")
    return cast


def _story_scene(story):
    """The shortcut (SPEC 4): no Scene wired, the Director's own story IS scene 1: its @Names, or everybody of the Cast."""
    sc, _notes = S.scene(story, "LLM", 5.0, S.ATTACHES[0], None, {}, "")
    sc["who_all"] = not sc["who"]
    return sc


def pick_pictures(who, p, refs, cap, off=()):
    """D-424: the scene's pictures for H3's slots, in order (people as she named them, each with her drawer's order, then the
    scene's references). Too many: the FIRST photo of every person stays, then the scene's references, then the other photos.
    off = the ids her CAST switched off in this scene (D-485): left out, the others keep their number (pid.k = the k-th of the
    Character's list, the writer's header reads the same k). -> (kept in order, [left out])."""
    people = [(pid, [f"{pid}.{k}" for k, iid in enumerate(by_id_images(p, pid), 1) if iid not in off]) for pid in who]
    prio = [ph[0] for _pid, ph in people if ph] + list(refs) + [x for _pid, ph in people for x in ph[1:]]
    keep = set(prio[:cap]) if cap is not None else set(prio)
    ordered = [x for _pid, ph in people for x in ph] + list(refs)
    return [x for x in ordered if x in keep], [x for x in ordered if x not in keep]


FILE_TAG = re.compile(r"^(.+)_[a-z]+_\d+$", re.I)               # a Character's file tag: Anna_img_2, Anna_voice_1, Anna_clip_1


def _fx_hit(p, sc, ref, tag, mine):
    """D-572: an effect is placed where the story wants it (after the lines before its `#`), not at the file's own second:
    -> {"onset": when it starts in the file, "lead": how much speech comes before it}, {} = unmeasured, placed as the file is."""
    import director_media as M
    path = next(c for c in p["cast"] if c["id"] == ref).get("file")
    onset = M.sound_onset(path)
    lead = L.lead_before(sc.get("story") or "", tag)
    if onset is not None:                      # no # block: the file's own moment, said to the writer too
        return {"onset": onset, "lead": lead or 0.0, "end": M.sound_onset(path, M.loud_end) or onset,
                **({"in_story": True} if lead is not None else {})}
    if lead is not None:
        mine.append(L.note("sound", "warn", f"{tag}: its sound could not be measured in the file: it plays at its own second, "
                                            "maybe over a line. Save it as WAV, or start it right."))
    return {}


def _cast_videos(who, rows, off, by_id):
    """D-756. Membership and tile exclusions can be inherited. Role, sound and intent belong to this Scene."""
    overrides = {r["name"].lower(): r for r in rows}
    uses, media = [], {}
    for pid in who:
        p = by_id[pid]
        if not DP.video_subject(p):
            continue
        mid = p.get("clip")
        if mid in off or mid not in by_id:
            continue
        m = by_id[mid]
        row = overrides.get(p["name"].lower(), {})
        role = row.get("clip_role") or p.get("clip_role") or "reference"
        uses.append({"media_id": mid, "origin": "cast", "role": role, "send": m.get("send") is not False,
                     "sound": row.get("sound", m.get("sound", True)), "intent": row.get("intent", "")})
        media[mid] = {**m, "video_s": m.get("dur_s"), "tag": m["video_alias"]}
    return uses, media


def _video_slot(use):
    slot = {"ref": use["media_id"], "sound": use["sound"]}
    if use["origin"] == "cast":
        slot["origin"] = "cast"
    if use["role"] == "edit":
        slot["clip_role"] = "edit"
    elif use["intent"]:
        slot["intent"] = use["intent"]
    return slot


def build_project(cast_wire, scenes, settings=None, slots=None, *, preflight_only=None):
    """-> (project, notes per scene {n: [note]}). Everything the scene does not plug is inherited from the scene before
    (who, references); first / last frames stay with their scene; the soundtrack flows on (h3_plan.BASE_FIELDS)."""
    slots = slots or {"image": 9, "video": 3, "audio": 3}
    still = not slots.get("time", True)
    p = DP.new_project("Director")
    for k in ("w", "h"):
        if (settings or {}).get("size", {}).get(k):
            p["size"][k] = int(settings["size"][k])
    p["defaults"] = {k: v for k, v in (settings or {}).items() if k not in ("size",)}
    p["cast"] = _cast_items(cast_wire)
    cast_ids = {c["id"]: c for c in p["cast"]}
    people = [c for c in p["cast"] if c.get("kind") == "person"]
    by_name = {c["name"].lower(): c for c in people}
    previous_join = {}
    notes, who_prev, track_prev = {}, [], None                     # D-424: scene 1 with no @Name = nobody
    track_stays = False                                            # D-565: the scene before's track was a sound of ITS scene
    by_tag = {str(c.get("tag") or "").lstrip("@").lower(): c["id"] for c in p["cast"] if c.get("tag")}
    cast_prev, cast_from = None, 0                    # D-485: the last CAST of the chain ([] = emptied on purpose), and its scene
    for n, sc in enumerate(scenes, 1):
        mine = notes.setdefault(n, [])
        seg = {"uid": f"scene{n}", "fields": {}, "takes": []}
        p["segments"].append(seg)
        DP.set_own(seg, "label", f"scene {n}")
        DP.set_own(seg, "prompt_source", sc["source"])
        DP.set_own(seg, "prompt", sc["story"])
        who, off = [], set()
        own = sc.get("cast") or []
        # An audio alias points to the same Video. Real Subject names take precedence.
        said = []
        for name in sc["who"]:
            low = name.lower()
            if low not in by_name and low.endswith("_audio") and DP.video_subject(by_name.get(low[:-6])):
                name = name[:-6]
            elif low not in by_name and re.fullmatch(r"ref_clip_\d+_audio", low):
                continue
            said.append(name)
        if own or sc.get("cast_nobody"):
            cast_prev, cast_from = own, n
        if cast_prev is not None:
            # D-485 (her CAST): who is in it = the rows, in their order; what she switched off goes neither to H3 nor to the writer.
            # An empty CAST = the scene before's (inherited, grey on the face); a story @Name outside it stops the Run
            rows = list(cast_prev)
            if rows and not still:
                # A story can call a video alongside an explicit or inherited actor CAST.
                picked = {r["name"].lower() for r in rows}
                for name in said:
                    if name.lower() not in picked and DP.video_subject(by_name.get(name.lower())):
                        rows.append({"name": name})
                        picked.add(name.lower())
            who, off, more = cast_who(rows, said, by_name, by_tag, people, inherited=0 if cast_from == n else cast_from)
            mine.extend(more)
            sc_who = []
        else:
            sc_who = said
        for w in sc_who:                                           # D-424: the story's @Names (only Characters of the Cast)
            it = by_name.get(w.lower())
            if it is None and FILE_TAG.match(w) and FILE_TAG.match(w).group(1).lower() in by_name:
                continue                                           # D-434: @Anna_img_2 is a file of a Character, not a person
            if it is None:
                # D-434 (her Run: she renamed Adine to Succubus, the Scene still said @Adine, the writer invented Adine): stop, never guess
                mine.append(L.note("cast", "block", f"@{w} is not a Character of the Cast: rename it in the story to a Character's "
                                                    f"@Name (Cast: {', '.join('@' + c['name'] for c in people) or 'nobody'})."))
            elif it["id"] not in who:
                who.append(it["id"])
        if cast_prev is not None:
            pass
        elif sc.get("who_all"):
            who = [c["id"] for c in people]
        elif not who and not still:
            who = who_prev
            if who and n > 1:
                mine.append(L.note("cast", "info", "No @Name in the story: the same people as scene "
                                                   f"{n - 1} ({', '.join('@' + by_id_name(people, x) for x in who)})."))
        if not still:
            cast_refs = any(i not in off for person in people if person["id"] in who
                            for i in person["images"] + person["voices"])
            cast_videos, cast_media = _cast_videos(who, sc.get("cast_hold", []) + own, off, cast_ids)
            sc, _ = S.resolve_scene(sc, n=n, context={"cast_refs": cast_refs, "contract": {"slots": slots},
                                                      "cast_videos": cast_videos, "cast_media": cast_media,
                                                      "model": p["defaults"].get("model"), **previous_join})
            pf = sc["preflight"]
            eff = pf["effective"]
            previous_join = S.previous_join(sc)
            mine.extend(x for x in pf["notes"] if x["level"] == "block")
            # R39/R40 mask the original Duration. Timing comes from edit_timing in the plan.
            saved_duration = sc["requested"].get("duration") if eff["edit_id"] else None
            DP.set_own(seg, "duration", float(saved_duration or eff["duration"]))
            # Retain overflow conflicts for consumers of an already materialized project, outside the recipe.
            videos = S.video_uses(sc["media"], n) + cast_videos
            overflow = [v for v in videos if v["send"]][slots["video"]:]
            if overflow and any(v["send"] and v["role"] == "edit" for v in videos):
                seg["video_overflow"] = overflow
        DP.set_own(seg, "attach", sc["attach"] if still else sc["requested"].get("attach") or S.ATTACHES[0])
        if not still and eff["chained"] and who_prev:
            # D-591 (her latent relay of 19/11: scene 2 said "@Succubus ... @huudis", <Picture 1> went from huudis to Succubus and H3
            # swapped their faces): a scene that goes on from the frames before keeps who was there in the same order (their
            # <Picture N> and <Subject N> stay); a newcomer comes after; one who left leaves no hole (the slots are positional)
            who = [x for x in who_prev if x in who] + [x for x in who if x not in who_prev]
        if still:
            # Selection comes from the Scene, picture order from the Cast Stack. A video gives nothing to a picture (D-785).
            for c in people:
                if c["id"] in who and DP.video_subject(c):
                    mine.append(L.note("cast", "info", f"@{c['name']} is a video: a picture does not use it."))
            who = [person["id"] for person in people if person["id"] in who and not DP.video_subject(person)]
        who_prev = who
        if preflight_only is not None:
            preflight_only.append(sc)
            continue
        seg["who"] = who
        if cast_prev == []:
            seg["cast_nobody"] = True                               # emptied on purpose: the writer is told who is not here
        read = []
        for pid in who:                                            # D-476: the Character's rows with 📖 LLM: read, never sent
            c = next(x for x in people if x["id"] == pid)
            for i in c.get("images_off") or []:
                if i not in off:                                   # D-485: off in her CAST = not even the writer reads it
                    read.append({"ref": i, "role": f"photo of @{c['name']}"})
            for i in c.get("voices_off") or []:
                if i not in off:
                    read.append({"ref": i, "role": f"{'voice' if DP.actor(c) else 'sound'} of @{c['name']}"})
            if c.get("first_off") and (c.get("images_off") or [None])[0] not in off:
                mine_first = f"@{c['name']}'s first photo is LLM only: her face does not go to the sampler (the first photo that is on stands for it)." \
                    if c.get("images") else f"@{c['name']} has no photo for the sampler (all LLM only): the video model never sees the face."
                mine.append(L.note("send", "warn", mine_first))
            elif c.get("images_off") or c.get("voices_off"):
                mine.append(L.note("send", "info", f"@{c['name']}: {len(c.get('images_off') or []) + len(c.get('voices_off') or [])} row(s) LLM only — "
                                                   "described to the writer, not sent to the sampler."))
        items = S.all_media(sc) if not still and not eff["anchored"] else sc["media"]
        # R45: the Edit source's ♪ owns the sound. The project keeps every other sound as she set it (the plan mutes them), so the
        # allocation is the one she gets back without the ♪, and its notes wait with it.
        edit_sound = not still and eff["edit_sound"]
        heard_notes = [] if edit_sound else mine
        # Sync: only its track reaches H3
        sing = not still and (eff["sync"] or edit_sound and any(m.get("sing") and m.get("send") is not False for m in items))
        unsent = []
        mine_refs = {"image": [], "clip": [], "sound": []}
        if not still:
            # Keep existing local slot numbers. Append active Cast videos in CAST order, once per use.
            mine_refs["clip"] = [_video_slot(v) for v in videos if v["send"]]
            for v in cast_videos:
                m = cast_media[v["media_id"]]
                if not v["send"]:
                    read.append({"ref": m["id"], "role": m["video_alias"], "intent": v["intent"] if v["role"] == "reference" else ""})
                elif sing and v["sound"] and m.get("has_sound"):
                    unsent.append("the sound of " + m["video_alias"])
        voice, first, last, track = None, None, None, None
        extra_fx = []                    # (Cast id, @tag) of the other copied effects (the first is the soundtrack)
        # Keep the original frame slots for R39 and for the Inspector. R10 uses the anchor in the Bridge.
        for m in items:
            if sing and m["kind"] == "sound" and not m.get("sing"):
                unsent.append(m.get("tag") or m["port"])
                continue
            if sing and m["role"] == "reference + sound":
                unsent.append(f"the sound of {m.get('tag') or m['port']}")
                # Keep the requested ♪ in the slot. The plan mutes it only while Sync is active.
            mid = S.media_id(n, m)
            item = {"id": mid, "name": f"scene{n}_{m['port']}" + (f"_{m['k']}" if m["k"] > 1 else ""), "kind": m["kind"],
                    "file": m["file"], "hash": m["hash"]}
            fields = ("dur_s", "row_s", "in_s", "out_s", "video_s", "frames", "fps")
            if still or m.get("image_role") != "edit":
                fields += ("w", "h")
            for f in fields:
                if m.get(f) is not None:
                    item[f] = m[f]
            # her ♪ (the role) says whether she wants the clip's sound; has_sound says whether the file has one (probed). Not probed
            # = her switch alone, as before. A clip with no audio stream never gets an <Audio N>
            if m.get("has_sound") is not None:
                item["has_sound"] = bool(m["has_sound"])
            elif m["role"] == "reference + sound":
                item["has_sound"] = True
            if m.get("tag") in (sc.get("fx_items") or ()):         # the scene's 2nd / 3rd effect (director_scene): H3 treats it like the first
                item["fx"] = True
            if m.get("inspired"):                                   # an FX "reference": H3 makes its own sound after it
                item["inspired"] = True
            if m.get("from_track"):
                item["from_track"] = True
                item["track_idx"] = int(m["track_idx"])     # audit 05: which cut of the Audio Track, up to the Collect's mix
            effect = m["kind"] == "sound" and (m.get("fx") or m.get("inspired") or m.get("tag") in (sc.get("fx_items") or ()))
            for f in ("note", "seen", "tag"):                      # D-424: her note, what the Scene's engine saw, its @tag
                if f == "seen" and effect and m.get("note") and not m.get("focus"):
                    if not L.speaks_of(m["note"], m.get("seen")):
                        continue                                   # it heard something else: her label alone
                    item["seen_for_writer"] = True                 # the writer reads it, the definition keeps her label alone
                if m.get(f):
                    item[f] = m[f]
            if still and m.get("image_role") == "edit" and m.get("send") is not False:
                item["image_role"] = "edit"
                if m.get("focus"):
                    item["focus"] = m["focus"]                  # D-771: her wish on the head or the gaze beats the photo
            p["cast"].append(item)
            role = m["role"]
            if m.get("send") is False:
                # D-466 (her switch): 📖 LLM only — the writer reads it in words (note / ✨), the sampler never gets it, no tag
                read.append({"ref": mid, "role": role,
                             **({"intent": m["intent"]} if m.get("intent") and m.get("clip_role") != "edit" else {}),
                             **({"start": float(m.get("start") or 0.0)} if role == "soundtrack" else {})})
                mine.append(L.note("send", "info", f"{m.get('tag') or item['name']} ({role}): LLM only — described to the writer, "
                                                   "not sent to the sampler."))
                continue
            if m.get("tag") in (sc.get("fx_items") or ()) and not m.get("inspired"):
                extra_fx.append((mid, str(m["tag"]).lower()))
            if m["kind"] == "clip" and role in ("reference", "reference + sound"):
                continue  # already allocated from the same VideoUses as preflight
            elif role in ("reference", "reference + sound", "sound"):
                mine_refs[m["kind"]].append(mid)
            elif role == "first frame":
                first = first or mid
            elif role == "last frame":
                last = last or mid
            elif role == "soundtrack":
                track = track or {"ref": mid, "start": float(m.get("start") or 0.0), **({"sing": True} if m.get("sing") else {}), **({"fx": True} if m.get("fx") else {}), **({"bg": True} if m.get("bg") else {}), **({"mix": True} if m.get("mix") else {}), **({"guide": True} if m.get("guide") else {})}
            elif role == "voice":
                owner = by_name.get(str(m.get("who") or "").lower())
                if m.get("who") and owner is None:
                    mine.append(L.note("cast", "warn", f"voice: @{m['who']} is not in the Cast; it is used as the voice anyway."))
                voice = voice or mid
        if track:
            # D-459 (her Run 13/11: an audio on the Scene and not a word about it anywhere): say it is there, and what the writer knows
            it = next(c for c in p["cast"] if c["id"] == track["ref"])
            known = "your note" if it.get("note") and not it.get("seen") else "✨ described" if it.get("seen") else ""
            # D-641 (her 21/11: "@huudis emette un peto / #huudis [@audio_1]" got "Nobody described it"): her story says who makes it
            # and what it is; the code places it there (hit_s). Only the warning was blind to it
            if not known and not track.get("sing") and it.get("tag") and re.search(r"#[\w-]+\s*\[[^\]]*" + re.escape(it["tag"]) + r"(?![\w-])", str(sc.get("story") or ""), flags=re.I):
                known = "your story: who makes it and when"
            # D-464: the same track on an attached scene, start 0 = it goes on where scene n-1 stopped (h3_plan counts the seconds)
            goes_on = eff["chained"] and track["start"] <= 1e-6 and track_prev == it.get("hash")
            where = (f"it goes on where scene {n - 1} stopped" if goes_on else f"from {track['start']:.2f} s of the track")
            # D-466 (her rule: H3 uses a resource only if the prompt names it): the track goes to the sampler as <Audio N>
            heard = (f"The writer fits the scene to it ({known})." if known else
                     "Nobody described it (no note on its row, no ✨ from an 'engine (listen)' that hears): the writer only knows it "
                     "is there, and cannot time anything to it.")
            sent = "goes to the sampler as an <Audio N> the prompt names"
            if not track.get("bg") and not track.get("sing") and eff["mode"] == "First / Last":
                sent = "is held in the video's own sound where its file sounds (no <Audio N>)"
            if track.get("sing"):
                known, heard = True, "Sync: the video follows what your prompt asks of it (lips, gestures, lights)."
                sent = ("is locked into the video's own sound (no <Audio N>)" if eff["first_frame"]
                        else "goes to the sampler as an <Audio N> and is locked into the video's sound")
            heard_notes.append(L.note("sound", "info" if known else "warn",
                               f"the Scene's audio {sent} ({where}, cut to the scene). " + heard))
        if sc.get("fit_cut"):
            heard_notes.append(L.note("R29", "warn", f"Fit: the audio is {sc['fit_cut']:.1f} s, the scene is cut at {sc['duration']:.2f} s."))
        track_prev = next(c for c in p["cast"] if c["id"] == track["ref"]).get("hash") if track and not edit_sound else None if edit_sound else track_prev
        # D-424: a scene's references are its own (nothing inherited); its people come with their whole kit
        pics, out = pick_pictures(who, p, mine_refs["image"], slots["image"], off)
        if still:
            # D-769: the photo to edit is always <Picture 1>, the Cast and the other references follow. Her canvas first, then the paint
            source = {c["id"] for c in p["cast"] if c.get("image_role") == "edit"}
            pics.sort(key=lambda x: x not in source)
            mode = "Text only" if sc.get("mode") == "Text only" or not pics else "Reference"
            DP.set_own(seg, "mode", mode)
            if mode == "Reference":
                for i, pic in enumerate(pics, 1):
                    DP.set_own(seg, f"pic{i}", pic)
            elif pics:                                  # D-771: Text only, her lit photos stay home and send their words
                seg["words"] = [pid for pid in who if any(DP.ref_of(x)[0] == pid for x in pics)]
            if read:
                seg["read"] = read
            continue
        if out:
            mine.append(L.note("slots", "warn", f"{len(pics) + len(out)} selected pictures for {slots['image']} slots: "
                                                f"left out {', '.join(out)} (switch some off to choose which)."))
        speakers = [pid for pid in who if DP.actor(next(c for c in people if c["id"] == pid))
                    and (next(c for c in people if c["id"] == pid)).get("voice") not in (None, *off)]
        if not sing:                       # D-740: the sounds of an outfit, a prop, a place: plain sounds, never a speaker's voice
            mine_refs["sound"] += [v for pid in who for c in people if c["id"] == pid and not DP.actor(c)
                                   for v in c.get("voices") or [] if v not in off]
        if sing:
            if speakers:
                unsent.append("the Characters' voices")
                speakers = []
            read = [x for x in read if not x["role"].startswith("voice of ")]
            if unsent:
                heard_notes.append(L.note("sound", "warn", f"Sync: only its track is sent; left out: {', '.join(unsent)}."))
        # D-605: the voices go in the order her story makes them heard (first to speak = <Audio 1> = S1, H3's guide 5.4);
        # the faces keep the CAST order (D-591). Who never speaks keeps the place the CAST gave.
        # every person of the scene is read (a line "@Bo dice a @Succubus" is Bo's even when Bo has no voice file), then the voiced
        heard = [x.lower() for x in L.speech_order(sc.get("story") or "", [by_id_name(people, s) for s in who])] \
            if L.VOICES_BY_SPEECH else []
        # D-632 (her Run 21/11, scene 3: huudis never speaks, his male voice still went to H3 beside hers and Snappy's; after the
        # facepalm she became huudis): once her story makes someone heard, a voiced person it never makes heard (no line, no
        # #Name [..], no voice verb) is silent here: his voice stays home. A story with no vocal event at all = as before.
        quiet = [s for s in speakers if L.QUIET_VOICES_HOME and heard and by_id_name(people, s).lower() not in heard
                 and not L.voice_named(sc.get("story") or "", by_id_name(people, s))]
        if quiet:
            speakers = [s for s in speakers if s not in quiet]
            heard_notes.append(L.note("sound", "warn", "silent in this scene, their voice is not sent: "
                                                + ", ".join("@" + by_id_name(people, s) for s in quiet)
                                                + ". A #Name [..] (a line or a sound of theirs) keeps it."))
        speakers.sort(key=lambda s: (heard.index(by_id_name(people, s).lower()) if by_id_name(people, s).lower() in heard
                                     else len(heard)))
        if voice is None and speakers:
            voice = speakers[0]                                    # the first person of the scene who has a voice
            others = [next(c for c in people if c["id"] == s)["voice"] for s in speakers[1:]]
        else:
            others = [next(c for c in people if c["id"] == s)["voice"] for s in speakers]
        if sing:
            if sc.get("mode") not in (None, "auto", eff["mode"]):
                heard_notes.append(L.note("sound", "warn", f'Sync uses {eff["mode"]} here: "{sc["mode"]}" is not used.'))
            if not eff["first_frame"] and last and not eff["edit_id"]:
                mine.append(L.note("sound", "warn", "Sync without a First frame: the Last frame alone is left out."))
            elif eff["first_frame"] and (pics or mine_refs["clip"]):
                mine.append(L.note("sound", "info", "Sync with a First frame: only the First / Last frames reach H3, the other "
                                                    "pictures and clips are not sent."))
        track_slot = bool(track and not track.get("mix") and eff["mode"] == "Reference")
        # the voices take H3's sound places first. A copied effect left without one is still locked in its window (h3_plan);
        # not beside a Sync track, where nothing is windowed
        held = set() if sing else {mid for mid, _tag in extra_fx}
        plain = [v for v in mine_refs["sound"] if v not in held]
        unplaced = []
        if track_slot and track.get("fx") and int(bool(voice)) + len(others) + len(plain) >= slots["audio"]:
            track_slot, track = False, {**track, "no_slot": True}
            unplaced.append(track["ref"])
        cap_audio = slots["audio"] - int(bool(voice)) - int(track_slot)
        spare = [v for v in mine_refs["sound"] if v in held][max(0, cap_audio - len(others) - len(plain)):]
        unplaced += spare
        mine_refs["sound"] = [v for v in mine_refs["sound"] if v not in spare]
        for mid in unplaced:
            tag = next(c for c in p["cast"] if c["id"] == mid).get("tag") or mid
            heard_notes.append(L.note("slots", "warn", f"{tag}: no <Audio N> for it (H3 has {slots['audio']} sound places, voices first). "
                                                "It is still in the video, held in its window."))
        if len(mine_refs["sound"]) + len(others) > cap_audio:
            # Too many voices for H3's sockets: the ones of people with a quoted line in the story go first, the quiet ones
            # wait outside. Order only: who is cut is still said in the warning below.
            names = {next(c for c in people if c["id"] == s)["voice"]: next(c for c in people if c["id"] == s)["name"]
                     for s in speakers}
            said = {who.lower() for _q, who in L.sure_lines({"request": sc.get("story") or "",
                                                              "speaker_names": {i: n for i, n in enumerate(names.values())}})}
            others.sort(key=lambda v: str(names.get(v, "")).lower() not in said)
        sounds = mine_refs["sound"] + others
        if len(sounds) > cap_audio and not sing:   # over: the voices keep their places, the order stays
            keep = (others + [v for v in mine_refs["sound"]])[:max(0, cap_audio)]
            heard_notes.append(L.note("slots", "warn", f"{len(sounds)} selected sounds for {max(0, cap_audio)} available slot(s): "
                                                f"{len(sounds) - len(keep)} left out (switch some off to choose which)."))
            sounds = [v for v in sounds if v in keep]
        for kind, vals, cap, pre in (("image", pics, len(pics), "pic"), ("video", mine_refs["clip"], slots["video"], "vid"),
                                     ("audio", sounds, cap_audio, "snd")):
            if len(vals) > cap:
                mine.append(L.note("slots", "warn", f"{len(vals)} selected {kind}s for {cap} available slot(s): the last "
                                                    "ones are left out (switch some off to choose which)."))
            for i in range(1, slots[kind] + 1):
                DP.set_own(seg, f"{pre}{i}", vals[i - 1] if i <= min(cap, len(vals)) else None)
        DP.set_own(seg, "voice", voice)
        if first:
            DP.set_own(seg, "first_frame", first)
        if last:
            DP.set_own(seg, "last_frame", last)
        if track:
            # D-570: a sound named in this scene's own `#..[..]` is an EFFECT of the scene (FX): the writer may not turn it into "reference"
            tag_now = str(next(c for c in p["cast"] if c["id"] == track["ref"]).get("tag") or "").lower()
            fx = bool(track.get("fx")) or (not track.get("bg") and bool(tag_now) and tag_now in L.hash_tags(sc.get("story") or ""))
            hit = _fx_hit(p, sc, track["ref"], tag_now, heard_notes) if fx else {}
            DP.set_own(seg, "soundtrack", {**track, "send": True, **({"fx": True} if fx else {}), **hit})
        elif not eff["allow_flow"] or sc.get("track_skip") or any(x["role"] == "soundtrack" for x in read):
            track_prev = None
            DP.set_own(seg, "soundtrack", None)                   # D-466: her track switched off = no track flows in from before
        elif track_stays:
            DP.set_own(seg, "soundtrack", None)                   # D-565: a sound used in #..[..] of the scene before stays there
            mine.append(L.note("sound", "info", f"the sound of scene {n - 1} (used in a # block there) stays in scene {n - 1}: "
                                                "it does not flow into this one."))
        track_stays = False                                        # stopped once is enough: the scene after inherits a None
        if track:
            tag = str(next(c for c in p["cast"] if c["id"] == track["ref"]).get("tag") or "").lower()
            track_stays = bool(track.get("fx")) or (not track.get("bg") and bool(tag) and tag in L.hash_tags(sc.get("story") or ""))   # D-571: FX never flows on
        if read:
            seg["read"] = read
        if extra_fx:
            seg["fx_more"] = [{"ref": mid, **_fx_hit(p, sc, mid, tag, heard_notes)} for mid, tag in extra_fx]
        if sc.get("ping_pong"):
            seg["ping_pong"] = int(sc["ping_pong"]) if isinstance(sc["ping_pong"], int) else 1
        DP.set_own(seg, "mode", pf["field_mode"])
    return p, notes


def cast_who(rows, said, by_name, by_tag, people, inherited=0):
    """D-485: a scene's CAST -> (who [ids, the rows' order], off {ids switched off}, notes). said = the story's @Names: one that is
    a Character but not in the CAST stops the Run ("Pick @Bo in CAST first"); one that is nobody stops it too (D-434)."""
    who, off, notes = [], set(), []
    whose = f" (this scene has no CAST of its own: it uses scene {inherited}'s)" if inherited else ""
    for r in rows:
        it = by_name.get(r["name"].lower())
        if it is None:
            notes.append(L.note("cast", "block", f"CAST: @{r['name']} is not a Character of the Cast (Cast: "
                                                 f"{', '.join('@' + c['name'] for c in people) or 'nobody'}): pick another in its row."))
            continue
        if it["id"] not in who:
            who.append(it["id"])
        mine = {by_tag[t.lower()] for t in r.get("off") or [] if t.lower() in by_tag}
        off |= mine
        imgs = it.get("images") or []
        on = [i for i in imgs if i not in mine]
        voice = it.get("voice") and it["voice"] not in mine
        if mine and imgs and not on:
            notes.append(L.note("cast", "warn", f"CAST: every photo of @{it['name']} is switched off: right if @{it['name']} is only "
                                                "heard (off-screen); if seen, the video model invents the face."))
        elif mine and not DP.video_subject(it):
            notes.append(L.note("cast", "info", f"CAST: @{it['name']} {len(on)} of {len(imgs)} photo(s) for the sampler"
                                                + ("" if voice or not it.get("voice") else ", no voice") + " (the rest switched off)."))
    names = {r["name"].lower() for r in rows}
    for w in said:
        m = FILE_TAG.match(w)
        if m and m.group(1).lower() in by_name:
            continue                                               # D-434: @Anna_img_2 is a file, not a person
        if w.lower() in names:
            continue
        if w.lower() in by_name:
            notes.append(L.note("cast", "block", f"Pick @{w} in CAST first: the story names @{w}, the scene's CAST does not{whose}."))
        else:
            notes.append(L.note("cast", "block", f"@{w} is not a Character of the Cast: rename it in the story to a Character's "
                                                 f"@Name (Cast: {', '.join('@' + c['name'] for c in people) or 'nobody'})."))
    return who, off, notes


def by_id_name(people, pid):
    return next((c["name"] for c in people if c["id"] == pid), pid)


def by_id_images(p, pid):
    it = next((c for c in p["cast"] if c["id"] == pid), None) or {}
    return it.get("images") or []


# ---------------------------------------------------------------- the Run ---------------------------------------------------
def _read(f):
    return f if f and os.path.isfile(f) else None


def _gkey(e):
    return ((e or {}).get("url"), (e or {}).get("model"))


def _engine_for(wired, writer, cap):
    """Who does a ✨ kind: the engine on its socket; unplugged = the writer if it says it can (caps True); else nobody."""
    if wired:
        return wired
    if writer and ((writer.get("caps") or {}).get(cap) is True):
        return writer
    return None


def enhance_scene_looks(cast_now, scenes, engine, server, cache, *, slots=None, settings=None, log=None):
    """Describe each distinct selected photo subset using the existing vision cache and current loaded engine.

    The Character's whole identity stays on its card. A scene gets evidence from its own selected photos, darling.
    """
    if not engine:
        return []
    project, _notes = build_project({"cast": cast_now}, scenes, settings, slots)
    by_id = {x["id"]: x for x in project["cast"]}
    original = {x["id"]: x for x in cast_now if x.get("kind") == "person"}
    flat = _flat_ids(cast_now)
    rows, seen = [], set()
    for seg in project["segments"]:
        for pid in seg.get("who") or []:
            person = original.get(pid)
            if not person:
                continue
            opts = (person.get("enhance") or {}).get("images") or {}
            if not opts.get("on"):
                continue  # Manual descriptions belong to the user.
            planned = by_id[pid]
            selected = []
            for field, packed in seg["fields"].items():
                value = packed.get("value")
                if not field.startswith("pic") or not isinstance(value, str):
                    continue
                ref, dot, index = value.rpartition(".")
                if dot and ref == pid and index.isdigit() and 0 < int(index) <= len(planned["images"]):
                    selected.append(planned["images"][int(index) - 1])
            full = [flat.get(x, _flat(x)) for x in person.get("images") or []]
            if not selected or selected == full:
                continue
            key = L.canonical(selected)
            if (pid, key) in seen:
                continue
            seen.add((pid, key))
            wire = C.cast_of({"cast": cast_now})
            target = next(x for x in wire if x.get("id") == pid)
            target["images"] = [x for x in person["images"] if flat.get(x, _flat(x)) in selected]
            out, results = C.enhance_cast({"cast": wire}, [engine], [server], cache, only={person["name"].lower()},
                                          log=log, role_map={"eyes": 0, "ears": None, "writer": None})
            result = next((x for x in results if x.get("who") == person["name"]), {})
            if result.get("text"):
                person.setdefault("scene_looks", {})[key] = result["text"]
            rows.extend(results)
    return rows


def _tunes_of(tunes):
    """The Director's Tunes (a dict, or its JSON) -> a dict ({} when none or unreadable)."""
    if isinstance(tunes, dict):
        return dict(tunes)
    if isinstance(tunes, str) and tunes.strip():
        try:
            parsed = json.loads(tunes)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def clip_windows(cast_now, scenes, prof_mod, settings=None, slots=None, read=None, log=None, flags=None):
    """D-746: {(scene index, port): seconds} — how much of each clip the ✨ of the Scene's pictures asks about, the seconds
    the video model reads of it (the profile's clip_window on a plan made beforehand: the scene's real render, its 17k + 5 cut).
    flags = the project's switches that change a render (relay_finish), as the Run sets them.
    {} when no scene asks a clip (nothing planned twice), or the profile has no window (then the whole clip)."""
    want = [(i, m) for i, sc in enumerate(scenes) if "pics" in (sc.get("enhance") or {})
            for m in sc.get("media") or [] if m.get("kind") == "clip"]
    win = getattr(prof_mod, "clip_window", None)
    subjects = [p for p in cast_now if DP.video_subject(p) and (p.get("enhance") or {}).get("images", {}).get("on")]
    if not (want or subjects) or win is None:
        return {}
    import director_media as M
    rd = read or _read
    try:
        project, _n = build_project({"cast": cast_now}, scenes, settings, slots=slots)
        project.update(flags or {})
        planned = {s["n"]: s for s in prof_mod.scenes(project, {"exists": lambda _f: True})}
    except Exception as e:                                # the Run says it again later, where it belongs
        (log or (lambda *_: None))(f"✨ clips: no plan yet ({e}): the whole clip is described")
        return {}
    out = {}
    if subjects:
        by_id, _ = DP.cast_index(project)
        for p in subjects:
            mid = by_id[p["id"]].get("clip")
            lengths = out[("cast", p["id"])] = {}
            edits = out[("edit", p["id"])] = set()              # D-772: the scenes that edit it
            if not mid:
                continue
            length = by_id[mid].get("dur_s")
            for n, segment in planned.items():
                ref = next((r for r in segment["refs"] if r.get("ref") == mid), None)
                if ref:
                    lengths[n] = win(segment, length, edit=ref.get("clip_role") == "edit")
                    if ref.get("clip_role") == "edit":
                        edits.add(n)
                elif any(x["ref"] == mid for x in project["segments"][n - 1].get("read", [])):
                    lengths[n] = length
    for i, m in want:
        if i + 1 not in planned:
            continue
        path = rd(m.get("file"))
        length = M.clip_seconds(path) if path else None
        edit = m.get("clip_role") == "edit" and m.get("send") is not False
        out[(i, m["port"])] = win(planned[i + 1], length, **({"edit": True} if edit else {}))
    return out


PREFLIGHT_STOPS = ("R12", "R15", "R23", "R24", "R38", "R40", "R41", "R47")


def _edit_stop(scenes):
    """Check all candidates before slot allocation or any LLM. No provisional plan or file I/O needed."""
    bad = [f"scene {n}: {x['rule']} {x['text']}" for n, sc in enumerate(scenes, 1)
           for x in sc["preflight"]["notes"] if x["level"] == "block" and x["rule"] in PREFLIGHT_STOPS]
    if bad:
        raise DirectorError("Stopped before any LLM: " + " | ".join(bad))


def _used_cast(project, scenes):
    """D-764: select cards for ✨ without changing the project's Cast, slots or take keys."""
    people = [p for p in project["cast"] if p["kind"] == "person"]
    owners = {p["id"]: p["name"].lower() for p in people}
    names = set(owners.values())
    for p in people:
        name = p["name"].lower()
        for key in ("images", "images_off", "voices", "voices_off", "clips"):
            for mid in p.get(key) or []:
                owners[mid] = name
        for mid in (p.get("voice"), p.get("clip")):
            if mid:
                owners[mid] = name
    tags = {c["tag"].lstrip("@").lower(): owners[c["id"]] for c in project["cast"]
            if c.get("tag") and c["id"] in owners}
    used = set()
    for n, (sc, seg) in enumerate(zip(scenes, project["segments"]), 1):
        used.update(owners[pid] for pid in seg["who"])
        if seg.get("cast_nobody"):
            continue
        for m in sc.get("media") or []:
            if m.get("who") and m["who"].lower() in names:
                owners[S.media_id(n, m)] = m["who"].lower()
        refs = [field["value"] for key, field in seg["fields"].items()
                if key.startswith(("pic", "vid", "snd")) or key in ("voice", "first_frame", "last_frame", "soundtrack")]
        for value in refs + seg.get("read", []) + seg.get("fx_more", []):
            ref = DP.ref_of(value)
            if ref and ref[0] in owners:
                used.add(owners[ref[0]])
        # A file tag can name its owner without a separate @Name. #Name is not in Scene.mentions.
        for name in sc["who"]:
            if name.lower() not in names and name.lower() in tags:
                used.add(tags[name.lower()])
        hashes = re.findall(r"(?<![\w#])#([\w-]+)", sc["story"].lower())
        used.update(name for name in hashes if name in names and name != L.SCENE_HASH and not L.PLACE_HANDLE.match(name))
    # Legacy unnamed films asked for the whole stack. An explicitly cleared CAST stays empty.
    if not used and not any(sc.get("cast") or sc.get("cast_nobody") or sc["who"] for sc in scenes):
        return names
    return used


def enhance_all(cast_now, scenes, writer, eyes, ears, *, cache, server_of, notify, log, writer_srv=None, slots=None, settings=None,
                track=None, read=None, audio=True, windows=None):
    """D-496 A (her answers 1-3): EVERY ✨ of the film, asked by the Director — the Characters' looks, the Scenes' pictures and
    audio — grouped by engine: first all the hearing, then all the seeing; one model loaded once, and sent home (unload, as its
    Succy LLM says) before the next one or the writer. An engine that only met its cache is never called, never unloaded.
    Same cache keys as when each node asked (file + question + model): nothing is asked again for the move.
    -> (the Cast with looks, Character rows, {scene n: {block: rows}}, [engines that worked: {model, role}])."""
    see = _engine_for(eyes, writer, "sees")
    hear = _engine_for(ears, writer, "hears") if audio else None
    people = [c for c in cast_now if c.get("kind") == "person"]
    asks = [(i, b) for i, sc in enumerate(scenes) for b in (sc.get("enhance") or {}) if b in SCENE_ASK]
    muted = {i for i, sc in enumerate(scenes) if sc.get("preflight", {}).get("effective", {}).get("edit_sound")}
    track_jobs = [("track", (i, m)) for i, sc in enumerate(scenes) if audio and i not in muted
                  for m in (sc.get("media") or []) if m.get("from_track") and m.get("track_enhance")]
    used = None
    if people and scenes:
        project, _ = build_project({"cast": cast_now}, scenes, settings, slots)
        used = _used_cast(project, scenes)
    wordy = set()
    if used and not (slots or {}).get("time", True):     # D-771: a still that gets no photo of a Subject gets all of its words
        wordy = {pid for seg in project["segments"] for pid in seg.get("words", ())}
        lit = {DP.ref_of(f["value"])[0] for seg in project["segments"] for k, f in seg["fields"].items() if k.startswith("pic") and f["value"]}
        cast_now[:] = [{**c, "full": True} if c["id"] in wordy - lit else c for c in cast_now]
        wordy &= lit
    cast_job = [("cast", None)] if people and (used is None or used) else []
    pics = [("scene", x) for x in asks if x[1] == "pics"]
    auds = [("scene", x) for x in asks if audio and x[0] not in muted and x[1] == "audio"]
    nobody = (cast_job + pics if see is None else []) + (auds + track_jobs if hear is None else [])
    plan = [(None, nobody)] if nobody else []           # nobody to ask: only the rows that say so
    for eng, jobs in ((hear, auds + track_jobs), (see, cast_job + pics)):
        if eng is None or not jobs:
            continue
        same = next((g for g in plan if g[0] is not None and _gkey(g[0]) == _gkey(eng)), None)
        if same is not None:
            same[1].extend(jobs)                        # one model on two sockets: one group, loaded once
        else:
            plan.append((eng, jobs))
    srvs = {}

    def srv(e):
        k = _gkey(e)
        if k not in srvs:
            srvs[k] = writer_srv if (writer_srv is not None and k == _gkey(writer)) else server_of(e)
        return srvs[k]
    char_rows, scene_rows, track_rows, worked, home = [], {}, {}, [], None
    for eng, jobs in plan:
        if eng is not None and home is not None and _gkey(home) != _gkey(eng):
            _home(home, srv(home), log)                 # the one before goes home before this one comes in
            home = None
        called = False
        for kind, x in jobs:
            if kind == "cast":
                if not people:
                    continue
                out, rows = C.enhance_cast({"cast": cast_now}, [eng] if eng else [], [srv(eng)] if eng else [], cache,
                                           notify=lambda nid, pl: notify(C.EVENT, nid, pl), log=log, windows=windows, only=used,
                                           role_map={"writer": None, "eyes": 0 if eng else None, "ears": None})
                cast_now[:] = out["cast"]
                scoped = (enhance_scene_looks(cast_now, scenes, eng, srv(eng) if eng else None, cache,
                                              slots=slots, settings=settings, log=log)
                          if L.SCENE_LOOKS else [])                     # D-621: one card = one outfit, no vision per subset
                if wordy:                               # and with a photo in another scene: both texts, the face shows the short one
                    more, long_rows = C.enhance_cast({"cast": [{**c, "full": True} if c["id"] in wordy else c for c in cast_now]},
                                                     [eng] if eng else [], [srv(eng)] if eng else [], cache, log=log, windows=windows,
                                                     only={c["name"].lower() for c in cast_now if c["id"] in wordy},
                                                     role_map={"writer": None, "eyes": 0 if eng else None, "ears": None})
                    looks = {c["id"]: c.get("look") for c in more["cast"] if c["id"] in wordy}
                    cast_now[:] = [{**c, "look_full": looks[c["id"]]} if c["id"] in looks else c for c in cast_now]
                    scoped = scoped + long_rows
                people = [c for c in cast_now if c.get("kind") == "person"]
                char_rows += rows
                called = called or any(r["src"] == "llm" for r in rows + scoped)
                continue
            if kind == "track":
                i, item = x
                sc = scenes[i]
                folder = sc.get("folder") or os.path.join(L.user_dir("director", "media"), "track")
                os.makedirs(folder, exist_ok=True)
                slice_dur = float(item.get("slice_s") or sc.get("duration") or 5.0)
                slice_wav = _track_slice_wav(track, float(item.get("start") or 0.0), slice_dur, folder, read)
                copy = dict(item, tag=f"@cut_{int(item.get('track_idx') or 0) + 1}")
                if slice_wav:
                    copy["slice_wav"] = slice_wav
                    copy["hash"] = hashlib.sha1(
                        f"{item.get('hash')}:{float(item.get('start') or 0.0):.4f}:{slice_dur:.4f}".encode("utf-8")
                    ).hexdigest()[:16]
                try:
                    rows = S.enhance_media([copy], eng, srv(eng) if eng else None, cache, kinds=("sound",),
                                           read=read, log=log, system=item.get("track_system") or "",
                                           scene_s=slice_dur, folder=folder)
                except L.LLMError as err:
                    raise L.LLMError(f"scene {i + 1}: {err}")
                row = rows[0]
                if row.get("text"):
                    item["seen"] = row["text"]
                track_rows[str(int(item.get("track_idx") or 0))] = {
                    "cut": int(item.get("track_idx") or 0) + 1,
                    "scene_n": i + 1,
                    "src": row["src"],
                    "text": row["text"],
                    "note": row["note"],
                }
                called = called or row["src"] == "llm"
                continue
            i, b = x
            sc = scenes[i]
            try:
                rows = S.enhance_media(sc["media"], eng, srv(eng) if eng else None, cache, kinds=SCENE_ASK[b],
                                       log=log, system=sc.get("system", ""),
                                       scene_s=sc.get("duration"), folder=sc.get("folder"), still=not (slots or {}).get("time", True),
                                       windows={p: s for (j, p), s in (windows or {}).items() if j == i})
            except L.LLMError as err:
                raise L.LLMError(f"scene {i + 1}: {err}")
            scene_rows.setdefault(i + 1, {})[b] = rows
            notify(EVENT_SCENE, sc.get("node_id"), {"block": b, "rows": rows, "keep": S.kept_text(rows),
                                                     "at": time.strftime("%Y-%m-%d %H:%M")})
            called = called or any(r["src"] == "llm" for r in rows)
        if eng is not None:
            role = " + ".join(r for r, e in (("hears", hear), ("sees", see)) if e and _gkey(e) == _gkey(eng))
            worked.append({"model": eng.get("model") or "(first listed)", "kind": eng.get("kind"), "role": role, "called": called})
            if called:
                home = eng
    if track and track.get("node_id") and track_rows:
        notify(EVENT_TRACK, str(track["node_id"]), {"rows": track_rows, "at": time.strftime("%Y-%m-%d %H:%M")})
    if home is not None and _gkey(home) != _gkey(writer):
        _home(home, srv(home), log)                     # the writer comes in alone
    for p in people:
        p.pop("system", None)                           # D-437: the ✨ system never reaches the writer's keys
    for sc in scenes:
        for k in ("enhance", "system", "folder"):
            sc.pop(k, None)
    return cast_now, char_rows, scene_rows, worked


def _home(e, srv, log):
    try:
        _unload(e, srv, log)
    except L.LLMError as err:
        log(f"✨ engine {e.get('model') or '?'}: not unloaded ({err})")


def _track_total_s(track):
    """Full master track duration in seconds (never the slice duration)."""
    if float(track.get("duration_s") or 0) > 0:
        return round(float(track["duration_s"]), 4)
    w, sr = track.get("waveform"), track.get("sample_rate")
    if w is not None and sr:
        try:
            return round(w.shape[-1] / float(sr), 4)
        except Exception:
            pass
    ends = [float(track.get("out_s") or 0.0)]
    for sl in track.get("slices") or ():
        ends.append(float(sl.get("end_s") or (float(sl.get("start_s") or 0.0) + float(sl.get("duration_s") or 0.0))))
    return round(max(ends or [0.0]), 4)


def _track_slice_wav(track, start_s, dur_s, folder, read=None):
    """Cut [start_s .. start_s + dur_s] from a Track's decoded waveform (or WAV file) into `folder` -> path or None."""
    import director_media as M
    w = (track or {}).get("waveform")
    sr = int((track or {}).get("sample_rate") or 0)
    if w is not None and sr > 0 and folder:
        try:
            t = w.detach().float().cpu() if hasattr(w, "detach") else w
            while getattr(t, "ndim", 0) > 2:
                t = t[0]
            if getattr(t, "ndim", 0) == 1:
                t = t.unsqueeze(0) if hasattr(t, "unsqueeze") else t[None, :]
            a = min(int(t.shape[-1]), max(0, int(round(float(start_s or 0.0) * sr))))
            b = min(int(t.shape[-1]), max(a, int(round((float(start_s or 0.0) + float(dur_s or 0.0)) * sr))))
            if b > a:
                seg = t[:, a:b]
                arr = seg.numpy() if hasattr(seg, "numpy") else seg
                return M.keep(L.wav_from_samples(arr, sr), ".wav", folder)["file"]
        except Exception:
            pass
    src = (read or _read)((track or {}).get("file"))
    return M.wav_piece(src, start_s, dur_s, folder) if (src and folder) else None


def _apply_audio_track(scenes, track):
    """Apply SUCCY_TRACK slices (duration, lyric/cue note, Exclusive/Shared/Skip) onto a copy of scenes."""
    if not track or not isinstance(track, dict):
        return scenes
    out = [dict(sc, media=list(sc.get("media") or [])) for sc in scenes]
    src_file = str(track.get("file") or "")
    src_hash = str(track.get("source_hash") or "track")
    total_s = _track_total_s(track)
    track_sys = str(track.get("system") or "").strip()
    for sl in track.get("slices") or ():
        idx = int(sl.get("scene_n") or 0) - 1
        if not (0 <= idx < len(out)):
            continue
        mode = str(sl.get("mode") or "Exclusive")
        sc = out[idx]
        if mode == "Skip":
            sc["track_skip"] = True
            continue
        slice_dur = round(float(sl.get("duration_s") or sc.get("duration") or 5.0), 4)
        sc["duration"] = slice_dur
        note = str(sl.get("note") or "").strip()
        if note and note not in str(sc.get("story") or ""):
            story = str(sc.get("story") or "").strip()
            sc["story"] = f"{story}\n{L.TRACK_CUE}{note}]".strip()
        is_excl = mode == "Exclusive"
        enh_on = bool(sl.get("enhance_on"))
        kept_seen = str(sl.get("seen") or "").strip()
        entry = {
            "port": "track",
            "k": int(sl.get("index") or 0) + 1,
            "kind": "sound",
            "role": "soundtrack",
            "file": src_file,
            "hash": src_hash,
            "start": float(sl.get("start_s") or 0.0),
            "dur_s": total_s,
            "slice_s": slice_dur,
            "bg": True,
            "note": note,
            "focus": str(sl.get("focus") or "").strip(),
            "track_enhance": enh_on,
            "track_idx": int(sl.get("index") or 0),
            "track_system": track_sys,
            "from_track": True,
            "sing": is_excl,
            "mix": not is_excl,
            **({"seen": kept_seen} if (not enh_on and kept_seen) else {}),
        }
        sc["media"] = [entry, *sc["media"]] if is_excl else [*sc["media"], entry]
    # D-683: a soundtrack FLOWS into the next scene when that one has none (h3_plan "flow"). A skipped Scene (the film in the
    # middle of the videoclip) and the first Scene after the last cut must not inherit the song: the track stops there.
    covered = {int(sl.get("scene_n") or 0) for sl in track.get("slices") or () if sl.get("mode") != "Skip"}
    skip = {int(x) for x in track.get("skip_scenes") or () if str(x).strip().lstrip("-").isdigit()}
    for i, sc in enumerate(out):
        n = i + 1
        if n not in covered and (n in skip or (n - 1) in covered):
            sc["track_skip"] = True
    return out


def _snap_track(cast_wire, scenes, track, prof_mod, prof_set):
    """D-693: the Track's cuts moved onto the model's frame grid -> (a COPY of the track, [(scene_n, warning)]). A throwaway
    plan tells what each scene can really keep (prof_mod.snap_keep); the cuts are then chained in whole frames from her In, each
    to the valid count nearest to where she cut it, so the film and the master track never drift apart. Slices get start_f /
    end_f; the track gets grid_origin_s / grid_fps for the Collect. A model that does not declare its grid (no snap_keep) keeps
    the cuts, and its master track is not laid. — Succubus"""
    if not hasattr(prof_mod, "snap_keep"):
        return {**track, "original_audio": False}, [(1, "The model did not declare its frame grid: the master track is not laid, "
                                                        "the model's own audio is kept.")]
    pre, _ = build_project({"cast": C.cast_of(cast_wire)}, _apply_audio_track(scenes, track), prof_set, slots=_slots(prof_mod))
    planned = {s["n"]: s for s in prof_mod.scenes(pre, {"exists": lambda _f: True})}
    fps = next(prof_mod.timing(s)["fps"] for s in planned.values())
    origin_s = float(track["slices"][0]["start_s"])
    master_f = math.floor((_track_total_s(track) - origin_s) * fps + 1e-9)
    cur_f, slices, notes = 0, [], []
    for sl in track["slices"]:
        old_end = float(sl["end_s"])
        target_end_f = int(round((old_end - origin_s) * fps))
        sc = planned.get(int(sl.get("scene_n") or 0))
        if sc is None or sl.get("mode") == "Skip":          # not a scene of the film: its time only passes on the master
            slices.append(dict(sl))
            cur_f = max(cur_f, target_end_f)
            continue
        keep_f = prof_mod.snap_keep(sc, max(1, target_end_f - cur_f), max_keep_f=master_f - cur_f)
        start_f, cur_f = cur_f, cur_f + keep_f
        new_end = origin_s + cur_f / fps
        slices.append({**sl, "start_f": start_f, "end_f": cur_f, "start_s": round(origin_s + start_f / fps, 6),
                       "end_s": round(new_end, 6), "duration_s": round(keep_f / fps, 6)})
        moved_f = (new_end - old_end) * fps
        if abs(moved_f) >= 0.5 - 1e-9:
            notes.append((int(sl["scene_n"]), f"Cut {int(sl.get('index') or 0) + 1} (scene {sl['scene_n']}): {old_end:.3f} s -> "
                                              f"{new_end:.3f} s ({(new_end - old_end) * 1000:+.0f} ms / {int(round(moved_f)):+d} f, "
                                              + ("the length of its Edit source)" if prof_mod.timing(sc).get("edit") else
                                                 "frame grid of the model)")))
    return {**track, "slices": slices, "grid_origin_s": origin_s, "grid_fps": fps}, notes


def direct(cast_wire, chain, engine, *, profile=None, settings=None, story="", system=L.SYSTEM_AUTO, system_text="",
           calls=L.CALLS[0], write_mode=L.WRITE[0], scene_n=0, retries=1, cache=None, keys=None, server=None,
           notify=None, node_id="", log=None, read=None, stop=None, unload_srv=None, kept=None, eyes=None, ears=None,
           track=None, writer_switches=None, relay_finish=False, scene_movie=False, tunes=None, succy_protocol=None):
    """The whole Run (SPEC 5.1, D-423) -> {wire, prompts [text per scene], report}. engine = ONE SUCCY_LLM dict (the writer:
    text only, it never gets a file — the Characters already described theirs with their own engines). server = the writer
    ready to call (tests pass a fake; else director_llm.server_of). Before writing, the Characters' engines that are not the
    writer are unloaded (one model in VRAM at a time). notify(event, node_id, payload) speaks to the faces. Raises
    DirectorError for L0 (nothing to direct, LLM scenes and no engine)."""
    notify = notify or (lambda *_: None)
    log = log or (lambda *_: None)
    read = read or _read
    cache = cache or L.Cache(None)
    unload_srv = unload_srv or (lambda e: L.server_of(e, keys))
    scenes = list(chain or [])
    shortcut = False
    if not scenes:
        if not str(story or "").strip():
            raise DirectorError("Nothing to direct: wire the last Scene to 'scenes', or write the story here.")
        scenes, shortcut = [_story_scene(story)], True
    prof_mod, prof_set, pnotes = profile_of({"module": profile} if isinstance(profile, str) else profile, default=_h3())
    prof_set = {**prof_set, **(settings or {})}
    caps = getattr(prof_mod, "CAPS", {})
    cast_now = C.cast_of(cast_wire)
    if not caps.get("audio", True):
        track = ears = None
    if not caps.get("time", True):
        cast_now, scenes = prof_mod.project_inputs(cast_now, scenes)
        for n, sc in enumerate(scenes, 1):
            edits = [m for m in sc["media"] if m.get("image_role") == "edit" and m.get("send") is not False]
            if len(edits) > 1:
                raise DirectorError(f"Stopped before any LLM: scene {n}: R38 {len(edits)} pictures are Edit source. "
                                    "Keep one picture and set the others to Reference.")
            if edits:
                sc["mode"] = "Reference"
        relay_finish = scene_movie = succy_protocol = False
        tunes = writer_switches = None
    grid_notes = []
    if track:
        if isinstance(track, dict) and track.get("slices"):
            track, grid_notes = _snap_track(cast_wire, scenes, track, prof_mod, prof_set)
        elif isinstance(track, dict):
            grid_notes = [(1, "The master track has no cuts assigned: it is not used (✂ Cut here on the Audio Track).")]
        scenes = _apply_audio_track(scenes, track)
    # D-429: the Director's 🔒 Keep & edit — her edited prompts ({n: text}) replace the writer for those scenes (they become Text)
    for n, text in (kept or {}).items():
        if 1 <= n <= len(scenes) and str(text or "").strip():
            scenes[n - 1] = {**scenes[n - 1], "source": "Text", "story": str(text).strip(), "kept": "director"}
    if caps.get("time", True):
        slots = _slots(prof_mod)
        if any(DP.video_subject(c) for c in cast_now):
            resolved = []
            build_project({"cast": cast_now}, DP.copy_project(scenes), prof_set, slots, preflight_only=resolved)
            scenes = resolved
        else:
            scenes, _ = S.normalize_chain(scenes, {"model": prof_set.get("model"), "contract": {"slots": slots} if slots else None})
        _edit_stop(scenes)
    if not engine and any(s["source"] == "LLM" for s in scenes):
        raise DirectorError("Connect a Succy LLM on engine: the LLM scenes need it (or set them to Text).")
    srv = (L.server_of(engine, keys) if server is None else server) if engine else None
    st = {"t0": None, "said": 0.0, "what": None, "doing": ""}

    def working(text):
        if engine:
            st["doing"] = text
            notify(EVENT_WORKING, engine.get("node_id"), {"text": text, "role": "writer"})

    def tick(n, nt):
        """D-416: the streamed answer's tokens on the engine's face; D-418: every ~10 s the same line in the console too."""
        now = time.time()
        if st["what"] != st["doing"] or st["t0"] is None or n + nt < st.get("last", 0):
            st.update(t0=now, what=st["doing"], said=now, told_first=False)
        st["last"] = n + nt
        rate = (n + nt) / max(1e-3, now - st["t0"])
        line = (st["doing"] or "working for Director") + f" · {n} tokens" + (f" (+{nt} thinking)" if nt else "") + \
            f" · {rate:.1f} tok/s · {now - st['t0']:.0f} s"
        notify(EVENT_WORKING, engine.get("node_id"), {"text": line, "role": "writer"})
        first = getattr(srv, "t_first", None)
        if first and not st.get("told_first"):
            st["told_first"] = True
            log(f"{engine.get('model') or 'engine'}: first words after {first - srv.t_call:.0f} s (the server reading the prompt)")
        if now - st["said"] >= 10:
            st["said"] = now
            log(f"{engine.get('model') or 'engine'}: {line}")

    if srv is not None and hasattr(srv, "progress"):
        srv.progress = tick
        srv.stop = stop

    # (2) D-496 A: every ✨ of the film here, by engine (ears, eyes), each sent home before the next and before the writer
    tunes_dict = _tunes_of(tunes)
    plan_flags = {"relay_finish": True} if (relay_finish or tunes_dict.get("relay_finish")) else {}   # they change a scene's render
    windows = clip_windows(cast_now, scenes, prof_mod, prof_set, slots=_slots(prof_mod), read=read, log=log,
                           flags=plan_flags)                                      # D-746: what H3 reads of each clip
    cast_now, char_rows, scene_rows, worked = enhance_all(cast_now, scenes, engine, eyes, ears, cache=cache,
                                                           server_of=unload_srv, notify=notify, log=log, writer_srv=srv,
                                                        slots=_slots(prof_mod), settings=prof_set, track=track, read=read,
                                                        audio=caps.get("audio", True), windows=windows)
    project, scene_notes = build_project({"cast": cast_now}, scenes, prof_set,
                                         slots=_slots(prof_mod))
    if isinstance(track, dict) and "grid_origin_s" in track:       # the plan must keep exactly the frames the cut was snapped to
        keeps = {s["n"]: prof_mod.timing(s)["keep"] for s in prof_mod.scenes(project, {"exists": lambda _f: True})}
        bad = [(sl["scene_n"], keeps.get(sl["scene_n"]), sl["end_f"] - sl["start_f"]) for sl in track["slices"]
               if "start_f" in sl and keeps.get(sl["scene_n"]) != sl["end_f"] - sl["start_f"]]
        if bad:
            track = {**track, "original_audio": False}
            grid_notes.append((bad[0][0], f"Scene {bad[0][0]}: the plan keeps {bad[0][1]} f, the cut asks {bad[0][2]} f: the master "
                                          "track is not laid, the model's own audio is kept."))
    for n, text in grid_notes:
        scene_notes.setdefault(n, []).append(L.note("track", "warn", text))
        log(text)
    if tunes_dict:
        project["tunes"] = tunes_dict
    if scene_movie:
        project["scene_movie"] = True
    project.update(plan_flags)
    if succy_protocol:
        project["succy_protocol"] = True
    if writer_switches and system == L.structured.SYSTEM:
        project["writer_switches"] = writer_switches
    if track and isinstance(track, dict):
        project["audio_track"] = {
            k: track[k]
            for k in ("file", "waveform", "sample_rate", "duration_s", "in_s", "out_s", "mode", "role", "under_vol", "skip_scenes",
                      "start_scene", "original_audio", "source_hash", "slices", "grid_origin_s", "grid_fps")
            if k in track
        }
    # Ordinary Scene notes stay advisory. Structural preflight failures must remain blocks. She looks, she decides.
    scene_notes = {n: [{**x, "level": "warn"} if x["level"] == "block" and x.get("rule") not in PREFLIGHT_STOPS else x for x in ns] for n, ns in scene_notes.items()}

    # (3)-(5) the scenes: the writer writes (words only, D-422 / D-423), the code checks, retry, unload (director_llm.write)
    total = len(scenes)
    res = {"project": project, "rows": [], "lines": [], "calls": 0, "unloaded": None, "skipped": []}
    if engine and (any(s["source"] == "LLM" for s in scenes) or write_mode != L.WRITE[0]):
        def wlog(msg):
            log(msg)
            m = STEP.match(msg)
            if m:
                n, what = int(m.group(1)), m.group(2)
                working(f"working for Director: scene {n}/{total}" + (" (cached)" if what == "cached" else ""))
                notify(EVENT_ROW, node_id, {"n": n, "status": "writing" if what == "writing" else what})
            elif msg.startswith("whole film"):
                working(f"working for Director: the whole film ({total} scenes)")

        res = L.write(prof_mod, project, srv, engine.get("model") or "", system=system, system_text=system_text, calls=calls,
                      write_mode=write_mode, scene_n=scene_n, hears=False, retries=retries, read=read, cache=cache,
                      send_files=False, unload=engine.get("unload") or "never", log=wlog)
    if engine:
        notify(EVENT_WORKING, engine.get("node_id"), {"text": "", "done": True})

    # (6) the prompts, as the Run will read them
    proj = res["project"]
    plan = prof_mod.scenes(proj, {"exists": lambda f: True})
    by_uid = {s["uid"]: s for s in proj["segments"]}
    prompts, rows = [], []
    wrote = {r["n"]: r for r in res["rows"]}
    for s in plan:
        seg = by_uid[s["uid"]]
        src = scenes[s["n"] - 1]["source"]
        llm = seg.get("llm") or {}
        text = llm.get("text", "") if src == "LLM" or s["n"] in wrote else (s.get("prompt") or "")
        prompts.append(text)
        r = wrote.get(s["n"])
        status = r["status"] if r else ("text" if src == "Text" else ("skipped" if s["n"] in res.get("skipped", []) else "waiting"))
        if scenes[s["n"] - 1].get("kept") and not r:
            status = "kept"
        rows.append({"n": s["n"], "source": src, "status": status, "node": str(scenes[s["n"] - 1].get("node_id") or ""),
                     "by": scenes[s["n"] - 1].get("kept") or "",
                     "notes": [x for x in s.get("notes") or [] if x.get("rule") in
                               (("R37", "R29") if caps.get("time", True) else ("slots", "R17", "R19"))]
                              + (r or {}).get("notes", []) + scene_notes.get(s["n"], []),
                     "mode": s["mode"], "chars": len(text)})
    for s in plan:                                      # D-533: the order every reference goes to the sampler, one line per scene
        try:
            cast_by_id = {c.get("id"): c for c in proj.get("cast") or []}
            order = []
            for it in s.get("refs") or []:
                c = cast_by_id.get(it.get("ref")) or {}
                who = c.get("name") or str(it.get("ref") or ("carry" if it.get("carry") else ""))
                order.append(f"{it.get('tag')}={it.get('kind')}:{who}")
            trace("SUCCY_REF_ORDER " + json.dumps({"n": s["n"], "mode": s["mode"], "refs": order}))
        except Exception as e:                          # a diagnostic never stops the Run
            trace(f"SUCCY_REF_ORDER {{\"n\": {s['n']}, \"err\": {json.dumps(str(e)[:200])}}}")
    dump = getattr(prof_mod, "audio_dump", None)        # D-520: what reaches the video model's audio sockets, measured
    if dump:
        for s, text in zip(plan, prompts):
            try:
                trace("SUCCY_AUDIO_SLOTS " + json.dumps(dump(proj, s, text), ensure_ascii=False))
            except Exception as e:                      # a diagnostic never stops the Run
                trace(f"SUCCY_AUDIO_SLOTS {{\"n\": {s['n']}, \"err\": {json.dumps(str(e)[:200])}}}")
    wire = {"version": VERSION, "project": proj, "profile": {"module": prof_mod.__name__, "settings": prof_set,
                                                            "name": getattr(prof_mod, "NAME", "")},
            "scenes": scenes, "prompts": prompts}
    report = {"engines": ([{"model": engine.get("model") or "(first listed)", "kind": engine.get("kind"), "role": "writer",
                            "can": (engine.get("caps") or {}).get("kind", "?")}] if engine else []) + worked,
              "scene_enhance": {str(n): v for n, v in scene_rows.items()},
              "profile": getattr(prof_mod, "NAME", ""), "shortcut": shortcut, "calls": res["calls"],
              "unloaded": res["unloaded"], "characters": [r for r in char_rows if r["src"] != "off"], "scenes": rows,
              "lines": res["lines"], "notes": pnotes}
    return {"wire": wire, "prompts": prompts, "report": report}


def _unload(e, srv, log):
    if (e or {}).get("kind") == "Local" and (e.get("unload") or "never") != "never":
        ok = bool(srv.unload(e.get("model") or ""))
        log(f"✨ engine {e.get('model') or '?'}: " + ("unloaded" if ok else "L9: still in VRAM"))


def _h3():
    try:
        import h3_profile
        return h3_profile
    except ImportError:                                                    # pragma: no cover
        return None


def _slots(mod):
    try:
        return {**mod.limits()["slots"], "time": getattr(mod, "CAPS", {}).get("time", True)}
    except Exception:
        return None


def kept_of(text):
    """D-429: the Director's kept prompts (=== SCENE N === blocks, as prompts_text writes them) -> {n: text}. No block = scene 1."""
    t = str(text or "").strip()
    if not t:
        return {}
    marks = list(L.BLOCK.finditer(t))
    if not marks:
        return {1: t}
    return {int(m.group(1)): t[m.end():(marks[i + 1].start() if i + 1 < len(marks) else len(t))].strip()
            for i, m in enumerate(marks)}


def prompts_text(prompts):
    """All the final prompts in one STRING (to see / save them): === SCENE N === blocks, like the whole-film answer."""
    return "\n\n".join(f"=== SCENE {i} ===\n{t}" for i, t in enumerate(prompts, 1))


QUIET = ("L7", "cache-context", "voice")   # D-518: a length hint; the next scene changed; a silent voice taken out (right)


def summary_rows(report):
    """The face's rows: one per Character block that was asked, one per scene."""
    out = []
    for r in report.get("characters") or []:
        tail = {"llm": f"✓ {r['model']}", "cache": "✓ cached", "none": "⚠ " + r["note"],
                "error": "⚠ " + r["note"], "empty": r["note"] or "nothing to describe"}.get(r["src"], r["src"])
        out.append(f"{r['who']} · {r['block']} {tail}")
    for r in report.get("scenes") or []:
        mark = {"cached": "✓ cached", "written": "✓ written", "red": "⚠ red", "text": "Text (hers)", "kept": "🔒 kept (hers)",
                "skipped": "skipped", "waiting": "not written"}.get(r["status"], r["status"])
        n_notes = len(r["notes"])
        out.append(f"{r['n']} {mark} · {r['mode']}" + (f" · {n_notes} note(s)" if n_notes else ""))
        # D-467 (her: "the node does not say WHY it is blocked"): the red ones that stop the Run, under their scene
        for x in [x for x in r["notes"] if x.get("level") == "block"][:4]:
            out.append(f"   ⛔ {x.get('rule', '')}: {str(x.get('text', ''))[:300]}")
        # D-518 (her rule): what is wrong but does not stop the Run = a WARNING under its scene, whole, never hidden
        for x in [x for x in r["notes"] if x.get("level") == "warn" and x.get("rule") not in QUIET][:6]:
            out.append(f"   ⚠ {x.get('rule', '')}: {str(x.get('text', ''))[:400]}")
    return out


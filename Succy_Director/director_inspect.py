# ====================================================================== #
#  director_inspect — the Scene Inspector's brain (SPEC_SCENE_INSPECTOR  #
#  sez. 10-11, D-587). The LAST WORD on the Director's scenes, between   #
#  the Director and the Bridge: per scene, media switched off, a prompt  #
#  written by hand (Manual) or corrected by the Director's own writer    #
#  (LLM: her request + the last version -> director_llm.write, the same  #
#  brief, checks, retries and cache). The Director's wire is never       #
#  touched: a deep copy goes out, so unplugging the Inspector (or        #
#  Restore original) gives the Director's text back as it was.          #
#  She reads every scene twice; the second time she says what's wrong.  #
# ====================================================================== #
import copy
import json
import os
import re

import director_llm as L
import director_project as DP

MODES = ("LLM", "Manual")
FIXED = ("voice", "first_frame", "last_frame", "soundtrack")      # one value each; slots (pic / vid / snd N) apart
SLOT_PRE = ("pic", "vid", "snd")
CORRECTION = L.CORRECTION_HEAD + "\n{ask}\n\n" + L.CORRECTION_LAST + "\n{last}"


def edits_for(raw, family):
    """Legacy 'scenes' belongs to video. Corrections never cross render families."""
    try:
        packed = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return {}
    if not isinstance(packed, dict) or not family or family == "MiniMax H3":
        return packed
    families = packed.get("by_family")
    return {"scenes": families.get(family)} if isinstance(families, dict) else {}


def _edit_rows(raw):
    try:
        got = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return ()
    rows = got.get("scenes") if isinstance(got, dict) else None
    return rows.items() if isinstance(rows, dict) else ()


def edits_of(raw):
    """The packed `edits` widget -> {n (1-based): {mode, ask, ask_seed, text, off[, node]}} for the scenes she touched. Never
    raises. node = the id of the Scene the entry was written for."""
    out = {}
    for k, e in _edit_rows(raw):
        try:
            n = int(k)
        except (TypeError, ValueError):
            continue
        if n < 1 or not isinstance(e, dict):
            continue
        seed = e.get("ask_seed", 0)
        off = e.get("off") if isinstance(e.get("off"), list) else []
        out[n] = {"mode": e.get("mode") if e.get("mode") in MODES else MODES[0], "ask": str(e.get("ask") or "").strip(),
                  "ask_seed": int(seed) if isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0 else 0,
                  "text": str(e.get("text") or ""), "off": [str(x) for x in off if x],
                  **({"node": str(e["node"])} if e.get("node") else {})}
    return out


OTHER_SCENE = ("Your edit of this number was written for another Scene (node {node}): not applied. Write it again here, "
               "or Restore original.")


def other_scene(e, sc):
    """Written for another Scene than the one now at this number (the wire changed under it): not this scene's."""
    return bool(e and e.get("node")) and e["node"] != str(sc.get("node_id") or "")


# D-595 (rerun wiring, round 1): between a Scene Collect and the Bridge of the next pass the wire is the Collect's plan. Here
# the Inspector gives a scene its OWN seed for that pass and, by hand, new words; the latents and cuts stay as the pass made them.
PLAN_TAG = "succy_scene_plan"               # Succy_Scene_Run.PLAN_TAG (the Inspector never imports the Run's module)


def is_plan(wire):
    return isinstance(wire, dict) and wire.get("_succy") == PLAN_TAG


def pass_edits_of(raw):
    """The packed `edits` on a later pass -> {n: {seed: int | None, text, ask}}: a seed >= 0 of its own, a Manual prompt."""
    out = {}
    for k, e in _edit_rows(raw):
        try:
            n = int(k)
        except (TypeError, ValueError):
            continue
        if n < 1 or not isinstance(e, dict):
            continue
        seed, ask_seed = e.get("seed"), e.get("ask_seed", 0)
        out[n] = {"seed": seed if isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0 else None,
                  "text": str(e.get("text") or "") if e.get("mode") == "Manual" else "",
                  "ask": str(e.get("ask") or "").strip() if e.get("mode", "LLM") == "LLM" else "",
                  "ask_seed": ask_seed if isinstance(ask_seed, int) and not isinstance(ask_seed, bool) and ask_seed >= 0 else 0}
    return out


def inspect_pass(plan, edits, *, server_of=None, cache=None, system_text=None, log=None, stop=None):
    """A Collect's plan + her edits -> (the plan the next Bridge reads, report). Nothing touched = the SAME plan object.
    Its `edits` = {"n": {seed, prompt}}: the Bridge reads them (a seed / words changed = that scene alone redone).
    Her 20/11: an LLM request works here too: the Director's writer (riding on the plan since pass 1) writes the scene again
    with her correction over the prompt the pass before used; same cache as the Director (same request + seed = no call)."""
    scenes = list(plan.get("scenes") or [])
    p = int(plan.get("pass") or 1) + 1
    mine, rows, calls = {}, [], 0
    for i, sc in enumerate(scenes):
        n = i + 1
        e = edits.get(n) or {}
        warn, by = [], "director"
        text = (e.get("text") or "").strip()
        if text:
            by = "manual"
        elif e.get("ask"):
            got = _rewrite_pass(plan, n, sc, e, server_of=server_of, cache=cache, system_text=system_text, log=log, stop=stop)
            calls += got["calls"]
            warn += got["warnings"]
            if got["llm"]:
                text, by = got["llm"]["text"], "llm-red" if got["llm"].get("red") else "llm"
        if e.get("seed") is not None or text:
            mine[str(n)] = {"seed": e.get("seed"), "prompt": text}
        rows.append({"n": n, "node": "", "source": f"pass {p}", "director": str(sc.get("prompt") or ""),
                     "prompt": text or str(sc.get("prompt") or ""), "by": by, "warnings": warn,
                     "media": [], "off": [], "seed": e.get("seed"), "pass": p})
    rep = {"scenes": rows, "calls": calls, "edited": sorted(int(n) for n in mine), "pass": p}
    if not mine:
        return plan, rep
    return {**plan, "edits": {**(plan.get("edits") or {}), **mine}}, rep


def _rewrite_pass(plan, n, sc, e, *, server_of, cache, system_text, log, stop):
    """Scene n of a later pass written again by the Director's writer (its correction over the prompt the pass before used)."""
    writer, project = plan.get("writer"), plan.get("project")
    if not _writer_ok(writer) or not isinstance(project, dict) or not project.get("segments") or server_of is None:
        return {"llm": None, "calls": 0, "warnings": ["No writer on this wire (run the Director with an engine, then the pass "
                                                      "before, after this update): write the prompt by hand (Manual)."]}
    wire = {"project": project, "profile": plan.get("profile"),
            "prompts": [str(x.get("prompt") or "") for x in (plan.get("scenes") or [])]}
    prof = _profile(wire)
    plan0 = prof.scenes(project, {"exists": lambda f: True})
    if not 1 <= n <= len(plan0):
        return {"llm": None, "calls": 0, "warnings": ["This scene is not in the Director's plan any more: write it by hand (Manual)."]}
    ent = {"mode": "LLM", "ask": e["ask"], "ask_seed": int(e.get("ask_seed") or 0)}
    return _rewrite(wire, plan0[n - 1], ent, writer, server_of=server_of, cache=cache, system_text=system_text,
                    log=log or (lambda *_: None), stop=stop)


def touched(e):
    """Does this scene's entry change anything? (an LLM request, a hand-written text, a medium off)"""
    if not e:
        return False
    if e["off"]:
        return True
    return bool(e["ask"]) if e["mode"] == "LLM" else bool(e["text"].strip())


def _ref_str(v):
    r = DP.ref_of(v)
    return "" if r is None else (r[0] + (f".{r[1]}" if r[1] is not None else ""))


def _photo(project, v):
    """A Character's photo `pid.k` -> (person, its image item), else (None, None)."""
    r = DP.ref_of(v)
    cast = project.get("cast") or []
    person = next((c for c in cast if r and r[1] is not None and c.get("id") == r[0] and c.get("kind") == "person"), None)
    pics = (person or {}).get("images") or []
    if not person or not 1 <= r[1] <= len(pics):
        return None, None
    return person, next((c for c in cast if c.get("id") == pics[r[1] - 1]), None)


def _key_ref(project, v):
    """Audit 04: the ref an 'off' key holds. A Character's photo is `pid.k` = the k-th photo the sampler gets, which moves when
    a photo before it turns LLM only: its key is the photo's own id (drawer row, batch) and its file instead."""
    _person, img = _photo(project, v)
    if img is None:
        return _ref_str(v)
    return f"{img['id']}:{str(img.get('hash') or '')[:12]}"


def _by_place(project, v):
    """The key an older Inspector saved for a Character's photo (`pid.k`), when it still names that same photo: every photo of
    hers is still sent and k is still her drawer's own number. Else None (it could hit another file)."""
    person, img = _photo(project, v)
    if img is None or person.get("images_off"):
        return None
    for k, iid in enumerate(person["images"], 1):
        m = re.search(r"_(\d+)$", str((next((c for c in project["cast"] if c.get("id") == iid), None) or {}).get("tag") or ""))
        if not m or int(m.group(1)) != k or "_" in iid.rsplit("image", 1)[-1]:
            return None
    return _ref_str(v)


def _is_off(project, pre, v, off):
    old = _by_place(project, v)
    return f"{pre}={_key_ref(project, v)}" in off or (old is not None and f"{pre}={old}" in off)


def stale_off(project, values, off):
    """The keys of `off` an older Inspector saved by place that now name no photo for sure: never applied, said."""
    live = {k for m in media_of(project, values) for k in (m["key"], m.get("old")) if k}
    return [k for k in off if k not in live and re.match(r"^(?:pic|first_frame|last_frame)=[^=]+\.\d+$", k)]


def _label(project, v):
    """'Anna 🖼2' / 'scene1_ref_image_1' / '?' for a slot value."""
    r = DP.ref_of(v)
    if r is None:
        return "?"
    item = next((c for c in project.get("cast") or [] if c.get("id") == r[0]), None) or {}
    name = item.get("name") or r[0]
    return f"{name} 🖼{r[1]}" if r[1] is not None else str(item.get("video_alias") or item.get("tag") or name).lstrip("@")


def _icon(field, project, v):
    r = DP.ref_of(v)
    item = next((c for c in project.get("cast") or [] if r and c.get("id") == r[0]), None) or {}
    if field in ("voice", "soundtrack") or field.startswith("snd") or item.get("kind") == "sound":
        return "🔊"
    if field.startswith("vid") or item.get("kind") == "clip":
        return "🎞"
    return "🖼"


THUMB_NAME = re.compile(r"^[0-9a-f]{16}\.(png|jpg|jpeg|webp)$")


def _item(project, v):
    r = DP.ref_of(v)
    return (next((c for c in project.get("cast") or [] if r and c.get("id") == r[0]), None) or {}), r


def _owner(project, item):
    """Her 19/11 (the Inspector like the Scene's CAST): whose file it is — a Character's name, or "" = this scene's own."""
    iid = str(item.get("id") or "")
    head = iid.split(".", 1)[0].lower() if "." in iid else ""
    for c in project.get("cast") or []:
        if c.get("kind") != "person":
            continue
        if head and str(c.get("name") or "").lower() == head:
            return c["name"]
        mine = [*(c.get("images") or []), *(c.get("voices") or []), *(c.get("images_off") or []), *(c.get("voices_off") or []),
                c.get("voice"), c.get("clip")]
        if iid and iid in mine:                     # D-591: the project's ids are flat (anna_voice1): the person's own lists say whose
            return c["name"]
    return ""


def _look(project, v, field):
    """The extras a tile needs: owner, kind (image / voice / clip), tag, and `thumb` = the file's name in the Director's media
    folder when it is a picture there (the route /succy/director/thumb serves a small copy of it, nothing else)."""
    item, r = _item(project, v)
    who, num = "", None
    if item.get("kind") == "person":
        k_pos = r[1] if r and isinstance(r[1], int) else None
        # D-591 (her pink 🖼 instead of the photos): a Character's photo is `pid.k` = the k-th of its pictures, not the person
        who = str(item.get("name") or "")
        pics = item.get("images") or []
        k = r[1] if r and isinstance(r[1], int) else 0
        pid = pics[k - 1] if 1 <= k <= len(pics) else None
        item = next((c for c in project.get("cast") or [] if pid and c.get("id") == pid), None) or {}
        num = None if re.search(r"\d+$", str(item.get("tag") or "")) else k_pos   # her drawer's own number first (Anna_img_2)
    f = str(item.get("file") or "")
    kind = "voice" if _icon(field, project, v) == "🔊" else ("clip" if _icon(field, project, v) == "🎞" else "image")
    base = os.path.basename(f)
    if num is None:                                 # the tile's number, as on the Scene's CAST: the file's own (…_image2 -> 2)
        m = re.search(r"(\d+)$", str(item.get("tag") or item.get("id") or ""))
        num = int(m.group(1)) if m else None
    return {"owner": who or _owner(project, item), "kind": kind, "tag": str(item.get("video_alias") or item.get("tag") or "").lstrip("@"), "n": num,
            "thumb": base if kind == "image" and THUMB_NAME.match(base) else ""}


def media_of(project, values, states=None, plan=None):
    """One scene's media as the Inspector's squares: [{key, field, label, icon}] in H3's order. key = field=ref (an id that
    survives a new Director Run: another file in that slot is another key, so an old 'off' never hits it)."""
    out = []

    def old(pre, v):                                # audit 04: the older key by place, while it still names this photo
        was = _by_place(project, v)
        return {"old": f"{pre}={was}"} if was is not None else {}
    for f in ("first_frame", "last_frame"):
        if values.get(f):
            out.append({"key": f"{f}={_key_ref(project, values[f])}", **old(f, values[f]), "field": f,
                        "label": f"{_label(project, values[f])} ({f.replace('_', ' ')})", "icon": "🖼", **_look(project, values[f], f)})
    for pre in SLOT_PRE:
        i = 1
        while f"{pre}{i}" in values:
            v = values[f"{pre}{i}"]
            if v:
                out.append({"key": f"{pre}={_key_ref(project, v)}", **old(pre, v), "field": f"{pre}{i}", "label": _label(project, v),
                            "icon": _icon(pre, project, v), **_look(project, v, pre)})
            i += 1
    if values.get("voice"):
        out.append({"key": f"voice={_ref_str(values['voice'])}", "field": "voice", "label": _label(project, values["voice"]) + " (voice)",
                    "icon": "🔊", **_look(project, values["voice"], "voice")})
    st = values.get("soundtrack")
    if isinstance(st, dict) and st.get("ref"):
        out.append({"key": f"soundtrack={st['ref']}", "field": "soundtrack", "label": _label(project, st["ref"]) + " (audio)", "icon": "🔊",
                    **_look(project, st["ref"], "soundtrack")})
    for row in out:
        field = row["field"]
        if field.startswith("pic") and _item(project, values[field])[0].get("image_role") == "edit":
            row["image_role"] = "edit"
        if field.startswith("vid"):
            v = values[field]
            slot = v if isinstance(v, dict) else {}
            item, _ = _item(project, v)
            ref = _ref_str(v)
            # A disabled slot can slide after exclusions. Match sound and role by media identity.
            active = next((r for r in (plan or {}).get("refs", []) if r.get("ref") == ref and r["kind"] == "video"), {})
            row.update(clip_role=DP.clip_role(v), sound=bool(active.get("sound_tag")))
            if row["clip_role"] == "reference" and slot.get("intent"):
                row["intent"] = slot["intent"]
            current = next((k for k, val in (plan or {}).get("values", {}).items()
                            if k.startswith("vid") and val and _ref_str(val) == ref), field)
            reason = ((states or {}).get(current + ":sound") or {}).get("why")
            if item.get("has_sound") is False or str(item.get("file", "")).lower().endswith(".gif"):
                reason = "No audio stream in this clip"
            elif not row["sound"] and slot.get("sound", True) and (plan or {}).get("effective", {}).get("sync"):
                reason = reason or "Sync owns the audio"
            if reason:
                row["sound_why"] = reason
        key = "refs" if field.startswith(SLOT_PRE) else field
        state = (states or {}).get("snd" if field.startswith("snd") else field) or (states or {}).get(key)
        if state and (not state["on"] or not state["show"]):
            row["disabled"] = True
            row["why"] = state["why"] or "Only active in First / Last mode."
    return out


def switch_off(project, n, off, resolved):
    """Scene n's media in `off` leave its segment (slots close up, as the core does). The scene after keeps exactly what it had:
    a field it inherited from scene n is pinned first (same values = same take, D-482). resolved = director_project.resolve()."""
    off = set(off)
    segs = project["segments"]
    seg, vals = segs[n - 1], resolved[n - 1]["values"]
    changed = set()
    for f in FIXED:
        v = vals.get(f)
        if v and (f"soundtrack={v.get('ref')}" in off if f == "soundtrack" and isinstance(v, dict) else _is_off(project, f, v, off)):
            changed.add(f)
    for pre in SLOT_PRE:
        names = sorted((k for k in vals if k.startswith(pre) and k[len(pre):].isdigit()),
                       key=lambda k: int(k[len(pre):]))
        kept = [vals[x] for x in names if vals[x] and not _is_off(project, pre, vals[x], off)]
        now = kept + [None] * (len(names) - len(kept))
        if now != [vals[x] for x in names]:
            changed.update(names)
            for x, v in zip(names, now):
                DP.set_own(seg, x, v)
    pin_next(segs, n, changed, resolved)
    for f in changed & set(FIXED):
        DP.set_own(seg, f, None)
    return changed


def pin_next(segs, n, fields, resolved):
    """The scene after n keeps what it inherited from n (same values = same take, D-482): pinned BEFORE scene n changes."""
    if n < len(segs):
        nxt, nvals = segs[n], resolved[n]
        for f in fields:
            if f not in (nxt.get("fields") or {}) and nvals["src"].get(f) not in ("local", "project"):
                DP.set_own(nxt, f, nvals["values"].get(f))


def _writer_ok(writer):
    return isinstance(writer, dict) and isinstance(writer.get("engine"), dict)


def inspect(wire, edits, *, prof_mod, resolve, writer=None, server_of=None, cache=None, system_text=None, log=None, stop=None):
    """The Director's wire + her edits -> (the wire the Bridge reads, report). Nothing touched = the SAME wire object goes out
    (byte-identical scenes, the Bridge redoes nothing). writer = the Director's {engine, system, retries} riding on its wire;
    server_of(engine) -> a server (tests pass a fake); resolve(project) -> director_project.resolve over the profile's fields;
    stop = ComfyUI's Cancel check (the call being streamed stops at once, as on the Director)."""
    log = log or (lambda *_: None)
    project = wire.get("project") if isinstance(wire, dict) else None
    if not isinstance(project, dict) or not project.get("segments"):
        raise ValueError("Scene Inspector: nothing on `scenes`. Wire the Director's `scenes` output here.")
    plan0 = prof_mod.scenes(project, {"exists": lambda f: True})
    prompts0 = list(wire.get("prompts") or [])
    chain = list(wire.get("scenes") or [])
    todo = {n: e for n, e in edits.items() if 1 <= n <= len(plan0) and touched(e)}
    rows = {}
    for s0 in plan0:
        n, e = s0["n"], edits.get(s0["n"])
        sc = chain[n - 1] if n - 1 < len(chain) else {}
        director = prompts0[n - 1] if n - 1 < len(prompts0) else ""
        warn = []
        if other_scene(e, sc):
            todo.pop(n, None)
            warn, e = [OTHER_SCENE.format(node=e["node"])], None
        stale = stale_off(project, s0["values"], (e or {}).get("off") or [])
        if stale:
            # audit 04: switched off by an older Inspector by its place, which now holds another photo: left on, said
            warn = warn + [f"{len(stale)} medium(s) switched off before this update by their place, which now holds another file: "
                           "not applied. Click the photo to switch it off again."]
        rows[n] = {"n": n, "node": str(sc.get("node_id") or ""), "source": sc.get("source") or (s0["values"].get("prompt_source") or "Text"),
                   "director": director, "prompt": director, "by": "director", "warnings": warn,
                   "media": media_of(project, s0["values"], s0.get("states"), s0), "off": list((e or {}).get("off") or [])}
    if not todo:
        return wire, {"scenes": [rows[n] for n in sorted(rows)], "calls": 0, "edited": []}
    out_wire = {**wire, "project": DP.copy_project(project), "prompts": list(prompts0)}
    p = out_wire["project"]
    segs = p["segments"]
    resolved = resolve(project)
    for n in sorted(todo):                              # (1) media off, each scene on its own
        if todo[n]["off"]:
            changed = switch_off(p, n, todo[n]["off"], resolved)
            eid = (plan0[n - 1].get("effective") or {}).get("edit_id")
            if eid and any(f.startswith("vid") for f in changed) and n <= len(chain):
                import director_scene as S
                sc = chain[n - 1]
                if not any(DP.clip_role(v.get("value")) == "edit" for k, v in segs[n - 1]["fields"].items() if k.startswith("vid")):
                    # Removing the Edit restores the original time controls, including Fit at this position.
                    vals = resolve(p)[n - 1]["values"]
                    remaining = {_ref_str(v) for k, v in vals.items() if k.startswith("vid") and v}
                    rest = [m for m in sc.get("media", []) if m["kind"] != "clip" or S.media_id(n, m) in remaining]
                    # Re-evaluate Auto with the remaining Cast references, even if the only Subject was the Edit.
                    refs = any(v for k, v in vals.items() if k.startswith(("pic", "snd", "vid")) or k == "voice")
                    restored, _ = S.resolve_scene({**sc, "media": rest}, n=n, context={"cast_refs": refs})
                    DP.set_own(segs[n - 1], "duration", restored["duration"])
                    DP.set_own(segs[n - 1], "mode", restored["preflight"]["field_mode"])
                    out_wire["scenes"] = list(out_wire["scenes"])
                    out_wire["scenes"][n - 1] = restored
            resolved = resolve(p)
    calls, llm_text = 0, {}
    for n in sorted(todo):                              # (2) her word on the text: Manual = a Text scene (the Director's 🔒), LLM = the writer
        e, row = todo[n], rows[n]
        if e["mode"] == "Manual" and e["text"].strip():
            pin_next(segs, n, ("prompt", "prompt_source"), resolved)
            DP.set_own(segs[n - 1], "prompt_source", "Text")
            DP.set_own(segs[n - 1], "prompt", e["text"])
            segs[n - 1].pop("llm", None)
            resolved = resolve(p)
            row["by"] = "manual"
        elif (e["mode"] == "LLM" and e["ask"]) or (e["off"] and row["source"] == "LLM"):
            # a correction, or media off under an LLM text (its <Picture N> count the old media): the Director's writer again
            if not _writer_ok(wire.get("writer")):
                row["warnings"].append("No writer on the Director's wire (run the Director with an engine, after this "
                                       "update): the Director's text goes on unchanged.")
                continue
            s_now = prof_mod.scenes(p, {"exists": lambda f: True})[n - 1]
            got = _rewrite(out_wire, s_now, e, wire["writer"], server_of=server_of, cache=cache, system_text=system_text, log=log, stop=stop)
            calls += got["calls"]
            row["warnings"] += got["warnings"]
            if got["llm"]:
                segs[n - 1]["llm"] = got["llm"]         # the plan, its key and its notes read the new text too
                llm_text[n] = got["llm"]["text"]
                row["by"] = "llm-red" if got["llm"].get("red") else "llm"
    plan = prof_mod.scenes(p, {"exists": lambda f: True})
    for s in plan:                                      # (3) the prompts as the Run will read them (director_run.direct, step 6)
        n = s["n"]
        # Keep the original squares, including switched-off media, with the new plan's compatibility.
        rows[n]["media"] = media_of(project, plan0[n - 1]["values"], s.get("states"), s)
        if n not in todo:
            continue
        row = rows[n]
        if n in llm_text:
            text = llm_text[n]
        elif row["by"] == "manual" or row["source"] != "LLM":
            text = s.get("prompt") or ""                # compiled: her @names become the tags this scene loads now
        else:
            text = row["director"]
        out_wire["prompts"][n - 1] = text
        row["prompt"] = text
        row["warnings"] += [x["text"] for x in s.get("notes") or [] if x.get("rule") == "R17"][:3]
    return out_wire, {"scenes": [rows[n] for n in sorted(rows)], "calls": calls, "edited": sorted(todo)}


def _rewrite(wire, s, e, writer, *, server_of, cache, system_text, log, stop=None):
    """Scene s written again by the Director's writer: its request + her correction + the last version. Same brief, checks,
    retries and cache as the Director (director_llm.write): same request + same seed = no call."""
    p = DP.copy_project(wire["project"])
    seg = p["segments"][s["n"] - 1]
    request = str(s["values"].get("prompt") or "")
    if e["mode"] == "LLM" and e["ask"]:
        last = wire["prompts"][s["n"] - 1] or (seg.get("llm") or {}).get("text") or ""
        request = (request + "\n\n" if request.strip() else "") + CORRECTION.format(ask=e["ask"], last=last)
    DP.set_own(seg, "prompt", request)
    DP.set_own(seg, "prompt_source", "LLM")
    engine = {**writer["engine"], "sampling": {**(writer["engine"].get("sampling") or {}), "seed": int(e["ask_seed"])}}
    system = writer.get("system") or L.SYSTEM_EXPLAINED
    try:
        srv = server_of(engine)
        if stop is not None:
            srv.stop = stop
        res = L.write(_profile(wire), p, srv, engine.get("model") or "", system=system,
                      system_text=system_text(system) if system_text else "", write_mode="scene N", scene_n=s["n"],
                      retries=int(writer.get("retries", 1)), cache=cache, send_files=False,
                      unload=engine.get("unload") or "never", log=log)
    except L.LLMError as err:
        return {"llm": None, "calls": 0, "warnings": [f"The writer said no: {err} The Director's text goes on."]}
    row = next((r for r in res["rows"] if r["n"] == s["n"]), None)
    llm = (res["project"]["segments"][s["n"] - 1].get("llm") or None) if row else None
    if not llm or not llm.get("text"):
        return {"llm": None, "calls": res["calls"], "warnings": ["The writer wrote nothing for this scene: the Director's text goes on."]}
    red = row["status"] == "red"
    warn = [x["text"] for x in row["notes"] if x.get("level") in ("block", "warn")][:3]
    return {"llm": llm, "calls": res["calls"],
            "warnings": (["The writer's answer is red (its notes below): change the request or its seed."] if red else []) + warn}


def _profile(wire):
    import director_run as R
    mod, _set, _notes = R.profile_of(wire.get("profile"), default=R._h3())
    return mod


_THUMBS = {}


def thumb_bytes(name, folder, size=96):
    """A small PNG of one picture of the Director's media folder (by its hash name only: nothing else can be asked), kept in
    memory (the last 64). None = not such a file. Read only: nothing is written anywhere."""
    if not isinstance(name, str) or not THUMB_NAME.match(name):
        return None
    if name in _THUMBS:
        return _THUMBS[name]
    path = os.path.join(folder, name)
    if not os.path.isfile(path):
        return None
    import io
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, "PNG")
    data = buf.getvalue()
    while len(_THUMBS) >= 64:
        _THUMBS.pop(next(iter(_THUMBS)))
    _THUMBS[name] = data
    return data

# ====================================================================== #
#  director_protocol.py — Succy Protocol: deterministic Sequence Diary   #
#  & CAST-vs-REQUEST integration (pure Python, stdlib only, 0 LLM calls) #
# ====================================================================== #
import json
import re

VERSION = 7
MAX_BLOCK_CHARS = 1100

HOLD_PROMPT = (
    "REQUIRED: right after presence: (before subject_definitions:), write hold:, one line per active @Name of the scene. "
    "For a person visible at the last frame: @Name: followed by their exact final body and clothing state at that instant "
    "(seated/kneeling/lying/standing, what bears their weight, clothing state if changed, whom or what they touch) "
    "as a present state, never a movement or past action. "
    "For a person who left the frame through an edge during the scene: @Name: gone <edge> (left, right, top, bottom or back). "
    "Omit anyone who stayed off-screen. Not sent to the video model."
)

STYLE_FORMAT_NOTE = (
    "Establish visual style only (lighting, color grade, grain, texture, atmosphere) before [Shot 1]; "
    "never put camera framing, shot size, or camera motion before [Shot 1]."
)

_ALL_META_FIELDS = (
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "integrated_multimodal_description",
    "overall_soundscape",
    "non_diegetic_music",
    "stage",
    "presence",
    "hold",
)

# "gone left", and the leave verbs the writer uses instead ("exits left", "steps out of frame to the right")
_GONE_RX = re.compile(r"^(?:gone|(?:exit(?:s|ed|ing)?|leav(?:es|ing)|(?:walk|step)(?:s|ed)?\s+out|left\s+(?:the\s+)?(?:frame|shot))"
                      r"(?:\s+(?:through|to|toward|towards|out|of|off|the|frame|shot|edge|screen|via))*)"
                      r"\s+(left|right|top|bottom|back)\b", re.I)
_SHOT_RX = re.compile(r"\[Shot\s+\d+\](?:\s*At\s+\d+:\d+(?:\.\d+)?)?", re.I)
_DLG_RX = re.compile(r"<d\b[^>]*>.*?</d\s*>", re.I | re.S)
_QUOTED_RX = re.compile(r'"[^"\n]*"|\u201c[^\u201d\n]*\u201d|\u00ab[^\u00bb\n]*\u00bb|\u201e[^\u201c\u201d\n]*[\u201c\u201d]')
_PRONOUN_RX = re.compile(r"\b(?:he|him|his|himself|she|her|hers|herself|they|them|their|theirs)\b", re.I)
_PRESENCE_ENTRY_RX = re.compile(r"(@[A-Za-z_][\w-]*)\s*=\s*(on_screen|off_screen|voiceover)")
# a side the REQUEST names, English or Italian: it decides the way back in, never the Diary
_REQUEST_SIDE_RX = re.compile(
    r"\b(?:from|on|at|to|toward|towards|through|into)\s+(?:the\s+)?(?:frame[\s-]+|screen[\s-]+|far\s+)?(left|right)\b"
    r"|\b(?:frame|screen)[\s-]+(left|right)\b|\b(left|right)[\s-]+(?:edge|side)\b"
    r"|\b(?:re-?)?(?:enter|walk|step|come|came)\w*\s+(?:back\s+)?(?:in\s+)?(left|right)\b"
    r"|\b(destr[aoie]|sinistr[aoie])\b", re.I)
_OTHER_SIDE = {"left": "right", "right": "left"}

_COMMON_WORDS = frozenset({
    "will", "may", "can", "do", "so", "no", "in", "art", "mark", "bill",
    "pat", "sue", "ray", "joy", "grace", "rose", "he", "she", "it",
})


def parse_hold(text, people):
    """Parse `hold:` lines (supports single-line `;`/`.` separated entries) into `{person_lower: {"state": str, "gone": str|None}}`."""
    if not text or not people:
        return {}
    by_lower = {str(p).lower(): str(p) for p in people if p}
    if not by_lower:
        return {}
    names_alt = "|".join(re.escape(p) for p in sorted(by_lower.values(), key=len, reverse=True))
    # the markdown the writer adds on its own ("- **@Name** — state") -> "@Name: state"
    text = re.sub(r"(?m)^[ \t]*[-*•]+[ \t]*", "", re.sub(r"\*\*|__", "", str(text)))
    text = re.sub(r"(?im)^([ \t]*@?(?:" + names_alt + r"))[ \t]+[—–-][ \t]+", r"\1: ", text)
    normalized = re.sub(
        r"(?:(?:^|(?<=\n)|(?<=;)|(?<=\.))\s*|(?<=\s)(?=@))([*-]*\s*@?(?:" + names_alt + r")\s*:)",
        lambda m: "\n" + m.group(1),
        str(text),
        flags=re.I,
    )
    out = {}
    for raw_line in normalized.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = re.match(r"^[*-]*\s*@?([A-Za-z_][\w-]*)\s*:\s*(.+)$", line)
        if not m:
            continue
        key = m.group(1).lower()
        if key not in by_lower:
            continue
        rest = " ".join(m.group(2).split()).strip(" ;")
        if not rest:
            continue
        gm = _GONE_RX.match(rest)
        if gm:
            out[key] = {"state": "", "gone": gm.group(1).lower()}
        else:
            out[key] = {"state": rest[:150].rstrip(".;"), "gone": None}
    return out


def extract_meta(raw_ans, people):
    """Extract `(hold_text, presence_map)` from raw LLM answer `raw_ans` without mutating it."""
    raw = str(raw_ans or "").strip()
    if not raw:
        return "", {}
    stripped = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", raw).strip()
    got = {}
    try:
        j = json.loads(stripped)
        if isinstance(j, dict):
            for k in ("hold", "presence"):
                if k in j:
                    got[k] = str(j[k]).strip()
    except Exception:
        got = {}
    if not got:
        pat = re.compile(
            r"^[ \t#>*_-]*\**(" + "|".join(map(re.escape, _ALL_META_FIELDS)) + r")\**[ \t]*\**[ \t]*:[ \t]*\**",
            re.I | re.M,
        )
        marks = list(pat.finditer(stripped))
        for i, m in enumerate(marks):
            k = m.group(1).lower()
            if k not in ("hold", "presence") or k in got:
                continue
            end = marks[i + 1].start() if i + 1 < len(marks) else len(stripped)
            got[k] = stripped[m.end():end].strip()

    hold_text = got.get("hold", "")
    presence_map = {}
    by_lower = {str(p).lower() for p in (people or ()) if p}
    for entry in re.split(r"[;\n]+", got.get("presence", "")):
        m = _PRESENCE_ENTRY_RX.fullmatch(entry.strip())
        if not m:
            continue
        nm = m.group(1)[1:].lower()
        if not by_lower or nm in by_lower:
            presence_map[nm] = m.group(2)
    return hold_text, presence_map


def _extract_description_body(text):
    raw = str(text or "").strip()
    if not raw:
        return ""
    pat = re.compile(
        r"^[ \t#>*_-]*\**(" + "|".join(map(re.escape, _ALL_META_FIELDS)) + r")\**[ \t]*\**[ \t]*:[ \t]*\**",
        re.I | re.M,
    )
    marks = list(pat.finditer(raw))
    for i, m in enumerate(marks):
        k = m.group(1).lower()
        if k in ("detailed_description", "integrated_multimodal_description"):
            end = marks[i + 1].start() if i + 1 < len(marks) else len(raw)
            return raw[m.end():end].strip()
    return raw


_CAMERA_FRAMING_RX = re.compile(
    r"\b(?:"
    r"(?:the\s+)?camera\s+(?:holds?|keeps?|stays?|remains?|frames?|is\s+(?:already\s+)?(?:in|at|on|fixed|locked)|"
    r"moves?|pans?|tilts?|zooms?|orbits?|drifts?|pulls?|pushes?|widens?|tightens?)"
    r"|(?:medium|extreme|tight)?\s*close[\s-]up"
    r"|bust\s+framing"
    r"|(?:medium[\s-])?wide\s+shot"
    r"|full[\s-]body\s+(?:shot|framing)"
    r"|long\s+shot"
    r"|two[\s-]shot"
    r"|shot\s+size"
    r"|framing\s+on"
    r")\b",
    re.I,
)


def strip_camera_sentences(text):
    """Drop sentences describing camera framing/scale/motion from a style preamble while keeping look/lighting."""
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if not s:
        return ""
    sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", s) if x.strip()]
    kept = [sent for sent in sents if not _CAMERA_FRAMING_RX.search(sent)]
    return " ".join(kept).strip()


def extract_style_preamble(named_or_text):
    """Extract visual style text written before `[Shot 1]`, capped at 420 chars. Empty if none."""
    body = _extract_description_body(named_or_text)
    if not body:
        return ""
    chunks = _SHOT_RX.split(body)
    if len(chunks) <= 1:
        return ""
    style = strip_camera_sentences(_DLG_RX.sub(" ", chunks[0]))
    return style[:420]


def _last_shot_body(named_or_text):
    body = _extract_description_body(named_or_text)
    if not body:
        return ""
    chunks = _SHOT_RX.split(body)
    last = chunks[-1] if chunks else body
    return _DLG_RX.sub(" ", last).strip()


def _names_rx(names):
    cleaned = [re.escape(str(n)) for n in sorted(set(names or ()), key=lambda x: len(str(x)), reverse=True) if n]
    if not cleaned:
        return None
    return re.compile(r"(?<!\w)@?(?:" + "|".join(cleaned) + r")(?!\w)", re.I)


def filter_continuity_sentences(sentences, absent_names, present_names=()):
    """Drop sentences naming any cast-OFF person, plus immediate orphan-pronoun follow-up sentences."""
    if not absent_names or not sentences:
        return list(sentences)
    absent_rx = _names_rx(absent_names)
    if absent_rx is None:
        return list(sentences)
    present_rx = _names_rx(present_names)
    out = []
    prev_dropped = False
    for sent in sentences:
        if absent_rx.search(sent):
            prev_dropped = True
            continue
        if prev_dropped and _PRONOUN_RX.search(sent) and not (present_rx and present_rx.search(sent)):
            prev_dropped = True
            continue
        prev_dropped = False
        out.append(sent)
    return out


_POSTURE_LEAD_RX = re.compile(
    r"^\s*((?:bent\s+(?:forward|over|down)|seated|sitting|kneeling|crouched|crouching|squatting|"
    r"lying(?:\s+(?:flat|back|down|prone|supine))?|supine|prone|standing(?:\s+upright)?|"
    r"leaning(?:\s+(?:forward|back|low|in))?|straddling))\b",
    re.I,
)


def filter_hold_text(text, absent_names):
    """Remove any clause mentioning a cast-OFF character from a hold state string, keeping leading posture words."""
    s = str(text or "").strip()
    if not s or not absent_names:
        return s
    absent_rx = _names_rx(absent_names)
    if absent_rx is None or not absent_rx.search(s):
        return s
    kept = []
    for cl in re.split(r"[,;.]+", s):
        cl = cl.strip()
        if not cl:
            continue
        if not absent_rx.search(cl):
            kept.append(cl)
        else:
            m = _POSTURE_LEAD_RX.match(cl)
            if m and not absent_rx.search(m.group(1)):
                kept.append(m.group(1).strip())
    return ", ".join(kept).strip()


def unmentioned_active(raw_request, active_names, bare_names=(), seen_in_seq=()):
    """Active cast names not referenced in `raw_request` (outside quoted dialogue), ignoring unseen bare characters."""
    if not active_names:
        return []
    req = _QUOTED_RX.sub(" ", _DLG_RX.sub(" ", str(raw_request or "")))
    bare_lowers = {str(n).lower() for n in (bare_names or ()) if n}
    seen_lowers = {str(n).lower() for n in (seen_in_seq or ()) if n}
    out = []
    for name in active_names:
        if not name:
            continue
        low = name.lower()
        if low in bare_lowers and low not in seen_lowers:
            continue
        at_hit = re.search(r"(?<![\w@#<])[@#]" + re.escape(name) + r"(?![\w-])", req, re.I)
        if at_hit:
            continue
        flags = 0 if low in _COMMON_WORDS else re.I
        bare_hit = re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", req, flags)
        if bare_hit:
            continue
        out.append(name)
    return out


def request_sides(raw_request):
    """{"left", "right"} the REQUEST names (outside quoted dialogue), English or Italian."""
    req = _QUOTED_RX.sub(" ", _DLG_RX.sub(" ", str(raw_request or "")))
    out = set()
    for m in _REQUEST_SIDE_RX.finditer(req):
        word = next(g for g in m.groups() if g).lower()
        out.add("right" if word.startswith(("right", "destr")) else "left")
    return out


class SequenceDiary:
    """Deterministic per-sequence spatial & visual-style memory (resets on Sc. 1 and `New shot`)."""

    def __init__(self):
        self.seq_start = 1
        self.style = ""
        self.style_scene = 0
        self.chars = {}
        self.prev_active_sides = {}
        self.prev_visible = set()
        self.prev_scene_n = 0

    def reset(self, seq_start=1):
        self.seq_start = int(seq_start or 1)
        self.style = ""
        self.style_scene = 0
        self.chars = {}
        self.prev_active_sides = {}
        self.prev_visible = set()
        self.prev_scene_n = 0

    def update(self, scene_n, *, active_names, named_text="", stage_text="", hold_text="",
               presence_map=None, all_people=(), stage_sides_fn=None, is_red=False):
        active_list = [str(n) for n in (active_names or ()) if n]
        active_lowers = {n.lower() for n in active_list}
        if is_red:
            self.prev_visible &= active_lowers
            for k, rec in self.chars.items():
                if k not in active_lowers and rec.get("status") != "exited":
                    rec["status"] = "hidden"
            self.prev_scene_n = scene_n
            return
        if not self.style:
            st = extract_style_preamble(named_text)
            if st:
                self.style = st
                self.style_scene = scene_n

        hold_map = parse_hold(hold_text, all_people or active_list)
        sides_now = stage_sides_fn(stage_text, active_list) if (stage_sides_fn and stage_text) else {}
        last_shot = _last_shot_body(named_text)
        presence_map = presence_map or {}

        has_named_evidence = bool(hold_map or presence_map) or (
            bool(last_shot) and any(re.search(r"(?<!\w)@?" + re.escape(name) + r"(?!\w)", last_shot, re.I) for name in active_list)
        )
        if active_list and not has_named_evidence:
            self.prev_visible &= active_lowers
            for k, rec in self.chars.items():
                if k not in active_lowers and rec.get("status") != "exited":
                    rec["status"] = "hidden"
            self.prev_scene_n = scene_n
            return

        for name in active_list:
            k = name.lower()
            prev = self.chars.get(k)
            role = presence_map.get(k, "")
            h = hold_map.get(k)
            in_last_shot = (
                bool(re.search(r"(?<!\w)@?" + re.escape(name) + r"(?!\w)", last_shot, re.I))
                if last_shot else True
            )

            if h and h["gone"]:
                self.chars[k] = {
                    "name": name,
                    "status": "exited",
                    "last_seen_scene": scene_n,
                    "side": None,
                    "hold": "",
                    "hold_scene": 0,
                    "exit_side": h["gone"],
                    "scene_sides_snapshot": dict(sides_now),
                }
            elif role == "off_screen" or (not in_last_shot and not (h and h["state"])):
                if prev:
                    if prev.get("status") != "exited":
                        prev["status"] = "off_screen"
                else:
                    self.chars[k] = {
                        "name": name,
                        "status": "off_screen",
                        "last_seen_scene": 0,
                        "side": None,
                        "hold": "",
                        "hold_scene": 0,
                        "exit_side": None,
                        "scene_sides_snapshot": {},
                    }
            else:
                if h and h["state"]:
                    kept_hold, hold_scene = h["state"], scene_n
                elif not hold_map and prev and prev.get("status") != "exited" and prev.get("hold"):
                    kept_hold = prev["hold"]
                    hold_scene = prev.get("hold_scene", prev.get("last_seen_scene", 0))
                else:
                    kept_hold, hold_scene = "", 0
                self.chars[k] = {
                    "name": name,
                    "status": "on_screen",
                    "last_seen_scene": scene_n,
                    "side": sides_now.get(k),
                    "hold": kept_hold,
                    "hold_scene": hold_scene,
                    "exit_side": None,
                    "scene_sides_snapshot": dict(sides_now),
                }

        for k, rec in self.chars.items():
            if k not in active_lowers and rec.get("status") != "exited":
                rec["status"] = "hidden"

        self.prev_active_sides = dict(sides_now)
        self.prev_visible = {
            k for k in active_lowers
            if self.chars.get(k, {}).get("status") == "on_screen"
        }
        self.prev_scene_n = scene_n

    def _orbit_flipped(self, rec):
        snap = rec.get("scene_sides_snapshot") or {}
        if not snap or not self.prev_active_sides:
            return False
        own = str(rec.get("name") or "").lower()
        flips = sides = 0
        for k, old_side in snap.items():
            if k == own or k not in self.prev_active_sides:
                continue
            new_side = self.prev_active_sides[k]
            sides += {old_side, new_side} <= {"left", "right"}
            if {old_side, new_side} == {"left", "right"}:
                flips += 1
        # two swapped neighbours, or the only one there is (a two-person film); one of three crossing over is a walk
        return flips >= 1 and flips >= min(2, sides)

    def render_block(self, scene_n, *, joined, active_names, absent_names, raw_request,
                     bare_names=(), prev_has_style=False, is_sync=False, skip_carried=False,
                     is_edit=False):
        """Return `(block_text, info_dict)` emitting only non-empty delta sections within `MAX_BLOCK_CHARS`."""
        active_list = [str(n) for n in (active_names or ()) if n]
        seen_in_seq = [
            rec["name"] for rec in self.chars.values()
            if rec.get("last_seen_scene", 0) > 0
        ]

        returning_lines = []
        returning_names = []
        carried_lines = []
        exited_unmentioned = set()
        exited_unmentioned_entries = []
        reenter = {}
        if joined:
            for name in active_list:
                k = name.lower()
                rec = self.chars.get(k)
                if not rec or rec.get("last_seen_scene", 0) <= 0:
                    continue
                if k in self.prev_visible:
                    if not skip_carried and rec.get("hold_scene") == self.prev_scene_n:
                        clean_hold = filter_hold_text(rec.get("hold") or "", absent_names)
                        if clean_hold:
                            carried_lines.append(f"- @{name}: {clean_hold[:110]}")
                    continue
                if rec.get("status") == "exited" and unmentioned_active(raw_request, [name]):
                    exited_unmentioned.add(k)
                    exited_unmentioned_entries.append((name, rec["last_seen_scene"]))
                    continue
                returning_names.append(name)
                flipped = self._orbit_flipped(rec)
                last_n = rec["last_seen_scene"]
                if rec.get("status") == "exited" and rec.get("exit_side"):
                    edge = rec["exit_side"]
                    if flipped:
                        returning_lines.append(
                            f"- @{name}: exited frame in scene {last_n}; camera axis rotated since, enter per REQUEST."
                        )
                    else:
                        returning_lines.append(
                            f"- @{name}: exited through {edge} edge in scene {last_n}; "
                            f"unless REQUEST sets another side, re-enter from {edge}."
                        )
                        if edge in _OTHER_SIDE:
                            reenter[k] = (returning_lines[-1], edge)
                else:
                    parts = []
                    if rec.get("side") and not flipped:
                        parts.append(f"frame {rec['side']}")
                    clean_hold = filter_hold_text(rec.get("hold") or "", absent_names)
                    if clean_hold:
                        parts.append(clean_hold)
                    state_desc = ", ".join(parts) if parts else "unchanged starting position"
                    returning_lines.append(
                        f"- @{name}: {state_desc} (static frame-0 state from scene {last_n}; do not replay prior action)."
                    )

        style_line = ""
        style_injected = False
        if joined and self.style and not prev_has_style:
            style_injected = True
            style_line = (
                f"SEQUENCE VISUAL STYLE (from scene {self.style_scene}; keep lighting, grade and texture "
                f"unless the REQUEST changes them): {self.style[:340]}"
            )

        unmentioned = [] if is_edit else [                # D-749: what they do is in the source recording, nothing is added
            n for n in unmentioned_active(raw_request, active_list, bare_names=bare_names, seen_in_seq=seen_in_seq)
            if n.lower() not in exited_unmentioned
        ]
        unmentioned_line = ""
        if unmentioned:
            who = ", ".join("@" + n for n in unmentioned)
            audio_clause = (
                "keep reactions strictly visual and silent with no mouth movement or vocal sound unless assigned"
                if is_sync
                else "make no new event, relocation, speech or vocal sound"
            )
            unmentioned_line = (
                f"ACTIVE CAST NOT IN REQUEST ({who}): sole exception for silent continuity — "
                f"unless the REQUEST refers to them, where the requested framing includes their space, keep them physically alive "
                f"in place with subtle posture and contextual reactions; {audio_clause}. "
                f"If the requested framing excludes their space, keep them out of frame."
            )

        exited_line = ""
        if exited_unmentioned_entries:
            who_ex = ", ".join(f"@{nm} (scene {ln})" for nm, ln in exited_unmentioned_entries)
            exited_line = (
                f"OFF-FRAME EXITED CAST ({who_ex}): exited frame earlier and not named here — "
                f"keep them off-screen unless the REQUEST refers to them."
            )

        if not returning_lines and not carried_lines and not exited_line and not style_line and not unmentioned_line:
            return "", {
                "seq_start": self.seq_start,
                "returning": [],
                "unmentioned": [],
                "style_injected": False,
                "reenter_sides": {},
            }

        def build_sections(cur_style):
            secs = []
            if returning_lines:
                secs.append(
                    "RETURNING SUBJECTS (carried frames from the previous shot do not show them; "
                    "where they appear in this shot, apply their frame-0 state unless REQUEST moves them):\n" + "\n".join(returning_lines)
                )
            if carried_lines:
                secs.append(
                    f"CARRIED BODY STATE (from scene {self.prev_scene_n}; keep posture unless REQUEST changes it):\n"
                    + "\n".join(carried_lines)
                )
            if exited_line:
                secs.append(exited_line)
            if cur_style:
                secs.append(cur_style)
            if unmentioned_line:
                secs.append(unmentioned_line)
            return secs

        sections = build_sections(style_line)
        header = "SUCCY PROTOCOL:\n"
        full = header + "\n".join(sections)
        if len(full) > MAX_BLOCK_CHARS and style_line:
            style_line = (
                f"SEQUENCE VISUAL STYLE (from scene {self.style_scene}; keep lighting, grade and texture "
                f"unless the REQUEST changes them): {self.style[:160]}"
            )
            sections = build_sections(style_line)
            full = header + "\n".join(sections)

        final_sections = sections
        if len(full) > MAX_BLOCK_CHARS:
            # Priority truncation: returning > carried_body > exited > style > unmentioned
            kept = []
            rem = MAX_BLOCK_CHARS - len(header)
            for idx, sec in enumerate(sections):
                sep = 1 if kept else 0
                if len(sec) + sep <= rem:
                    kept.append(sec)
                    rem -= len(sec) + sep
                elif idx == 0 and rem > 40:
                    kept.append(sec[:rem - 3].rstrip() + "...")
                    rem = 0
                elif rem > 80 and (
                    (style_line and sec == style_line)
                    or (carried_lines and sec.startswith("CARRIED BODY STATE"))
                    or (exited_line and sec == exited_line)
                ):
                    kept.append(sec[:rem - 3].rstrip() + "...")
                    rem = 0
                else:
                    break
            final_sections = kept
            full = header + "\n".join(kept)

        info = {
            "seq_start": self.seq_start,
            "returning": returning_names if any(s.startswith("RETURNING SUBJECTS") for s in final_sections) else [],
            "unmentioned": unmentioned if any(s.startswith("ACTIVE CAST NOT IN REQUEST") for s in final_sections) else [],
            "style_injected": any(s.startswith("SEQUENCE VISUAL STYLE") for s in final_sections),
            # the edge each returning person must come back in by: only a line the writer reads, and never one the REQUEST overrides
            "reenter_sides": {k: edge for k, (line, edge) in reenter.items()
                              if line in full and _OTHER_SIDE[edge] not in request_sides(raw_request)},
        }
        return full, info

    @staticmethod
    def summary_line(scene_n, info):
        ret = ", ".join("@" + x for x in (info.get("returning") or ())) or "none"
        unm = ", ".join("@" + x for x in (info.get("unmentioned") or ())) or "none"
        st = "injected" if info.get("style_injected") else "ok"
        return (
            f"[Succy Protocol] sc.{scene_n} (seq #{info.get('seq_start', 1)}) · "
            f"style: {st} · returning: {ret} · unmentioned: {unm}"
        )

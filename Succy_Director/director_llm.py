# ====================================================================== #
#  director_llm.py — the LLM writes the scenes' prompts (D3 of           #
#  SPEC_DIRECTOR, D-405). Pure, no ComfyUI: the node (Succy LLM Request) #
#  only hands it the project, the profile and how to read a file.        #
#    Server       one client, OpenAI chat/completions (+ llama-swap's    #
#                 /health /running /unload), stdlib only                 #
#    brief()      what goes to the LLM for one scene: header (tags in    #
#                 the profile's order), timing (the GENERATED clock),    #
#                 continuity, her request, the output format             #
#    check()      the answer, rule by rule (L1-L8); final() puts the     #
#                 alignment line on top (L6: the code writes it)         #
#    write()      the whole film: cache, one retry, unload (L9)          #
#    listen_probe a 1 s tone and 1 s of silence: does it really hear?    #
#    engine       (D-413) the SUCCY_LLM wire: Local / API, providers and #
#                 the fields each accepts, keys on her PC only           #
#  The profile (Succy_H3/h3_profile.py for H3) knows the model; this     #
#  file only knows how to ask nicely, and how to check what it gets.     #
#  She tells it what happens. The code tells it when.                    #
# ====================================================================== #
import base64
import hashlib
import io
import json
import math
import os
import re
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from types import SimpleNamespace

import director_protocol as proto
import director_structured as structured
from director_project import ACTORS, actor, video_subject, video_aliases
from _succy_common import say   # D-699: chatter only with Console talk on


VERSION = 4                                 # selected resources, previous-final continuity, audio layers
DEFAULT_URL = "http://127.0.0.1:8080/v1"
SYSTEM_AUTO = "H3 official (auto)"
SYSTEM_COMPACT = "H3 compact (fast)"           # D-418: ~250 tokens instead of the official guide's ~4000-6000
SYSTEM_EXPLAINED = "H3 explained (no examples)"  # D-429: her rule — explain everything, never an example (models copy examples)
SYSTEMS = (SYSTEM_EXPLAINED, SYSTEM_AUTO, SYSTEM_COMPACT, structured.SYSTEM)
SYSTEM_RETIRED = ("H3 scene plan (JSON)",)          # D-518: the JSON mode of 16/11, retired: a saved workflow writes "explained"
SCENE_TOKENS = 2048                            # D-418: one scene's answer (350-500 words ~ 700 tokens; was 4096)
COMPACT = ("You write named scenes for MiniMax H3, a video + audio model. Write the fields asked, in that order, each as "
           "`name:` on its own line; include stage only when requested. Use only the listed @Names. The code assigns all "
           "reference labels and speaker IDs. Define each subject as @Name: description, without reference numbers. "
           "Each spoken line has its own sentence: @Name says <d>[Language] ...</d>, naming only that speaker. "
           "Establish visual style before [Shot 1]; every later shot is [Shot N] At MM:SS.mmm inside the computed times. Describe what is seen "
           "and heard in plain, concrete present tense: camera, light, motion, voices, sounds. No markdown, no comments, no "
           "alignment line.")
CALLS = ("one per scene", "whole film")
WRITE = ("only LLM scenes", "all", "scene N")
LISTEN = ("auto", "on", "off")
UNLOAD = ("llama-swap /unload", "never")
VRAM = ("never", "before", "before & after")   # D-433: her Clean VRAM on top of the node (before = ComfyUI's models out, after = the LLM home)
KINDS = ("Local", "API")
USER_AGENT = "Succy-Pack-LLM/1.0"
PROVIDER_NAMES = ("openai", "openrouter", "gemini", "groq", "custom")
CACHE_MAX = 600                              # prompts remembered on disk (oldest out first)
HISTORY = 5                                  # last writings kept per scene
TAG = re.compile(r"<(Picture|Video|Audio) (\d+)>")
ATTACHED = ("Latent relay", "Last frame", "Last frame + sound", "Carry clip")   # h3_plan: an Attach that goes on from scene n-1
CORRECTION_HEAD = "CORRECTION (the director's note on the last version of this scene: apply it, keep everything else as it was):"
CORRECTION_LAST = "LAST VERSION (write it again with the correction):"


def _visible_end_s(t):
    td = float(t.get("tail_drop") or 0)
    fps = float(t.get("fps") or 0)
    return float(t["render_s"]) - td / fps if (td and fps) else t["render_s"]
SHOT = re.compile(r"\[Shot (\d+)\](?:\s*At\s+(\d+):(\d+(?:\.\d+)?))?")
SPEAKER = re.compile(r"\(S(\d+)\)")
# D-568 (her pista D-567, a switch, default OFF: it changes what the writer is asked, so it changes the voice line): the scene BEFORE an
# attached one lets nobody talk in its last ~1 s and ends its last line with the lips closed (the official guide's way), so the
# held frames the next scene continues show a closed mouth, not a moving one. 22 / 24 = h3_plan.TRIM at 24 fps (a test pins it).
TAIL_QUIET = False   # D-574: fixed, NOT a knob for her (she asked them gone); tests flip it
TAIL_QUIET_S = 22 / 24
LIPS_SHUT = re.compile(r"\blips?\b[^.\n]{0,40}\b(clos\w+|shut|seal\w+|press\w+|together|parted? no)\b|"
                       r"\b(clos\w+|shut\w*|seal\w+)\b[^.\n]{0,30}\b(lips?|mouths?)\b|\bmouth\b[^.\n]{0,20}\b(clos\w+|shut)\b", re.I)
# D-464: reading the answer against the scene (L10-L13)
DLG = re.compile(r"<d>(.*?)</d>", re.S | re.I)
HEARD_MUSIC = re.compile(r"\b(?:music\w*|songs?|soundtrack|phonk|(?<!heart )beats?|bass\w*|melod\w+|synth\w*|rhythm|(?:a|an|the|unseen|audio|sound)\s+tracks?)\b", re.I)
GUIDE_RULE = ("a SOUND REFERENCE for the scene's background: the video model makes a NEW sound like it, never a copy; describe in "
              "words what is heard, in overall_soundscape, with {tag}.")
NONE_TXT = re.compile(r"^\W*(n\s*/\s*a|none|no (background )?music|silence|nothing|-)?\W*$|^\W*(n\s*/\s*a|none)\b", re.I)
MUSIC_W = re.compile(r"\b(music|song|track|melody|tune|beat|score|soundtrack|chorus|verse|instrumental|piano|guitar|synth|"
                     r"strings|drums?)\b", re.I)
RESTART = re.compile(r"\b(begins?(?!\s+to\b)|starts?(?!\s+to\b)|kicks? in|fades? in|opens? with|intro(duction)?|"
                     r"from the (beginning|top|start)|restarts?|starts? over|comes? in|enters?)\b", re.I)
SUBJ_LINE = re.compile(r"^\W*<Subject \d+>")
PIC = re.compile(r"<Picture \d+>")
LAST_MUSIC = re.compile(r"(?im)^[ \t#*_]*non_diegetic_music\**[ \t]*:[ \t]*(.*)\Z", re.S)
ALIGN_START = ("for the target video", "how the reference pictures align")
THINK = re.compile(r"^\s*<think>(.*?)</think>", re.S)
BLOCK = re.compile(r"^\s*=+\s*SCENE\s+(\d+)\s*=+\s*$", re.I | re.M)
IMG_EXT = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
AUD_EXT = {".wav": "wav", ".mp3": "mp3"}


def user_dir(*sub):
    """ComfyUI's user/succy/<sub> (keys, probes, caches, the Director's media). Outside ComfyUI (the bank, the tests): a temp
    folder, never inside the pack."""
    try:
        import folder_paths
        root = os.path.join(folder_paths.get_user_directory(), "succy")
    except Exception:
        import tempfile
        root = os.path.join(tempfile.gettempdir(), "succy_user")
    return os.path.join(root, *sub)


# ---------------------------------------------------------------- D-437: her systems (S2) --------------------------------
OUR_SYSTEM = "Succy (built-in)"   # the ✨ of Character / Scene: our own question, no system message (the list's first entry)


def systems_dir():
    """Her systems: ComfyUI's user/succy/llm/systems/*.md — outside the pack, so an update never touches them."""
    return user_dir("llm", "systems")


def system_presets():
    """The .md files of her folder, names without .md, sorted (read again at every call: ⟳ needs no restart)."""
    try:
        return sorted((f[:-3] for f in os.listdir(systems_dir()) if f.lower().endswith(".md") and f[:-3].strip()), key=str.lower)
    except OSError:
        return []


def system_file(name):
    """One of her systems -> its text. "" / ours / one of the Director's built-ins = "" (the caller uses its own). A name that is
    not a plain file name, or a file gone from the folder = ValueError with a sentence for her (the Run stops: no silent swap)."""
    name = str(name or "").strip()
    if not name or name == OUR_SYSTEM or name in SYSTEMS:
        return ""
    if os.path.basename(name) != name or name.startswith("."):
        raise ValueError(f"The system '{name}' is not a file name of user/succy/llm/systems/.")
    try:
        with open(os.path.join(systems_dir(), name + ".md"), encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        raise ValueError(f"The system '{name}' is gone from user/succy/llm/systems/ (⟳ reloads the list).")


# D-438: her system speaks about style, tone, length; the FORMAT is the code's (it reads the answer back)
SYSTEM_GUARD = ("\n\n(Succy) Whatever the above says about style, tone or length, keep the FORMAT the user message asks for: "
                "plain text, no title, no markdown; when it asks for one line per file, start each line with the file's tag and a colon.")
_SYSTEM_NO = re.compile(r"system|role|alternat|template", re.I)   # a chat template that takes no system message says one of these


def with_guard(system):
    """Her system + our one line on the format ("" stays "": ours sends no system message)."""
    s = str(system or "").strip()
    return s + SYSTEM_GUARD if s else ""


def ask_with_system(server, model, system, text, parts, **kw):
    """✨ with her system (D-438): our format line in its tail. A model whose chat template refuses the system role (some Gemma,
    old Mistral: "System role not supported", "roles must alternate") -> asked once more with her text on top of the user message,
    instead of stopping the Run. Any other no (too big, rate limit, key) stops it as before (D-432)."""
    sysm = with_guard(system)
    if not sysm:
        return server.chat(model, classic_messages("", text, parts), **kw)
    try:
        return server.chat(model, classic_messages(sysm, text, parts), **kw)
    except LLMError as e:
        if not _SYSTEM_NO.search(str(e)) or TOO_BIG.search(str(e)):
            raise
        return server.chat(model, classic_messages("", sysm.strip() + "\n\n" + text, parts), **kw)


def open_systems_folder(opener=None):
    """📂: creates the folder if needed and opens it in her file manager (the PC that runs ComfyUI = hers). opener(path) for the
    tests. -> {dir, opened, error?}."""
    d = systems_dir()
    os.makedirs(d, exist_ok=True)
    try:
        if opener:
            opener(d)
        elif hasattr(os, "startfile"):
            os.startfile(d)                                         # Windows
        else:
            import subprocess
            import sys
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", d])
        return {"dir": d, "opened": True}
    except Exception as e:
        return {"dir": d, "opened": False, "error": f"{type(e).__name__}: {e}"[:200]}


class LLMError(RuntimeError):
    """A clear sentence for her: what the server said, never a stack trace."""


def note(rule, level, text):
    return {"rule": rule, "level": level, "text": text}


# ---------------------------------------------------------------- the server ------------------------------------------------
def root_of(url):
    """http://host:8080/v1 -> http://host:8080 (llama-swap's own routes live at the root)."""
    u = (url or DEFAULT_URL).rstrip("/")
    return u[:-3] if u.endswith("/v1") else u


def local_host(url):
    """True for loopback / private-LAN http(s) URLs: the only ones the pack's routes may poke (PROTOCOLLO_NODI 1)."""
    import ipaddress
    try:
        p = urllib.parse.urlsplit(url)
        if p.scheme not in ("http", "https") or not p.hostname:
            return False
        if p.hostname in ("localhost",):
            return True
        ip = ipaddress.ip_address(p.hostname)
        return ip.is_loopback or ip.is_private
    except ValueError:
        return False


def meta_modalities(meta):
    """D-431: what a model takes when the model list carries it in its metadata (llama-swap's per-model `metadata:` comes out
    as `meta`, maybe under `llamaswap`): `input_modalities` / `modalities` (a list, or {vision, audio}) / `capabilities`
    (Ollama-like) / `vision`, `audio` flags. -> ["text", "image", "audio"...] or None."""
    if not isinstance(meta, dict):
        return None
    for sub in (meta, meta.get("llamaswap"), meta.get("succy")):
        if not isinstance(sub, dict):
            continue
        for k in ("input_modalities", "modalities", "capabilities"):
            v = sub.get(k)
            if isinstance(v, list):
                out = [str(x).lower() for x in v]
                return ["image" if x == "vision" else x for x in out]
            if isinstance(v, dict):
                return [x for x, on in (("image", v.get("vision") or v.get("image")), ("audio", v.get("audio"))) if on] + ["text"]
        if "vision" in sub or "audio" in sub:
            return [x for x, k in (("image", "vision"), ("audio", "audio")) if sub.get(k)] + ["text"]
    return None


def said_of(text, cap=200):
    """What an API said in its error body ({"error": {"message"}} / {"error": "..."} / {"message"} / plain text), short."""
    t = str(text or "").strip()
    try:
        j = json.loads(t)
        e = j[0] if isinstance(j, list) and j else j
        e = e.get("error", e) if isinstance(e, dict) else e
        t = str(e.get("message") or e.get("detail") or e) if isinstance(e, dict) else str(e)
    except Exception:
        pass
    return " ".join(t.split())[:cap]


class Server:
    """One OpenAI-compatible server (llama.cpp, llama-swap, LM Studio, Ollama /v1, vLLM, OpenRouter...)."""

    def __init__(self, url=DEFAULT_URL, key="", timeout=180, extra=None, think=None):
        self.extra = dict(extra or {})           # sent with every chat (her Options, the seed): they win over the defaults
        self.think = think                       # True / False -> chat_template_kwargs.enable_thinking; None = not sent
        self.url = (url or DEFAULT_URL).rstrip("/")
        self.root = root_of(self.url)
        self.key = key or ""
        self.timeout = float(timeout or 180)
        self.progress = None                     # D-416: fn(tokens, thinking_tokens) while a streamed answer comes in
        self.stop = None                         # D-418: fn() that raises when she presses Cancel in ComfyUI (the Director sets it)
        self.clean_before = False                # D-433: Clean VRAM before / before & after: ComfyUI's models out before the 1st call
        self.cleaned = None                      # the console line of that cleaning (None = not done yet)

    def _req(self, method, url, body=None, timeout=None):
        """-> (status, text). Connection trouble -> (0, why); never raises."""
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        # D-414: Python's own "Python-urllib/3.x" is refused by APIs behind Cloudflare (Groq: 403, error 1010) — a name of ours
        req.add_header("User-Agent", USER_AGENT)
        req.add_header("Accept", "application/json")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        if self.key:
            req.add_header("Authorization", "Bearer " + self.key)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            try:
                return e.code, e.read().decode("utf-8", "replace")
            except Exception:
                return e.code, str(e)
        except Exception as e:                  # refused, timeout, DNS...
            return 0, f"{type(e).__name__}: {getattr(e, 'reason', e)}"

    def health(self):
        """True when the server answers /health (llama-swap / llama.cpp) or, failing that, /v1/models."""
        st, _ = self._req("GET", self.root + "/health", timeout=5)
        if st == 200:
            return True
        st, _ = self._req("GET", self.url + "/models", timeout=5)
        return st == 200

    def models(self):
        """-> [{id, name, description}] from /v1/models (llama-swap adds name / description)."""
        st, text = self._req("GET", self.url + "/models", timeout=10)
        if st != 200:
            # D-477: the API's own words (a wrong key, a model list closed to her plan...), not just the code
            raise LLMError(f"The server at {self.url} did not list its models ({st or text}{': ' + said_of(text) if st else ''}).")
        try:
            data = json.loads(text).get("data") or []
        except Exception:
            raise LLMError("This server does not speak OpenAI chat/completions (/v1/models is not JSON).")
        out = []
        for m in data:
            if not isinstance(m, dict) or not m.get("id"):
                continue
            row = {"id": str(m.get("id")), "name": str(m.get("name") or m.get("id")), "description": str(m.get("description") or "")}
            mods = (m.get("architecture") or {}).get("input_modalities") or m.get("input_modalities")   # OpenRouter (D-414)
            if not isinstance(mods, list):                                  # D-431: llama-swap `metadata:` (her config) / others
                mods = meta_modalities(m.get("meta") or m.get("metadata"))
            if isinstance(mods, list):
                row["input_modalities"] = [str(x).lower() for x in mods]
            out.append(row)
        return out

    def running(self):
        """llama-swap's /running -> [model ids] (None when the server has no such route)."""
        st, text = self._req("GET", self.root + "/running", timeout=5)
        if st != 200:
            return None
        try:
            return [str(r.get("model", r) if isinstance(r, dict) else r) for r in json.loads(text).get("running") or []]
        except Exception:
            return None

    def props(self, model="", loaded_only=False):
        """What the server itself says the model can take: llama.cpp's /props -> {"vision": bool, "audio": bool}, through
        llama-swap's /upstream/<model>/props first. None when the server does not say (LM Studio, Ollama, an API...).
        loaded_only: only the llama-swap route (the caller knows the model is already loaded: nothing is loaded for this)."""
        urls = ([self.root + "/upstream/" + urllib.parse.quote(str(model), safe="") + "/props"] if model else [])
        urls += [] if loaded_only else [self.root + "/props"]
        for u in urls:
            st, text = self._req("GET", u, timeout=5 if loaded_only else 120)   # llama-swap may have to load the model first
            if st != 200:
                continue
            try:
                m = json.loads(text).get("modalities")
            except Exception:
                continue
            if isinstance(m, dict):
                return {"vision": bool(m.get("vision")), "audio": bool(m.get("audio"))}
        return None

    def unload(self, model=""):
        """Send the model home. llama-swap's POST /api/models/unload/<model> first (only that one; idea from Gibby's LLM
        Connect), then GET /unload (everything). -> True when one of them said yes."""
        if model:
            st, _ = self._req("POST", self.root + "/api/models/unload/" + urllib.parse.quote(str(model), safe=""), body={},
                              timeout=30)
            if st == 200:
                return True
        st, _ = self._req("GET", self.root + "/unload", timeout=30)
        return st == 200

    def _stream(self, url, body):
        """D-416: a streamed chat/completions -> (status, the same JSON a plain call returns). The timeout is now SILENCE between
        two pieces (a long answer that keeps coming never times out: before, 180 s for the whole answer killed a slow local
        writer). A server that ignores `stream` answers plain JSON: read as it is."""
        data = json.dumps(body).encode("utf-8")
        self.t_call, self.t_first = time.time(), None        # D-418: the console says how long the server read the prompt
        req = urllib.request.Request(url, data=data, method="POST")
        req.add_header("User-Agent", USER_AGENT)
        req.add_header("Accept", "text/event-stream, application/json")
        req.add_header("Content-Type", "application/json")
        if self.key:
            req.add_header("Authorization", "Bearer " + self.key)
        try:
            r = urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            try:
                return e.code, e.read().decode("utf-8", "replace")
            except Exception:
                return e.code, str(e)
        except Exception as e:
            return 0, f"{type(e).__name__}: {getattr(e, 'reason', e)}"
        with r:
            if "event-stream" not in (r.headers.get("Content-Type") or ""):
                return r.status, r.read().decode("utf-8", "replace")
            text, think, finish, usage, timings, n, nt, last = [], [], "", {}, {}, 0, 0, 0.0
            done = False
            try:
                for raw in r:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    chunk = line[5:].strip()
                    if chunk == "[DONE]":
                        done = True
                        break
                    try:
                        j = json.loads(chunk)
                    except ValueError:
                        continue
                    usage = j.get("usage") or usage
                    timings = j.get("timings") or timings
                    for ch in j.get("choices") or []:
                        d = ch.get("delta") or {}
                        if d.get("content"):
                            text.append(d["content"] if isinstance(d["content"], str) else
                                        "".join(p.get("text", "") for p in d["content"] if isinstance(p, dict)))
                            n += 1
                        rc = d.get("reasoning_content") or d.get("reasoning")
                        if rc:
                            think.append(str(rc))
                            nt += 1
                        finish = ch.get("finish_reason") or finish
                    if self.t_first is None and (n or nt):
                        self.t_first = time.time()
                    if self.stop:
                        self.stop()                      # Cancel in ComfyUI: out at once (raises, never caught below)
                    if self.progress and time.time() - last > 1.0:
                        last = time.time()
                        try:
                            self.progress(n, nt)
                        except Exception:
                            pass
            except Exception as e:                   # silence past the timeout, connection cut
                if type(e).__name__ == "InterruptProcessingException":
                    raise
                if not text:
                    return 0, f"{type(e).__name__}: {getattr(e, 'reason', e)} (nothing came for {self.timeout:.0f} s)"
                if not finish:
                    return 0, "The stream ended before the reply was complete."
            if not (done or finish):
                return 0, "The stream ended before the reply was complete."
        if not usage and (n or nt):
            usage = {"completion_tokens": n + nt}       # one piece ~ one token: a server that sends no usage
        msg = {"role": "assistant", "content": "".join(text)}
        if think:
            msg["reasoning_content"] = "".join(think)
        return 200, json.dumps({"choices": [{"message": msg, "finish_reason": finish}], "usage": usage, "timings": timings})

    def ask(self, model, messages, max_tokens=None, temperature=None, response_format=None):
        """One chat/completions call -> {text, thinking, tokens, tps, finish}. Never raises for an EMPTY answer (the caller
        decides): a model that thinks puts its thoughts in `reasoning_content` (or inside <think>...</think>) and, with too
        few tokens, writes no answer at all. self.extra (her Options, the seed) wins over the defaults; self.think goes to
        the chat template (enable_thinking) only on a server of this PC / LAN: a paid API may refuse a field it does not know."""
        body = {"model": model, "messages": messages, "stream": True}
        if max_tokens is not None:
            body["max_tokens"] = int(max_tokens)
        if temperature is not None:
            body["temperature"] = float(temperature)
        body.update(self.extra)
        if response_format is not None:
            body["response_format"] = response_format  # per-call schema wins over the general JSON checkbox
        if self.think is not None and local_host(self.url):
            body["chat_template_kwargs"] = {"enable_thinking": bool(self.think)}
        if self.clean_before and self.cleaned is None:
            self.cleaned = free_comfy_vram()
            if self.cleaned:
                say(f"[Succy LLM] {self.cleaned}")
        t0 = time.time()
        st, text = self._stream(self.url + "/chat/completions", body)
        if st != 200:
            raise LLMError(refusal(st, text))
        try:
            j = json.loads(text)
            ch = j["choices"][0]
            msg = ch["message"]
        except Exception:
            raise LLMError("This server does not speak OpenAI chat/completions (the answer had no choices[0].message).")
        out = msg.get("content")
        if isinstance(out, list):               # some servers answer in parts
            out = "".join(p.get("text", "") for p in out if isinstance(p, dict))
        out = str(out or "")
        thinking = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        m = THINK.match(out)
        if m:                                   # the thoughts inline: they leave the answer
            thinking = (thinking + "\n" + m.group(1)).strip()
            out = out[m.end():]
        elif out.lstrip().startswith("<think>"):
            thinking = (thinking + "\n" + out.lstrip()[len("<think>"):]).strip()
            out = ""
        usage = j.get("usage") or {}
        tokens = int(usage.get("completion_tokens") or 0)
        tps = (j.get("timings") or {}).get("predicted_per_second")
        if not tps and tokens:
            tps = tokens / max(1e-3, time.time() - t0)
        return {"text": out.strip(), "thinking": thinking.strip(), "tokens": tokens, "tps": round(float(tps or 0), 1),
                "finish": str(ch.get("finish_reason") or "")}

    def chat(self, model, messages, max_tokens=4096, temperature=0.7, response_format=None):
        """-> the answer's text. An empty answer is an error with its reason (D-406: it used to pass as an empty prompt)."""
        kw = {"response_format": response_format} if response_format is not None else {}
        got = self.ask(model, messages, max_tokens=max_tokens, temperature=temperature, **kw)
        if not got["text"]:
            raise LLMError(empty_why(got))
        return got["text"]



TOO_BIG = re.compile(r"too large|too long|reduce the length|context length|context window|maximum context|tokens per minute|"
                     r"\btpm\b|request_too_large|exceeds? the", re.I)


def refusal(status, text):
    """D-432: the server's no in her words — its own message (OpenAI / Groq / OpenRouter JSON `error.message`), the code, and
    what it means when it is a limit (a free API refuses a big prompt: the Run must STOP, never go on with an empty text)."""
    msg = str(text or "")
    try:
        j = json.loads(msg)
        e = j.get("error", j) if isinstance(j, dict) else j
        msg = str(e.get("message") or e.get("error") or e) if isinstance(e, dict) else str(e)
    except Exception:
        pass
    msg = " ".join(msg.split())[:400]
    hint = ""
    if status == 413 or TOO_BIG.search(msg):
        hint = " -> the request is bigger than this model / plan takes (free APIs have small limits)."
    elif status == 429 or "rate limit" in msg.lower():
        hint = " -> the provider's rate limit: wait a little, or use another model."
    elif status in (401, 403):
        hint = " -> the key was refused (🔑 Set key)."
    return f"The LLM said no ({status or 'no answer'}): {msg}{hint}"


def empty_why(got):
    """Why an answer came back empty, in her words."""
    if got.get("thinking"):
        return ("The model only thought and wrote no answer (its tokens ended inside the reasoning): turn Think off, or give "
                "it more max_tokens in Options.")
    return "The model answered nothing" + (f" (finish: {got['finish']})." if got.get("finish") else ".")


# ---------------------------------------------------------------- the listening test -----------------------------------------
def wav_bytes(seconds=1.0, freq=0.0, rate=16000):
    """A mono 16-bit WAV: a sine at freq Hz (0 = silence). Made here, no file, no library."""
    n = int(seconds * rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        amp = 0.5 * 32767 if freq else 0
        w.writeframes(b"".join(struct.pack("<h", int(amp * math.sin(2 * math.pi * freq * i / rate))) for i in range(n)))
    return buf.getvalue()


def audio_part(data, fmt="wav"):
    return {"type": "input_audio", "input_audio": {"data": base64.b64encode(data).decode("ascii"), "format": fmt}}


def one_word(server, model, content):
    """D-431: a probe's short answer. A model that thinks anyway (the template ignores enable_thinking) may spend 256 tokens
    thinking and say nothing: asked once more with room (2048) and the soft switch /no_think. -> ask()'s dict."""
    ans = server.ask(model, [{"role": "user", "content": content}], max_tokens=256, temperature=0)
    if not ans["text"].strip() and ans.get("thinking"):
        more = [dict(content[0], text=content[0]["text"] + " /no_think")] + list(content[1:])
        ans = server.ask(model, [{"role": "user", "content": more}], max_tokens=2048, temperature=0)
    return ans


def listen_probe(server, model):
    """Two short calls: a 1 s 880 Hz tone, then 1 s of silence. -> (hears: True / False / None, why). It passes only if both
    answers are right: a model that guesses (or never got the sound) fails at least one of them. Thinking is turned off and
    the answer has room (D-406: 16 tokens all spent thinking came back EMPTY). An empty answer proves nothing -> None
    (never saved as 'does not hear')."""
    ask = "Listen to the attached audio. Is it a tone, speech or silence? Answer with one word."
    got = []
    think = server.think
    server.think = False
    try:
        for freq, want in ((880.0, ("tone", "beep")), (0.0, ("silence", "silent", "nothing"))):
            try:
                ans = one_word(server, model, [{"type": "text", "text": ask}, audio_part(wav_bytes(1.0, freq))])
            except LLMError as e:
                return False, f"audio refused: {e}"
            word = ans["text"].strip().lower()
            if not word:
                return None, "empty answer: not proven (" + empty_why(ans) + ")"
            got.append(word[:24])
            if not any(w in word for w in want):
                return False, f"heard {' / '.join(got)}"
        return True, f"heard {' / '.join(got)}"
    finally:
        server.think = think


# ---------------------------------------------------------------- what a model takes, from the metadata (D-414) ---------------
# Her rule: no chat request just to know it. The server's own word, never loading a model: llama.cpp /props (only for a model
# already loaded: llama-swap's /upstream/<m>/props would load it), Ollama /api/show (capabilities), LM Studio /api/v0/models
# (type vlm), OpenRouter's input_modalities. Nobody says it -> a guess from the name, marked as such. 🔍 = the real test (by hand).
NAME_SEES = re.compile(r"(^|[^a-z])(vl|vlm|vision|llava|pixtral|minicpm-?v|internvl|moondream|omni|gemma-?[34]|"
                       r"mistral-?small-?3\.[12]|llama-?4|qwen\d*(\.\d+)?-?vl|glm-?4\.?\dv|smolvlm|idefics|molmo)", re.I)
NAME_HEARS = re.compile(r"(^|[^a-z])(omni|audio|voxtral|ultravox|gemma-?3n|qwen\d*-?audio|whisper)", re.I)


def name_caps(name):
    """A guess from the model's name (and description): {"sees", "hears"} — True or None (a name never proves a 'no')."""
    t = str(name or "")
    return {"sees": True if NAME_SEES.search(t) else None, "hears": True if NAME_HEARS.search(t) else None}


def meta_caps(server, models, running=None):
    """{model id: {"sees", "hears", "from"}} from what the server says, without loading anything and without a chat.
    from = "server" (its own metadata) · "name" (a guess) · "" (nothing known)."""
    out = {}
    root = server.root
    ollama = server._req("GET", root + "/api/version", timeout=3)[0] == 200
    lms = {}
    st, text = server._req("GET", root + "/api/v0/models", timeout=3)
    if st == 200:
        try:
            lms = {str(m.get("id")): str(m.get("type") or "") for m in json.loads(text).get("data") or [] if isinstance(m, dict)}
        except Exception:
            lms = {}
    plain = None
    if running is None and not ollama and not lms:                     # a plain llama.cpp: /props is THE loaded model
        st, text = server._req("GET", root + "/props", timeout=3)
        if st == 200:
            try:
                plain = json.loads(text).get("modalities")
            except Exception:
                plain = None
    for m in models or []:
        mid = str(m.get("id") or "")
        said = None
        if isinstance(m.get("input_modalities"), list):
            mods = m["input_modalities"]
            said = {"vision": "image" in mods, "audio": "audio" in mods}
        elif mid in lms and lms[mid]:
            said = {"vision": lms[mid] == "vlm", "audio": None}
        elif ollama:
            st, text = server._req("POST", root + "/api/show", {"model": mid}, timeout=5)
            ollama = st == 200          # llama-swap answers /api/version too, not /api/show: one 404 and we stop asking
            if st == 200:
                try:
                    caps = [str(c).lower() for c in json.loads(text).get("capabilities") or []]
                    said = {"vision": "vision" in caps, "audio": "audio" in caps}
                except Exception:
                    said = None
        elif isinstance(plain, dict):
            said = {"vision": bool(plain.get("vision")), "audio": bool(plain.get("audio"))}
        elif running and mid in running:
            said = server.props(mid, loaded_only=True)
        if said is not None:
            g = name_caps(mid + " " + str(m.get("name") or ""))
            out[mid] = {"sees": said["vision"], "hears": said["audio"] if said["audio"] is not None else g["hears"], "from": "server"}
            continue
        g = name_caps(" ".join(str(m.get(k) or "") for k in ("id", "name", "description")))
        out[mid] = {**g, "from": "name" if (g["sees"] or g["hears"]) else ""}
    return out


# ---------------------------------------------------------------- the seeing test (D-414, by hand: 🔍) -----------------------
def png_bytes(rgb, size=32):
    """A plain PNG of one colour, made here (zlib, no PIL): what the seeing test shows."""
    import zlib
    row = b"\x00" + bytes(rgb) * size
    raw = zlib.compress(row * size)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)) + chunk(b"IDAT", raw)
            + chunk(b"IEND", b""))


def png_part(data):
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode("ascii")}}


def see_probe(server, model):
    """Two short calls: a red picture, then a blue one, "which colour? one word". -> (sees: True / False / None, why). Passes
    only if both are right (a text-only model that guesses fails one); a refused picture = does not see; empty = not proven."""
    ask = "What colour fills the attached picture? Answer with one word."
    got = []
    think = server.think
    server.think = False
    try:
        for rgb, want in (((220, 20, 20), ("red",)), ((20, 40, 220), ("blue",))):
            try:
                ans = one_word(server, model, [{"type": "text", "text": ask}, png_part(png_bytes(rgb))])
            except LLMError as e:
                return False, f"picture refused: {e}"
            word = ans["text"].strip().lower()
            if not word:
                return None, "empty answer: not proven (" + empty_why(ans) + ")"
            got.append(word[:24])
            if not any(w in word for w in want):
                return False, f"saw {' / '.join(got)}"
        return True, f"saw {' / '.join(got)}"
    finally:
        server.think = think


def kind_of(sees, hears):
    """The model in one word for the face: "vision + listen" · "vision" · "listen" · "text only" · "?" (not proven)."""
    if sees is None and hears is None:
        return "?"
    if sees and hears:
        return "vision + listen"
    if sees:
        return "vision"
    if hears:
        return "listen"
    if sees is None or hears is None:
        return "?"
    return "text only"


def capabilities(server, model, probes):
    """Does it see, does it hear — the server's own word first (llama.cpp /props: a 'no' there is certain, no mmproj), then
    the tests for every 'yes' or 'don't know'. Saved per (server, model). -> {"sees", "hears", "kind", "why"}."""
    said = server.props(model)
    if said is not None and not said["vision"]:
        sees, why_s = False, "no vision (server)"
    else:
        sees, why_s = see_probe(server, model)
    if said is not None and not said["audio"]:
        hears, why_h = False, "no audio (server)"
    else:
        hears, why_h = listen_probe(server, model)
    probes.put(server.url, model, hears, why_h, sees=sees, why_sees=why_s)
    return {"sees": sees, "hears": hears, "kind": kind_of(sees, hears), "why": f"{why_s} · {why_h}"}


class Probes:
    """What each (server, model) proved it can do: {"hears_audio": bool, "sees": bool, "at": "YYYY-MM-DD", "why": ...}. A small
    JSON file. Only what was proven is written (None = not proven, asked again next time)."""

    def __init__(self, path=None):
        self.path = path

    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                d = json.load(f)
                return d if isinstance(d, dict) else {}
        except Exception:
            return {}

    def get(self, url, model):
        return self._load().get(f"{root_of(url)}|{model}") if self.path else None

    def put(self, url, model, hears, why="", sees=None, why_sees=""):
        if not self.path or (hears is None and sees is None):   # not proven = not remembered: the next Run asks again
            return
        d = self._load()
        k = f"{root_of(url)}|{model}"
        row = dict(d.pop(k, None) or {})
        if hears is not None:
            row.update({"hears_audio": bool(hears), "why": str(why)[:120]})
        if sees is not None:
            row.update({"sees": bool(sees), "why_sees": str(why_sees)[:120]})
        row["at"] = time.strftime("%Y-%m-%d")
        d[k] = row
        while len(d) > 100:
            d.pop(next(iter(d)))
        _write_json(self.path, d)


def _write_json(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, path)


# ---------------------------------------------------------------- the cache ---------------------------------------------------
class Cache:
    """key -> {text, notes, model, at}. Same key = the same question = no call. Capped (CACHE_MAX), oldest out first."""

    def __init__(self, path=None):
        self.path, self.mem = path, None

    def _all(self):
        if self.mem is None:
            self.mem = {}
            if self.path:
                try:
                    with open(self.path, encoding="utf-8") as f:
                        d = json.load(f)
                        self.mem = d if isinstance(d, dict) else {}
                except Exception:
                    self.mem = {}
        return self.mem

    def get(self, key):
        return self._all().get(key)

    def put(self, key, value):
        d = self._all()
        d.pop(key, None)
        d[key] = value
        while len(d) > CACHE_MAX:
            d.pop(next(iter(d)))
        if self.path:
            _write_json(self.path, d)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def settings_of(server_or_engine):
    """D-436: what of the engine's settings changes an answer (seed, temperature, top_p... = `sampling` / Server.extra), as a
    canonical string for the cache keys. "" when nothing is set (the keys of before stay the same: no rewrite for nothing)."""
    e = server_or_engine
    got = getattr(e, "extra", None) if not isinstance(e, dict) else e.get("sampling")
    return canonical(got) if got else ""


def cache_key(parts):
    return "llm:" + hashlib.sha256(canonical(parts).encode("utf-8")).hexdigest()[:32]


# ---------------------------------------------------------------- files -> message parts --------------------------------------
def image_part(path, max_side=1024, max_mp=None):
    """A picture as a data URL (shrunk to max_side and JPEG'd when PIL is here). None when it cannot be read.
    D-435: max_mp (the engine's Picture MP) wins over max_side when given: 0 = as it is, else that many megapixels."""
    try:
        from PIL import Image
        im = Image.open(path)
        if max_mp is not None:
            return pil_part(im, max_mp=float(max_mp))
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=88)
        data, mime = buf.getvalue(), "image/jpeg"
    except Exception:
        mime = IMG_EXT.get(os.path.splitext(path)[1].lower())
        if not mime:
            return None
        try:
            with open(path, "rb") as f:
                data = f.read()
        except OSError:
            return None
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(data).decode("ascii")}}


def _gif_rgb(im):
    """Composite a GIF frame (palette / transparency) onto black and return RGB PIL.Image."""
    from PIL import Image
    rgba = im.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
    return Image.alpha_composite(bg, rgba).convert("RGB")


def _video_frames_gif(path, count, start_s=0.0, end_s=None, max_side=768, ends=False, max_mp=0.0, at=None):
    """Decode animated GIF frames sequentially (preserving disposal/delta state) -> [image parts]."""
    try:
        from PIL import Image
    except Exception:
        return []
    try:
        with Image.open(path) as im:
            n_frames = int(getattr(im, "n_frames", 1) or 1)
            if at is not None:
                want = sorted(float(x) for x in at)
                out, last_part, t = [], None, 0.0
                for i in range(n_frames):
                    im.seek(i)
                    im.load()
                    ms = im.info.get("duration", 0)
                    d = (float(ms) / 1000.0) if (ms and float(ms) > 0) else 0.1
                    t1 = t + d
                    cur_part = None
                    while len(out) < len(want) and want[len(out)] < t1 - 1e-6:
                        if cur_part is None:
                            cur_part = pil_part(_gif_rgb(im), max_side, max_mp)
                        out.append(cur_part)
                    if cur_part is not None:
                        last_part = cur_part
                    elif len(out) < len(want) or i == n_frames - 1:
                        last_part = pil_part(_gif_rgb(im), max_side, max_mp)
                    t = t1
                    if len(out) >= len(want):
                        break
                while last_part is not None and len(out) < len(want):
                    out.append(last_part)
                return out
            d_list = []
            for i in range(n_frames):
                im.seek(i)
                ms = im.info.get("duration", 0)
                d_list.append((float(ms) / 1000.0) if (ms and float(ms) > 0) else 0.1)
            dur = sum(d_list)
            end = min(end_s if end_s is not None else dur, dur or end_s or 0)
            if count <= 0 or end <= start_s:
                return []
            if ends:
                step = dur / float(n_frames) if n_frames else 0.0
                want = spread_times(count, start_s, max(start_s, end - step))
            else:
                want = [start_s + (end - start_s) * (i + 0.5) / count for i in range(count)]
        with Image.open(path) as im:
            out, last_part, t, idx = [], None, 0.0, 0
            for i, d in enumerate(d_list):
                im.seek(i)
                im.load()
                t1 = t + d
                cur_part = None
                while idx < len(want) and want[idx] < t1 - 1e-6:
                    if cur_part is None:
                        cur_part = pil_part(_gif_rgb(im), max_side, max_mp)
                    out.append(cur_part)
                    idx += 1
                if cur_part is not None:
                    last_part = cur_part
                elif idx < len(want) or i == len(d_list) - 1:
                    last_part = pil_part(_gif_rgb(im), max_side, max_mp)
                t = t1
                if idx >= len(want):
                    break
            while last_part is not None and len(out) < len(want):
                out.append(last_part)
            return out
    except Exception:
        return []


def video_frames(path, count, start_s=0.0, end_s=None, max_side=768, ends=False, max_mp=0.0, at=None):
    """count frames spread over start_s..end_s of a clip -> [image parts]. ends=False: the middles of count equal slices (the
    Director); ends=True: first and last included, evenly in between, 1 = the middle one (the classic node, D-406). `path`
    may be a file-like (a ComfyUI VIDEO's stream). Frames are decoded in order and dropped at once: never the whole clip in
    RAM. [] without PyAV / PIL or when it cannot be read.
    at = the file's own seconds to take, growing (the Scene's ✨ of a clip tells the VLM these moments): count / ends unused,
    one part per moment, the clip's last frame for a moment past its end."""
    if isinstance(path, str) and path.lower().endswith(".gif"):
        return _video_frames_gif(path, count, start_s=start_s, end_s=end_s, max_side=max_side, ends=ends, max_mp=max_mp, at=at)
    try:
        import av
        from PIL import Image  # noqa: F401
    except Exception:
        return []
    out, last = [], None
    if at is not None:
        want = sorted(float(x) for x in at)
        try:
            with av.open(path) as c:
                for fr in c.decode(video=0):
                    if fr.time is None:
                        continue
                    last = fr
                    while len(out) < len(want) and fr.time + 1e-6 >= want[len(out)]:
                        out.append(pil_part(fr.to_image(), max_side, max_mp))
                    if len(out) >= len(want):
                        break
                while last is not None and len(out) < len(want):            # moments past the last frame: that frame
                    out.append(pil_part(last.to_image(), max_side, max_mp))
        except Exception:
            return []
        return out
    try:
        with av.open(path) as c:
            st = c.streams.video[0]
            dur = float(st.duration * st.time_base) if st.duration else float(c.duration or 0) / 1e6
            end = min(end_s if end_s is not None else dur, dur or end_s or 0)
            if count <= 0 or end <= start_s:
                return []
            if ends:
                step = 1.0 / float(st.average_rate) if st.average_rate else 0.0
                want = spread_times(count, start_s, max(start_s, end - step))
            else:
                want = [start_s + (end - start_s) * (i + 0.5) / count for i in range(count)]
            i = 0
            for fr in c.decode(video=0):
                if fr.time is None:
                    continue
                last = fr
                if fr.time + 1e-6 >= want[i]:
                    out.append(pil_part(fr.to_image(), max_side, max_mp))
                    i += 1
                    if i >= len(want):
                        break
            if last is not None and 0 < len(out) < len(want) and ends:       # the clip ended a hair early: its last frame
                out.append(pil_part(last.to_image(), max_side, max_mp))
    except Exception:
        return []
    return out


def pil_part(im, max_side=0, max_mp=0.0, quality=88):
    """A PIL picture -> an image part (JPEG data URL), shrunk to max_side px and / or max_mp megapixels (0 = as it is)."""
    im = im.convert("RGB")
    w, h = im.size
    nw, nh = fit_mp(w, h, max_mp)
    if max_side and max(nw, nh) > max_side:
        k = max_side / float(max(nw, nh))
        nw, nh = max(1, round(nw * k)), max(1, round(nh * k))
    if (nw, nh) != (w, h):
        im = im.resize((nw, nh))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")}}


def sound_part(path):
    """A WAV / MP3 file as input_audio. None for other formats (not converted here)."""
    fmt = AUD_EXT.get(os.path.splitext(path or "")[1].lower())
    if not fmt:
        return None
    try:
        with open(path, "rb") as f:
            return audio_part(f.read(), fmt)
    except OSError:
        return None


# ---------------------------------------------------------------- what the LLM gets ------------------------------------------
def _cast(project):
    return {c["id"]: c for c in project.get("cast") or []}


def _file_of(item, k, by_id):
    """The file behind a reference: a person's k-th picture, else the item's own file."""
    if not item:
        return None
    if item.get("kind") == "person":
        imgs = item.get("images") or []
        img = by_id.get(imgs[(k or 1) - 1]) if 0 < (k or 1) <= len(imgs) else None
        return (img or {}).get("file")
    return item.get("file")


def _hash_of(item, k, by_id):
    if not item:
        return None
    if item.get("kind") == "person":
        imgs = item.get("images") or []
        return _hash_of(by_id.get(imgs[(k or 1) - 1]) if 0 < (k or 1) <= len(imgs) else None, None, by_id)
    return item.get("hash") or f"nohash:{item.get('file', '')}"


def _mmss(s):
    s = max(0.0, float(s))
    return f"{int(s // 60):02d}:{s - 60 * int(s // 60):06.3f}"


CLOCK = re.compile(r"(?<![\d:])(\d{1,2}):(\d{2}(?:\.\d{1,3})?)(?![\d:])")


def shift_times(text, drop_s, end_s):
    """D-467: the ✨ times the scene's part of the track from its start (MM:SS.mmm); the video starts drop_s earlier (the head
    that gets cut). -> (the text with every MM:SS.mmm moved by drop_s, [the moved times inside the video, growing, once])."""
    got = []

    def mv(m):
        x = int(m.group(1)) * 60 + float(m.group(2)) + float(drop_s or 0.0)
        if x <= float(end_s) + 1e-6:
            got.append(round(x, 3))
        return _mmss(x)
    out = CLOCK.sub(mv, str(text or ""))
    return out, sorted(set(got))


# D-538: `#Name [ ... ]` = the person's sound action. Inside: "quotes" = a line in HER voice, an @tag = that sound comes from her,
# any other words = a non-verbal vocal sound (growl, laugh, scream) in her voice sample. Quotes may hold a `]`.
_BRACKET = r"\[((?:\"[^\"]*\"|\u201c[^\u201d]*\u201d|[^\]])*)\]"
_QUOTED = re.compile(r"\"([^\"]*)\"|\u201c([^\u201d]*)\u201d")
_ATTAG = re.compile(r"(?<![\w@<])@([A-Za-z_][\w-]*)")
_IMG_TAG = re.compile(r"(?<![\w@<])@img_\d+(?![\w-])", re.I)


def flat_hash_quotes(text):
    """D-620 (her Snappy of 21/11: a closed line that wraps, `#Snappy ["... shout,\nHere comes ..."]`): inside a `#Name [ .. ]`
    block a quote's line breaks become one space, so every reader that counts lines one row at a time sees the whole line.
    Only inside the brackets: a stray quote elsewhere still never swallows a paragraph. Her words stay as she wrote them."""
    def block(m):
        return _QUOTED.sub(lambda q: " ".join(q.group(0).split()) if "\n" in q.group(0) else q.group(0), m.group(0))
    return re.sub(r"#[\w.-]+\s*" + _BRACKET, block, str(text or ""), flags=re.S)


def sound_acts(text, names):
    """D-538: what each `#Name [ ... ]` asks -> {Name: {"say": [lines], "sound": [@tags], "vocal": "words"}} (merged per person)."""
    out, text = {}, flat_hash_quotes(text)                            # D-620
    for name in sorted(names, key=len, reverse=True):
        for m in re.finditer(r"#" + re.escape(name) + r"\s*" + _BRACKET, text, flags=re.I | re.S):
            inner = m.group(1)
            say = [(q.group(1) or q.group(2)).strip() for q in _QUOTED.finditer(inner)]
            rest = _QUOTED.sub(" ", inner)
            tags = [t for t in _ATTAG.findall(rest) if t.lower() not in {n.lower() for n in names} and not PLACE_HANDLE.match(t)]
            vocal = " ".join(_ATTAG.sub(" ", rest).split()).strip(" ,;.")
            a = out.setdefault(name, {"say": [], "sound": [], "vocal": ""})
            a["say"] += [x for x in say if x]
            a["sound"] += ["@" + t for t in tags if "@" + t not in a["sound"]]
            a["vocal"] = (a["vocal"] + "; " + vocal).strip("; ") if vocal else a["vocal"]
    return out


# D-621 (her rule 21/11: one outfit per Character card; a second outfit = a second card): the scene uses the card's ONE
# description + the notes she writes next to each photo. No new vision per selected-photo subset (it rewrote the outfit scene
# by scene). True = the old D-5xx behaviour, kept only to switch back.
SCENE_LOOKS = False
HASH_AMBIENT = True     # D-542: `#img_N [..]` / `#scene [..]` = the place's background sound or music. False = left as text
SCENE_HASH = "scene"    # the whole scene, with or without a picture of the place
PLACE_HANDLE = re.compile(r"^@?img_\d+$", re.I)    # a picture of the Scene's own drawers (director_scene.SCENE_TAG)
AUDIO_HANDLE = re.compile(r"^@audio_\d+$", re.I)    # a sound of the Scene's audio drawer


def ambient_places(at_tags):
    """D-542: the places `#` may name in this scene -> ["scene", "img_1", ...] (the Scene's own pictures, never a person's)."""
    return [SCENE_HASH] + sorted({a.lstrip("@").lower() for a in (at_tags or {}) if PLACE_HANDLE.match(a)},
                                 key=lambda x: int(re.search(r"\d+", x).group()))


def ambient_acts(text, places):
    """D-542: every `#place [ ... ]` -> [{"place": "@img_1" | None (the whole scene), "words": "...", "sound": [@tags]}].
    Quotes inside are description (a song title, a sign), never a spoken line."""
    out = []
    if not HASH_AMBIENT:
        return out
    for m in re.finditer(r"(?<![\w#<&])#(" + "|".join(re.escape(p) for p in sorted(places, key=len, reverse=True)) +
                         r")(?![\w-])\s*" + _BRACKET, text, flags=re.I | re.S):
        inner = _QUOTED.sub(lambda q: " " + (q.group(1) or q.group(2) or "") + " ", m.group(2))
        tags = ["@" + t for t in _ATTAG.findall(inner)]
        words = " ".join(_ATTAG.sub(" ", inner).split()).strip(" ,;.")
        place = None if m.group(1).lower() == SCENE_HASH else "@" + m.group(1).lower()
        out.append({"place": place, "words": words, "sound": tags})
    return out


def ambient_marks(text, places):
    """D-542: the `#place [..]` taken out of the request (they go to the writer as SOUND ambient rows, not as people's lines):
    `#img_1 [..]` -> `@img_1` (the picture stays named), `#scene [..]` -> nothing. Same with no brackets."""
    if not HASH_AMBIENT:
        return text
    alt = "|".join(re.escape(p) for p in sorted(places, key=len, reverse=True))

    def one(m):
        return "" if m.group(1).lower() == SCENE_HASH else "@" + m.group(1)
    text = "\n".join(x for x in text.split("\n") if not re.fullmatch(r"\s*#" + SCENE_HASH + r"\s*\[\s*\]\s*", x, flags=re.I))   # emptied: no blank line
    text = re.sub(r"(?<![\w#<&])#(" + alt + r")(?![\w-])\s*" + _BRACKET, one, text, flags=re.I | re.S)
    text = re.sub(r"(?<![\w#<&])#(" + alt + r")(?![\w-])", one, text, flags=re.I)
    return re.sub(r"[ \t]{2,}", " ", text)


def ambient_rows(acts, music_words=None):
    """D-542: the writer's rows, one per `#place [..]`: where it plays, what it is, which layer of the video model it fills."""
    rows = []
    for a in acts:
        where = "the place " + a["place"] if a["place"] else "the whole scene"
        what = "; ".join(x for x in (a["words"], ("the scene track " + " ".join(a["sound"]) + " is this background") if a["sound"] else "") if x)
        if not what:
            continue
        musical = bool(music_words and music_words.search(a["words"] or ""))
        layer = ("it is the audience-only score (non_diegetic_music), not heard by the people" if musical else
                 "it is the ambience of the place (overall_soundscape)")
        rows.append(f"SOUND ambient ({where}): {what}. It plays from the first frame to the last; nobody in the scene makes "
                    f"it; {layer}. Write it in English.")
    return rows


def image_binds(text, names, at_tags):
    """D-651: `#Name [@img_N]` binds the scene's picture N to that person -> {"<Picture N>": Name}. Not a sound: the text of the
    scene stays her description. A name not in the scene or a tag that is not one of the scene's pictures is ignored."""
    out = {}
    for name in names:
        for m in re.finditer(r"#" + re.escape(name) + r"\s*" + _BRACKET, str(text or ""), flags=re.I | re.S):
            for t in _ATTAG.findall(_QUOTED.sub(" ", m.group(1))):
                if PLACE_HANDLE.match(t) and "@" + t.lower() in at_tags:
                    out.setdefault(at_tags["@" + t.lower()], name)
    return out


def hash_tags(text):
    """D-565 (her rule): the @tags used INSIDE any `#Name [ .. ]` / `#scene [ .. ]` block -> {"@audio_1", ...} (lower case).
    A file named there is a sound of THAT scene (a fart, a barrel falling): it never flows on to the next scene as its track."""
    got = set()
    for m in re.finditer(r"#[\w.-]+\s*" + _BRACKET, str(text or ""), flags=re.S):
        got.update(t.lower() for t in re.findall(r"@[\w.-]+", _QUOTED.sub(" ", m.group(1))))
    return got


FILE_TIME = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:s|sec|secs|seconds?)\b", re.I)   # D-572: "at 1.25 s" in a ✨ = the FILE's clock
def fx_rule(tag, hit_s=None):
    """D-572: what the writer must do with an effect the code placed at hit_s (one moment, one sound). No hit_s (a scene's
    second or third effect): the writer picks the moment from the story."""
    hit = _mmss(float(hit_s)) if hit_s is not None else "MM:SS.mmm"
    when = (f"The code places it so it is heard ONCE, at {hit} on this video's clock" if hit_s is not None
            else "It is heard ONCE, at the moment the story puts it, on this video's clock")
    return (f"{when}: that is the moment of the action that makes "
            f"it (\"At {hit}, ...\"). The supplied file IS that sound and the code writes its sentences: you write the gesture, "
            "the reaction and the time, and no word for the sound itself in any field (neither what it is nor how it is heard). "
            f"Write {tag}: partially_copy in retention_analysis; name {tag} once, in "
            f"the [Shot N]{f' at {hit}' if hit_s is not None else ''}, inside the sentence of the action that makes it (a sentence of its own: who does it, a verb for the movement, then {tag}; never the person followed straight by {tag}); it is not music.")


FX_GAP_S = 0.3          # D-572: a breath between the end of the line and the effect
LINE_LEAD_S = 0.5       # D-727: after a Last frame, no line before this (At 00:00.042 = a stray bit of voice on the cut)
FX_WORDS_PER_S = 3.0    # D-572: the lines before an effect at an acted pace (a smug line is slower than WORDS_PER_S)


def lead_before(text, tag):
    """D-572 (her scene 2: "Are you jealous..." then `#huudis [.. @audio_1]`, the file's fart landed over the line): the seconds of
    speech the REQUEST puts BEFORE the first `#..[..]` that names `tag` (every quoted line before it, at WORDS_PER_S, at least
    half a second each). None when no `#` block names the tag (the effect has no place in the story: placed as before)."""
    text, tag = flat_hash_quotes(text), str(tag or "").lower()
    if not tag:
        return None
    for m in re.finditer(r"#[\w.-]+\s*" + _BRACKET, text, flags=re.S):
        inner = m.group(1)
        bare = _QUOTED.sub(lambda q: " " * len(q.group(0)), inner)          # a tag inside a line is a word, not the sound
        hit = next((t for t in re.finditer(r"@[\w.-]+", bare) if t.group(0).lower() == tag), None)
        if hit is None:
            continue
        before = text[:m.start(1) + hit.start()]
        said = [q[0][1:-1] for q in QUOTE.finditer(before)]
        return round(sum(max(0.5, len(_words(x).split()) / FX_WORDS_PER_S) for x in said if _words(x)), 3)
    return None


def sound_marks(text, names):
    """D-533 (her format): `@Name` = an action, `#Name` = an action that makes SOUND (a line, a growl, a fart on a sound file).
    The writer and the checks only know @Name, so #Name becomes @Name here and the set of who makes sound is kept.
    D-538: `#Name [ "line" growls @audio_1 ]` becomes `@Name: "line"` + `@Name growls @audio_1` (one per line)."""
    sounders = set()
    text = flat_hash_quotes(text)                                     # D-620: a line that wraps is still one line
    for name in sorted(names, key=len, reverse=True):
        def one(m, name=name):
            inner = m.group(1)
            lines = ["@%s: \"%s\"" % (name, (q.group(1) or q.group(2)).strip()) for q in _QUOTED.finditer(inner) if (q.group(1) or q.group(2)).strip()]
            rest = " ".join(_QUOTED.sub(" ", inner).split()).strip(" ,;.")
            bare = " ".join(_IMG_TAG.sub(" ", rest).split()).strip(" ,;.")      # D-651: a picture bound to her makes no sound
            if rest and not bare and not lines:
                binds.append(name)
                return "@" + name
            if bare:
                lines.append("@%s %s" % (name, bare))
            return "\n".join(lines) or "@" + name
        binds = []
        text, n = re.subn(r"#" + re.escape(name) + r"\s*" + _BRACKET, one, text, flags=re.I | re.S)
        n -= binds.count(name)
        text, n2 = re.subn(r"#" + re.escape(name) + r"(?![\w])", "@" + name, text, flags=re.I)
        if n or n2:
            sounders.add(name)
    return text, sounders


def _request_of(scene):
    v = scene["values"].get("prompt")
    return (v.get("text", "") if isinstance(v, dict) else str(v or "")).strip()


def speakers(project, scene, refs):
    """S1, S2... = the people of this scene in Cast order of appearance (a person's picture, or her voice). The code assigns them."""
    by_id, out = _cast(project), []
    voice_of = {c.get("voice"): c["id"] for c in by_id.values() if actor(c) and c.get("voice")}
    for r in refs:
        if actor(by_id.get(r.get("ref"))):
            pid = r.get("ref")
        elif r["role"] == "voice" or r.get("ref") in voice_of:           # D-416: any person's voice makes her a speaker
            pid = voice_of.get(r.get("ref"))
        else:
            pid = None
        if pid and pid not in out:
            out.append(pid)
    seg = next((x for x in project.get("segments") or [] if x.get("uid") == scene.get("uid")), {})
    out.extend(pid for pid in seg.get("who") or [] if actor(by_id.get(pid)) and pid not in out)
    return [(f"S{i}", by_id[p]["name"], p) for i, p in enumerate(out, 1)]


# D-740: what a Subject that does not act is in the scene (a Creature acts: it is a person of the scene)
ROLE_OF = {"Cloth": "an outfit worn in the scene", "Item": "a prop of the scene", "Background": "the background environment of the scene",
           "Style": "the visual and artistic style of the scene"}
# D-771: her focus on a still joins the question. Asked to come first, it took the place of her whole outfit.
HER_FOCUS = "Add this to everything asked above, leaving none of it out. Where the two differ, this wins."
# A Style lit in a scene: how the whole picture is rendered, never what its photos show (one text for the video and the still writer)
STYLE_RULE = ("A style subject governs only how the whole picture is rendered: its medium, texture, palette and light apply in one "
              "consistent way to every person, object and place of the scene alike. What its reference photos depict is not part "
              "of the scene: none of their people, objects or composition is copied into it.")


# D-743: a Background with 2+ photos lit in a scene: they are angles of one place (H3's full_ref 2.1: what each source gives)
VIEWS_RULE = ("The selected photos of a background are views of one same place from different angles: an element named in two "
              "views is the same point where they join in space. The camera shows only what falls inside its current angle")
VIDEO_VIEWS_RULE = (VIEWS_RULE + ", and "
              "turning around a subject reveals the opposite side of the room step by step; the photo references stay out of the "
              "[Shot] timeline.")


# D-578: the Character's M / F. Said first, whatever she looks like: the writer's pronouns and the voice's key follow it
SEX_LINE = {"M": " Sex: male, ALWAYS he / him / his, whatever he looks like.",
            "F": " Sex: female, ALWAYS she / her, whatever she looks like."}


def sex_of(b):
    """D-578: {name lower: "m" / "f"} of the Characters whose M / F is set (the brief's `sexes`)."""
    return {k: v for k, v in (b.get("sexes") or {}).items() if v in ("m", "f")}


def _about(person, *, visual=True, voice=True):
    """Keep visual identity and voice guidance separate when projecting a Character into a scene."""
    out = SEX_LINE.get(str(person.get("sex") or "").upper(), "")
    for key, label in (("description", "Who"), ("look_note", "Look"), ("voice_note", "Voice" if person.get("subject_type", "Character") in ACTORS else "Sound")):
        if (key == "voice_note" and not voice) or (key != "voice_note" and not visual):
            continue
        v = str(person.get(key) or "").strip()
        if key == "look_note":
            # D-605: a ✨ of his photos said "a young woman ... she" right after "Sex: male": the writer got two orders. Only the
            # look (one person, by its nature); her "Who" may name others ("he teases Succubus about her skirt")
            v = sex_words(v, str(person.get("sex") or "").lower())
        if v:
            out += f" {label}: {v}" + ("" if v[-1] in ".!?" else ".")
    return out


def views_text(items):
    """D-743: a Background's photos described one by one -> one text, each view after its photo's @tag (one photo: its text)."""
    if len(items) == 1:
        return items[0]["view"]
    return " ".join(f"{str(it.get('tag') or '').lower()}: {it['view']}" for it in items)


def speaks_of(label, text):
    """Do these words share one of her label's (3+ letters, not "the")? A label with no such word says nothing: yes."""
    words = [w for w in re.findall(r"[^\W\d_]{3,}", str(label or "").lower()) if w != "the"]
    return not words or any(re.search(r"\b" + re.escape(w) + r"\b", str(text or "").lower()) for w in words)


def _defined(item):
    """_plain for a definition line: without a listen that only the writer reads."""
    return _plain({**(item or {}), "seen": ""} if (item or {}).get("seen_for_writer") else item)


def _desc(item):
    """D-424: what she wrote on a scene's file and what the Scene's engine saw in it: " — her note. Seen: ..." ("" when none)."""
    note = str((item or {}).get("note") or "").strip().rstrip(".")
    seen = str((item or {}).get("seen") or "").strip().rstrip(".")
    tag = str((item or {}).get("tag") or "") if (item or {}).get("kind") != "person" else ""
    return (f" ({tag})" if tag else "") + (f" — {note}" if note else "") + (f". Seen: {seen}" if seen else "")


def _plain(item):
    """_desc without its (@tag): for a place that already wraps it in brackets."""
    return re.sub(r"^ \([^)]*\)", "", _desc(item)).strip(" —.")


def _said(person, k, by_id):
    """D-421: what she wrote on this picture of the drawer, with its @tag (her texts may name it): " (@Anna_img_1) — her face"."""
    imgs = person.get("images") or []
    img = by_id.get(imgs[k - 1]) if 0 < k <= len(imgs) else None
    if not img:
        return ""
    tag, note = str(img.get("tag") or ""), str(img.get("note") or "").strip().rstrip(".")
    return (f" ({tag})" if tag else "") + (f" — {note}" if note else "")


def subject_slots(b):
    """Build stable subject IDs from this scene's speakers, people and reference pictures."""
    people = list(b.get("people") or [])
    speaker_names = b.get("speaker_names") or {}
    sx_by_name = {str(name).lower(): sx for sx, name in speaker_names.items()}
    picture_rows = []
    for tag, owner in (b.get("owners") or {}).items():
        if (b.get("tags") or {}).get(tag) != "reference":
            continue
        number = re.search(r"\d+", tag)
        num = int(number.group()) if number else 0
        alias = next((a for a, t in (b.get("at_tags") or {}).items() if t == tag), "")
        picture_rows.append({"tag": tag, "n": num, "owner": owner, "at": alias,
                             "note": (b.get("picture_notes") or {}).get(tag, ""),
                             "state": (b.get("picture_state") or {}).get(tag, "")})

    scene_people = set(speaker_names.values())
    scene_people.update(x.get("who", "") for x in b.get("voices") or [])
    scene_people.update(x.get("owner", "") for x in picture_rows if x.get("owner"))
    scene_people.update(b.get("bare") or [])
    ordered = []
    for sx, name in sorted(speaker_names.items(), key=lambda x: int(re.search(r"\d+", x[0]).group())):
        if name and name not in ordered:
            ordered.append(name)
    ordered.extend(name for name in people if name in scene_people and name not in ordered)

    slots, subject_of = [], {}
    for name in ordered:
        sx = sx_by_name.get(name.lower(), "")
        pics = [p for p in picture_rows if str(p.get("owner") or "").lower() == name.lower()]
        voice = next((v for v in b.get("voices") or [] if str(v.get("who") or "").lower() == name.lower()), None)
        slot = {"at": "@" + name, "name": name, "kind": "person", "n": len(slots) + 1, "sx": sx,
                "pics": pics, "voice": voice,
                "about": (b.get("person_notes") or {}).get(name.lower(), "")}
        slots.append(slot)
        subject_of[name.lower()] = slot

    for name, kind in (b.get("props") or {}).items():          # D-740: a Cloth / Item / Background of the scene: never a person
        pics = [p for p in picture_rows if str(p.get("owner") or "").lower() == name.lower()]
        sound = next((v for v in b.get("sounds") or [] if str(v.get("who") or "").lower() == name.lower()), None)
        slot = {"at": "@" + name, "name": name, "kind": kind.lower(), "n": len(slots) + 1, "sx": "",
                "pics": pics, "voice": None, "sound": sound,
                "about": (b.get("person_notes") or {}).get(name.lower(), "")}
        slots.append(slot)
        subject_of[name.lower()] = slot

    place_rows = [p for p in picture_rows if not p.get("owner") and p.get("at")]
    for p in sorted(place_rows, key=lambda x: x.get("n", 0)):
        alias = p["at"]
        slot = {"at": alias, "name": alias[1:], "kind": "place", "n": len(slots) + 1, "sx": "",
                "pics": [p], "voice": None}
        slots.append(slot)
        subject_of[alias.lower()] = slot

    return slots


_MOUTHS = ("Its voice is already in the track: nobody says or sings it aloud. Whoever the REQUEST shows speaking or singing "
           "moves their lips in time with it.")


def _song_heard(item, song, drop_s=0.0, render_s=None):
    """The ✨'s words about the track, in brackets. It hears the whole file: for a part of it, its "ending with..." became an
    ending of the video, so they are left out. Track slices already heard only this scene's cut: keep them and shift times."""
    if item.get("from_track"):
        heard = _plain(item).strip()
        heard = FILE_TIME.sub("its moment", heard).strip()
        if drop_s or render_s is not None:
            heard, _ = shift_times(heard, drop_s, render_s if render_s is not None else 1e9)
        else:
            heard = CLOCK.sub("its moment", heard).strip()
        return f" ({heard})" if heard else ""
    heard = _plain(item if song["whole"] else {**item, "seen": ""})
    heard = FILE_TIME.sub("its moment", CLOCK.sub("its moment", heard)).strip()
    return f" ({heard})" if heard else ""


def brief(profile, project, scene, *, hears=False, read=None, max_images=12, offset=(0, 0), send=True, protocol=False,
          continued_cloths=()):
    """One scene's question -> {n, header, timing, format, request, parts[], tags{}, speakers[], fmt, media[]}.
    read(name) -> real path or None (the node passes the input folder's reader; tests pass their own).
    offset = (images, audios) already attached before this scene (whole film: one call, one numbering).
    send=False (D-422, the default of the Director): no file goes to the writer — the header still lists every tag with what the
    Character says of it (her notes, the ✨), so even a text-only model knows what each picture / voice is.
    continued_cloths = the Cloth names this joined scene goes on wearing from the scene before (D-746)."""
    if not getattr(profile, "CAPS", {}).get("time", True):
        import director_image
        return director_image.brief(profile, project, scene, read=read, max_images=max_images, offset=offset, send=send)
    by_id, read = _cast(project), read or (lambda f: None)
    refs, untagged, t, fmt = profile.refs(scene), profile.untagged(scene), profile.timing(scene), profile.prompt_format(scene)
    spk = speakers(project, scene, refs)
    sx = {pid: s for s, _, pid in spk}
    voice_of = {c.get("voice"): c for c in by_id.values() if actor(c) and c.get("voice")}
    sound_of = {v: c for c in by_id.values() if c.get("kind") == "person" and not actor(c) for v in c.get("voices") or []}
    lines, parts, media, tags, told, voices, sounds = ["ATTACHMENTS, in this exact order:"], [], [], {}, set(), [], []
    picture_state = {}
    owners = {}                                        # D-464 (L13): picture tag -> whose it is (a Character's name, or None)
    picture_notes = {}
    img_n, aud_n = offset
    budget = max(0, int(max_images) - img_n) if send else 0
    hears = hears and send
    pics = [r for r in refs if r["kind"] == "image"]
    # D-490 (her scene 3: Monstah 2 photos on of 3, "photo 1 of 3" in the header = the writer gave her 3 and the corridor slid to
    # <Picture 10>): a person's count is the photos THIS scene sends, never her drawer
    sent_of = {}
    for r in pics:
        if r["role"] not in ("first_frame", "last_frame", "anchor_first"):
            sent_of.setdefault(r.get("ref"), []).append(r["tag"])
    vids = [r for r in refs if r["kind"] == "video"]
    auds = [r for r in refs if r["kind"] == "audio"]
    trk = next((r for r in auds if r["role"] == "track"), None)

    def name(r):
        it = by_id.get(r.get("ref")) or {}
        return it.get("name") or "?"

    def lit(c):
        """D-743 / D-765: any Subject with 2+ photos in Each photo (`view`s): its look = the views of the photos THIS scene sends."""
        imgs = c.get("images") or []
        n = len(imgs) + len(c.get("images_off") or [])
        if n < 2 or not any((by_id.get(i) or {}).get("view") for i in imgs):
            return None
        k = [int(r.get("k") or 1) for r in pics if r.get("ref") == c.get("id")]
        its = [by_id.get(imgs[x - 1]) or {} for x in k if 0 < x <= len(imgs)]
        return views_text([it for it in its if it.get("view")])

    bound = image_binds(_request_of(scene), [nm for _, nm, _ in spk], _at_tags(refs, by_id))      # D-651
    for r in pics:
        it, tag = by_id.get(r.get("ref")), r["tag"]
        tags[tag] = r["role"]
        owners[tag] = (it or {}).get("name") if (it or {}).get("kind") == "person" else bound.get(tag)
        picture_item = it or {}
        if picture_item.get("kind") == "person":
            images = picture_item.get("images") or []
            k = int(r.get("k") or 1)
            picture_item = by_id.get(images[k - 1]) or picture_item if 0 < k <= len(images) else picture_item
        picture_notes[tag] = str(picture_item.get("note") or "").strip()
        if r["role"] == "anchor_first":
            lines.append(f"{tag}: the last frame of scene {scene['n'] - 1} (the video starts from it; not rendered yet, so not "
                         f"attached). Use {tag} standalone, as the first frame of [Shot 1].")
            continue
        path = read(_file_of(it, r.get("k"), by_id))
        part = image_part(path) if (path and budget > 0) else None
        if part:
            img_n += 1
            budget -= 1
            parts.append(part)
            media.append(_hash_of(it, r.get("k"), by_id))
            head = f"Image {img_n} = {tag}"
            picture_state[tag] = "attached"
        else:
            why = "described in words" if not send else "over the picture limit" if path and budget <= 0 else "file not readable here"
            head = f"{tag} (not attached: {why})"
            picture_state[tag] = f"not attached: {why}"
        if r["role"] in ("first_frame", "last_frame"):
            which = "first frame of [Shot 1]" if r["role"] == "first_frame" else "last frame of the final shot"
            lines.append(f"{head}: \"{name(r)}\"{_desc(it)}, the {which}. Use {tag} standalone (not inside a <Subject>).")
        elif (it or {}).get("kind") == "person":
            mine = sent_of.get(r.get("ref")) or [tag]
            k = r.get("k") or 1
            lines.append(f"{head}: {it['name']} (character), photo {mine.index(tag) + 1} of {len(mine)} in this scene"
                         f"{_said(it, k, by_id)}. Use it inside <Subject> for {it['name']}, not as a standalone picture."
                         + (_about(it if lit(it) is None else {**it, "look_note": lit(it)}) if it["id"] not in told else ""))
            told.add(it["id"])
        else:
            lines.append(f"{head}: \"{name(r)}\" (picture){_desc(it)}. Use it inside a <Subject> (a place, an object or a look).")

    per = [(by_id[ref]["name"], ts) for ref, ts in sent_of.items() if (by_id.get(ref) or {}).get("kind") == "person"]
    places = [t for t in owners if not owners[t] and tags.get(t) not in ("first_frame", "last_frame", "anchor_first")]
    pic_count = ""
    if per:
        pic_count = ("PICTURES PER SUBJECT (exactly these, no more): " + " · ".join(
            f"{nm} = {', '.join(ts)} ({len(ts)})" for nm, ts in per) + (f" · not a person = {', '.join(places)}" if places else "")
            + f". There is no <Picture N> past <Picture {max(int(t[9:-1]) for t in owners)}>.")
        lines.append(pic_count)
    for r in vids:
        tag = r["tag"]
        tags[tag] = r["role"]
        if r["role"] == "carry":
            lines.append(f"{tag}: the end of scene {r.get('upstream_n') or scene['n'] - 1} (not rendered yet: its final prompt is "
                         f"under CONTINUITY). Continuation source: \"Continue seamlessly from {tag}\".")
            continue
        it = by_id.get(r.get("ref")) or {}
        if it.get("video_alias"):
            media.append([_hash_of(it, None, by_id), it.get("in_s"), it.get("out_s"), r["role"]])
        path = read(it.get("file"))
        want = min(4, budget)
        frames = video_frames(path, want, float(it.get("in_s") or 0.0), it.get("out_s")) if (path and want > 0) else []
        if frames:
            a = img_n + 1
            img_n += len(frames)
            budget -= len(frames)
            parts.extend(frames)
            if not it.get("video_alias"):
                media.append(_hash_of(it, None, by_id))
            span = f"Images {a}-{img_n}" if len(frames) > 1 else f"Image {a}"
            lines.append(f"{span} = {tag}: \"{it.get('name', '?')}\" (clip, {len(frames)} frames spread over it){_desc(it)}."
                         + (EDIT_SOURCE if r["role"] == "edit" else ""))
        else:
            lines.append(f"{tag}: \"{it.get('name', '?')}\" (clip; frames not attached here){_desc(it)}."
                         + (EDIT_SOURCE if r["role"] == "edit" else ""))

    track_times = []
    for r in auds:
        tag = r["tag"]
        tags[tag] = r["role"]
        if r["role"] == "video_sound":
            src = next((v for v in vids if v["tag"] == r.get("of")), None)
            it = by_id.get((src or {}).get("ref")) or {}
            label = f"sound of {r.get('of')}"
            path = read(it.get("file")) if src and src["role"] != "carry" else None
            part = None                          # a clip's own sound would need decoding: described, not sent (D-405)
        elif r["role"] == "track":
            # D-466 (her rule: H3 uses a resource only if the prompt says "use <Audio N> for this"): the Scene's audio ON = a
            # named reference, reused 1:1 as the video's sound
            it = by_id.get(r.get("ref")) or {}
            path = read(it.get("file"))
            part = sound_part(path) if (hears and path) else None
            st = scene.get("soundtrack") or {}
            goes_on = (f" It CONTINUES the music of scene {st['continues']} (the first {t['drop_s']:.2f} s are the end of "
                       f"scene {st['continues']}): already playing, it does not start again (no intro, no new start of the music)."
                       if st.get("continues") else "")
            # D-467 (her idea: the writer picks the track's role from the request, the code checks it): the three official
            # markers, its own lines written by the writer; the ✨'s times (the scene's part) moved onto this video's clock
            shifted, times = shift_times(_desc(it), t["drop_s"], t["render_s"])
            track_times = [] if (st.get("sing") and not it.get("from_track")) or st.get("guide") else times   # Sync keeps its own; Track slices keep theirs; a BG reference is a NEW sound
            if st.get("guide"):
                label = (f"the scene's track{FILE_TIME.sub('its moment', CLOCK.sub('its moment', _desc(it)))}, "
                         + GUIDE_RULE.format(tag=tag).rstrip("."))
            elif st.get("hit_s") is not None:
                # D-572 (her scene 2: the ✨ said "fart at 1.25 s", the file was laid at 0.92 s, the writer put the push at 2.5 s
                # and H3 made a second fart there): an effect the code placed has ONE time on this clock; the file's own
                # times (the ✨'s) no longer describe this video, so they are not given
                hit = _mmss(float(st["hit_s"]))
                track_times = [round(float(st["hit_s"]), 3)]
                fx_desc = FILE_TIME.sub("its moment", CLOCK.sub("its moment", _desc(it)))
                label = f"the scene's SOUND EFFECT{fx_desc}. " + fx_rule(tag, st["hit_s"]).rstrip(".")
            else:
                label = (f"the scene's own audio track{shifted}, from {float(st.get('start') or 0):.2f} s of the file, cut to this "
                     f"video ({t['render_s']:.2f} s)" + (f"; its times are already on this video's clock" if times else "") +
                     f". Choose its role from the REQUEST. Normally it plays as it is: partially_copy = copied, and the scene adds dialogue, "
                     f"ambience or sounds on top (or only part of it is used); fully_copy = copied and it is the WHOLE final audio "
                     f"(nobody speaks, nothing added). reference = NOT copied, new music in its style, rhythm or timbre: only if "
                     f"the REQUEST asks for music like it. Write its line in subject_definitions, its retention line ({tag}: <marker> - reason) and "
                     f"non_diegetic_music to match, NAMING {tag} there when it is copied (H3's form: '{tag} is directly reused as the "
                     f"audience-only score', a few words of its style may follow; described without its tag = the video model "
                     f"composes NEW music); name {tag} in the [Shot N] where it plays and time the action and every "
                     "spoken line to it." + goes_on
                     + ("" if it.get("note") or it.get("seen") or part else
                        " Nothing is known of how it sounds: invent no detail of it")).rstrip(".")
        else:
            it = by_id.get(r.get("ref")) or {}
            path = read(it.get("file"))
            part = sound_part(path) if (hears and path) else None
            who = voice_of.get(r.get("ref"))
            if r["role"] == "voice" or who:                                 # D-416: Bo's voice in a sound slot is a voice too
                s = sx.get((who or {}).get("id"))
                label = (f"{who['name']}'s voice. Voice-timbre reference for {who['name']}" + (f" ({s})" if s else "")
                         if who else "a voice. Voice-timbre reference")
                if not part and who and who.get("voice_note"):
                    label += f". Not sent: her voice is \"{who['voice_note']}\""
                voices.append({"tag": tag, "sx": s or "", "note": (who or {}).get("voice_note") or "",
                               "who": (who or {}).get("name") or "a voice", "ref": r.get("ref")})
            elif r.get("ref") in sound_of:                                 # D-740: a sound of an outfit, a prop, a place: never a voice
                thing = sound_of[r["ref"]]
                label = f"{thing['name']}'s sound. Sound/ambience reference for {thing['name']} (not a voice){_desc(it)}"
                sounds.append({"tag": tag, "who": thing["name"], "ref": r.get("ref")})
            else:
                label = f"\"{it.get('name', '?')}\" (sound){_desc(it)}"
        if part:
            aud_n += 1
            parts.append(part)
            media.append(_hash_of(it, None, by_id))
            lines.append(f"Audio {aud_n} = {tag}: {label}.")
        else:
            why = "" if hears or r["role"] == "video_sound" else (" (not sent: described in words)" if not send else
                                                                   " (not sent: this model does not listen)")
            lines.append(f"{tag}: {label}.{why}")

    seg = next((g for g in project.get("segments") or [] if g.get("uid") == scene.get("uid")), {})
    bare = []
    for pid in seg.get("who") or []:                                       # D-416: the people of the scene with no picture here
        it = by_id.get(pid)
        if actor(it) and pid not in told:
            about = _about(it)
            # D-488 (her Run 15/11: Gibson's photos all off in the CAST, the writer copied scene 1's "Defined by <Picture 4>,
            # <Picture 5>, <Picture 6>" from CONTINUITY = L2 red): said as a rule, and bare_pictures() cleans what slips through
            bare.append(it["name"])
            # her (15/11): no picture can mean "seen, told in words" OR "not seen at all, but he speaks": the REQUEST decides
            nm = it["name"]
            s_id = sx.get(pid)
            # D-488c (hers, 15/11; H3's own rule: "if the same subject speaks off-screen, keep the same form and mark it as
            # off-screen"): a person with a reference (her voice) stays a <Subject>; not seen = said off-screen, no look at all
            lines.append(f"{nm} (character): in this scene WITHOUT any picture. Follow the REQUEST: if it shows {nm}, describe "
                         f"{nm} in words only (no <Picture N>"
                         + (", the <Picture N> of the scene before are not this scene's" if scene["n"] > 1 else "") + "). "
                         f"If it does not show {nm}, {nm} is NOT seen, only heard: keep {nm}'s <Subject N>, defined only as "
                         f"off-screen (no look, no clothes, no place in the frame)"
                         + (f"; {nm}'s lines are \"<Subject N> ({s_id}) says off-screen <d>...</d>\"" if s_id else "")
                         + "; the others may glance off-screen toward the voice, never turn to face a person in the frame."
                         + (f" If shown:{seen}" if (seen := _about({**it, 'voice_note': ''})) else "")
                         + (f" Voice: {it['voice_note'].strip()}" if str(it.get("voice_note") or "").strip() else ""))
    # D-467 (her Run 14/11: scene 2 "@Succubus ... laugh", the writer kept Gibson from the scene before "behind the camera" and
    # H3 made him appear out of nowhere): who is in this video is her @Names, said as a rule
    here = [by_id[x]["name"] for x in seg.get("who") or [] if actor(by_id.get(x)) and by_id[x].get("name")]
    # D-491 (her 15/11: a Character added to no scene rewrote every prompt): only someone of ANOTHER scene of the film can be
    # copied in from the scene before; a Character in no scene is never named, so the header (= the cache key) does not move
    # D-512 (her 16/11: two scenes added at the end rewrote and resampled scenes 1-3): only the people of the scenes BEFORE this one
    # and of the very next one (its opening is the writer's hint) can be copied in; a scene added further on moves no header here
    segs_all = list(project.get("segments") or [])
    me = next((i for i, g in enumerate(segs_all) if g is seg or (g.get("uid") and g.get("uid") == seg.get("uid"))), None)
    near = segs_all if me is None else segs_all[:me]
    film = {x for g in near for x in g.get("who") or []}
    gone = [c["name"] for c in by_id.values() if actor(c) and c.get("name") and c["name"] not in here
            and c["id"] in film]
    if here and gone:
        lines.append("PEOPLE IN THIS SCENE: " + ", ".join(here) + ". " + ", ".join(gone) + (" is" if len(gone) == 1 else " are")
                     + " NOT in this video (even if in the scene before): never define, name or place them, not even off-screen "
                     "or behind the camera.")
    loose = []
    for u in untagged:
        if u["role"] == "anchor":
            loose.append(f"the video starts from the last frame of scene {u['from_n']} (anchor only, no tag in the text)")
        elif u["role"] == "relay":
            loose.append(f"the video continues scene {u['from_n']} directly (latent relay, no tag in the text)")
        elif u["role"] == "soundtrack":
            # D-459: the Scene's audio IS the sound of the video: the writer fits the scene to it (before: "it plays under the
            # scene" = a prompt with not a word of it and `non_diegetic_music: N/A` over a song)
            it = by_id.get(u.get("ref")) or {}
            # D-467: the ✨ hears the scene's part (times from the start of the scene), moved onto the video's clock here
            seen_txt, _t = shift_times(_desc(it), t["drop_s"], t["render_s"])
            when = "its times are already on this video's clock"
            # D-464 (her 13/11: the same song on scene 2 restarted, and the writer wrote N/A over it = H3 silenced it)
            goes_on = (f" It CONTINUES the music of scene {u['continues']}: already playing, it does not start again (no intro, "
                       f"no new start of the music)." if u.get("continues") else "")
            loose.append(f"the scene's own audio track, from {u['start_s']:.2f} s of the track, {u['len_s']:.2f} s long: it IS the "
                         f"sound of this video and will be heard exactly as it is (never write a tag or <Audio N> for it){seen_txt}."
                         f"{goes_on} "
                         + (f"Fit the scene to it: time the action and every spoken line to what is described of it ({when}), and "
                            "describe it where it belongs — non_diegetic_music if only the audience hears it, overall_soundscape if "
                            "the characters do; never N/A for it" if it.get("note") or it.get("seen") else
                            "Nothing is known of how it sounds: invent no detail of it and no sound against it; non_diegetic_music "
                            "only says that the scene's own track plays, never N/A"))
    ro = []
    reads = [x for x in seg.get("read") or [] if not ((scene.get("effective") or {}).get("edit_sound")      # R45: no other sound
                                                      and (by_id.get(x.get("ref")) or {}).get("kind") == "sound")]
    for x in reads:                                                       # D-466: 📖 LLM only on the Scene's row
        it = by_id.get(x.get("ref")) or {}
        what = ("the scene's audio" if x.get("role") == "soundtrack" else str(x.get("role") or "file"))
        if it.get("video_alias"):
            it = {**it, "name": it["video_alias"], "tag": "", "seen": it.get("scene_seen", {}).get(str(scene["n"]), it.get("seen"))}
            what = "video"
        ro.append(f"\"{it.get('name', '?')}\" ({what}){_desc(it)}" + (f" — take from it: {x['intent']}" if x.get("intent") else ""))
    for u in untagged:
        if u["role"] == "soundtrack_read":
            it = by_id.get(u.get("ref")) or {}
            ro.append(f"\"{it.get('name', '?')}\" (the scene's audio; this mode takes no reference sound){_desc(it)}")
    if loose:
        lines.append("Not attached as tags: " + "; ".join(loose) + ".")
    if ro:
        lines.append("READ ONLY — for you, NOT sent to the video model: never write a tag for them; where they matter, say in "
                     "words what they show or how they sound: " + "; ".join(ro) + ".")
    at_tags = _at_tags(refs, by_id)
    for r in refs:
        if r["kind"] != "image" or owners.get(r["tag"]):
            continue
        if any(tag == r["tag"] for tag in at_tags.values()):
            continue
        item = by_id.get(r.get("ref")) or {}
        stem = os.path.splitext(os.path.basename(str(item.get("name") or item.get("file") or "reference")))[0]
        alias = "@" + re.sub(r"[^A-Za-z0-9_]+", "_", stem).strip("_")
        if alias != "@":
            at_tags[alias.lower()] = r["tag"]
    for r in auds:
        if r["role"] in ("voice", "track") or any(tag == r["tag"] for tag in at_tags.values()):
            continue
        item = by_id.get(r.get("ref")) or {}
        stem = os.path.splitext(os.path.basename(str(item.get("name") or item.get("file") or "audio")))[0]
        alias = "@" + re.sub(r"[^A-Za-z0-9_]+", "_", stem).strip("_")
        if alias != "@":
            at_tags[alias.lower()] = r["tag"]
    song, own_tag = None, ""
    st = scene.get("soundtrack") or {}
    locked = bool(st.get("lock")) and not st.get("tag")    # Sync with a First frame: the track has no <Audio N>
    if (trk or locked) and st.get("sing"):
        own_tag = str((by_id.get(st.get("ref")) or {}).get("tag") or "").lower()
        start = float(st.get("start") or 0.0)
        end_s, total = start + t["keep_s"], st.get("song_s")
        ends = total is not None and end_s >= float(total) - 0.1
        song = {"whole": ends and start <= 1e-6,
                "ends_at": round(float(total) - start + t["drop_s"], 3) if ends else None}
    slot_basis = {"people": [c["name"] for c in by_id.values() if actor(c) and c.get("name")],
                  "speaker_names": {s: nm for s, nm, _ in spk}, "owners": owners, "tags": tags,
                  "at_tags": at_tags, "picture_notes": picture_notes, "picture_state": picture_state,
                  "voices": voices, "bare": bare, "sounds": sounds,
                  "props": {by_id[x]["name"]: by_id[x]["subject_type"] for x in seg.get("who") or []
                            if by_id.get(x, {}).get("kind") == "person" and not actor(by_id[x]) and not video_subject(by_id[x]) and by_id[x].get("name")},
                  "person_notes": {str(c.get("name") or "").lower(): _about(
                                       c if lit(c) is None else {**c, "look_note": lit(c)}, visual=c.get("id") in sent_of,
                                       voice=any(v.get("who") == c.get("name") for v in voices + sounds)) for c in by_id.values()
                                   if c.get("kind") == "person" and c.get("name")},
                  "absent": gone if here or seg.get("cast_nobody") else []}
    scoped_names = {c["name"].lower() for c in by_id.values() if c.get("kind") == "person" and c.get("name") and lit(c)}
    for person in (c for c in by_id.values() if c.get("kind") == "person"):
        selected = [person["images"][int(r.get("k") or 1) - 1] for r in pics
                    if r.get("ref") == person["id"] and 0 < int(r.get("k") or 1) <= len(person.get("images") or [])]
        scoped = (person.get("scene_looks") or {}).get(canonical(selected)) if SCENE_LOOKS else None   # D-621
        if scoped:
            name_key = person["name"].lower()
            slot_basis["person_notes"][name_key] = _about(
                {**person, "description": "", "look_note": scoped},
                voice=any(v.get("who") == person["name"] for v in voices))
            scoped_names.add(name_key)
    slots = subject_slots(slot_basis)
    lines = ["SCENE REFERENCES — use only the @Names below; the code assigns the video references."]
    fixed = [(c["name"], str(c.get("sex") or "").upper()) for c in by_id.values()
             if c.get("kind") == "person" and c.get("name") and str(c.get("sex") or "").upper() in ("M", "F")
             and any(sl.get("name") == c["name"] for sl in slots)]
    if fixed:
        # D-578: her M / F, one line the writer cannot miss: every pronoun of these people, in every field, whatever they look like
        lines.append("PRONOUNS (fixed by the user, never change them, whatever the pictures show): " + "; ".join(
            f"@{nm} = {'he / him / his' if sx == 'M' else 'she / her'}" for nm, sx in fixed)
            + ". Never 'they' for one person (it reads as two or more).")   # D-579: no "name them" cage (the official guide uses pronouns)
    lines.append("GLOBAL IDENTITY is background context, not evidence that excluded references are active. "
                 "Only the selected photos below support visual details in this scene. Their individual notes guide which "
                 "view or feature to use. Do not import a pose, costume or view from an excluded photo. "
                 "Voice guidance applies only where a voice reference is active. The REQUEST decides who is visible or off-screen; "
                 "no photos alone does not mean off-screen, and an active voice alone does not require dialogue.")
    if any(slot["kind"] == "cloth" for slot in slots):
        lines.append("When a person wears a Cloth subject in this scene, those garments replace the clothes shown in that person's base photos.")
        kept = [slot["at"] for slot in slots if slot["kind"] == "cloth" and slot["name"] in continued_cloths]
        if kept:
            # D-746 (her kitchen scene 5: the worn Cloth written as attribute_transfer on a Latent relay = H3 redid body and room)
            lines.append(f"{', '.join(kept)} {'is' if len(kept) == 1 else 'are'} already worn at the end of the scene before: the "
                         "carried frames show those garments on, so they go on unchanged (fully_preserved in retention_analysis). "
                         "Writing them as a change of clothes applied now (attribute_transfer) tells the video model to dress the "
                         "person again from scratch, and it regenerates the body and the room instead of continuing them.")
    if any(slot["kind"] == "style" for slot in slots):
        lines.append(STYLE_RULE)
    for slot in slots:
        total = len(slot["pics"])
        photos = ", ".join(f"{p['at'] or f'photo {i + 1}'} (photo {i + 1} of {total}"
                            + (f"; {p['note']}" if p.get("note") else "")
                            + (f"; {p['state']}" if p.get("state") and p["state"] != "attached" else "") + ")"
                            for i, p in enumerate(slot["pics"]))
        voice = "yes" if slot.get("voice") or slot.get("sound") else "no"
        role = next((r for k, r in ROLE_OF.items() if k.lower() == slot["kind"]), "")
        lines.append(f"{slot['at']}: {slot['kind']}{' (' + role + ', not a person: it never acts or speaks)' if role else ''}; "
                     f"photos: {photos or 'none'}; {'sound' if role else 'voice'} reference: {voice}."
                     + (f" {'SELECTED PHOTO DESCRIPTION' if slot['name'].lower() in scoped_names else 'GLOBAL IDENTITY'}: "
                        + slot['about'] if slot.get("about") else ""))
        if slot["kind"] == "person" and not slot["pics"]:
            lines.append(f"{slot['at']} has no reference photos in this scene; if visible, describe only what the REQUEST shows; "
                         "if not visible, keep the person off-screen and do not invent an appearance.")
    if any(slot["kind"] == "background" and len(slot["pics"]) > 1 for slot in slots):
        lines.append(VIDEO_VIEWS_RULE)
    if slot_basis["absent"]:
        lines.append(", ".join("@" + name for name in slot_basis["absent"]) +
                     " are not in this scene; do not define or mention them, even off-screen.")
    if ro:
        lines.append("READ ONLY — for you, NOT sent to the video model: never write a name or reference for these; describe them in words "
                     "only where relevant: " + "; ".join(ro) + ".")
    if song and locked:
        track_item = by_id.get(st.get("ref")) or {}
        if track_item.get("from_track") and not track_times:
            _, track_times = shift_times(_desc(track_item), t["drop_s"], t["render_s"])
        heard = _song_heard(track_item, song, t["drop_s"], t["render_s"])
        lines.append("THE TRACK" + heard + " is the sound of this video, already fixed. It has no @Name: never name or tag it. "
                     + _MOUTHS + " Nothing else is heard: no other music, voice or sound, whatever happens in the picture.")
    if trk:
        track_item = by_id.get(trk.get("ref")) or {}
        track_alias = next((a for a, tag in slot_basis["at_tags"].items() if tag == trk["tag"]), str(track_item.get("tag") or ""))
        details = _plain(track_item)
        source = (f", from {float((scene.get('soundtrack') or {}).get('start') or 0):.2f} s of the file" if trk else "")
        unknown = (" Nothing is known of how it sounds: invent no detail of it; never N/A." if not track_item.get("note")
                   and not track_item.get("seen") else "")
        hit_s = (scene.get("soundtrack") or {}).get("hit_s")
        if song:
            lines.append(f"{track_alias}: the TRACK of this scene" + _song_heard(track_item, song, t["drop_s"], t["render_s"]) + ", copied as it is into the "
                         "video's sound. " + _MOUTHS + " Nothing else is heard: no other music, voice or sound, whatever happens in "
                         "the picture. Name it in the shot where it plays.")
        elif (scene.get("soundtrack") or {}).get("guide"):
            heard = FILE_TIME.sub("its moment", CLOCK.sub("its moment", details)).strip()    # what the new sound is made from
            lines.append(f"{track_alias} ({heard or 'no written notes'}): " + GUIDE_RULE.format(tag=track_alias) + unknown)
        elif hit_s is not None:                 # D-572: an effect the code placed: one time, the file's own times dropped
            fx_details = FILE_TIME.sub("its moment", CLOCK.sub("its moment", details)).strip()
            lines.append(f"{track_alias}: the scene's SOUND EFFECT ({fx_details or 'no written notes'}). " + fx_rule(track_alias, hit_s)
                         + unknown)
        else:
            lines.append(f"{track_alias}: scene audio track ({details or 'no written notes'}){source}; name it in the shot where it plays.{unknown}")
    for r in vids:
        alias = next((a for a, tag in slot_basis["at_tags"].items() if tag == r["tag"]), "")
        if alias:
            clip = by_id.get(r.get("ref")) or {}
            if clip.get("video_alias"):
                clip = {**clip, "tag": "", "seen": clip.get("scene_seen", {}).get(str(scene["n"]), clip.get("seen"))}
            lines.append(f"{alias}: {({'carry': 'continuation source', 'edit': 'source video of the edit'}).get(r['role'], 'video reference')}{_desc(clip)}.")
            if r.get("intent"):
                lines.append(f"What to take from {alias}: {r['intent']}\nExpress this relationship in the shot and in "
                             f"retention_analysis for {alias}. Match how the requested aspect relates to the target.")
    windows = []                                    # her copied effects with the second the code gave each
    for w in scene.get("fx_windows") or []:
        item = by_id.get(w.get("ref")) or {}
        windows.append({"tag": w.get("tag"), "hit_s": w.get("hit_s"), "lead": w.get("lead") or 0.0, "after_s": w.get("after_s"),
                        "alias": str(item.get("tag") or "").lower(),
                        "about": FILE_TIME.sub("its moment", CLOCK.sub("its moment", _plain(item))).strip()})
    for r in auds:
        alias = next((a for a, tag in slot_basis["at_tags"].items() if tag == r["tag"]), "")
        if alias and r.get("inspired"):
            about = FILE_TIME.sub("its moment", CLOCK.sub("its moment", _plain(by_id.get(r.get("ref"))))).strip()
            lines.append(f"{alias}: SOUND REFERENCE ({about or 'no written notes'}). The video model makes a NEW sound inspired by it, never "
                         f"a copy: in the [Shot N] sentence of the action that makes the sound (who does it, a verb, then {alias}) describe "
                         f"the sound in words; write {alias}: reference in retention_analysis; it is not music.")
        elif alias and r.get("fx"):                # the scene's 2nd / 3rd effect: the same rule as the first, without a placed time
            fx_details = FILE_TIME.sub("its moment", CLOCK.sub("its moment", _plain(by_id.get(r.get("ref"))))).strip()
            hit = next((w["hit_s"] for w in windows if w["tag"] == r["tag"]), None)
            lines.append(f"{alias}: the scene's SOUND EFFECT ({fx_details or 'no written notes'}). " + fx_rule(alias, hit))
        elif alias and r.get("ref") in sound_of:        # D-740: the sound of an outfit, a prop, a place
            lines.append(f"{alias}: the sound/ambience of @{sound_of[r['ref']]['name']}{_desc(by_id.get(r.get('ref')))}: a reference "
                         "for how it sounds, never a voice and never copied (reference in retention_analysis).")
        elif alias and r["role"] == "video_sound":      # D-760: public alias of the source clip, never its internal tag or visual Seen:
            src_alias = next((a for a, tag in slot_basis["at_tags"].items() if tag == r.get("of")), "")
            lines.append(f"{alias}: synchronized audio track of {src_alias}." if src_alias else f"{alias}: synchronized audio track.")
        elif alias and r["role"] not in ("voice", "track"):
            lines.append(f"{alias}: sound reference{_desc(by_id.get(r.get('ref')))}.")
    for w in windows:
        if not w["tag"]:                            # locked with no <Audio N> (First / Last): said in words, one per effect
            at = f" at {_mmss(float(w['hit_s']))} on this video's clock" if w["hit_s"] is not None else ""
            lines.append(f"A SOUND EFFECT ({w['about'] or 'no written notes'}) is already fixed in this video's sound{at}, heard "
                         "once, exactly as supplied: it has no @Name, never name or tag it. Write the gesture that makes it at "
                         "that moment and the reaction, and no word for that sound in any field (the code writes its sentence); "
                         "everything else heard and seen is yours to write.")
    for u in untagged:
        if u["role"] == "anchor":
            lines.append(f"The video starts from the last frame of scene {u['from_n']}; this anchor has no @Name.")
        elif u["role"] == "relay":
            lines.append(f"Continue scene {u['from_n']} directly; its latent relay has no @Name.")
        elif u["role"] == "soundtrack" and not song and not u.get("window"):
            it = by_id.get(u.get("ref")) or {}
            continues = (f" It CONTINUES the music of scene {u['continues']}; it is already playing and does not restart."
                         if u.get("continues") else "")
            if u.get("mix"):                             # D-522: the code lays the music under the video after it is made
                seen_mix = shift_times(str(it.get("seen") or ""), t["drop_s"], t["render_s"])[0] if it.get("from_track") else str(it.get("seen") or "")
                hits = ", ".join(m.group(0) for m in re.finditer(CLOCK.pattern + "|" + FILE_TIME.pattern, seen_mix, re.I))
                lines.append("The video model gets NO music: the code lays the scene's music under the video AFTER it is made. Write no "
                             "music, song, track, bass, beat or rhythm as something heard anywhere (subject_definitions, retention_analysis, "
                             "detailed_description, overall_soundscape), even if the REQUEST names it: the people may move to it, but the "
                             "video's own sound is only the ambience and what the action makes; non_diegetic_music is written by the code."
                             + (f" Strong accents of it, only to time the movement (name no sound for them): they mark poses and gestures of the body, never steps or the beat of feet or heels: {hits}." if hits else ""))
            else:
                lines.append(f"The scene's own audio track{_desc(it)} is the video's soundtrack; choose its use from the REQUEST, never N/A.{continues}")
    if not refs and not song:
        lines.append("No tagged references are attached.")

    vis_end = _visible_end_s(t)
    tl = [f"TIMING (computed, do not change):",
          f"Target video length: {t['keep_s']:.2f} s ({t['keep']} frames at {t['fps']} fps), the whole source recording."
          if t.get("edit") else
          f"Target video length: {t['render_s']:.2f} s ({t['render']} frames at {t['fps']} fps; {t['keep_s']:.2f} s kept"
          + (", anchored to the scene before" if t.get("anchored") else "") + ")."]
    if t["drop"]:
        tl.append(f"The first {t['drop_s']:.2f} s continue the previous scene and will be cut: start new action at "
                  f"{_mmss(t['drop_s'])} or later.")
    if t.get("tail_drop") and t.get("fps") and not t.get("edit"):      # D-749: an Edit's held frames are not the writer's business
        tl.append(f"The last {t['tail_drop'] / t['fps']:.2f} s are trimmed before the next relay: finish all actions and spoken lines by {_mmss(vis_end)}.")
    tl.append(f"Shots: write [Shot 1] with no time; every later [Shot N] At MM:SS.mmm only at times inside "
              f"{_mmss(t['drop_s'])}-{_mmss(vis_end)}, growing.")
    att = scene.get("attach") if scene.get("attach") in ATTACHED else None
    # D-745: the first line waits LINE_LEAD_S while the picture settles: after a Latent relay's seam (the carried head ends at
    # drop_s), else from the first frame (drop_s is then only the trimmed pre-roll). A scene or an early effect with no room for
    # it: as late as the room allows, never before drop_s. The quiet tail (D-568) is only known after the brief: kept free
    # whenever its switch is on
    drop = float(t["drop_s"])
    settle = drop + LINE_LEAD_S if att == "Latent relay" and scene["n"] > 1 else max(LINE_LEAD_S, drop)
    room = min([vis_end - (TAIL_QUIET_S if TAIL_QUIET else 0.0) - 0.8] + [float(w["hit_s"]) - FX_GAP_S - 0.5 for w in windows
                                  if w["hit_s"] is not None and w["lead"] > 0 and not w["after_s"]])
    lead, line_lead = round(max(drop, min(settle, room)), 3), None     # the number the writer reads = the one checked
    carry = any(r["role"] == "carry" for r in vids)
    # D-466: a frame the core anchors (first / last frame, Attach anchor) = "keyframe completion" is true
    frames = (any(v in ("first_frame", "last_frame", "anchor_first") for v in tags.values())
              or any(u["role"] == "anchor" for u in untagged))
    # D-658: only a Carry clip sends a source video; a relay or a last frame is no "video continuation"
    # an Edit source clip: the target IS that recording changed; the Cast's photos sent with it guide the change
    edit = any(r["role"] == "edit" for r in vids)
    cast_photos = any(r["role"] == "reference" and (by_id.get(r.get("ref")) or {}).get("kind") == "person" for r in pics)
    task = (("video editing" + (" + reference generation" if cast_photos else "")) if edit else
            "video continuation" if carry else "reference generation") + (" + keyframe completion" if frames else "")
    if att and scene["n"] > 1:
        # D-464 (her 13/11: scene 2 on Latent relay redid scene 1's shot, its line and its music): ask "do we continue it?"
        tl.append(f"ATTACHED TO SCENE {scene['n'] - 1} ({att}): this video goes on from the very end of scene {scene['n'] - 1}. "
                  "Unless the REQUEST says otherwise (a new place, a time jump, a cut), CONTINUE that scene: [Shot 1] starts from "
                  f"its END STATE — the same framing and camera, each person's pose and place, clothes, location, light; the music "
                  f"goes on, it does not start again." + (f" Write [{task}] in the summary." if "summary" in fmt["fields"] else "")
                  + f" Never repeat an action{'' if song else ' or a spoken line'} of scene {scene['n'] - 1}: they already happened. `stage:` only notes where "
                  "each person stands: [Shot 1] never moves or places anybody (left / right / center / behind); the carried frames already show it, keep it, unless the REQUEST places them.")
        if att == "Last frame":         # D-601 (hers): the picture IS frame 0: say it, a seamless transition, nobody jumps
            tl.append(f"FIRST FRAME = the exact last frame of scene {scene['n'] - 1}: the video starts ON that picture and continues it "
                      "seamlessly, a seamless transition with no cut. Same places, same light, same camera; nobody jumps, appears or "
                      "changes place in the first second; every move starts from where that picture leaves it.")
        if att in ("Last frame", "Last frame + sound") and not song:
            # D-727 (her 07/12: lines At 00:00.042 = a stray bit of voice on the cut, a pause, then the line again;
            # 13:43: the At went on huudis' entrance, his line got none and came out in a girl's voice)
            tl.append(f"Every spoken line has its own time in its own sentence: \"At MM:SS.mmm, <who> says <d>...</d>\"; the first "
                      f"one At {_mmss(lead)} or later: nobody speaks while the picture settles. An At on an action does "
                      "not time the line after it.")
            line_lead = lead
        elif protocol and att == "Latent relay" and not song:
            # D-745 (her kitchen scene 4: a line At 00:01.200, 0.28 s after a 0.917 s seam = two attacks of the voice)
            tl.append(f"Every spoken line has its own time in its own sentence: \"At MM:SS.mmm, <who> says <d>...</d>\"; "
                      f"start dialogue at {_mmss(lead)} or later so nobody speaks inside the carried head nor on the seam "
                      "while the transition settles. The timed sentence is the one moment the voice starts: a sentence before it "
                      "that already has the person speak gives the voice a second, untimed start. An At on an action does not "
                      "time the line after it.")
            line_lead = lead
    elif protocol and not song:
        tl.append(f"Every spoken line has its own time in its own sentence: \"At MM:SS.mmm, <who> says <d>...</d>\"; "
                  f"the first one At {_mmss(lead)} or later, with no separate \"lips move / begins to speak\" sentence "
                  "right before it. An At on an action does not time the line after it.")
        line_lead = lead
    line_times = line_lead is not None and not song     # D-745: the same rule the writer reads, _in_time checks it
    for fx_hit, after in sorted((w["hit_s"], w["after_s"] or 0.0) for w in windows if w["hit_s"] is not None and w["lead"] > 0):
        # D-572: the lines before the effect must be over when it comes (her line ran into the fart)
        if after:                       # a later effect: its lines start once the one before is over
            tl.append(f"SOUND EFFECT at {_mmss(float(fx_hit))}: every spoken line the REQUEST puts between the effect before it "
                      f"and this one starts at {_mmss(float(after))} or later and ENDS by "
                      f"{_mmss(max(float(after), float(fx_hit) - FX_GAP_S))}; the action that makes the sound is At "
                      f"{_mmss(float(fx_hit))}.")
            continue
        tl.append(f"SOUND EFFECT at {_mmss(float(fx_hit))}: every spoken line the REQUEST puts before it starts at {_mmss(t['drop_s'])} "
                  f"or later and ENDS by {_mmss(max(t['drop_s'], float(fx_hit) - FX_GAP_S))}; the action that makes the sound "
                  f"is At {_mmss(float(fx_hit))}.")
    if track_times:
        # D-467 (her 14/11: "after the first note" asked, the line had no time at all)
        tl.append("AUDIO TIMES (from the scene's audio track, on this video's clock): " + ", ".join(_mmss(x) for x in track_times)
                  + ". A moment the REQUEST ties to the audio (after a note, on every beat, with the music) takes its time from "
                  "these: a cut = [Shot N] At MM:SS.mmm; inside a shot = \"At MM:SS.mmm, ...\" before the action, one per hit "
                  "(never right after [Shot 1]: it opens with the first picture, the times come after). Every spoken line gets "
                  "its time this way.")
    # D-514 (her scene 1, 16/11: the first line at the very end, the rest after it): said up front, L22 checks it
    if song:
        tl.append(f"Everything the REQUEST asks happens INSIDE {_mmss(t['drop_s'])}-{_mmss(vis_end)}.")
        tl.append(f"The track ends inside this video, at {_mmss(song['ends_at'])}." if song["ends_at"] is not None else
                  "The track does NOT end here: it goes on after this video, which stops in the middle of it. Write no ending: the "
                  "sound does not stop or fade, the performance is not concluded, everything is still going on at the last moment.")
    else:
        tl.append(f"Everything the REQUEST asks (each action, each spoken line) happens INSIDE {_mmss(t['drop_s'])}-{_mmss(vis_end)}: "
                  f"a line takes about 1 s per 3 words and must END before {_mmss(vis_end)}; never put an action or a line after "
                  "the last moment.")
    tl.append("A new [Shot N] is a hard CUT. A camera move (rotation, orbit, rack focus, dolly, pan, zoom) is NOT a cut: keep it "
              "inside the same shot. Write [Shot 2] only if the request asks for a cut.")
    # D-428 (her Run 11/11: the camera orbited to Adine's face and Gibson was still "behind her", in her eyes): the stage after a move
    tl.append("Keep the space true through a camera move: an orbit or rotation changes who is in front of the lens and who is "
              "behind it. After the move, say again where each subject stands (to the camera and to each other); a subject "
              "looks only at someone in their line of sight.")
    if protocol:
        # D-747 (her kitchen scene 2: "the camera turns a little and ends behind her" became an orbit around her = a full turn)
        tl.append("Size a camera move to the angle the REQUEST asks: a move to an end point is a limited arc that stops on that "
                  "view; an orbit around a subject is a wide revolution that makes the video model invent sides of the room "
                  "no reference view shows.")

    fields = fmt["fields"]
    fl = ["OUTPUT FORMAT: write exactly these fields, in this order, each starting on its own line as `name:`:",
          ", ".join(fields) + ".",
          "Do NOT write the alignment line (\"For the target video...\" / \"How the reference pictures align...\"): the code adds it.",
          "Write people, places and the track ONLY as their @Name from the scene references.",
          # Sync: <d> asks the video model to say a line itself; only a spoken line of the story would be one
          ("Only a line the story itself has somebody speak is dialogue (`@Name says <d>[Language] ...</d>`); what is heard in the track never is."
           if song else "Every line of dialogue names its speaker in the same sentence: `@Name says <d>[Language] ...</d>`. A non-verbal sound is the person's @Name followed by the sound "
                          "written as a plain verb, with no dialogue tag and no angle brackets: angle brackets belong only to <d>...</d>, "
                          "and a word put inside them reaches the video model as a tag it does not know."),
          "Follow the request exactly: never add an action, a look or a gesture that contradicts it."]
    if any(slot["kind"] == "person" for slot in slots):
        fl.append("Before the final fields write presence: one @Name=on_screen, @Name=off_screen or @Name=voiceover "
                  "per scene person, separated by semicolons. Decide from the REQUEST, not photo count. "
                  "off_screen means never visible here; voiceover means narration rather than visible lip-synced speech.")
    if protocol:
        fl.append(proto.STYLE_FORMAT_NOTE)
        if any(slot["kind"] == "person" for slot in slots):
            fl.append(proto.HOLD_PROMPT + (" " + EDIT_HOLD if edit else ""))
    if voices and getattr(profile, "VOICE_LINES", None):
        fl.append("Do not define voice references; the code adds each voice reference and its timbre rules.")
    trk = next((r for r in auds if r["role"] == "track"), None)
    if song:
        fl.append("The track has no @Name: write no track tag anywhere; the code writes the sound fields." if locked else
                  "The scene track is the sound of this video: name it by its @Name in the shot where it plays; the code writes its "
                  "definition and retention line.")
        fl.append("Describe no sound other than the track, anywhere.")
    elif trk and (scene.get("soundtrack") or {}).get("guide"):
        fl.append("The scene track is only a sound reference: name it by its @Name in overall_soundscape, with words for the new sound it inspires; "
                  "never say it is copied or reused. The code writes its definition and retention line.")
    elif trk:
        fl.append("Name the scene track by its @Name in the shot where it plays. Normally it plays as it is: partially_copy (copied, the scene adds voices / sounds on top) or fully_copy (it is the whole final audio); reference ONLY if the REQUEST asks for new music in its style. The code writes its definition and retention line.")
    if voices:
        fl.append("Selected voice references remain active, including for vocal sounds without words. "
                  "Do not recite words from a voice sample. Silent people need no speaker ID.")
    if fmt.get("words"):
        fl.append(f"detailed_description: {fmt['words'][0]}-{fmt['words'][1]} words.")
    if any(r["role"] == "carry" for r in vids):
        fl.append("The summary must say [video continuation] and the text must continue seamlessly from the carried video.")
    edit_src = next((r for r in vids if r["role"] == "edit"), None)
    if edit_src:
        fl.append(EDIT_RULE + " " + EDIT_VOICE_RULE + (" " + EDIT_SOUND_RULE if any(r["role"] == "video_sound" and r.get("of") == edit_src["tag"]
                                                             for r in auds) else ""))
    raw_request = _request_of(scene)
    places = ambient_places(at_tags)                                  # D-542: `#place [..]` first: never a person, never a line
    ambient = ambient_acts(raw_request, places)
    raw_request = ambient_marks(raw_request, places)
    acts = sound_acts(raw_request, [nm for _, nm, _ in spk])
    request, sounders = sound_marks(raw_request, [nm for _, nm, _ in spk])
    sounders |= {w for _q, w in sure_lines({"request": request, "speaker_names": {s: nm for s, nm, _ in spk}, "sounders": sounders})} if sounders else set()
    # Audit 09 / 10: the REQUEST's quotes classified once, for the brief and every check: on a Sync track the # lines are the
    # track's own words (the lips follow it), never a line to generate
    cues = [q for w in sounders for q in (acts.get(w) or {}).get("say") or ()] if song else []
    inventory = quote_inventory({"request": request, "speaker_names": {s: nm for s, nm, _ in spk}, "sounders": sounders, "cues": cues})
    # D-743: a # REQUEST's quote outside every # block = a voice outside the CAST (a TV, a robot): its own (Sx), no <Audio N>
    outside = [x["text"] for x in inventory if x.get("outside")] if sounders and not song else []
    if song:
        request = re.sub(r"(?<![\w@])@audio_\d+(?![\w-])", lambda m: m.group() if not locked and m.group().lower() == own_tag else "",
                         request)
        for a in acts.values():                                       # the only sound of a Sync scene is the track
            a["sound"] = []
    if sounders and song:                        # Sync: nothing here may ask the video model to make the voice
        fl.append("# in the REQUEST: only " + ", ".join(sorted(sounders)) + " moves the lips with the track; nobody speaks over it.")
    elif sounders:
        fl.append("SOUND (the REQUEST marks them with #): only " + ", ".join(sorted(sounders)) + " make any sound or speak in this "
                  "scene. Every other person is silent: no <d> line, no voice, no vocal sound. A # line also names the sound "
                  "(its @audio_N, or the sound named there): that sound comes from that person.")
        for who in sorted(acts):                                      # D-538: one SOUND row per person: who, what, which sound
            a, bits = acts[who], []
            sample = any(v.get("who") == who for v in voices)       # audit 12: only a voice this scene sends to the video model
            if a["say"]:
                bits.append("speaks " + " / ".join('"%s"' % x for x in a["say"]) + " in " + who + "'s own voice")
            if a["sound"]:
                bits.append("makes the sound " + " ".join(a["sound"]) + " (it comes from " + who + ")")
            if a["vocal"]:
                bits.append("makes this vocal sound, no words" + (", with " + who + "'s voice sample" if sample else "") + ": " + a["vocal"])
                if a["sound"]:
                    # D-572 (her `#huudis [.. emette un peto @audio_1]`: two farts, one from the file, one made up): words that
                    # name the very sound of the file are that file, never a second sound. D-618 (her burp read as "farting"):
                    # no example sound here, the writer copied it into every scene of this shape
                    bits.append("if those words name the same sound as " + " ".join(a["sound"]) + ", the file IS that "
                                "sound: show only the action that makes it (body, face), never a second one")
            if bits:
                fl.append("SOUND " + who + ": " + "; ".join(bits) + ".")
        if outside:
            # D-745 (her kitchen scene 3: the robot's line in quotation marks = no voice; scene 4: it had no At of its own)
            fl.append("The REQUEST's quoted lines outside every # block come from the source it names for them, never from a "
                      "CAST person: write that source in plain words right before the line, with no @Name. A voice is heard only "
                      "from <d>[Language] ...</d>, so each of them is a spoken line like any other, in <d>, never in quotation marks"
                      + ("; its At MM:SS.mmm, its source and its <d> make one single sentence, because a line's time is read "
                         "only in the sentence that holds its <d>: a sentence that introduces the voice before it leaves the line "
                         "with no time, and a time written earlier belongs to another moment." if line_times else "."))
    fl.extend(ambient_rows(ambient, getattr(profile, "MUSIC_WORDS", None)))
    track_name = str((by_id.get((scene.get("soundtrack") or {}).get("ref")) or {}).get("tag") or "").lower()   # its own @audio_N
    b = {"n": scene["n"], "uid": scene["uid"], "header": "\n".join(lines), "timing": "\n".join(tl), "format": "\n".join(fl),
            "fx_by": fx_owner(acts, {track_name} | {a.lower() for a, t in at_tags.items() if trk and t == trk["tag"]}),   # D-644
            "request": request, "sounders": sorted(sounders), "ambient": ambient, "lines": inventory,
            "vocal_acts": {} if song else {w: a["vocal"] for w, a in acts.items() if a["vocal"] and w in sounders}, "parts": parts, "tags": tags, "speakers": [s for s, _, _ in spk],
            "speaker_names": {s: nm for s, nm, _ in spk}, "fmt": fmt,
            "time": t, "line_times": line_times, "line_lead_s": line_lead if line_times else None, "media": media, "voices": voices, "carry": carry, "offset": (img_n, aud_n),
            "attached": bool(att and scene["n"] > 1), "owners": owners, "frames": frames, "task": task,
            "people": [c["name"] for c in by_id.values() if actor(c) and c.get("name")],
            "sexes": {c["name"].lower(): str(c.get("sex") or "").lower() for c in by_id.values()
                      if actor(c) and c.get("name") and str(c.get("sex") or "").upper() in ("M", "F")},
            **({"sounds": sounds} if sounds else {}),
            **({"outside": {"sx": f"S{len(spk) + 1}", "lines": outside}} if outside else {}),
            "film_files": [{"tag": c.get("tag"), "name": c.get("name"), "note": c.get("note")}
                           for c in by_id.values() if c.get("kind") in ("image", "video", "sound", "audio")
                           and str(c.get("tag") or "").startswith("@")],
            "read_only_tags": [str((by_id.get(x.get("ref")) or {}).get("tag") or "").lower()
                               for x in reads],
            "absent": [c["name"] for c in by_id.values() if actor(c)
                       and c.get("name") not in {slot["name"] for slot in slots if slot["kind"] == "person"}],
            "bare": bare, "pic_count": pic_count,
                  "at_tags": at_tags,
            "fx_more": [{"tag": r["tag"], "note": (by_id.get(r.get("ref")) or {}).get("note") or "",
                         "defined": FILE_TIME.sub("its moment", CLOCK.sub("its moment", _defined(by_id.get(r.get("ref"))))).strip(),
                         "about": FILE_TIME.sub("its moment", CLOCK.sub("its moment", _plain(by_id.get(r.get("ref"))))).strip(),
                         **({"reference": True} if r.get("inspired") else {})}
                        for r in auds if r.get("fx") or r.get("inspired")],
            "track": ({"continues": (scene.get("soundtrack") or {}).get("continues"), "tag": trk["tag"],
                                                                                              **({"fx": True} if (scene.get("soundtrack") or {}).get("fx") else {}),
                       # her label on a copied effect's definition (focus: label + listen, director_run; no label: nothing)
                       **({"label": FILE_TIME.sub("its moment", CLOCK.sub("its moment", _defined(by_id.get(trk.get("ref")))))}
                          if (scene.get("soundtrack") or {}).get("fx") and (by_id.get(trk.get("ref")) or {}).get("note") else {}),
                       **({"guide": True} if (scene.get("soundtrack") or {}).get("guide") else {}),
                                                                                              **({"sing": song} if song else {}),
                                                                                              **({"hit_s": (scene.get("soundtrack") or {}).get("hit_s")} if (scene.get("soundtrack") or {}).get("hit_s") is not None else {})} if trk else
                      next(({"continues": u.get("continues"), **({"mix": True} if u.get("mix") else {}),
                             **({"window": True, "hit_s": u.get("hit_s")} if u.get("window") else {})}
                            for u in untagged if u["role"] == "soundtrack"), None)),
            "times": track_times, "picture_notes": picture_notes, "fx_windows": windows}
    if b.get("track") is not None and hasattr(profile, "audio_route"):
        route = profile.audio_route(scene.get("soundtrack") or {})
        b["track"]["route"] = route
        b["track"]["lock"] = route.startswith("sync")
    if trk and b.get("track"):
        st = scene.get("soundtrack") or {}
        duration = (by_id.get(trk.get("ref")) or {}).get("dur_s")
        b["track"]["slice"] = (duration is None or float(st.get("start") or 0) > 1e-6
                               or abs(float(duration) - float(st.get("len") or t["render_s"])) > 0.05)
    if b["track"]:
        b["track"]["alias"] = track_name
        if song:
            b["track"]["sing"] = song
    b["person_notes"] = slot_basis["person_notes"]
    if slot_basis["props"]:
        b["props"] = slot_basis["props"]
    if continued_cloths:
        b["continued_cloths"] = [nm for nm in continued_cloths if (b.get("props") or {}).get(nm) == "Cloth"]
    b["slots"] = subject_slots(b)
    b["manifest"] = [dict(r) for r in refs]
    b["track_why"] = _no_track_why(scene)
    return b


def _no_track_why(scene):
    """D-518 (her scene 6, twice: no music and nobody said why): why this scene sends no track, in her words."""
    st = scene.get("soundtrack")
    said = [n["text"] for n in scene.get("notes") or [] if n.get("field") == "soundtrack"]
    if st and st.get("tag"):
        return ""
    if st and st.get("read_only"):
        return f"the scene's mode is {scene.get('mode')}: only Reference sends a track"
    if st and not st.get("send"):
        return "the Scene has a track but does not SEND it (its send switch is off)"
    return " ".join(said) or "no track is loaded on this Scene and none flows from the scene before"


ALL_FIELDS = ("subject_definitions", "summary", "retention_analysis", "detailed_description", "integrated_multimodal_description",
              "overall_soundscape", "non_diegetic_music")
SIZES = (("close-up", re.compile(r"close[- ]?up|head and shoulders|portrait shot|tight shot", re.I)),
         ("medium", re.compile(r"medium|waist[- ]up|from the waist|mid[- ]shot|chest[- ]up|cowboy shot", re.I)),
         ("wide", re.compile(r"\bwide\b|full[- ]body(?!\s+(?:stretch|shudder|trembl|shiver|sigh|yawn|convuls|spasm|tension|jolt|flinch|tense|weight|motion|movement|reaction|contact|embrace)\w*)|full[- ]length|long shot|establishing|head to toe", re.I)))


def end_of(prev_text, n=3):
    """D-465: how the scene before ENDS — the last sentences of its last shot (detailed / integrated description)."""
    got = parse(prev_text or "", list(ALL_FIELDS))[0]
    body = got.get("detailed_description") or got.get("integrated_multimodal_description") or ""
    last = re.split(r"\[Shot \d+\][^\n]*?(?=\s)", body)[-1] if body else ""
    sent = [x.strip() for x in re.split(r"(?<=[.!?])\s+", last.strip()) if x.strip()]
    return " ".join(sent[-n:])


def shot_size(text):
    """close-up / medium / wide from the words of a description (a face alone = close-up), None if it says nothing."""
    for name, rx in SIZES:
        if rx.search(text or ""):
            return name
    # her Run 10/12, scene 6: "both figures hold their positions ... his masked face turned toward her" was read as a close-up
    # (L14 then made scene 7 open on one, scenes 7-8 zoomed out of it): a face is a close-up only when one person is in the end
    one = len(set(re.findall(r"<Subject \d+>|@\w+", text or ""))) < 2 and not re.search(r"\b(?:both|two|each other)\b", text or "", re.I)
    return "close-up" if one and re.search(r"\bface\b", text or "", re.I) else None


SAID_HOW = re.compile(r"\b(?:delivery|voice)\b|\b(?:his|her|their) tone\b", re.I)


def continuity(prev_text, next_request="", attached=False, absent=None, present=None, protocol=False, bg_changed=False):
    """A bounded extract of the previous final shot, never raw requests or future events.

    This is a prose extract, not a verified spatial reconstruction. The current request remains authoritative.
    next_request is accepted for old callers but deliberately ignored. D-744: bg_changed = a Background lights other photos
    than the scene before: the extract's room is told to be that old view's.
    """
    if not attached or not prev_text:
        return ""
    got = parse(prev_text, list(ALL_FIELDS))[0]
    body = got.get("detailed_description") or got.get("integrated_multimodal_description") or ""
    # New records already contain @Names. Legacy final prompts need local identities before their slot numbers are discarded.
    identity = {}
    for line in got.get("subject_definitions", "").splitlines():
        match = re.match(r"\s*(<Subject \d+>)\s*(?:is\s+|:\s*)(.*)", line)
        if match:
            desc = re.split(r"(?:,?\s*(?:shown in|defined by)|\.)", match.group(2), maxsplit=1, flags=re.I)[0]
            identity[match.group(1)] = desc.strip()[:160] or "the subject"
    body = re.sub(r"<Subject \d+>", lambda m: identity.get(m.group(), "the subject"), body)
    body = TAG.sub("the previous reference", body)
    body = SPEAKER.sub("", body)
    chunks = re.split(r"\[Shot \d+\](?:\s*At\s+\d+:\d+(?:\.\d+)?,?)?", body)
    style = re.sub(r"\s+", " ", DLG.sub(" ", chunks[0])).strip()[:500] if len(chunks) > 1 else ""
    if protocol and style:
        style = proto.strip_camera_sentences(style)[:500]
    body = chunks[-1]
    body = DLG.sub(" DIALOGUE_REMOVED ", body)
    sentences = [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", body.strip())
                 if x.strip() and "DIALOGUE_REMOVED" not in x and not SAID_HOW.search(x)]    # its tone is not this line's
    if absent:
        sentences = proto.filter_continuity_sentences(sentences, absent, present or ())
    end = " ".join(sentences[-6:])[-1800:]
    if not end and not style:
        return ""
    head = ("PREVIOUS VISUAL STYLE (keep the same lighting, exposure, color grade and texture unless the current "
            "REQUEST changes the look):\n" + style + ("\n\n" if end else "")) if style else ""
    tail = ("PREVIOUS ACCEPTED SCENE — FINAL SHOT EXTRACT (starting-state context only, not actions to repeat). "
            "Keep camera, poses and environment continuous where the current REQUEST keeps them. The current REQUEST "
            "overrides this context. Only this scene's selected references apply; do not copy old dialogue or reference numbers.\n" + end) if end else ""
    if tail and bg_changed:
        tail += ("\nThe background photos selected for this scene are not the ones of the scene before: the room in the extract "
                 "above is what the previous angle showed, so describe only the walls, furniture and objects this scene's selected "
                 "background photos support (their SELECTED PHOTO DESCRIPTION when the header gives one), never carrying in what "
                 "only an unselected or out-of-view angle showed.")
    elif tail and protocol:
        # D-746 (her kitchen: the television on the wall in scenes 3-4, on a shelf in scene 5, the same photos)
        tail += ("\nWhere the current REQUEST keeps this place, the room's fixed elements named in the extract stay where it put "
                 "them, on the same support: a room does not rebuild itself between two takes.")
    return head + tail


QUOTED = re.compile(r"\"[^\"\n]*\"|“[^”\n]*”|«[^»\n]*»|„[^“”\n]*[“”]")


def film_note(n, m, next_scene=None, people=(), attached=False, *, protocol=False, has_returning=False, has_unmentioned=False,
              edit=False):
    """Film position and current-scene staging guidance. No future scene contents enter this context. D-598: a joined scene
    is never asked to invent places (the carried frames show them)."""
    where = f"FILM: Scene {n} of {m}."
    if n == 1:
        where += " This is the FIRST scene: nothing comes before it, it opens the film."
    if n == m:
        where += " This is the LAST scene: the film ends with it."
    out = [where]
    how = ("HOW TO USE THE FILM: use the previous final shot only for attached continuity. Picture "
           + ("the set in 3D before you write: the carried frames already show where each person stands (keep it: never "
              "move anybody to the other side until a cut or a camera turning around them changes the view), where the camera is, what is behind them; " if attached else
              f"the set in 3D before you write: where each person stands (left / right, near / far{'' if edit else ', facing whom'}), where the "
              "camera is, what is behind them; ")
           + ("the source recording decides what happens and how this scene ends, changed only where the current REQUEST asks. "
              "Actions, moods and gestures come from the source recording, changed only where THIS scene's REQUEST asks. " if edit else
              "the current REQUEST decides what happens and how this scene ends. "
              "Actions, moods, gestures and lines come ONLY from THIS scene's REQUEST. ")
           + "Something known from another scene but not sent here (a place, prop or voice) is written in words, never as a reference.")
    if protocol and attached:
        how += (" If the previous scene widened or tightened its framing, start from that final shot scale; "
                "never claim the camera is already closer or wider than the carried frames (use an explicit zoom or camera move instead).")
    if protocol and attached and has_returning:
        how += " Carried frames show only subjects visible in the previous shot; returning subjects start from their SUCCY PROTOCOL state."
    if protocol and has_unmentioned:
        how += " Sole exception for unrequested movement: silent in-place micro-reactions for unmentioned active cast as instructed by SUCCY PROTOCOL."
    if protocol:
        how += (" The camera sees only what has a free line of sight from where it stands now: what a body or a surface covers "
                "stays unseen until the camera moves or the subject turns and uncovers it.")
    out.append(how)
    if edit:                             # D-749: a set picture of a recording says what was seen of it, never more
        out.append("Before the fields, write `stage:` with 2-3 short lines: who stands where (by @Name: left / right) and the camera "
                   "framing, through the scene and at its end, as observed in the source recording and as the REQUEST changes them. What "
                   "was not observed is left to the source recording: never write it as still or absent.")
    elif protocol:
        out.append("Before the fields, write `stage:` with 2-3 short lines: who stands where (by @Name: left / right) and the FINAL "
                   "camera framing/scale at the end of this scene"
                   + (" (continuing the previous scene's final framing unless this scene changes it)" if attached else "")
                   + ".")
    else:
        out.append("Before the fields, write `stage:` with 2-3 short lines: who stands where (by @Name: left / right) and where "
                   "the camera looks" + (", the places as the scene before left them" if attached else "") + ".")
    return "\n".join(out)


def next_opening(text, cap=300):
    """D-503: the next scene's request -> its first paragraph, its lines out, at most `cap` characters."""
    first = re.split(r"\n\s*\n", str(text or "").strip())[0]
    first = no_lines(first)
    return first if len(first) <= cap else first[:cap].rsplit(" ", 1)[0] + " ..."


def no_lines(text):
    """A request with its spoken lines out (what is between quotes): "(a line)" in their place."""
    return QUOTED.sub("(a line)", str(text or "")).strip()


def user_text(b, cont="", errors=None, last=""):
    if errors:
        aliases = {}
        for slot in b.get("slots") or []:
            aliases[f"<Subject {slot['n']}>"] = slot["at"]
            if slot.get("sx"):
                aliases[f"<Subject {slot['n']}> ({slot['sx']})"] = slot["at"]
            for picture in slot.get("pics") or []:
                aliases[picture["tag"]] = f"{slot['at']}'s picture"
        for sx, name in (b.get("speaker_names") or {}).items():
            aliases[f"({sx})"] = "@" + name
        for alias, tag in (b.get("at_tags") or {}).items():
            aliases.setdefault(tag, alias)
        for voice in b.get("voices") or []:
            aliases.setdefault(voice["tag"], "@" + voice["who"] + " voice")
        named_errors = []
        for e in errors:
            for tag, alias in sorted(aliases.items(), key=lambda x: len(x[0]), reverse=True):
                e = e.replace(tag, alias)
            named_errors.append(e)
        errors = named_errors
    if errors and b.get("still"):
        # A retry starts from the same evidence, never from a faulty audiovisual answer. Audit 14: it names only the visual
        # constraints that failed, by their handles (the same words twice = the same answer: write() stops there)
        return user_text(b) + "\n\nTHE LAST ANSWER BROKE THESE VISUAL CONSTRAINTS, keep to them:\n- " + "\n- ".join(errors)
    parts = [b["header"]] if b.get("still") else [b["header"], b["timing"]]
    if cont:
        parts.append(cont)
    parts.append(("REQUEST\n" if b.get("still") else "REQUEST (what happens in this scene):\n") + (b["request"] or "(no request: invent a fitting moment)"))
    parts.append(b["format"])
    if errors:
        # D-737 (her 08/12: scenes 2 and 10 came back twice without a summary): asked anew with the errors only, the model wrote a
        # new answer with the same fault. It gets the answer to fix: it changes what the errors say and keeps the rest
        if last:
            parts.append("YOUR LAST ANSWER:\n" + last.strip())
        parts.append("YOUR LAST ANSWER HAD THESE ERRORS, fix them and write all the fields again"
                     + (", keeping everything else as it was" if last else "") + ":\n- " + "\n- ".join(errors))
    return "\n\n".join(parts)


def messages(system, text, parts):
    content = [{"type": "text", "text": text}] + list(parts or [])
    return [{"role": "system", "content": system}, {"role": "user", "content": content if parts else text}]


# ---------------------------------------------------------------- reading and checking the answer ---------------------------
def parse(text, fields):
    """The answer -> ({field: text}, order seen, alignment line the LLM wrote or ""). Accepts `name:` lines (bold / ## too)
    or a JSON object with those keys."""
    raw = (text or "").strip()
    raw = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", raw)
    try:
        j = json.loads(raw)
        if isinstance(j, dict):
            got = {k: str(j[k]).strip() for k in fields if k in j}
            return got, [k for k in j if k in fields], ""
    except Exception:
        pass
    pat = re.compile(r"^[ \t#>*_-]*\**(" + "|".join(map(re.escape, fields)) + r")\**[ \t]*\**[ \t]*:[ \t]*\**", re.I | re.M)
    marks = list(pat.finditer(raw))
    got, order = {}, []
    align = ""
    head = raw[:marks[0].start()] if marks else raw
    for ln in head.splitlines():
        if ln.strip().lower().startswith(ALIGN_START):
            align = ln.strip()
    for i, m in enumerate(marks):
        k = m.group(1).lower()
        end = marks[i + 1].start() if i + 1 < len(marks) else len(raw)
        body = raw[m.end():end].strip()
        keep = []
        for ln in body.splitlines():
            if ln.strip().lower().startswith(ALIGN_START):
                align = align or ln.strip()
            else:
                keep.append(ln)
        body_text = "\n".join(keep).strip()
        if k not in got:
            got[k] = body_text
            if k in ("subject_definitions", "retention_analysis"):      # D-467: one entry per line, whatever the LLM did
                got[k] = ENTRY.sub("\n", got[k])
            order.append(k)
        elif body_text:
            extra = ENTRY.sub("\n", body_text) if k in ("subject_definitions", "retention_analysis") else body_text
            got[k] = (got[k] + ("\n" if k in ("subject_definitions", "retention_analysis") else "\n\n") + extra).strip()
    return got, order, align


# D-467 (her Run 14/11: the 27B wrote every entry of subject_definitions / retention_analysis on ONE line; the code works per
# line, so taking the voice's line out emptied both fields, and the track's marker was not found). D-736 (her scene 9, 08/12:
# "@Gibson: ... flip-flops. @huudis: ..."): the writer's own entries are @Name: ones
ENTRY = re.compile(r"(?<=[.;!?])[ \t]+(?=<(?:Subject|Audio) \d+>\s*(?::|is\b|are\b|fully_|partially_|reference|weak_|"
                   r"attribute_)|@[A-Za-z_](?:[\w.-]*\w)?\s*:)")


SHOT1_AT = re.compile(r"(\[Shot 1\])\s*At\s+(\d+):(\d+(?:\.\d+)?)\s*,?\s*")


def shot_one_time(b, got):
    """D-467 (her Run 14/11: "[Shot 1] At 00:00.167, the camera holds..." = L4 hard red, the Run stopped; the AUDIO TIMES made
    the writer time the opening too): a time right after [Shot 1] that falls on the opening (within 0.5 s of the kept start)
    is just the start — taken out. A later one stays (L4 asks, soft).
    Her Run 15/11 (scene 2 red: "No [Shot 1]"): a description with no [Shot N] at all IS one shot: the code writes [Shot 1]."""
    if not got:
        return got
    lim = float((b.get("time") or {}).get("drop_s") or 0.0) + 0.5
    out = dict(got)
    for f in ("detailed_description", "integrated_multimodal_description"):
        txt = out.get(f)
        if txt and txt.strip() and not SHOT.search(txt):
            txt = out[f] = "[Shot 1] " + txt.lstrip()
        m = SHOT1_AT.search(txt or "")
        if m and int(m.group(2)) * 60 + float(m.group(3)) <= lim + 1e-6:
            rest = txt[m.end():]
            out[f] = txt[:m.start()] + m.group(1) + " " + rest[:1].upper() + rest[1:]
    return out


def _at_tags(refs, by_id):
    """Bind each named asset once. A video's enabled audio must never overwrite the video or the scene track."""
    out = {}

    def put(alias, label):
        alias = alias.lower()
        if alias in out and out[alias] != label:
            suffix = TAG.fullmatch(label)
            alias += "_" + suffix.group(1).lower() + suffix.group(2)
        out[alias] = label

    video_names = {tag: alias for alias, tag in video_aliases(refs, by_id).items()}
    for r in refs:
        if r.get("role") == "video_sound":
            continue
        if r["tag"] in video_names:
            put(video_names[r["tag"]], r["tag"])
            continue
        it = by_id.get(r.get("ref")) or {}
        if it.get("kind") == "person" and r["kind"] == "image":
            imgs = it.get("images") or []
            k = r.get("k") or 1
            it = by_id.get(imgs[k - 1]) if 0 < k <= len(imgs) else {}
        elif it.get("kind") == "person" and r["kind"] == "audio":
            it = by_id.get(it.get("voice")) or {}
        tag = str((it or {}).get("tag") or "")
        if not tag.startswith("@"):
            name = "previous_video" if r.get("role") == "carry" else (it or {}).get("name") or (it or {}).get("file")
            stem = os.path.splitext(os.path.basename(str(name or "")))[0]
            stem = re.sub(r"[^A-Za-z0-9_]+", "_", stem).strip("_")
            if stem:
                tag = "@" + (stem if re.match(r"[A-Za-z_]", stem) else "ref_" + stem)
        if tag.startswith("@"):
            put(tag, r["tag"])
    for r in refs:
        if r.get("role") == "video_sound":
            if r["tag"] in video_names:
                put(video_names[r["tag"]], r["tag"])
                continue
            source = next((alias for alias, label in out.items() if label == r.get("of")), None)
            if source:
                put(source + "_audio", r["tag"])
    return out


# her Run 08/12, scene 8: the writer opened a line with "@d[English]"; one letter slipped past here and stopped the Bridge (R17)
AT_WORD = re.compile(r"(?<![\w@<])@([A-Za-z_](?:[\w.-]*\w)?)")


def unread_sounds(b, got):
    """Her Run 02:36: a 📖 llm sound is not sent, yet the writer tagged it: the tag became its label ("a fart a fart") and got a
    retention row. Its rows go, its tag leaves the prose (after a preposition or at a sentence start: "the sound")."""
    for tag in [t for t in b.get("read_only_tags") or [] if AUDIO_HANDLE.match(t)]:
        name = re.escape(tag) + r"(?![\w-])"
        for field, text in list(got.items()):
            if field in ("subject_definitions", "retention_analysis"):
                text = "\n".join(ln for ln in text.splitlines() if not re.match(r"\W*" + name, ln, re.I))
            text = re.sub(r"(^|[.!?\]]\s+)" + name, r"\1The sound", text, flags=re.I | re.M)
            text = re.sub(r"\b(with|by|of|from|to|on|in|over|under|and)\s+" + name, r"\1 the sound", text, flags=re.I)
            got = {**got, field: re.sub(r"[ \t]*,?[ \t]*\(?" + name + r"\)?", "", text, flags=re.I)}
    return got


def file_tags(b, got):
    """D-467 (her Run with the 7B writer: "@audio_1" copied into the prompt = "@audio_1 is not in the Cast", the Bridge stopped): no
    @ reaches the video model's prompt — a file's @tag becomes its <Audio N> / <Picture N>, any other @Word loses its @."""
    if not got:
        return got
    m = b.get("at_tags") or {}
    return {f: AT_WORD.sub(lambda x: m.get("@" + x.group(1).lower(), x.group(1)), txt) if isinstance(txt, str) else txt
            for f, txt in got.items()}


PIC_NOTE = re.compile(r"<Picture \d+>(?:\s*\((?!S\d+\))[^()\n]*\))?")
PIC_LEAD = re.compile(r"(?:\s*\b(?:(?:as\s+)?(?:defined|shown|seen|depicted|pictured|referenced|identified|based)\s+)?"
                      r"(?:by|in|from|with|on|see|using|per)\b)?\s*:?\s*\x00", re.I)


def _no_pics(ln, which=None):
    """A line with its <Picture N> (all, or only those in `which`) out, with their "(note)" and the words that only led to them:
    "Defined by <Picture 4>, <Picture 5>." -> "", "in <Picture 7> and <Picture 8>" -> "", "(<Picture 2>)" -> ""."""
    x = PIC_NOTE.sub(lambda m: "\x00" if which is None or PIC.match(m.group(0)).group(0) in which else m.group(0), ln)
    x = re.sub(r"\x00(?:\s*(?:,|;|&)?\s*(?:\band\b)?\s*\x00)+", "\x00", x)
    x = re.sub(r"\(\s*\x00\s*\)", "", x)
    x = PIC_LEAD.sub("", x).replace("\x00", "")
    x = re.sub(r"\(\s*[,;]?\s*\)", "", x)
    x = re.sub(r"\s+([,.;:)])", r"\1", x)
    x = re.sub(r"[,;]\s*(?:\band\b\s*)?([,.;])", r"\1", x)
    x = re.sub(r"\s*\b(?:and|or)\b\s*(?=[.;,)]|$)", "", x)                  # "<Picture 1> and." -> "<Picture 1>."
    x = re.sub(r":\s*[,;]\s*", ": ", x)                                       # "<Subject 2>:; Gibson" -> "<Subject 2>: Gibson"
    x = re.sub(r"[,;]\s*(?=\(S\d+\))", " ", x)                                # "Succubus, (S2)" -> "Succubus (S2)"
    x = re.sub(r"\.(?:\s*\.)+", ".", x)
    x = re.sub(r"(?<=\.)\s+(?:defined|shown|seen|depicted|pictured|referenced|references?|based)\.$", "", x, flags=re.I)
    return re.sub(r"[ \t]{2,}", " ", x).rstrip()


def _first_name(people, txt):
    hit = [(m.start(), p) for p in people for m in [re.search(r"(?<![\w@])" + re.escape(p) + r"(?!\w)", txt[:200], re.I)] if m]
    return min(hit)[1] if hit else None


def _whose(people, ln):
    """Whose <Subject N> line: the first name before its first <Picture N>, else the first name on the line (None = a place)."""
    first = PIC.search(ln)
    return _first_name(people, ln[:first.start()] if first else ln) or _first_name(people, ln)


def bare_pictures(b, got):
    """D-488: a person with no picture in this scene (b["bare"]) is defined in words. On a <Subject N> line of subject_definitions
    (and the lines under it up to the next <Subject>), whose person = the first name before its first <Picture N> (else the first
    name on the line): hers = every <Picture N> goes (even one that exists: the place's), with what led to it; nobody's = only
    the <Picture N> that do not exist go. Someone who has pictures: untouched (L2 / L13 ask again). -> (got, notes).
    No face tonight, darling: he is only a voice in the dark, and borrowed photos do not suit him."""
    bare = {n.lower() for n in b.get("bare") or []}
    sd = (got or {}).get("subject_definitions")
    if not bare or not sd:
        return got, []
    people, have = b.get("people") or [], set(b.get("tags") or {})
    out, cut, mode, who = [], {}, None, None
    for ln in sd.splitlines():
        if SUBJ_LINE.match(ln):
            who = _whose(people, ln)
            mode = "all" if who and who.lower() in bare else "missing" if not who else None
        tags = PIC.findall(ln)
        gone = tags if mode == "all" else [t for t in tags if t not in have] if mode == "missing" else []
        if gone:
            cut.setdefault(who or "", []).extend(t for t in gone if t not in cut.get(who or "", []))
            ln = _no_pics(ln, None if mode == "all" else set(gone))
        out.append(ln)
    if not cut:
        return got, []
    notes = [note("L2", "warn", (f"{w} has no picture in this scene: {', '.join(t)} taken out of {w}'s definition" if w else
                                 f"{', '.join(t)} taken out of subject_definitions (not in this scene)") +
                  " (copied from the scene before?).") for w, t in cut.items()]
    return {**got, "subject_definitions": "\n".join(out)}, notes


def over_pictures(b, got):
    """D-490 (her scene 3, red "L2: <Picture 10> does not exist"): Monstah sends 2 photos, the writer gave her 3 (<Picture 7>,
    <Picture 8>, <Picture 9>) and the corridor slid to <Picture 10>. Only when a <Picture N> that does not exist is written:
    on a person's line holding ALL her pictures and more, the extras go (with their notes); a missing <Picture N> on a line of
    nobody takes the place picture that was freed — only if the count matches one to one, in every field. Else L2 asks again.
    -> (got, notes). Greedy girl, three photos for a face that brought two: we hand the spare back to the hallway."""
    owners, tags = b.get("owners") or {}, b.get("tags") or {}
    fields = (b.get("fmt") or {}).get("fields") or list(got or {})
    body = "\n".join(str((got or {}).get(f) or "") for f in fields)
    missing = sorted({t for t in PIC.findall(body) if t not in tags}, key=lambda t: int(t[9:-1]))
    sd = (got or {}).get("subject_definitions")
    if not missing or not sd:
        return got, []
    people = b.get("people") or []
    rows, who = [], None
    for ln in sd.splitlines():
        if SUBJ_LINE.match(ln):
            who = _whose(people, ln)
        rows.append([ln, who])
    blocks = {}                                                   # who -> all the <Picture N> of her lines, in order
    for ln, w in rows:
        if w:
            blocks.setdefault(w, []).extend(t for t in PIC.findall(ln) if t not in blocks.get(w, []))
    drop, freed = {}, []
    for w, ts in blocks.items():
        mine = [t for t, o in owners.items() if o and o.lower() == w.lower()]
        extra = [t for t in ts if t not in mine]
        if mine and extra and set(mine) <= set(ts) and ts[:len(mine)] == mine:
            drop[w] = extra
            freed += [t for t in extra if t in tags and not owners.get(t)]
    nobody = {t for ln, w in rows if not w for t in PIC.findall(ln)}
    freed = sorted((t for t in set(freed) if t not in nobody), key=lambda t: int(t[9:-1]))
    lost = [t for t in missing if t in nobody]
    remap = dict(zip(lost, freed)) if len(lost) == len(freed) else {}
    others = "\n".join(str(got.get(f) or "") for f in fields if f != "subject_definitions")
    if not drop or any(t in others for ts in drop.values() for t in ts):     # the spare means something elsewhere: L2 asks
        return got, []
    out = [_no_pics(ln, set(drop[w])) if w in drop and any(t in drop[w] for t in PIC.findall(ln)) else ln for ln, w in rows]
    got = {**got, "subject_definitions": "\n".join(out)}
    if remap:
        sub = lambda x: PIC.sub(lambda m: remap.get(m.group(0), m.group(0)), x)
        got = {k: (sub(v) if isinstance(v, str) else v) for k, v in got.items()}
    notes = [note("L2", "warn", f"{w} has {len(blocks[w]) - len(t)} picture(s) in this scene: {', '.join(t)} taken out of "
                                f"{w}'s definition.") for w, t in drop.items()]
    notes += [note("L2", "warn", f"{a} renumbered {z} (the numbers had slid by one).") for a, z in remap.items()]
    return got, notes


def speaker_ids(b, got):
    """D-467 (her Run: "She shouts <d>...</d>" with no (Sx) = L5 red and her voice taken out as silent). NO guessing from the
    nearby text (D-467 bis tried "the last <Subject N> before the line" and gave her line to Gibson, the one she stares at):
    only when exactly ONE person of the scene has a voice, a line with no (Sx) near it is hers — "She/He/They ..." at the start
    of its sentence becomes "<Subject N> (Sx) ...", or " (Sx)" goes after her <Subject N> in that sentence. Else nothing: L5
    asks. A scene with no voice is never touched."""
    vs = [v for v in b.get("voices") or [] if v.get("sx")]
    names = b.get("speaker_names") or {}
    if len({v["sx"] for v in vs}) != 1 or not got or not got.get("subject_definitions"):
        return got
    sx = vs[0]["sx"]
    nm = names.get(sx) or vs[0].get("who") or ""
    n = _subject_of(got, nm, b) if nm else None       # D-514: by her pictures too
    if not n:
        return got
    out = dict(got)
    for f in ("detailed_description", "integrated_multimodal_description"):
        if f not in out:
            continue
        txt = out[f]
        for d in reversed(list(DLG.finditer(txt))):
            if SPEAKER.search(txt[max(0, d.start() - 400):d.end() + 150]):
                continue
            cut = max(txt.rfind(". ", 0, d.start()), txt.rfind("] ", 0, d.start()))
            st = cut + 2 if cut >= 0 else 0
            pro = re.match(r"(She|He|They)\b", txt[st:d.start()])
            mine = list(re.finditer(rf"<Subject {n}>", txt[st:d.start()]))
            if pro:
                txt = txt[:st] + f"<Subject {n}> ({sx})" + txt[st + pro.end():]
            elif mine:
                at = st + mine[-1].end()
                txt = txt[:at] + f" ({sx})" + txt[at:]
        out[f] = txt
    return out


def _said_line(x):
    """A <d> line as words only (its [Language] and punctuation out), to see the same line said twice."""
    return " ".join(re.findall(r"[^\W_]+", re.sub(r"^\s*\[[^\]]*\]", "", x).lower()))


def soft(n):
    """D-464: a reading of the text, not a fact — asked again, but never the red that stops the Run (write() turns it yellow)."""
    return {**n, "soft": True}


META_WORDS = re.compile(r"[^.!?\n]*\b(?:requested|as required|(?:the|this|current) request)\b[^.!?\n]*", re.I)


def field_notes(got, fields, order):
    out = []
    for f in fields:                                                            # L1
        if not got.get(f):
            out.append(note("L1", "block", f"Missing field: {f}."))
    seen = [f for f in order if f in fields]
    if not any(n["rule"] == "L1" for n in out) and seen != fields:
        # D-523 (her scene 5, red for this alone): final() writes the fields in H3's order anyway: nothing reaches H3 wrong
        out.append(note("L1", "info", "Fields out of order (put back in order by the code): " + ", ".join(seen) + "."))
    return out


def script_notes(got, fields):
    out = []
    # D-731 (her scene 10, 07/12: "His body微 trembles"): a CJK character the writer let slip is read by H3 as a word
    cjk = sorted({c for f in fields for c in re.findall(r"[぀-ヿ㐀-鿿가-힯]", str(got.get(f) or ""))})
    if cjk:
        out.append(soft(note("L37", "block", f"Characters from another script in the text ({''.join(cjk)}): write it in English only.")))
    return out


def check(b, got, order, align="", prev=""):
    """The rules L1-L13 on one scene's answer -> notes [{rule, level, text, soft?}]. level: block (retry, then red; a soft block
    turns yellow after the last try) · warn · info. prev = the final prompt of the scene before (L11, L12)."""
    if b.get("still"):
        import director_image
        return director_image.check(b, got, order)
    fmt, t = b["fmt"], b["time"]
    fields = fmt["fields"]
    out = field_notes(got, fields, order)
    summary = got.get("summary", "") if "summary" in fields else ""
    if summary and not re.search(r"[^\W\d_]{2,}", re.sub(r"\[[^\]]*\]|<[^>]*>", " ", summary)):       # L33
        out.append(soft(note("L33", "block", "The summary has only its [task] and labels: write in words what happens in the video.")))
    meta = [f"{f}: \"{m.group().strip()[:90]}\"" for f in fields if f not in ("subject_definitions", "retention_analysis")
            and (m := META_WORDS.search(DLG.sub("", got.get(f, ""))))]
    if meta:                                                                    # L34: the video model never reads the REQUEST
        out.append(soft(note("L34", "block", "; ".join(meta) + " talks about the request, not the video: write only what is "
                                             "seen and heard.")))
    body = "\n".join(got.get(f, "") for f in fields)
    used = {f"<{m.group(1)} {m.group(2)}>" for m in TAG.finditer(body)}
    for tag in sorted(used - set(b["tags"])):                                   # L2
        out.append(note("L2", "block", f"{tag} does not exist in scene {b['n']}." + (f" {b['pic_count']}" if b.get("pic_count") else "")))
    vtags = {v["tag"] for v in b.get("voices") or []}                         # D-514: Gibson's voice in a sound slot is a voice
    for tag, role in b["tags"].items():                                         # L3
        # D-466 (her rule): every tag sent to the sampler is named, else asked again (soft: yellow after the last try). A voice
        # with no line leaves the references (silent_voices), so it is not asked for
        if role not in ("first_frame", "last_frame", "anchor_first") and tag not in used \
                and tag != (b.get("track") or {}).get("tag"):            # the track: the code names it itself (D-526)
            out.append(note("L3", "warn", f"{tag} is never used.") if role == "voice" or tag in vtags else
                       soft(note("L3", "block", f"{tag} is sent to the video model but your text never names it: name it where "
                                                "it is used (H3 uses a reference only if the prompt names it).")))
    tr = b.get("track") or {}
    desc_f = "detailed_description" if "detailed_description" in fields else "integrated_multimodal_description"
    if tr.get("tag") and not tr.get("guide") and tr["tag"] not in got.get(desc_f, ""):   # L15 (D-466): the track named in its shot
        # D-526: no more asking the writer twice for one tag; the code writes it in (h3_profile.audio_prompt)
        out.append(note("L15", "info", f"{tr['tag']} (the scene's track) was not named in the timeline: the code added it."))
    asked = next((x for x in re.findall(r"(?<![\w@])@audio_\d+(?![\w-])", b.get("request") or "", re.I)
                  if x.lower() not in (b.get("at_tags") or {})                             # a sound that is sent is not missing
                  and x.lower() not in {w["alias"] for w in b.get("fx_windows") or []}), None)
    if not any(tr.get(k) for k in ("tag", "mix", "sing", "window")) and (asked or b.get("prev_track")):   # D-518 (her scene 6)
        out.append(note("track", "warn", (f"YOUR REQUEST names {asked}" if asked else f"Scene {b['n'] - 1} plays the track") +
                        ", but this scene sends NO track to the video model: the music stops here. Why: " +
                        (b.get("track_why") or "unknown") + "."))
    out += _track_role(b, got, fields) + _audio_times(b, got, desc_f)           # L16 / L17 (D-467)
    out += _ambient_field(b, got, fields)                                       # L27 (D-542)
    out += _fx_described(b, got, fields)                                        # L36
    out += _in_time(b, got, desc_f)                                             # L22 (D-514)
    out += _lips_closed(b, got, desc_f)                                         # L28 (D-568, only with the switch)
    body_all = DLG.sub("", "\n".join(got.get(f, "") for f in fields))
    away = [nm for nm in b.get("absent") or [] if re.search(r"(?<!\w)" + re.escape(nm) + r"(?!\w)", body_all, re.I)]
    if away:                                                                    # L18 (D-467): only the scene's people
        out.append(note("L18", "block", f"{', '.join(away)} {'is' if len(away) == 1 else 'are'} not in this scene (the "
                                             "request does not name them): take them out of every field — no definition, no "
                                             "mention, not even off-screen."))
    lo, hi = t["drop_s"], _visible_end_s(t)                                         # L4
    shots = list(SHOT.finditer(body))
    last = -1.0
    for i, m in enumerate(shots):
        num = int(m.group(1))
        if num != i + 1:
            out.append(note("L4", "block", f"[Shot {num}] comes where [Shot {i + 1}] should."))
            break
        if m.group(2) is None:
            if i > 0:
                out.append(note("L4", "block", f"[Shot {num}] has no time (At MM:SS.mmm)."))
            continue
        at = int(m.group(2)) * 60 + float(m.group(3))
        if i == 0:                                     # D-467: soft (a late time, the early one the code takes out)
            out.append(soft(note("L4", "block", "[Shot 1] takes no time: it starts the video. Put the time after the opening "
                                                "picture: \"[Shot 1] <the opening> ... At MM:SS.mmm, <the action>\".")))
        elif at > hi + 1e-6:
            out.append(note("L4", "block", f"[Shot {num}] At {_mmss(at)} is past the end ({hi:.2f} s)."))
        elif at < lo - 1e-6:
            out.append(note("L4", "block", f"[Shot {num}] At {_mmss(at)} is in the part that gets cut (before {lo:.2f} s)."))
        elif at <= last:
            out.append(note("L4", "block", f"[Shot {num}] At {_mmss(at)} does not come after the shot before."))
        last = max(last, at)
    if not shots:
        out.append(note("L4", "block", "No [Shot 1]: the description starts with [Shot 1]."))
    if b["speakers"]:                                                           # L5
        for s in sorted({int(x) for x in SPEAKER.findall(body)}):
            if f"S{s}" not in b["speakers"] + [(b.get("outside") or {}).get("sx")]:     # D-743: a voice outside the CAST
                out.append(note("L5", "block", f"S{s} is not in this scene."))
    desc = got.get("detailed_description", "")                                  # L5b (D-425): a line of dialogue needs its Sx
    if b["speakers"] and "<d>" in desc and not SPEAKER.search(desc):
        out.append(note("L5", "block", "A line of dialogue has no speaker: write <Subject N> (S1) in the sentence of <d>...</d>."))
    if align:                                                                   # L6
        out.append(note("L6", "info", "Alignment line set by code."))
    if fmt.get("words") and got.get("detailed_description"):                    # L7
        w = len(got["detailed_description"].split())
        a, z = fmt["words"]
        if not a <= w <= z:
            out.append(note("L7", "warn", f"{w} words: H3 likes {a}-{z}."))
    out += script_notes(got, fields)
    # L8 (the summary's [task]) is gone (D-734): summary_task writes it from the brief, asking the writer only burned her retries
    out += _against_scene(b, got, fields, prev)
    out += line_owners(b, got)                                                  # L19 (D-491): her lines, her speakers
    # L21 (D-503, her scene 2 of 16/11: "<Subject 1> stands in <Subject 3>" with no <Subject 3> defined — the hallway's picture
    # was off, the place came with the scene before): a <Subject N> used but never defined = asked again (soft)
    if "subject_definitions" in fields:
        have = {m.group(1) for m in (re.match(r"\W*<Subject (\d+)>", ln) for ln in got.get("subject_definitions", "").splitlines()) if m}
        used = sorted({m for f in fields if f != "subject_definitions" for m in re.findall(r"<Subject (\d+)>", got.get(f, ""))},
                      key=int)
        loose = [f"<Subject {n}>" for n in used if n not in have]
        if loose:
            out.append(soft(note("L21", "block", f"{', '.join(loose)} {'is' if len(loose) == 1 else 'are'} used but never defined "
                                                 "in subject_definitions: define it there (with its picture) or, with no picture "
                                                 "here, write it in words without the tag.")))
    return out


_HISS_NOISE = re.compile(r"\b(?:tape|static|analog)\s+hiss\b|\bfilm\s+grain\b", re.I)


def _ambient_field(b, got, fields):
    """D-542 L27 (soft): a `#place [..]` asked for a background and the sound fields came back empty: asked again, never copied
    in by the code (her words are not English)."""
    out = []
    snd_txt = got.get("overall_soundscape") or ""
    if "overall_soundscape" in fields and snd_txt and _HISS_NOISE.search(snd_txt) and not re.search(
            r"\b(?:hiss|tape|static)\b", b.get("request") or "", re.I):
        out.append(note("L27", "warn", "overall_soundscape asks for tape hiss / film grain as audio: keep visual grain in "
                                       "detailed_description so H3 does not add a hiss tail."))
    acts = [a for a in b.get("ambient") or [] if a.get("words") or a.get("sound")]
    layers = [f for f in ("overall_soundscape", "non_diegetic_music") if f in fields]
    if not acts or not layers or any(not _NONE_SOUND.match(got.get(f) or "") for f in layers):
        return out
    out.append(soft(note("L27", "block", "The REQUEST asks for a background (#" + ", #".join(
        (a["place"] or "@" + SCENE_HASH)[1:] for a in acts) + "): write it in " + " or ".join(layers) + ", in English, from the "
        "first frame to the last.")))
    return out


_NONE_SOUND = re.compile(r"^\s*(?:N/?A|none|silence|-)?\s*\.?\s*$", re.I)


AT_TIME = re.compile(r"\bAt\s+(\d+):(\d+(?:\.\d+)?)", re.I)
# D-745: "<d>...</d> at 00:01.400" / "</d>, At 00:01.400" times its line; "</d> At 00:03.000, ..." opens the next one
_AT_AFTER = re.compile(r"(?:\s*,\s*[Aa]t|\s+at)\s+(\d+):(\d+(?:\.\d+)?)")


_FX_EVENT = re.compile(r"\b(fart|flatulence|burp|belch|bang|thud|crash|scream|shout|laugh|giggle|slap|clap|whistle|cough|sneeze|"
                       r"moan|groan|growl|honk|snore|hiccup)(?:s|es|ed|ing)?\b", re.I)
_HEARD = re.compile(r"\b(?:sounds?|noises?|audible|heard|resonant|resonates?)\b", re.I)


def _fx_described(b, got, fields):
    """L36 (her scene 3, 29/11: "a loud, resonant fart ... wet and gurgling" beside the window = H3 made a second one after
    it): a windowed copy is her file; the writer gives gesture, reaction and time, never the sound. Soft: asked again."""
    windows = b.get("fx_windows") or []
    if not windows:
        return []
    events = {m.group(1).lower() for w in windows for m in _FX_EVENT.finditer(w.get("about") or "")}
    if events & {"fart", "flatulence"}:
        events |= {"fart", "flatulence"}
    marks = [x for w in windows for x in (w.get("tag"), w.get("alias"),
                                          _mmss(float(w["hit_s"])) if w.get("hit_s") is not None else None) if x]
    bad = []
    for f in ("summary", "detailed_description", "integrated_multimodal_description", "overall_soundscape"):
        if f not in fields:
            continue
        after = False                       # the sentence right after the one that holds the tag or the time
        for sent in re.split(r"(?<=[.!?])\s+", DLG.sub("", got.get(f, ""))):
            at_it = any(x.lower() in sent.lower() for x in marks)
            if (any(m.group(1).lower() in events for m in _FX_EVENT.finditer(sent)) or (at_it and _HEARD.search(sent))
                    or (after and re.match(r"\W*(?:the|this|that) sound\b", sent, re.I))) and f not in bad:
                bad.append(f)
            after = at_it
    if not bad:
        return []
    names = ", ".join(w.get("alias") or "the fixed sound effect" for w in windows)
    return [soft(note("L36", "block", f"Your {', '.join(bad)} describes the sound of {names}, which is a supplied file. Take out "
                                      "every word that names or qualifies that sound; keep the gesture, the reaction and the time."))]


def _track_role(b, got, fields):
    """D-467 L16 (soft): the named track's role is the writer's — it must be there and agree with the scene: a line in
    subject_definitions, a retention line with an official marker, and no fully_copy (= the WHOLE final audio) over a spoken line."""
    tag = (b.get("track") or {}).get("tag")
    if not tag or (b.get("track") or {}).get("guide") or (b.get("track") or {}).get("sing"):     # the code's lines
        return []
    bad = []
    if "subject_definitions" in fields and not any(tag in ln for ln in got.get("subject_definitions", "").splitlines()):
        bad.append(f"define {tag} in subject_definitions (the scene's audio track: copied or only referenced)")
    mark = audio_marker(got, tag) if "retention_analysis" in fields else "skip"
    if not mark:
        bad.append(f"give {tag} one retention line \"{tag}: fully_copy | partially_copy | reference - reason\", chosen from "
                   "the request")
    elif mark == "fully_copy" and DLG.search("\n".join(got.get(f, "") for f in fields if f not in ("subject_definitions",
                                                                                                       "retention_analysis"))):
        bad.append(f"{tag} is fully_copy (the WHOLE final audio) but someone speaks in this scene: a voice on top of it = "
                   "partially_copy")
    # D-494 (her phonk never heard, 15/11): copied but only DESCRIBED ("a phonk track with a fast tempo...") = H3 composes new
    # music; its manual names the tag where the layer belongs ("<Audio 2> is directly reused as the complete audience-only score")
    if False and mark in ("fully_copy", "partially_copy"):   # D-526: the code names the track itself (h3_profile.place_track)
        bad.append(f"name {tag} in non_diegetic_music (overall_soundscape if the characters hear it), H3's own form: \"{tag} is "
                   "directly reused as the audience-only score\" — the music only described, without its tag, makes the video "
                   "model compose NEW music")
    return [soft(note("L16", "block", "The scene's audio track: " + "; ".join(bad) + "."))] if bad else []


WORDS_PER_S = 3.5                                    # D-514: a brisk spoken pace (shouts are fast); at least half a second


def tail_quiet_for(s, scenes):
    """D-568: True when the switch is on and the scene AFTER this one is attached to it (only the fact, never its content)."""
    nxt = scenes[s["n"]] if s["n"] < len(scenes) else None
    return bool(TAIL_QUIET and nxt and nxt.get("attach") in ATTACHED)


def tail_quiet_line(b):
    t = b["time"]
    return (f"HAND-OVER: the next scene goes on from the last frames of this one. Nobody speaks after {_mmss(t['render_s'] - TAIL_QUIET_S)} "
            f"(the last {TAIL_QUIET_S:.1f} s are silent: still, calm, mouths at rest), and the sentence that follows the LAST spoken line "
            "says the speaker closes the lips and holds still.")


def _quiet_s(b):
    return TAIL_QUIET_S if b.get("tail_quiet") else 0.0


def request_fit(b):
    """D-518 (her scene 8: three lines, 23 words = ~6.6 s of speech in a 4.96 s video): HER request does not fit its duration.
    Read from the REQUEST alone (no writer): a yellow note that says how long the scene should be. The writer cannot fix it."""
    t = b["time"]
    lines = quote_inventory(b)
    out = [note("owner", "warn", f"YOUR REQUEST: \"{x['text'].strip()[:60]}\" has no sure speaker (its sentence names more than "
                                 "one person, or none): the writer chooses who says it. Check it in the prompt; to lock it, put "
                                 "the speaker ALONE in the sentence of the quote (e.g. `@Succubus dice \"...\"`).")
           for x in lines if not x["speaker"] and len(b.get("speaker_names") or {}) > 1]
    hi = _visible_end_s(t)
    need = sum(max(0.5, len(_words(x["text"]).split()) / WORDS_PER_S) for x in lines)
    have = hi - t["drop_s"] - _quiet_s(b)
    if len(lines) < 2 or need <= have + 0.05:
        return out
    return out + [note("fit", "warn", f"YOUR REQUEST: {len(lines)} lines = about {need:.1f} s of speech, the video has {have:.2f} s "
                                f"({_mmss(t['drop_s'])}-{_mmss(hi)}): H3 will rush or cut them. Make the scene about "
                                f"{need + 1.5:.0f} s long, or move a line to the next scene.")]


def _lips_closed(b, got, desc_f):
    """L28 (D-568): before an attached scene the text AFTER the last spoken line says the lips close. Soft: asked again, then yellow."""
    if not b.get("tail_quiet"):
        return []
    body = got.get(desc_f, "")
    last = None
    for last in DLG.finditer(body):
        pass
    if last is None or LIPS_SHUT.search(body[last.end():]):
        return []
    return [soft(note("L28", "block", "The next scene goes on from this one's last frames: after the LAST spoken line write that the "
                                      "speaker closes the lips and holds still."))]


def _in_time(b, got, desc_f):
    """L22 (D-514, her scene 1 of 16/11: "At 00:05.167" = the very end of a 5.17 s video, then "Gib.. erm...", the clapper,
    the laugh and "Sorry i can't remember shit" all after it): every action and line of the REQUEST happens inside the video.
    An "At MM:SS" outside it (L4 has the [Shot N] ones; L17 the rest when the track has times), a line that starts too late to
    be said before the end (its words at 3.5 a second), a quoted line of the REQUEST never spoken. Soft: asked again, then yellow."""
    body = got.get(desc_f, "")
    if not body:
        return []
    t, bad = b["time"], []
    lo, hi = t["drop_s"], _visible_end_s(t)
    end_s = hi - _quiet_s(b)                       # D-568: a line has to END before the quiet tail
    heads = [(m.start(), m.end()) for m in SHOT.finditer(body)]
    shots = [a for a, _z in heads] or [0]
    marks = [(m.start(), int(m.group(2)) * 60 + float(m.group(3))) for m in SHOT.finditer(body) if m.group(2)]
    inline = [(m.start(), int(m.group(1)) * 60 + float(m.group(2))) for m in AT_TIME.finditer(body)
              if not any(a <= m.start() < z for a, z in heads)]
    marks = sorted(marks + inline)
    if not b.get("times"):
        late = [v for _p, v in inline if not lo - 1e-6 <= v <= hi + 1e-6]
        if late:
            bad.append(f"At {_mmss(late[0])} is outside the video ({_mmss(lo)}-{_mmss(hi)})")
    speech_end, speech_mark = {}, {}
    for d in DLG.finditer(body):
        start = max((x for x in shots if x <= d.start()), default=0)
        mark, when = ([(p, v) for p, v in marks if start <= p < d.start()] or [(start, lo)])[-1]
        need = max(0.5, len(_words(d.group(1)).split()) / WORDS_PER_S)
        before = body[_sentence_start(body, d.start()):d.start()]
        if b.get("line_times") and re.sub(r"(?:\.{2,}|…+)", "", re.sub(r"\[[^\]]+\]", "", d.group(1))).strip():
            # D-745 (her kitchen scene 4: the (S2) voice's line had no At and took the (S1) line's): each line has its own
            # time, before it in its sentence or right after its </d> (h3_plan.first_line_untimed reads both)
            pre, post = list(AT_TIME.finditer(before)), _AT_AFTER.match(body, d.end())
            if pre:
                when = int(pre[-1].group(1)) * 60 + float(pre[-1].group(2))
            elif post:
                mark, when = d.end(), int(post.group(1)) * 60 + float(post.group(2))
            else:
                bad.append(f"<d>{d.group(1).strip()[:50]}</d> has no At MM:SS.mmm in its own sentence: write the "
                           "At in the very sentence that holds this <d> (move it there, or join to it the sentence that introduces "
                           "the voice), each time written once; an At in an earlier sentence times another moment")
            if pre or post:
                if b.get("line_lead_s") is not None and when < b["line_lead_s"] - 1e-6:
                    bad.append(f"<d>{d.group(1).strip()[:50]}</d> starts at {_mmss(when)}: nobody speaks before "
                               f"{_mmss(b['line_lead_s'])}, while the picture settles")
        ids = SPEAKER.findall(before)
        if ids:
            speaker = ids[-1]
            if speech_mark.get(speaker) == mark:
                # No new timestamp: prose says the next line follows, rather than restarting the same clock.
                when = max(when, speech_end[speaker])
            if when < speech_end.get(speaker, lo) - 0.05:
                bad.append(f"S{speaker} has overlapping dialogue at {_mmss(when)}; give sequential lines separate time")
            speech_end[speaker] = max(speech_end.get(speaker, lo), when + need)
            speech_mark[speaker] = mark
        if when + need > end_s + 0.05:
            bad.append(f"<d>{d.group(1).strip()[:50]}</d> starts at {_mmss(when)} and needs about {need:.1f} s: " +
                       (f"the last {TAIL_QUIET_S:.1f} s are silent (the next scene goes on from them), speech ends by {_mmss(end_s)}"
                        if b.get("tail_quiet") else f"the video ends at {_mmss(hi)}"))
    spoken = [(_words(text), (b.get("speaker_names") or {}).get(sx, "")) for text, sx in _dlg_speakers(got, b)]
    # Compare occurrences, not just a set of strings: two speakers saying "Yes" still require two utterances.
    consumed = set()
    missing = []
    for line in quote_inventory(b):
        q, who = line["text"], line["speaker"] or "unassigned speaker"
        match = next((i for i, (words, owner) in enumerate(spoken) if i not in consumed and same_line(words, _words(q))
                      and (not line["speaker"] or owner.lower() == line["speaker"].lstrip("@").lower())), None)
        if match is None:
            # A missing required utterance is a contract failure; duration estimates remain advisory.
            missing.append(note("L23", "block", f"\"{q.strip()[:60]}\" ({who}) is in the REQUEST but nobody says it."))
        else:
            consumed.add(match)
    if (b.get("track") or {}).get("sing"):              # 🎤: the song times the lines, no words-per-second estimate
        return missing
    fit = request_fit(b)
    if not bad:
        return fit + missing
    return fit + missing + [note("L22", "block", "Everything the REQUEST asks happens INSIDE the video (" + f"{_mmss(lo)}-{_mmss(hi)}): "
                 + "; ".join(bad) + ". Give each action and line its time, early enough to finish before the end.")]


def _audio_times(b, got, desc_f):
    """D-467 L17 (soft, only when the ✨ gave the track's times): every spoken line has its time (the last At before it in its
    shot), on a moment of the audio (0.15 s before to 1.0 s after one of its times); every time written is inside the video.
    Her request's "after the first note" / "a punch on every beat" ends up as At times, checked."""
    times = b.get("times") or []
    body = got.get(desc_f, "")
    if not times or not body:
        return []
    t = b["time"]
    shots = [m.start() for m in SHOT.finditer(body)] or [0]
    marks = [(m.start(), int(m.group(2)) * 60 + float(m.group(3))) for m in SHOT.finditer(body) if m.group(2)]
    marks += [(m.start(), int(m.group(1)) * 60 + float(m.group(2))) for m in AT_TIME.finditer(body)]
    marks.sort()
    bad = []
    for d in DLG.finditer(body):
        start = max((x for x in shots if x <= d.start()), default=0)
        when = [v for p, v in marks if start <= p < d.start()]
        line = d.group(1).strip()[:50]
        if not when:
            bad.append(f"<d>{line}</d> has no time: write \"At MM:SS.mmm, ...\" before it, from the audio's times")
        elif not any(x - 0.15 <= when[-1] <= x + 1.0 for x in times):
            bad.append(f"<d>{line}</d> at {_mmss(when[-1])} is on no moment of the audio (its times: "
                       f"{', '.join(_mmss(x) for x in times)})")
    hi = _visible_end_s(t)
    out_of = [v for _p, v in marks if not t["drop_s"] - 1e-6 <= v <= hi + 1e-6]
    if out_of:
        bad.append(f"{_mmss(out_of[0])} is outside the video ({_mmss(t['drop_s'])}-{_mmss(hi)})")
    # D-518 (her Run 16/11: three yellow L17 on lines that were fine): the music's beats are taste, not a wrong face / voice:
    # never asked again (a call saved), never on the face
    return [note("L17", "info", "Times: " + "; ".join(bad) + ".")] if bad else []


def _against_scene(b, got, fields, prev):
    """D-464 (her 13/11): L10 music N/A over the scene's own track · L11 a line of the scene before said again · L12 the music
    starting again in an attached scene · L13 a Character defined with somebody else's picture (Gibson with the place's)."""
    out, n = [], b["n"]
    tr = b.get("track")
    music = got.get("non_diegetic_music", "")
    if tr is not None and not any(tr.get(k) for k in ("mix", "guide", "sing", "window")) and "non_diegetic_music" in fields and NONE_TXT.match(music or ""):   # L10
        # D-467: the named track too (the writer writes that field again); soft there: a track the characters hear is his call
        n10 = note("L10", "block", "non_diegetic_music is N/A, but this scene has its own audio track: describe it (or say "
                                   "that the scene's track plays) — N/A makes the video model silence it.")
        out.append(note("L10", "info", "non_diegetic_music was N/A over the scene's track: the code placed the track.")
                   if tr.get("tag") else n10)
    if tr is not None and tr.get("mix"):                                                                         # L31: the music is the code's, not the video model's
        said = [f for f in ("summary", "detailed_description", "overall_soundscape") if f in fields and HEARD_MUSIC.search(DLG.sub("", got.get(f, "")))]
        if said:
            out.append(note("L31", "block", f"{', '.join(said)} name music, a song, a track, a beat, bass or rhythm: the video model gets no music in "
                                            "this scene (the code lays it under the video afterwards). Take every such mention out; the people may "
                                            "dance, but nothing plays."))
    if b.get("attached") and prev and not (tr or {}).get("sing"):                                                # L11 (a chorus repeats)
        old = {_said_line(x) for x in DLG.findall(prev)}
        for x in DLG.findall("\n".join(got.get(f, "") for f in fields)):
            w = _said_line(x)
            if len(w.split()) >= 2 and w in old:
                out.append(soft(note("L11", "block", f"<d>{x.strip()[:80]}</d> was already said in scene {n - 1}: write what "
                                                     "comes next, never the same line again.")))
                break
    if b.get("attached"):                                                                                        # L12
        pm = LAST_MUSIC.search(prev or "")
        goes_on = bool((tr or {}).get("continues")) or bool(pm and not NONE_TXT.match(pm.group(1).strip()))
        if goes_on:
            for f in ("non_diegetic_music", "overall_soundscape"):
                hit = next((x for x in re.split(r"(?<=[.!?])\s+", got.get(f, "")) if MUSIC_W.search(x) and RESTART.search(x)), None)
                if hit:
                    out.append(soft(note("L12", "block", f"{f}: \"{hit.strip()[:90]}\" — the music of scene {n - 1} goes on in "
                                                         "this scene: it does not begin or come in again.")))
                    break
    if b.get("attached") and prev and not b.get("prev_turn"):                                                     # L14
        want = b.get("prev_scale") or shot_size(end_of(prev))
        body = got.get("detailed_description") or got.get("integrated_multimodal_description") or ""
        m = SHOT.search(body)
        opening = " ".join(re.split(r"(?<=[.!?])\s+", body[m.end():].strip())[:2]) if m else ""
        have = shot_size(opening)
        if want and have and want != have:
            out.append(soft(note("L14", "block", f"Scene {n - 1} ends on a {want}; your [Shot 1] opens on a {have}: open on the "
                                                 f"same {want} (the video model cuts right after the held frames otherwise).")))
    return out + picture_owner_notes(b, got)


def picture_owner_notes(b, got):
    out = []
    owners, people = b.get("owners") or {}, b.get("people") or []
    for ln in got.get("subject_definitions", "").splitlines():                                                  # L13
        if not SUBJ_LINE.match(ln):
            continue
        first_pic = PIC.search(ln)
        lead = ln[:first_pic.start()] if first_pic else ln
        named = [p for p in people if re.search(r"(?<![\w@])" + re.escape(p) + r"(?!\w)", lead[:120], re.I)]
        pics = PIC.findall(ln)
        if len(named) != 1 or not pics:
            continue
        who = named[0]
        mine = [t for t, o in owners.items() if o and o.lower() == who.lower()]
        wrong = [t for t in pics if t in owners and t not in mine]
        if wrong and not any(t in mine for t in pics):
            whose = ", ".join(f"{t} is " + (f"{owners[t]}'s" if owners[t] else "not a Character's picture") for t in wrong)
            out.append(soft(note("L13", "block", f"{who} is defined with {', '.join(wrong)} ({whose}). " +
                                 (f"{who}'s pictures here: {', '.join(mine)}." if mine else
                                  f"{who} has no picture in this scene: describe {who} in words, with no <Picture N>."))))
    return out


def voice_lines(profile, b, got):
    """D-419 (SPEC 3.2): the code's own lines after each voice definition in subject_definitions — the voice note (hers or the
    ✨) and the profile's fixed lines (the audio is the voice's IDENTITY, never a sound to copy). The LLM can't forget them."""
    fixed = getattr(profile, "VOICE_LINES", None)
    if not fixed or "subject_definitions" not in got or not b.get("voices"):
        return got
    rows = got["subject_definitions"].splitlines()
    for v in b["voices"]:
        tag = v["tag"]
        lead = "Voice characteristics observed in" if getattr(profile, "VOICE_OLD_STYLE", False) else "Voice guidance supplied for"
        words = voice_words(v, sex_of(b))
        add = ([f"{lead} {tag}: {words}."] if words else []) + \
              [x.format(tag=tag) for x in fixed]
        add = [x for x in add if x.lower() not in got["subject_definitions"].lower()]
        at = next((i for i, r in enumerate(rows) if r.strip().startswith(tag)), None)
        rows = rows[:at + 1] + add + rows[at + 1:] if at is not None else rows + add
    # Only dress a <Subject N> line with a voice note when that person actually speaks or vocalizes in this scene: a silent
    # person's voice note on <Subject 1> can bleed onto the one who does speak.
    heard = b["voices"]
    has_text = any(f not in ("subject_definitions", "retention_analysis") and isinstance(txt, str) and txt.strip()
                   for f, txt in (got or {}).items())
    if has_text or b.get("sounders"):
        said = {sx for _t, sx in _dlg_speakers(got, b) if sx}
        names = {str(x).lower() for x in b.get("sounders") or []}
        names |= {str((b.get("speaker_names") or {}).get(sx) or "").lower() for sx in said}
        heard = [v for v in heard if (v.get("sx") and v["sx"] in said) or str(v.get("who") or "").lower() in names]
    sexes = sex_of(b)
    rows = [person_voice(r, heard, sexes) for r in rows]
    return {**got, "subject_definitions": "\n".join(rows)}


_FEM = {"she": "he", "her": "his", "hers": "his", "herself": "himself"}
_MASC = {"he": "she", "his": "her", "him": "her", "himself": "herself"}
_PRON = re.compile(r"\b(she|her|hers|herself|he|his|him|himself)\b", re.I)


_NOUN_TO = {"m": {"woman": "man", "women": "men", "girl": "boy", "girls": "boys", "lady": "man", "female": "male",
                  "gal": "guy"},
            "f": {"man": "woman", "men": "women", "boy": "girl", "boys": "girls", "gentleman": "woman", "guy": "woman",
                  "male": "female", "lad": "girl"}}
_LIKE = re.compile(r"(?:\blike|\bas|\bresembl\w*|\bas if|\bas though|\bsimilar to|\bpass(?:es|ing)? for|\bmistaken for)"
                   r"(?:\s+(?:a|an|the|some))?(?:\s+[\w-]+){0,2}\s*$", re.I)
_NOT_OWNED = {"and", "or", "but", "as", "with", "to", "in", "on", "at", "from", "for", "while", "when", "then", "again",
              "back", "up", "down", "off", "out", "is", "was", "away", "into", "over", "close", "closely", "a", "an", "the"}
# the noun that says what the person IS: "A woman ...", "huudis, a young woman", "he is a tall man" (not "smiles at the boy")
_HIM = re.compile(r"(?:^|[,:;\u2014(]\s*|\b(?:is|was|being)\s+)(?:a|an|the)\s+(?:[\w-]+\s+){0,3}$", re.I)   # H3's guide: "is the young woman in"
_VOICE_BIT = re.compile(r"\b(?:voice|voiced|timbre|sounds?|sounding|vocal)\b", re.I)


def sex_words(txt, g):
    """D-605 (her mall film: "<Subject 1> is huudis, a young woman with long blonde hair" for an M huudis, after the ✨ of his
    photos had said "a young woman ... she"): a text about ONE person whose M / F she set -> its pronouns and its gendered
    nouns follow her choice. Left as written: what he only looks LIKE ("a man who looks like a woman", "dressed as a girl"),
    a sentence about the voice (her voice note is hers), "feminine / masculine" (a look, not a sex), <d>...</d>."""
    if g not in _NOUN_TO or not txt:
        return txt
    words = _NOUN_TO[g]
    rx = re.compile(r"\b(" + "|".join(sorted(words, key=len, reverse=True)) + r")\b", re.I)
    out = []
    for bit in re.split(r"(<d>.*?</d>)", txt, flags=re.S):
        if bit.startswith("<d>"):
            out.append(bit)
            continue
        sents = re.split(r"(?<=[.!?;])(\s+)", bit)
        for i, s in enumerate(sents):
            if not s.strip():
                continue
            s = _PRON.sub(lambda m: _one_pron(m, s, g), s)
            if not _VOICE_BIT.search(s):               # "a female-sounding voice" in her voice note: hers, word for word
                s = rx.sub(lambda m, s=s: _case(m.group(0), words[m.group(0).lower()])
                           if _HIM.search(s[:m.start()]) and not _LIKE.search(s[:m.start()]) else m.group(0), s)
            sents[i] = s
        out.append("".join(sents))
    return "".join(out)


def _one_pron(m, s, g):
    """One pronoun of a one-person text -> g's ("her" before a word = his, else him)."""
    w = m.group(0).lower()
    if g == "m" and w == "her":
        nxt = re.match(r"\s+([a-z][\w-]*)", s[m.end():m.end() + 24], re.I)
        own = nxt and nxt.group(1).lower() not in _NOT_OWNED
        return _case(m.group(0), "his" if own else "him")
    swap = _FEM if g == "m" else _MASC
    return _case(m.group(0), swap[w]) if w in swap else m.group(0)


def pronouns_follow_definition(got, b=None):
    """D-577 / D-578 (her mall scene, 19/11: same text, two writer seeds; the seed that called huudis "she / her" lost his male
    voice): a person's pronouns follow her M / F (or her own definition line). CONSERVATIVE: a correct text comes out
    byte-identical. Sentence by sentence; a person is in play when named by tag OR by her name in words; only a sentence whose
    people are all one sex is touched; never inside <d>...</d>. When the scene holds both sexes, only the forms that are
    surely the mentioned person's change (he / she, and his / her before a word, not after a preposition): "smirks at her"
    or "looks at her face" may be someone else. A sentence with nobody named follows the one before only when that one was
    wrong too (the writer still on the wrong track). -> got"""
    gender = subject_sexes(got, b)
    if not gender:
        return got
    out = dict(got)
    sexes = sex_of(b or {})
    if sexes and out.get("subject_definitions"):
        # her M / F also rules the person's OWN definition line (the writer's "she" on huudis' line: H3 reads it first)
        rows = []
        for ln in out["subject_definitions"].splitlines():
            m = re.match(r"^\W*<Subject (\d+)>", ln)
            g = gender.get(m.group(1)) if m and m.group(1) in _set_by_her(got, b) else None
            if g and "<d>" not in ln:
                ln = sex_words(ln, g)          # D-605: "a young woman" on an M person's own line too, not only "she"
            rows.append(ln)
        out["subject_definitions"] = "\n".join(rows)
    names = {k: v for k, v in sexes.items()}
    for f in ("detailed_description", "integrated_multimodal_description", "summary", "overall_soundscape"):
        txt = out.get(f)
        if isinstance(txt, str) and txt:
            out[f] = _groups(_before_line(_follow(txt, gender, names), gender, names)[0], gender)
    return out


def _before_line(txt, gender, names):
    """Her scene 4 of 27/11 ("..., he speaks with a soft, warm, and sexy voice, his lips moving ... <Subject 2> (S1) says <d>",
    Succubus): the sentence before a line, with the other sex's he / she (or his / her voice, lips, mouth) and nobody of that
    sex named in it. Sure = that pronoun speaks and the only person named there or in the line's sentence is its speaker: swapped.
    -> (text, [(sentence, speaker's key, speaker's sex)] left for L35)"""
    bits, left = re.split(r"(<d>.*?</d>)", txt, flags=re.S), []
    for i in range(0, len(bits) - 1, 2):
        sents = re.split(r"((?<=[.!?…])\s+)", bits[i])
        if len(sents) < 3:
            continue
        head = _mentions(sents[-1], gender, names)
        if len({x[2] for x in head}) != 1 or not head[0][3]:
            continue
        key, g = head[0][2], head[0][3]
        other, he, his = ("m", "he", "his") if g == "f" else ("f", "she", "her")
        if i and not _mentions("".join(sents[:-3]), gender, names):
            continue                # "<d>..</d>. Her voice is soft." tells of the line just said: nobody new is on stage yet
        sent = sents[-3]
        mouth = rf"\b{his}(?=(?:\s+[\w-]+)?\s+(?:voice|lips|mouth)\b)"
        wrong = rf"\b{he}\b|{mouth}"
        ms = _mentions(sent, gender, names)
        if not re.search(wrong, sent, re.I) or any(x[3] == other for x in ms):
            continue
        speaks = rf"\b{he}(?=(?:\s+\w+ly)?\s+(?:speaks|says|replies|answers|shouts|whispers|talks)\b)|{mouth}"
        if {x[2] for x in ms} <= {key} and re.search(speaks, sent, re.I):
            swap = _MASC if g == "f" else _FEM
            sents[-3] = re.sub(wrong, lambda m: _case(m.group(0), swap[m.group(0).lower()]), sent, flags=re.I)
            bits[i] = "".join(sents)
        else:                       # her scene 7: "He tilts his head. His ... he shifts" = Gibson, named earlier in the paragraph
            para = "".join(sents[:-3]).split("\n\n")[-1]
            if re.search(speaks, sent, re.I) or all(x[3] != other for x in _mentions(para, gender, names)):
                left.append((sent, key, g))
    return "".join(bits), left


def _groups(txt, gender):
    """D-598 bis (her scenes 2-3: "the two women" = huudis + Succubus): "two women" / "both women" in a scene with fewer than two
    women (her M / F) -> "two people" / "both of them"; the same for men. Never inside <d>...</d>."""
    n = {"f": sum(1 for v in gender.values() if v == "f"), "m": sum(1 for v in gender.values() if v == "m")}
    bad = [w for w, x in (("women", "f"), ("men", "m")) if n[x] < 2 and n["f"] + n["m"] >= 2]
    if not bad:
        return txt
    rx = re.compile(r"\b(two|both)\s+(" + "|".join(bad) + r")\b", re.I)
    bits = re.split(r"(<d>.*?</d>)", txt, flags=re.S)
    for i in range(0, len(bits), 2):
        bits[i] = rx.sub(lambda m: m.group(1) + (" people" if m.group(1).lower() == "two" else " of them"), bits[i])
    return "".join(bits)


# D-598 bis (her mall film, 20/11, Sex set: huudis "her lips / She speaks / Her eyes close" all through scene 1). Who a pronoun
# is, the way a reader reads it: the subject of its clause; a clause that starts with a pronoun, or a sentence that names
# nobody, goes on with the person the text was about (the last subject). Only the forms that surely belong to that person
# change (he / she, his / her before a word, not after a preposition); a clause holding both sexes' pronouns, two subjects
# ("<A> and <B> wave"), or a later clause whose pronoun fits a person named / meant before it, stays as written.
_SUBJ = re.compile(r"\b(?:he|she)\b", re.I)
_CLAUSE = re.compile(r"(;\s*|,?\s+(?:while|whereas|but)\s+|,\s+(?=<Subject \d+>\s+\w+ing\b)|,?\s+and\s+(?=(?:he|she|his|her|<Subject|[A-Z])\b))")


def _mentions(text, gender, names):
    """[(start, end, key, sex)] of the people a text names: <Subject N> (by its number) and her names in words."""
    out = [(m.start(), m.end(), m.group(1), gender.get(m.group(1))) for m in re.finditer(r"<Subject (\d+)>", text)]
    for k, v in names.items():
        out += [(m.start(), m.end(), "name:" + k, v) for m in re.finditer(r"(?<![\w@<])" + re.escape(k) + r"(?!\w)", text, re.I)]
    return sorted(out)


def _clauses(sent):
    """_CLAUSE.split, but "between <Subject 1> and <Subject 2>" (or "between her X and his Y") stays one clause; so
    does D-735 "<Subject 1> on the left and <Subject 2> on the right"."""
    parts = _CLAUSE.split(sent)
    k = 1
    while k < len(parts):
        if re.fullmatch(r",?\s+and\s+", parts[k]) and (
                re.search(r"\bbetween\b[^,.;!?]*$", parts[k - 1], re.I)
                or (re.search(r"(?:<Subject \d+>|[A-Z]\w*)(?:\s+(?:on|at|to)\s+(?:the\s+)?[\w-]+)?\s*$", parts[k - 1])
                    and not re.match(r"(?:he|she|his|her)\b", parts[k + 1], re.I))):
            parts[k - 1:k + 2] = [parts[k - 1] + parts[k] + parts[k + 1]]
            continue
        k += 2
    return parts


def _sexes_in(text):
    """The sexes of the gendered pronouns in a text: {"m", "f"} subset."""
    got = set()
    for m in _PRON.finditer(text):
        w = m.group(0).lower()
        got.add("m" if w in _MASC else "f")
    return got


_SUBJ_PREP = re.compile(r"\b(?:after|before|since|until)\s+$", re.I)
_REP_SPEECH = re.compile(
    r"\b(?:says?|said|repl(?:y|ies|ied)|answers?|answered|explains?|explained|adds?|added|whispers?|whispered|"
    r"shouts?|shouted|thinks?|thought|knows?|knew|notices?|noticed|sees?|saw|feels?|felt|realizes?|realized|asks?|asked)"
    r"\s+(?:that|whether|if)\b", re.I)


def _follow(txt, gender, names):
    topic = None                                            # (key, sex) the text is about: the last clause subject
    prev = ""                                               # the sentence before, as it came out
    bits = re.split(r"(<d>.*?</d>)", txt, flags=re.S)
    for i in range(0, len(bits), 2):                        # odd = a <d> line: her words, untouched
        # her Run 10/12, scene 7 ("As the zoom reveals <Subject 2>'s masked figure, <Subject 1> (S1) says <d>..</d>, her voice
        # soft" became "his voice"): what follows a line is about its speaker
        spk = re.search(r"<Subject (\d+)>\s*\(S\d+\)[^<.!?]*$", bits[i - 2]) if i else None
        if spk and gender.get(spk.group(1)):
            topic = (spk.group(1), gender[spk.group(1)])
        sents = re.split(r"(?<=[.!?\u2026])(\s+)", bits[i])
        for j in range(0, len(sents), 2):
            parts = _clauses(sents[j])
            main, done = None, ""
            for c in range(0, len(parts), 2):
                cl = parts[c]
                ms = _mentions(cl, gender, names)
                # D-649 (her Run 22/11: "... but lifts her head to look directly at <Subject 2>. Her expression ... She shifts her
                # hips" on huudis): a person named right after a preposition is the object, not who the clause is about
                # ... unless an -ing verb follows ("ends with <Subject 1> holding her smile": he holds it)
                # or a temporal conjunction introduces a subject + finite verb ("after <Subject 1> finishes her line").
                obj = [x for x in ms if _PREP.search(cl[:x[0]])
                       and not re.match(r"(?:\u2019s|'s)?\s+(?:(?:still|\w+ly)\s+)?\w+ing\b", cl[x[1]:])
                       and not (_SUBJ_PREP.search(cl[:x[0]])
                                and re.match(r"\s+(?:(?:still|already|\w+ly)\s+)?[a-z]{3,}(?:s|ed|ing)\b", cl[x[1]:]))]
                # D-735 (her scene 11, 08/12: "the distance to <Subject 1>'s hand and <Subject 2>'s lower body"): a name joined by
                # "and" to an object is an object too
                for p, x in zip(ms, ms[1:]):
                    if p in obj and re.fullmatch(r"(?:\u2019s|'s)?(?:\s+[\w-]+){0,4}\s+and\s+", cl[p[1]:x[0]]):
                        obj.append(x)
                ms = [x for x in ms if x not in obj] + obj
                first = ms[0] if ms and ms[0] not in obj else None
                pre = cl[:first[0]] if first else cl
                # D-735: "As <Subject 1> finishes speaking, <Subject 2>'s bison mask remains static": the clause is the second one's
                then = first and re.fullmatch(r"(?:At [\d:.]+,\s*)?(?:as|when|while|once|until|since|if)\s+", pre, re.I) and \
                    next((x for x in ms if x not in obj and x[0] > first[1] and re.search(r",\s*$", cl[first[1]:x[0]])), None)
                # D-735: "<Subject 1> on the left and <Subject 2> on the right" is two people too
                pair = first and len(ms) > 1 and re.fullmatch(r"(?:\s+(?:on|at|to)\s+(?:the\s+)?[\w-]+)?\s*(?:,\s*|\s+and\s+)",
                                                              cl[first[1]:ms[1][0]])
                two = bool(pair) and ms[1][2] != first[2]
                if c == 0:
                    ctx = topic
                    # D-735 (her scene 11, 08/12: "... <Subject 2>'s scroto hanging down between his legs. His hips shift" went to
                    # her): the sentence before ends on the one person of that sex, with his own pronoun: the text is about him now
                    lead = _PRON.search(pre) if not first or _led(pre) else None
                    if ctx and lead and _sexes_in(lead.group(0)) != {ctx[1]}:
                        tail = list(_PRON.finditer(prev))
                        fit = {(x[2], x[3]) for x in _mentions(prev, gender, names) if x[3] in _sexes_in(lead.group(0))
                               and tail and x[1] <= tail[-1].start()}
                        if len(fit) == 1 and _sexes_in(tail[-1].group(0)) == _sexes_in(lead.group(0)):
                            ctx = fit.pop()
                else:                                       # a later clause: a pronoun that fits somebody before it is theirs
                    before = _mentions(done, gender, names)
                    ctx = main
                    want = _sexes_in(cl[:first[0]] if first else cl)
                    if want and (want & ({x[3] for x in before} | _sexes_in(done))) - ({main[1]} if main else set()):
                        # D-735 (her scene 11, 08/12: "tightening onto <Subject 2>'s backside while his mesh overlay sways. His
                        # fingers tighten" went to her): the one person of that sex named before it is who the text is about now
                        fit = {(x[2], x[3]) for x in before if x[3] in want}
                        ctx = fit.pop() if len(fit) == 1 and len(want) == 1 else None
                if then:                                    # "<B> nods, his smile fading" may be A's smile: as written
                    own = (then[2], then[3])
                    seg = [(0, then[0], (first[2], first[3])), (then[0], len(cl), own if then[3] == first[3] else None)]
                elif first and not _led(pre):              # its subject is the first person it names
                    own = None if two else (first[2], first[3])
                    topic = topic if own else None          # D-735: two people named, a "her" after them is either one
                    seg = [(0, len(cl), own)]
                elif first and pre.rstrip().endswith(","):  # "As she finishes speaking, <Subject 3> enters"
                    seg = [(0, first[0], ctx), (first[0], len(cl), None if two else (first[2], first[3]))]
                    own = seg[-1][2]
                else:                                       # its subject is a pronoun (or nobody is named): the one before
                    own = ctx
                    lead = _PRON.search(pre)
                    # D-735 (her scene 11: "Her nails trail a strand from his skin as she lifts her hand" after a "he"): both
                    # sexes here and it opens on the other one's: the writer knows who it is, the code no longer does.
                    # Also guard contrast sentences ("she ... and he ...") and possessive-led sentences matching a same-sex object.
                    # her Run 10/12, scene 8: "arcing away from <Subject 1> as she slides out" (she = the one just named)
                    if own and lead and _sexes_in(lead.group(0)) != {own[1]} and (
                            len(_sexes_in(cl)) > 1
                            or (c == 0 and len(_sexes_in(sents[j])) > 1)
                            or (first and first[3] == own[1])
                            or any(x[3] in _sexes_in(lead.group(0)) and x[1] <= lead.start() for x in obj)):
                        own = topic = None
                    seg = [(0, len(cl), own)]
                other_before = {x[3] for x in _mentions(done, gender, names) if x[3]} if done else set()
                new = ""
                for a, z, who in seg:
                    piece = cl[a:z]
                    psex = _sexes_in(piece)
                    has_subj_or_refl = bool(re.search(r"\b(?:he|she|himself|herself)\b", piece, re.I))
                    if who and who[1] and len(psex) < 2 and (has_subj_or_refl or not ((psex - {who[1]}) & other_before)):
                        # D-735 ("the tick of <Subject 1>'s chain bracelet as her hand moves", "<Subject 2> on the right, who
                        # gestures beneath his bison mask"): after the other sex's "<X>'s" or "<X>, who", a pronoun may be X's
                        cut = next((x[0] for x in _mentions(piece, gender, names) if x[3] and x[3] != who[1]
                                    and re.match(r"’s|'s|(?:\s+(?:on|at|to)\s+(?:the\s+)?[\w-]+)?,\s+who\b", piece[x[1]:])),
                                   len(piece))
                        rep = _REP_SPEECH.search(piece)
                        if rep:
                            cut = min(cut, rep.start())
                        piece = _swap(piece[:cut], who[1], True)[0] + piece[cut:]
                    new += piece
                parts[c] = new
                if own and own[1]:
                    topic = own
                    main = main or own
                done += new + (parts[c + 1] if c + 1 < len(parts) else "")
            sents[j] = "".join(parts)
            prev = sents[j]
        bits[i] = "".join(sents)
    return "".join(bits)


_PREP = re.compile(r"\b(?:at|to|on|in|into|onto|with|from|toward|towards|for|of|by|about|behind|beside|near|past|over|under|"
                   r"around|against|like|than|after|before|upon|between|among|through|throughout|during|amid|amidst|despite|"
                   r"beneath|underneath|following|across|beyond|without)\s+$", re.I)


def _led(pre):
    """Does the clause open on a pronoun before the first person it names? he / she, or D-735 (her scene 10, 07/12: "Her fingertips
    find <Subject 3>'s scrotum" made huudis the subject and her hands his): her / his before a word, not after a preposition, and
    no comma right before the name ("after finishing her sentence, <Subject 1>'s face shifts" is his)."""
    return bool(_SUBJ.search(pre)) or not pre.rstrip().endswith(",") and \
        any(not _PREP.search(pre[:m.start()]) for m in re.finditer(r"\b(?:her|his)(?=\s+\w)", pre, re.I))


# D-646 (her Run 21/11: "A self-satisfied, tight smile spreads across her face." on huudis, after his gesture): a smile spreads
# ACROSS one's own face, tears run DOWN one's own cheeks: these few prepositions carry the clause's own body. "on her shoulder",
# "at her face", "into her eyes" stay as written (they can be the other person's)
_OWN_PREP = re.compile(r"\b(?:across|down|along)\s+$", re.I)


def _swap(sent, g, mixed):
    """The pronouns of the other sex -> g's. mixed = only he / she and a possessive before a word, not after a preposition.
    -> (sentence, changed?)"""
    swap = _FEM if g == "m" else _MASC

    def owns(m):                    # a possessive: "her" / "his" right before a word
        return m.group(0).lower() in ("her", "his") and re.match(r"\s\w", sent[m.end():m.end() + 2])

    def sure(m):
        w = m.group(0).lower()
        # D-642 (her Run 21/11: "<Subject 1> holds her pose ... not reacting to the sound herself" on huudis): a reflexive is
        # its clause's subject's, never the other person's
        return w in ("she", "he", "herself", "himself") or (owns(m) and (not _PREP.search(sent[:m.start()])
                                                                         or _OWN_PREP.search(sent[:m.start()])))

    def after_prep(m):
        return owns(m) and _PREP.search(sent[:m.start()])
    wrong = [m for m in _PRON.finditer(sent) if m.group(0).lower() in swap]
    # D-642: "tilts her head, a smile on her face": the writer already on the wrong track here (a sure form wrong), so a
    # possessive after a preposition goes with it. An object pronoun ("hands him the bag and he takes it") still vetoes
    vouched = any(sure(m) for m in wrong)
    if mixed and any(not sure(m) and not (vouched and after_prep(m)) for m in wrong):
        return sent, False          # "hands him the bag and he takes it": the other person is in it, unnamed: left as written

    def one(m):
        w = m.group(0).lower()
        return _case(m.group(0), swap[w]) if w in swap else m.group(0)
    got = _PRON.sub(one, sent)
    return got, got != sent


def pronoun_notes(got, b):
    """L35 ("<Subject 1>'s posture collapses as pain hits her" on huudis): an object pronoun is never swapped, so ask again.
    A sentence opening on a person with M / F set, where the other sex is named neither in it nor in the sentence before or after;
    and the sentence before a line (_before_line) that the code could not swap."""
    sexes = sex_of(b or {})
    if not sexes:
        return []
    gender, mine = subject_sexes(got, b), _set_by_her(got, b)

    def ask(sent, n, g):
        at = {f"<Subject {s['n']}>": s["at"] for s in b.get("slots") or []}      # the writer knows @Names only
        said = re.sub(r"<(?:Subject|Picture|Audio|Video) \d+>", lambda m: at.get(m.group(), "the reference"),
                      SPEAKER.sub("", sent)).strip()
        who = at.get(f"<Subject {n}>") or _subject_people(b, got)[n]
        return [soft(note("L35", "block", f"\"{said[:90]}\": {who} is {'male' if g == 'm' else 'female'} (set by the user) "
                                          "and the sentence has the other sex's pronoun: use this person's own."))]
    for f in ("detailed_description", "integrated_multimodal_description"):
        for sent, n, g in _before_line(got.get(f) or "", gender, sexes)[1]:
            if n in mine:
                return ask(sent, n, g)
        before = set()
        sents = re.split(r"(?<=[.!?])\s+", DLG.sub(" ", got.get(f) or ""))
        for sent, after in zip(sents, sents[1:] + [""]):
            ms = _mentions(sent, gender, sexes)
            here = {x[3] for x in ms}
            if ms and ms[0][2] in mine and re.fullmatch(r"(?:\[Shot \d+\]\s*)?(?:At [\d:.]+,\s*)?", sent[:ms[0][0]]):
                g = ms[0][3]
                sent_sexes = _sexes_in(sent)
                other = "f" if g == "m" else "m"
                if g in sent_sexes and other in gender.values() and not re.search(
                        rf"\b{'he' if other == 'm' else 'she'}\b", sent, re.I):
                    before = here | sent_sexes
                    continue
                if ({"m", "f"} - {g}) & (sent_sexes - here - before - {x[3] for x in _mentions(after, gender, sexes)}):
                    return ask(sent, ms[0][2], g)
            before = here | _sexes_in(sent)
    return []


def _set_by_her(got, b):
    """The <Subject N> numbers whose person has her M / F set (only those lines are rewritten by it)."""
    sexes, out = sex_of(b or {}), set()
    if not sexes:
        return out
    people = _subject_people(b, got) if b else {}
    for n, p in people.items():
        if str(p or "").lower() in sexes:
            out.add(n)
    return out


_PLURAL_THEM = re.compile(r"\b(?:behind|between|among|around|near|past|beside|both\s+of|all\s+of|two\s+of)\s+them\b"
                            r"|\bboth\s+(?:characters|figures|people|subjects)\b", re.I)
_PLURAL_NOUNS = re.compile(r"\b(?:eyes|hands|fingers|fingernails|nails|arms|shoulders|hips|legs|feet|knees|lips|cheeks|"
                             r"heels|chains|wrists|brows|eyebrows|shoppers|people|figures|characters)\b", re.I)
_SINGULAR_OWN = re.compile(r"\btheir\s+own\s+(?:appearance|face|body|head|gaze|voice|expression|posture|smile|skin)\b", re.I)


def they_notes(got, b):
    """D-578: "they / their" on ONE person whose M / F is set (her real texts: "<Subject 1> shifts their gaze") -> a yellow
    note (not swapped: "they hold" -> "he hold" would break the verb). Excludes plural objects ("behind them", "eyes...their")."""
    sexes = sex_of(b or {})
    if not sexes:
        return []
    gender, mine = subject_sexes(got, b), _set_by_her(got, b)
    hits = []
    for f in ("detailed_description", "integrated_multimodal_description"):
        txt = re.sub(r"<d>.*?</d>", " ", got.get(f) or "", flags=re.S)
        for sent in re.split(r"(?<=[.!?])\s+", txt):
            tags = set(re.findall(r"<Subject (\d+)>", sent))
            if len(tags) == 1 and next(iter(tags)) in mine and re.search(r"\b(?:they|their|them|themselves)\b", sent, re.I):
                if (_PLURAL_THEM.search(sent) or _PLURAL_NOUNS.search(sent)) and not _SINGULAR_OWN.search(sent):
                    continue
                hits.append(sent.strip()[:90])
    return [note("L29", "warn", f"\"they / their\" on one person whose M / F is set: \"{hits[0]}\" — H3 may read two people.")] if hits else []


def subject_sexes(got, b=None):
    """D-578: {"N": "m" / "f"} for each <Subject N>: the Character's M / F when set (her choice, never guessed; the person by
    the code's own map, _subject_people), else the pronouns of the line itself (at least 2, one side only)."""
    sexes, out = sex_of(b or {}), {}
    people = _subject_people(b, got) if (b and sexes) else {}
    things = {str(s["n"]) for s in (b or {}).get("slots") or [] if s.get("kind") not in ("person", "place")}   # D-740: no pronouns
    for ln in (got.get("subject_definitions") or "").splitlines():
        m = re.match(r"^\W*<Subject (\d+)>", ln)
        if not m or m.group(1) in things:
            continue
        name = str(people.get(m.group(1)) or "").lower()
        if name in sexes:
            out[m.group(1)] = sexes[name]
            continue
        voice = re.search(r"\b(?:His|Her) voice:.*", ln)       # person_voice puts it after the pictures
        lead = PIC.split(ln)[0] + (" " + voice.group() if voice else "")
        he = len(re.findall(r"\b(?:he|his|him|himself)\b", lead, re.I))
        she = len(re.findall(r"\b(?:she|her|hers|herself)\b", lead, re.I))
        if max(he, she) < 2:                                  # a line with no pronouns: "a man", "a woman"
            he = 2 * len(re.findall(r"\b(?:man|male|boy|guy)\b", lead, re.I))
            she = 2 * len(re.findall(r"\b(?:woman|female|girl)\b", lead, re.I))
        if he != she and max(he, she) >= 2:
            out[m.group(1)] = "m" if he > she else "f"
    return out


def _case(was, new):
    return new[:1].upper() + new[1:] if was[:1].isupper() else new


_VOICE_GENDER_BY_SEX = {
    "m": re.compile(r"\b(?:male|masculine|man'?s|maschile|uomo|baritone|tenor|bass)\b", re.I),
    "f": re.compile(r"\b(?:female|feminine|woman'?s|femminile|donna|soprano|alto)\b", re.I),
}
_VOICE_GENDER_ANY = re.compile(
    r"\b(?:fe)?male\b|\b(?:masculine|feminine|man'?s|woman'?s|maschile|femminile|uomo|donna|baritone|tenor|bass|soprano|alto)\b",
    re.I,
)


def voice_words(v, sexes):
    """D-732 (her: "otherwise why do I pick the gender?"): the voice said in H3's own words, as the guide's example does ("a casual
    young male voice") — "female voice" / "male voice" from her Character tab first, then her note word for word. Her note
    already saying male / female (or masculine/feminine/baritone/soprano/etc.) keeps it alone; no M / F and no note = ''."""
    note = str(v.get("note") or "").strip().rstrip(".")
    sex = {"m": "male", "f": "female"}.get((sexes or {}).get(str(v.get("who") or "").lower()))
    if sex and not _VOICE_GENDER_ANY.search(note):
        return f"{sex} voice, {note}" if note else f"{sex} voice"
    return note


def person_voice(row, voices, sexes=None):
    """D-576 (her runs 19/11: huudis kept his male voice only when the writer happened to write "His voice is male" IN his
    <Subject N> line; with two voices H3 pairs a voice by the face): the person's own definition line also says her voice
    note, so the voice is tied to the face, not only to the file. Pronoun from the line itself (he / she / they), her note
    word for word; nothing when the line already holds it or the person has no note. -> the row."""
    if not SUBJ_LINE.match(row):
        return row
    pic = PIC.search(row)
    lead = row[:pic.start()] if pic else row
    for v in voices or []:
        who, note = str(v.get("who") or ""), voice_words(v, sexes)
        if not who or not note or not re.search(r"\bis\s+" + re.escape(who) + r"(?!\w)", lead[:160], re.I):
            continue
        if note.lower() in row.lower():
            return row
        he = len(re.findall(r"\b(?:he|his|him)\b", lead, re.I))
        she = len(re.findall(r"\b(?:she|her|hers)\b", lead, re.I))
        sx = (sexes or {}).get(who.lower())                  # D-578: her M / F first; "Their" never (it moves two people)
        pron = {"m": "His", "f": "Her"}.get(sx) or ("His" if he > she else "Her" if she > he else "The")
        return row.rstrip(" ,;.") + f". {pron} voice: {note}."
    return row


REUSE = re.compile(r"^(\s*\[)([^\]]*)(\])")


KEYFRAME = re.compile(r"\s*\+?\s*keyframe completion\s*\+?\s*", re.I)


MARKERS = ("fully_copy", "partially_copy", "reference", "weak_reference")
AUD_LINE = re.compile(r"^\W*(<Audio \d+>)\W*?(?:is\s+)?\b(fully_copy|partially_copy|weak_reference|reference)\b\W*(.*)$", re.I)


def audio_marker(got, tag):
    """The marker the writer gave `tag` in retention_analysis ("" = none / no line)."""
    for ln in (got or {}).get("retention_analysis", "").splitlines():
        m = AUD_LINE.match(ln)
        if m and m.group(1) == tag:
            return m.group(2).lower()
    return ""


def fake_tags(b, got):
    """D-508 (her Run 16/11: "<Subject 1>: <Succubus>, ...", "The video shows <Succubus> and <Gibson>"): a person's name in
    brackets is no tag H3 knows. On her own definition line it becomes her name; elsewhere her <Subject N> (her name if she has
    none); never inside a <d> line. Also a retention marker line ("<Audio 3>: partially_copy - ...") copied into
    subject_definitions goes when retention_analysis has that tag's marker. -> (got, notes)
    Brackets are for tags, darling — names wear them only in the writer's dreams."""
    if not got:
        return got, []
    out, notes, fake = dict(got), [], set()
    sd = out.get("subject_definitions")
    for name in b.get("people") or []:
        pat = re.compile(r"<\s*" + re.escape(name) + r"\s*>", re.I)
        if not any(isinstance(v, str) and pat.search(v) for v in out.values()):
            continue
        n = _subject_of({"subject_definitions": pat.sub(name, sd or "")}, name)
        for f, txt in list(out.items()):
            if not isinstance(txt, str):
                continue
            if f == "subject_definitions":
                new = pat.sub(name, txt)
            else:                                        # outside <d>...</d> only: a line says what it says
                bits = re.split(r"(<d>.*?</d>)", txt, flags=re.S | re.I)
                new = "".join(x if x.lower().startswith("<d>") else pat.sub(f"<Subject {n}>" if n else name, x) for x in bits)
            if new != txt:
                out[f], _ = new, fake.add(name)
    # D-632 (her scene 2, 21/11: "<Subject 3> <audio> lets out a loud ..."): a bare <audio> / <@audio> is no tag H3 knows; the
    # code already names the effect's <Audio N> where it lands, so the stray one just goes (never inside a <d> line)
    bare = re.compile(r"[ \t]*<\s*@?audio\s*>", re.I)
    for f, txt in list(out.items()):
        if f == "subject_definitions" or not isinstance(txt, str) or not bare.search(txt):
            continue
        bits = re.split(r"(<d>.*?</d>)", txt, flags=re.S | re.I)
        new = "".join(x if x.lower().startswith("<d>") else bare.sub("", x) for x in bits)
        if new != txt:
            out[f] = new
            if not any("<audio>" in x["text"] for x in notes):
                notes.append(note("L2", "warn", "L2 fixed: <audio> is not a tag H3 knows: taken out (the effect is named by its <Audio N>)."))
    if fake:
        notes.append(note("L2", "warn", "L2 fixed: " + ", ".join(f"<{x}>" for x in sorted(fake)) + " is not a tag H3 knows: "
                                        "written as the person's <Subject N>."))
    if isinstance(out.get("subject_definitions"), str) and isinstance(out.get("retention_analysis"), str):
        marked = {m.group(1) for m in map(AUD_LINE.match, out["retention_analysis"].splitlines()) if m}
        rows = out["subject_definitions"].splitlines()
        keep = [ln for ln in rows if not ((m := AUD_LINE.match(ln)) and m.group(1) in marked)]
        if len(keep) != len(rows):
            out["subject_definitions"] = "\n".join(keep)
            notes.append(note("L16", "warn", "L16 fixed: a retention line (\"<Audio N>: marker - ...\") written in "
                                             "subject_definitions too: kept only in retention_analysis."))
    return (out, notes) if notes else (got, [])


def invented_voices(b, got):
    """D-509 (her scene 3 rewritten, 16/11: "<Audio 4>: Monstah's voice" next to his real "<Audio 2>" = L2 red, the Run stopped):
    an <Audio N> this scene does not send, whose subject_definitions line says it is the voice of someone who HAS a voice tag
    here = a double. Its lines in subject_definitions / retention go, every other use becomes the real tag. An invented tag
    that is nobody's voice stays for L2 (asked again). -> (got, notes)
    One throat per monster, sweetheart, however many he dreams of."""
    if not got or not isinstance(got.get("subject_definitions"), str):
        return got, []
    have = set(b.get("tags") or {})
    real = {(v.get("who") or "").lower(): v["tag"] for v in b.get("voices") or [] if v.get("who")}
    double = {}
    for ln in got["subject_definitions"].splitlines():
        m = re.match(r"^\W*(<Audio \d+>)", ln)
        if not m or m.group(1) in have or m.group(1) in double:
            continue
        who = [w for w in real if re.search(r"(?<!\w)" + re.escape(w) + r"(?:'s)?\s+voice\b", ln, re.I)]
        if len(who) == 1:
            double[m.group(1)] = real[who[0]]
    if not double:
        return got, []
    out = dict(got)
    for f, txt in got.items():
        if not isinstance(txt, str):
            continue
        if f in ("subject_definitions", "retention_analysis"):
            txt = "\n".join(ln for ln in txt.splitlines() if not any(ln.lstrip(" -*").startswith(t) for t in double))
        for t, r in double.items():
            txt = re.sub(re.escape(t) + r"(?!\d)", r, txt)
        out[f] = txt
    return out, [note("L2", "warn", f"L2 fixed: {t} does not exist here, it was a second copy of {r} (the same voice): {r} kept.")
                 for t, r in double.items()]


LANGUAGES = ("English", "Italian", "Spanish", "French", "German", "Russian", "Portuguese", "Japanese", "Chinese", "Mandarin",
             "Cantonese", "Korean", "Arabic", "Hindi", "Dutch", "Polish", "Turkish", "Swedish", "Greek", "Ukrainian")
_LANG = re.compile(r"^\s*\[\s*([A-Za-z][A-Za-z -]{0,30}?)\s*\]\s*")
_BARE_LANG = re.compile(r"^\s*(" + "|".join(LANGUAGES) + r")\b\s*[:,-]?\s+", re.I)
# D-744 (her scene 3, 11/12: an Italian REQUEST, an English line -> "<d>[Italian-accented English] ...</d>" for a Russian voice
# and a robot TV): the tag names the language spoken; how it sounds is the voice reference's
_ACCENT = re.compile(r"^[A-Za-z -]*?\baccented\s+(?=[A-Za-z])", re.I)


_SAID = r"(?:says|shouts|yells|screams|exclaims|whispers|mutters|murmurs|asks|replies|answers|sings|cries|calls|growls)"
# Audit 09: what a quote is, read once from the words that lead to it (the REQUEST's and the writer's alike): words a voice says,
# or words that are seen (a sign, a label, a screen). A voice outside the CAST says its line with these too (D-745)
_SPEECH = re.compile(r"\b(?:" + _SAID[3:-1] + r"|announces|declares|responds|speaks|states|says?|speaks?|whispers?|answers?|reply"
                     r"|responds?|exclaims?|mutters?|murmurs?|announces?|declares?|shouts?|dic[eo]|parl[ao]|sussurr[ao]|rispond[eo]"
                     r"|esclam[ao]|mormor[ao]|bisbigli[ao]|annunci[ao]|dichiar[ao]|urla|grida)\b", re.I)
_SHOWN_VERB = re.compile(r"\b(?:reads?|reading|displays?|displaying|shows?|showing|written|recita|scritt[ao]|mostr[ao])\b", re.I)
_SHOWN = re.compile(r"\b(?:signs?|labels?|banners?|subtitles?|neon|screens?|captions?|cartell[oi]|insegn[ae]|etichett[ae]"
                    r"|sottotitol[oi]|scritt[ae]|schermo)\b", re.I)


def quote_kind(head):
    """Audit 09: the words right before a quote -> "said" (a voice says it: its sentence's last verb is a speech verb, or it
    opens on a colon), "shown" (its last verb shows it, or what does it is a sign, a label, a screen) or "" (nothing says)."""
    sent = head[_sentence_start(head, len(head)):]
    verbs = sorted([(m.start(), "said") for m in _SPEECH.finditer(sent)] + [(m.start(), "shown") for m in _SHOWN_VERB.finditer(sent)])
    if not verbs:
        return "said" if sent.rstrip().endswith(":") else ""
    at, kind = verbs[-1]
    return "shown" if kind == "shown" or _SHOWN.search(_SAY_CLAUSE.split(sent[:at])[-1]) else "said"


_BARE_QUOTE = re.compile(r"\"([^\"\n<>]+)\"|“([^”\n<>]+)”")


_STRAY_TAG = re.compile(r"<\s*([a-z][a-z' -]{0,40}?)\s*>")


def stray_tags(b, got):
    """D-746 (her kitchen scene 2: "@Hachu <strains> audibly", the brief's `<sound verb>` copied as it was): a lowercase word in
    brackets outside <d>...</d> is no tag H3 knows: its words stay, the brackets go. <d>, <audio> and a person's <Name> are
    left to the passes that own them. -> (got, notes)"""
    keep = {x.lower() for x in b.get("people") or []} | {"audio"}
    hit = set()

    def one(m):
        word = m.group(1).strip()
        if word.lower() in keep or re.match(r"d\b", word):
            return m.group(0)
        hit.add(word)
        return word
    out = {f: "".join(x if x.lower().startswith("<d>") else _STRAY_TAG.sub(one, x) for x in re.split(r"(<d>.*?</d>)", txt, flags=re.S | re.I))
           if isinstance(txt, str) else txt for f, txt in got.items()}
    return (out, [note("L2", "warn", "L2 fixed: " + ", ".join(f"<{x}>" for x in sorted(hit)) + " is not a tag H3 knows: "
                                     "written as plain words.")]) if hit else (got, [])


def kept_cloths(b, got):
    """D-746 (her kitchen scene 5, Latent relay: the Cloth worn since scene 2 written as attribute_transfer = H3 reset the frame,
    the room and the skirt): a Cloth the scene before already wore goes on unchanged. Only those Cloths, only that marker."""
    names = b.get("continued_cloths") or []
    if not names or not isinstance(got.get("retention_analysis"), str):
        return got, []
    rx = re.compile(r"^\W*@(" + "|".join(re.escape(n) for n in names) + r")(?![\w-])\s*[:\-–—]?\s*attribute_transfer\b.*$", re.I | re.M)
    hit = [m.group(1) for m in rx.finditer(got["retention_analysis"])]
    if not hit:
        return got, []
    text = rx.sub(lambda m: f"@{m.group(1)}: fully_preserved - the outfit already worn goes on unchanged from the carried frames.",
                  got["retention_analysis"])
    return {**got, "retention_analysis": text}, [note("L16", "warn", f"L16 fixed: @{x} is worn since the scene before: "
                                                                     "fully_preserved, not attribute_transfer.") for x in hit]


_WEARS = r"\b(?:wear\w*|dressed|clad|has on|put\w* on|don(?:s|ned|ning)?)\b(?:\s+(?!<)[\w'-]+){0,3}\s+|\bin\s+(?:(?:the|her|his|their)\s+)?"


def worn_cloths(b, text):
    """Audit 11: the Cloths a scene's final text has on a person -> {names}: put on there (attribute_transfer, or the text
    says a person wears it) or going on from the scene before (b["continued_cloths"]). A Cloth only held or shown is not."""
    got = parse(text or "", ["retention_analysis", "detailed_description", "integrated_multimodal_description"])[0]
    desc = " ".join(got.get(f) or "" for f in ("detailed_description", "integrated_multimodal_description"))
    out = set(b.get("continued_cloths") or ())
    for slot in b.get("slots") or []:
        if slot["kind"] != "cloth":
            continue
        label = rf"(?:<Subject {slot['n']}>|@?{re.escape(slot['name'])}(?![\w-]))"
        if re.search(rf"^\W*{label}\W*attribute_transfer\b", got.get("retention_analysis") or "", re.M | re.I) or \
                re.search(rf"(?:{_WEARS}){label}|{label}\s+(?:is\s+|are\s+)?worn\b", desc, re.I):
            out.add(slot["name"])
    return out


def bare_cast(b, got):
    """Her Run 10/12, scene 12 ("At 00:05.200, Gibson says <d>...</d>", asked again three times and still bare: no <Subject 3>, no
    (S1), the line reached H3 with nobody's voice): a scene person's own name written without its @ is that person. Never inside
    <d>...</d>; a film person out of this scene stays a plain name (D-518). -> (got, notes)"""
    at = {x["name"]: x["at"] for x in b.get("slots") or [] if x.get("kind") == "person" and x.get("name") and x.get("at")}
    if not got or not at:
        return got, []
    rx = re.compile(r"(?<![\w@<])(" + "|".join(re.escape(n) for n in sorted(at, key=len, reverse=True)) + r")(?![\w-])")
    out, hit = dict(got), set()

    def one(m):
        hit.add(at[m.group(1)])
        return at[m.group(1)]
    for f, txt in got.items():
        if isinstance(txt, str) and f != "presence":
            out[f] = "".join(x if x.lower().startswith("<d>") else rx.sub(one, x) for x in re.split(r"(<d>.*?</d>)", txt, flags=re.S | re.I))
    return (out, [note("L23", "info", f"{', '.join(sorted(hit))} written without @ (fixed).")]) if hit else (got, [])


def quoted_lines(b, got):
    """Her scene 8 of 27/11 ('@huudis shouts, "do you like it rough? ..."', asked again by L23, still bare = H3 had no words):
    a speaker's quote right after the verb goes into <d></d>. Before compile_names, which then gives the line its (Sx), and
    dialogue_text its [Language]. -> (got, notes)"""
    at = [re.escape(x["at"]) for x in b.get("slots") or [] if x.get("sx")]
    outside = bool(((b.get("outside") or {}).get("lines")))
    if not got or not (at or outside) or (b.get("track") or {}).get("sing"):      # 🎤: a quoted line of the song never goes into <d>
        return got, []
    bare = at and re.compile(r"((?<![\w@])(?:" + "|".join(at) + r")(?![\w-])(?:\s*\(S\d+\))?\s+" + _SAID + r"\b\s*[,:]?\s*)"
                             r"(?:\"([^\"\n<>]+)\"|“([^”\n<>]+)”)", re.I)
    out, notes = dict(got), []

    def one(m):
        words = (m.group(2) or m.group(3)).strip()
        notes.append(note("L23", "info", f"\"{words[:60]}\" was outside <d> (fixed: written in <d>)."))
        return f"{m.group(1)}<d>{words}</d>"

    def voiced(m):
        # D-745 (her kitchen scene 3: 'The robotic voice says "..."', three retries, no <d>): one of the REQUEST's lines of the
        # voice outside the CAST, said by a speech verb, is that voice's line; the same words read off a sign stay visible text
        words, head = (m.group(1) or m.group(2)).strip(), m.string[:m.start()]
        head = head[_sentence_start(head, len(head)):]
        if quote_kind(head) != "said" or not outside_sx(b, _words(words)):
            return m.group(0)
        notes.append(note("L23", "info", f"\"{words[:60]}\" was outside <d> (fixed: written in <d>)."))
        return f"<d>{words}</d>"

    for f in ("detailed_description", "integrated_multimodal_description"):
        if isinstance(got.get(f), str):
            txt = got[f]
            if bare:
                txt = "".join(x if x.lower().startswith("<d>") else bare.sub(one, x)
                              for x in re.split(r"(<d>.*?</d>)", txt, flags=re.S | re.I))
            if outside:
                txt = "".join(x if x.lower().startswith("<d>") else _BARE_QUOTE.sub(voiced, x)
                              for x in re.split(r"(<d>.*?</d>)", txt, flags=re.S | re.I))
            out[f] = txt
    return out, notes


_ENGLISH = frozenset("the you your you're i'm it it's is are what did this that with and not we they he's she's don't can't let's "
                     "gonna wanna like my".split())
_ITALIAN = frozenset("che non sono sei il gli uno una del della perché cosa questo questa mi ti più ma ho hai stai quando anche "
                     "molto".split())


def _tongue(words):
    """The language a line's own words show (her scene 8 of 27/11: "[Italian] do you like it rough?" on an Italian story):
    two common words of one language and none of the other -> its name, else None (a noise, a short line: the tag stays)."""
    said = set(re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", words.lower().replace("’", "'")))
    en, it = len(said & _ENGLISH), len(said & _ITALIAN)
    return "English" if en >= 2 and not it else "Italian" if it >= 2 and not en else None


def dialogue_text(b, got):
    """D-518 (her scenes 7 / 8 of 16/11: "<d>English did i miss anything?</d>", "...my perfect skin</d>" without its "?"):
    every <d> of the action fields starts with [Language] and, when it is one of her quoted lines, carries the REQUEST's
    exact words (H3 says what is written: the writer's copy loses "?", "...", commas). A line that is not hers keeps its words.
    The line's own words name its language (_tongue), else its tag; no tag anywhere = the language of the scene's other
    lines, else English. -> (got, notes)"""
    quotes = [x["text"].strip() for x in quote_inventory(b)]
    out, notes = dict(got), []
    _placeholder_lang = frozenset({"language", "lang", "lingua"})
    fields = [f for f in ("detailed_description", "integrated_multimodal_description") if isinstance(got.get(f), str)]
    known = [_ACCENT.sub("", m.group(1).strip()) for f in fields for d in DLG.finditer(got[f])
             if (m := _LANG.match(d.group(1))) and m.group(1).strip().lower() not in _placeholder_lang]
    default = known[0] if known else "English"

    def hers(words):
        w = _words(words)
        return next((q for q in quotes if _words(q) == w), None) or next((q for q in quotes if same_line(w, _words(q))), None)

    def one(m):
        body = m.group(1)
        lang = _LANG.match(body)
        if lang:
            raw_name, rest = _ACCENT.sub("", lang.group(1).strip()), body[lang.end():]
            name = default if raw_name.lower() in _placeholder_lang else raw_name
        else:
            bare = _BARE_LANG.match(body)
            if bare and (hers(body[bare.end():]) or not hers(body)):
                name, rest = bare.group(1).capitalize(), body[bare.end():]
            else:
                name, rest = default, body
        q = hers(rest)
        words = q if q is not None else rest.strip()
        if name in ("English", "Italian"):          # only these two are told apart: "[French] il est tard, ma chérie" stays
            name = _tongue(words) or name
        new = f"[{name}] {words}"
        if new == body:
            return m.group(0)
        accent_only = lang and raw_name != lang.group(1).strip() and new == f"[{raw_name}] {rest.strip()}"
        if not accent_only:                     # D-744: an accent taken off the tag says nothing
            notes.append(note("L23", "info", f"<d>{body.strip()[:60]}</d> -> <d>{new[:60]}</d> (fixed: [Language] + the REQUEST's words)."))
        return m.group(0)[:m.start(1) - m.start(0)] + new + m.group(0)[m.end(1) - m.start(0):]

    for f in fields:
        out[f] = DLG.sub(one, got[f])
    return out, notes


def track_marker(b, got):
    """D-507 (her scene 1, 16/11: "<Audio 2>: fully_copy" over two lines of hers, asked again, still so): fully_copy = the WHOLE
    final audio (H3 manual), a voice in the scene would go under it. Someone speaks (a <d>) = the code writes partially_copy.
    -> (got, notes). The music stays, darling; it just learns to let her talk."""
    tag = (b.get("track") or {}).get("tag")
    if (b.get("track") or {}).get("sing") or not tag or not got or audio_marker(got, tag) != "fully_copy":
        return got, []                          # 🎤: fully_copy, whatever else is heard (her protocol)
    if not DLG.search("\n".join(v for f, v in got.items() if f not in ("subject_definitions", "retention_analysis")
                                and isinstance(v, str))):
        return got, []
    rows = got["retention_analysis"].splitlines()
    for i, ln in enumerate(rows):
        m = AUD_LINE.match(ln)
        if m and m.group(1) == tag:
            rows[i] = re.sub(r"\bfully_copy\b", "partially_copy", ln, count=1, flags=re.I)
    return {**got, "retention_analysis": "\n".join(rows)}, [note("L16", "warn", f"L16 fixed: {tag} was fully_copy (the whole "
                                                                                 "final audio) under spoken lines: partially_copy.")]


SOUND_WHY = "the sound/ambience of its subject follows {tag} without copying the original signal."   # D-740
# The Scene's Edit source clip (Astra 14/12, sec. 7.4): the writer is told the principle, the code writes the edit's lines
EDIT_SOURCE = " It is the SOURCE VIDEO of this scene: the target video is this recording, edited as the REQUEST asks."
EDIT_RULE = ("The source recording establishes the physical and temporal state of the scene, and the REQUEST alone decides what "
             "changes in it. Whatever the REQUEST replaces takes the place of the original throughout its visible trajectory: it "
             "occupies the original's evolving position and takes part in the same physical relationships, with the visible "
             "consequences adapted to its own form. Whatever the REQUEST leaves untouched, visible text included, continues exactly "
             "as in the source recording, with its own causal continuity. Use the supplied observations as evidence and respect the "
             "uncertainty of information that was not observed. Anything the change removes is absent from the target video, so "
             "it is not one of its subjects. Whatever the REQUEST replaces takes only its identity from the references: the light, the "
             "colour and the rendering of the image are those of the source recording, and the text says how that light falls on "
             "it. The light and the background of the reference photos never enter the target video. Movement, performance and "
             "camera belong to the source recording for its whole duration: the text describes what was observed of the camera and of "
             "how hands, arms and bodies move, each change with its moment, and refers to the source recording for the rest, and it "
             "never declares still or absent what was not observed to be so. Where a head is turned, its tilt, the gaze, the eyelids, the mouth and "
             "the expression change faster than any observation, so no field says how they are at any moment, "
             "nor that a mouth is closed because nobody speaks. Of whoever takes "
             "somebody's place the text says once that all of these follow the person replaced in the source recording moment by "
             "moment, with the same timing and the same intensity. Whoever the REQUEST leaves in the recording stays as they are in "
             "it. What the REQUEST asks of a head, a gaze, a mouth or an expression, a spoken line included, wins and is told.")
# D-749: the same principle where the writer pictures the scene (`hold:`)
EDIT_HOLD = ("In this scene the final state is the one observed in the source recording, as the REQUEST changes it: write what was "
             "observed, and leave out what was not.")
# always with an Edit source: what is heard comes from the recording or the REQUEST, never from who could speak
EDIT_VOICE_RULE = ("Voices, spoken lines and music exist in the target video only where the source recording contains them or where "
                   "the REQUEST asks for them; a cast member having a voice reference is no reason for anyone to speak.")
# only when the clip's own sound reaches the video model
EDIT_SOUND_RULE = "The source recording's own sound is reused as the sound of the target video."


def audio_lines(b, got):
    """D-467 (her idea: the writer picks every audio's role, the code checks and only fixes what follows from it). Every
    <Audio N> retention line in the official form "<Audio N>: marker - reason" (her run 14/11: "<Audio 1> reference." = a marker
    H3 cannot read, and it recited the voice sample); a voice is always "reference" (D-419: its signal is never copied) and gets
    its line if the writer forgot it. The track's marker stays the writer's. Also (D-466, any scene): "keyframe completion" out of
    the [task] when no frame is anchored."""
    out = dict(got or {})
    if out.get("summary") and not b.get("frames"):
        m = REUSE.match(out["summary"])
        if m and KEYFRAME.search(m.group(2)):
            task = " + ".join(x.strip() for x in KEYFRAME.sub(" + ", m.group(2)).split("+") if x.strip())
            out["summary"] = REUSE.sub(lambda x: f"{x.group(1)}{task}{x.group(3)}", out["summary"], count=1)
    if not got or "retention_analysis" not in out:
        return out if got else got
    voices = {v["tag"] for v in b.get("voices") or []}
    sounds = {v["tag"] for v in b.get("sounds") or []}
    cast_names = {str(x).strip() for x in list(b.get("people") or [])
                  + [s.get("name") for s in b.get("slots") or [] if isinstance(s, dict)]
                  + [v.get("who") for v in b.get("voices") or [] if isinstance(v, dict)]
                  if x and str(x).strip()}
    bare_voice_rx = (re.compile(r"^\W*(?:" + "|".join(re.escape(n) for n in sorted(cast_names, key=len, reverse=True))
                                + r")\s+(?:audio|voice)\s*:", re.I) if cast_names else None)
    rows, seen = [], set()
    for ln in out["retention_analysis"].splitlines():
        if re.match(r"^\W*(?:<Subject \d+>|@[A-Za-z_][\w-]*)\s+(?:audio|voice)\s*:", ln, re.I) or (
                bare_voice_rx and bare_voice_rx.match(ln)):
            continue
        m = AUD_LINE.match(ln)
        if m:
            tag, mark, why = m.group(1), m.group(2).lower(), m.group(3).strip()
            mark = "reference" if tag in voices | sounds else mark
            why = why or (f"the target speaker follows {tag}'s voice timbre without copying the original signal."
                          if tag in voices else SOUND_WHY.format(tag=tag) if tag in sounds else "as the request asks.")
            ln = f"{tag}: {mark} - {why}"
            seen.add(tag)
        rows.append(ln)
    for tag in sorted(voices - seen, key=lambda t: int(TAG.match(t).group(2))):
        rows.append(f"{tag}: reference - the target speaker follows {tag}'s voice timbre without copying the original signal.")
    for tag in sorted(sounds - seen, key=lambda t: int(TAG.match(t).group(2))):
        rows.append(f"{tag}: reference - " + SOUND_WHY.format(tag=tag))
    out["retention_analysis"] = "\n".join(rows)
    return out


def audio_tasks(got):
    """D-467: the summary's [task] follows the audio markers left in retention_analysis (after silent_voices): "audio reuse" for
    a fully / partially_copy, "audio reference" for a (weak_)reference — a voice included (her run 14/11: only "audio reuse" was
    declared and H3 reused the voice sample). Other task types stay as the writer wrote them."""
    if not got or not got.get("summary") or "retention_analysis" not in got:
        return got
    marks = {m.group(2).lower() for m in map(AUD_LINE.match, got["retention_analysis"].splitlines()) if m}
    want = {"audio reuse": bool(marks & {"fully_copy", "partially_copy"}),
            "audio reference": bool(marks & {"reference", "weak_reference"})}
    m = REUSE.match(got["summary"])
    task = [x.strip() for x in m.group(2).split("+") if x.strip()] if m else []
    keep = [x for x in task if x.lower() not in want or want[x.lower()]]
    keep += [k for k, on in want.items() if on and k not in (x.lower() for x in keep)]
    if [x.lower() for x in keep] == [x.lower() for x in task]:
        return got
    if not keep:
        return got
    body = REUSE.sub("", got["summary"], count=1).lstrip() if m else got["summary"].lstrip()
    return {**got, "summary": f"[{' + '.join(keep)}] {body}"}


AUDIO_TASKS = ("audio reuse", "audio reference")
INPUTS_SAID = re.compile(r"(?:(?<=[.!?])\s+|^)[^.!?]*\b(?:photos|pictures|references?)\b[^.!?]*\b(?:are|is) used\b[^.!?]*[.!?]", re.I)


def summary_task(got, b):
    """D-731 (her scene 1, 07/12: the one take with her own voice had no summary; the four without it said "[reference generation,
    video continuation + audio reference] ... selected photos and voice references are used" on a New shot with ONE voice):
    the [task] is what the scene really is (the brief's, as the structured writer already does), the audio types stay for
    audio_tasks, and a sentence that only lists the inputs leaves. -> got"""
    if not got or not got.get("summary") or not b.get("task"):
        return got
    m = REUSE.match(got["summary"])
    body = INPUTS_SAID.sub("", REUSE.sub("", got["summary"], count=1) if m else got["summary"]).strip()
    audio = [x.strip() for x in re.split(r"[+,]", m.group(2)) if x.strip().lower() in AUDIO_TASKS] if m else []
    return {**got, "summary": f"[{' + '.join([b['task']] + audio)}] {body}".rstrip()}


VOICE_SAID = re.compile(r"\b(?:voice|voices|voiced|timbre)\b", re.I)
MOUTH_SHUT = re.compile(r"[^.!?]*\b(?:mouth|lips)\b[^.!?]*\b(?:does not move|do not move|doesn't move|don't move|stays? (?:shut|"
                        r"closed)|remains? (?:completely )?(?:shut|closed))\b[^.!?]*[.!?]\s*", re.I)


_VOICE_CORE = re.compile(r"\b(?:voice|voices|voiced|timbre|accent|male|female|baritone|tenor|bass|alto|soprano)\b", re.I)


def _trim_repeated_voice_clauses(note, context):
    """Drop comma-separated trailing modifier fragments (e.g. ', seductive') when the sentence right before <d>
    already stated those same descriptors and the fragment carries no voice/gender/accent keyword. Never empties note."""
    if not note or "," not in note or not context:
        return note
    ctx_words = set(re.findall(r"[a-z]{3,}", context.lower()))
    if not ctx_words:
        return note
    parts = [p.strip() for p in note.split(",") if p.strip()]
    if len(parts) < 2:
        return note
    kept = []
    for p in parts:
        p_words = re.findall(r"[a-z]{3,}", p.lower())
        if not _VOICE_CORE.search(p) and p_words and all(w in ctx_words for w in p_words):
            continue
        kept.append(p)
    return ", ".join(kept) if kept else note


with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Succy_H3", "limits.json"), encoding="utf-8") as _f:
    VOCAL_SOUNDS = json.load(_f)["MiniMax H3"]["vocal_sounds"]    # D-742: the one list of vocal sounds (H3's silent_voices and the JS read it too)
_SOUND_PERIPHRASIS = r"(?:emits?|exhales?|lets? out)\b[^.!?]*\b(?:scream|laugh|groan|sigh|yawn)"
VOCAL_ACT = r"(?:" + VOCAL_SOUNDS + r"|" + _SOUND_PERIPHRASIS + r")\b"


_SPEECH_VERB = re.compile(
    r"\b(?:says?|speaks?|whispers?|shouts?|screams?|yells?|replies?|answers?|asks?|"
    r"mutters?|murmurs?|exclaims?|calls?|cries?|sings?|responds?|adds?|continues?)\b",
    re.I,
)
_NON_SPEECH_VOCAL = re.compile(r"^\s*,?\s*(?!(?:shout|scream|yell|cr(?:y|ie))\w*)(?:" + VOCAL_SOUNDS + r")\b", re.I)   # the loud ones can carry words


def _line_speaker(head):
    """Pick the (Sx) number that actually speaks the upcoming <d>, skipping bystanders tagged on non-speech vocal verbs."""
    matches = list(SPEAKER.finditer(head))
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0].group(1)
    slices = [
        (m.group(1), head[m.end():matches[idx + 1].start() if idx + 1 < len(matches) else len(head)])
        for idx, m in enumerate(matches)
    ]
    speech = [num for num, sl in slices if _SPEECH_VERB.search(sl) and not _NON_SPEECH_VOCAL.match(sl)]
    if speech:
        return speech[-1]
    for num, sl in slices:
        if not _NON_SPEECH_VOCAL.match(sl):
            return num
    return matches[0].group(1)


def _inject_voice_gender(seg, want_sex):
    m = re.search(r"\b(voice|timbre)\b", seg, re.I)
    if not m:
        return seg
    # Never produce "his female voice" or "her male voice" if the possessive right before disagrees
    pre_words = seg[max(0, m.start() - 40):m.start()]
    poss = list(re.finditer(r"\b(his|her)\b", pre_words, re.I))
    if poss:
        last_p = poss[-1].group(1).lower()
        if (want_sex == "f" and last_p == "his") or (want_sex == "m" and last_p == "her"):
            return seg
    gword = "male" if want_sex == "m" else "female"
    return seg[:m.start()] + f"{gword} {m.group(1)}" + seg[m.end():]


def voice_at_line(got, b):
    """D-731 (her run 07/12): the lines that came out in their owner's voice all had the voice said right at them ("Her voice
    carries the characteristic sexy slutty timbre", "His deep voice ... from behind the mask", her 14:28 take "her voice low
    and measured"); the three in an invented voice had none, one even "His mouth ... does not move at all" on Gibson's own
    line. The official example says it at every line too. So each <d> of a voice H3 gets, with no voice word in its own
    sentence or the two after it, gains "Her voice is her own: <her note>." (no <Audio N> in it: that was D-529); a closed mouth on
    the speaker's own line, the next sentence, leaves. -> got"""
    by_tag = {v["tag"]: v for v in b.get("voices") or []}
    voices = {sx: by_tag[tag] for tag, sx in re.findall(r"(<Audio \d+>) is the voice-timbre reference for <Subject \d+> \((S\d+)\)",
                                                        (got or {}).get("subject_definitions") or "") if tag in by_tag}
    if not voices:
        return got
    sexes = sex_of(b)
    ends =re.compile(r"[.!?]+[\"')]*(?=\s|$)")
    out = dict(got)
    for f in ("detailed_description", "integrated_multimodal_description"):
        txt = out.get(f)
        if not isinstance(txt, str):
            continue
        for m in reversed(list(DLG.finditer(txt))):
            head_start = _sentence_start(txt, m.start())
            head = txt[head_start:m.start()]
            spk = _line_speaker(head)
            v = voices.get(f"S{spk}") if spk else None
            if not v or not _words(m.group(1)):
                continue
            # "...what do you mean?</d> His mouth ..." ends at the </d>; "...aaaah!</d> as he staggers ..." does not.
            # Never cross a blank-line paragraph break when searching for the end of an unpunctuated </d> sentence.
            para_end = re.search(r"[ \t]*\n\s*\n", txt[m.end():])
            para_stop = m.end() + para_end.start() if para_end else len(txt)
            closed = (m.group(1).rstrip()[-1:] in ".!?" and re.match(r"\s+[A-Z<]", txt[m.end():])) or bool(
                re.match(r"[ \t]*\n\s*\n", txt[m.end():]))
            end = None if closed else ends.search(txt, m.end(), para_stop)
            stop = m.end() if closed else (end.end() if end else para_stop)
            if "<d>" in txt[m.end():stop]:
                continue
            nxt = ends.search(txt, stop)
            after = txt[stop:nxt.end() if nxt else len(txt)]
            sex = sexes.get(str(v.get("who") or "").lower())
            me = re.findall(r"(<Subject \d+>)\s*\(S" + spk + r"\)", head)
            if ("<d>" not in after and MOUTH_SHUT.fullmatch(after) and set(re.findall(r"<Subject \d+>", after)) <= set(me)
                    and (me and me[0] in after or re.search({"m": r"\b(?:his|he)\b", "f": r"\b(?:her|she)\b"}.get(sex, r"$^"), after, re.I))):
                txt, after = txt[:stop] + txt[stop + len(after):], ""
            two = ends.search(txt, stop + len(after))                   # her scene 4 said it two sentences on
            post_win = txt[m.end():two.end() if two else len(txt)].split("<d>")[0]
            if VOICE_SAID.search(head + post_win):
                raw_note = str(v.get("note") or "")
                has_m = bool(_VOICE_GENDER_BY_SEX["m"].search(raw_note))
                has_f = bool(_VOICE_GENDER_BY_SEX["f"].search(raw_note))
                want_sex = "m" if (has_m and not has_f) else ("f" if (has_f and not has_m) else None)
                if want_sex and not _VOICE_GENDER_BY_SEX[want_sex].search(head + post_win):
                    new_post = _inject_voice_gender(post_win, want_sex)
                    if new_post != post_win:
                        txt = txt[:m.end()] + new_post + txt[m.end() + len(post_win):]
                continue
            pron = {"m": ("His", "his"), "f": ("Her", "her")}.get(sex, ("The speaker's", "the speaker's"))
            prev_sent = ""
            if head_start > 0:
                prev_probe = len(txt[:head_start].rstrip())
                prev_start = _sentence_start(txt, max(0, prev_probe - 1))
                cand = txt[prev_start:head_start]
                if "\n\n" not in cand and "</d" not in cand.lower():
                    prev_sent = cand
            note = _trim_repeated_voice_clauses(voice_words(v, sexes), prev_sent + " " + head)
            txt = txt[:stop] + f" {pron[0]} voice is {pron[1]} own" + (f": {note}." if note else ".") + txt[stop:]
        out[f] = txt
    return out


_SENTENCE_END = re.compile(r"[.!?]+[\"')]*\s+|\]\s+|</d\s*>|\n\s*\n")


def _sentence_start(txt, pos):
    """Where the sentence holding `pos` starts: after ". " / ".\n" (any space after . ! ?), "] ", a "</d>" or a blank line.
    D-518 (her scene 5): ".\n\nAt 00:03.500, @Snappy says" was glued to the sentence before (". " only), so its (S2) went on
    "@Snappy stares down". The dot of 00:03.500 has no space after it: never an end."""
    last = 0
    for m in _SENTENCE_END.finditer(txt, 0, pos):
        last = m.end()
    return last


def _owner_of(b, words, k=None):
    """D-502: the REQUEST's speaker of a line (her quoted lines) -> "Sx" or None. k: see _paired."""
    if not b:
        return None
    sx_of = {nm.lower(): sx for sx, nm in (b.get("speaker_names") or {}).items()}
    _q, who = _sure_owner(b, words, k)
    return sx_of.get(who.lower()) if who else None


def _nth(txt, at, words):
    """How many <d> of txt before `at` say these words (the k of _paired)."""
    return sum(1 for m in DLG.finditer(txt, 0, at) if same_line(_words(m.group(1)), words))


def _paired(b, words, k):
    """Audit 08 (`#Ada ["Hello"]` and a robot saying "Hello" too): words the REQUEST quotes more than once are told apart by
    their order: the k-th written <d> with them is the k-th of the REQUEST's lines with them (the last one past it). -> that
    inventory line, or None when the words name at most one line (they alone decide, as before) or k is unknown."""
    if k is None or not b:
        return None
    hits = [x for x in quote_inventory(b) if same_line(words, _words(x["text"]))]
    return hits[min(k, len(hits) - 1)] if len(hits) > 1 else None


def outside_sx(b, words, k=None):
    """D-743: the (Sx) of a voice outside the CAST when these words are one of its REQUEST lines -> "Sx" or None."""
    out = (b or {}).get("outside") or {}
    pair = _paired(b, words, k)
    if pair is not None:
        return out.get("sx") if pair.get("outside") else None
    return out["sx"] if any(same_line(words, _words(q)) for q in out.get("lines") or []) else None


def voice_id(head, sx):
    """D-743: the sentence before a line of a voice outside the CAST gets its (Sx) after the voice's own words (H3's guide: "a
    stable voice description followed by (Sx)"): before its speech verb, else right before the line. Another (Sx) there goes."""
    st = _sentence_start(head, len(head))
    span = re.sub(r"\s*\(S\d+\)", "", head[st:])
    verbs = list(_SAYS.finditer(span)) or list(_SAYING.finditer(span))
    at = verbs[-1].start() if verbs else len(span.rstrip(" \t:,"))
    return head[:st] + span[:at].rstrip() + f" ({sx}) " + span[at:].lstrip() if verbs else \
        head[:st] + span[:at] + f" ({sx})" + span[at:]


def _dlg_speakers(got, b=None):
    """Every <d>...</d> of the text fields -> [(its words, "Sx" or None)]: the last (Sx) before it, else the first after it.
    D-502: with the brief, a line of her REQUEST whose owner's (Sx) is in the line's own sentence is hers ("<Subject 1> (S1)
    turns to <Subject 2> (S2) and replies <d>..</d>" = S1, not the last (Sx))."""
    out = []
    for f, txt in (got or {}).items():
        if f in ("subject_definitions", "retention_analysis") or not isinstance(txt, str):
            continue
        for m in DLG.finditer(txt):
            own = _owner_of(b, _words(m.group(1)), _nth(txt, m.start(), _words(m.group(1))))
            if own and f"({own})" in txt[_sentence_start(txt, m.start()):m.start()]:
                out.append((m.group(1), own))
                continue
            back = SPEAKER.findall(txt[max(0, m.start() - 400):m.start()])
            ahead = SPEAKER.findall(txt[m.end():m.end() + 150].split("<d>")[0])
            sx = back[-1] if back else (ahead[0] if ahead else None)
            out.append((m.group(1), f"S{sx}" if sx else None))
    return out


def _words(x):
    return re.sub(r"\W+", " ", re.sub(r"^\s*\[[^\]]*\]", "", x).lower()).strip()


QUOTE = re.compile(r'"[^"\n]+"|“[^”\n]+”|«[^»\n]+»')


def request_lines(b):
    """D-491: her REQUEST's quoted lines and who says them: the last @Name of a speaker before the quote, in its paragraph
    ("@Succubus says\n"Gib.. erm..."" -> Succubus). -> [(quote, name)]."""
    req, names = b.get("request") or "", list((b.get("speaker_names") or {}).values())
    out = []
    for m in QUOTE.finditer(req):
        para = re.split(r"\n\s*\n", req[:m.start()])[-1]
        hits = [(h.start(), n) for n in names for h in re.finditer(r"@" + re.escape(n) + r"(?![\w])", para, re.I)]
        if hits and _words(m[0][1:-1]):
            out.append((m[0][1:-1], max(hits)[1]))
    return out


def same_line(t, w):
    """D-504: a written line t and a REQUEST quote w (both _words) are the same line: equal, or one inside the other by WHOLE
    words ("hi" is not in "this is fine"), the shorter at least 60% of the longer."""
    if not t or not w:
        return False
    if t == w:
        return True
    a, z = (t, w) if len(t) <= len(w) else (w, t)
    return f" {a} " in f" {z} " and len(a) >= 0.6 * len(z)


PREPOSITIONS = ("verso", "a", "al", "alla", "allo", "ad", "con", "da", "dal", "dalla", "di", "del", "della", "per", "tra", "fra",
                "su", "contro", "dietro", "davanti", "accanto", "vicino", "to", "toward", "towards", "at", "with", "from", "by",
                "of", "behind", "beside", "near", "against")
_PREP_NAME = re.compile(r"\b(?:" + "|".join(PREPOSITIONS) + r")\s+(?:a\s+|ad\s+|the\s+)?@([\w.-]*\w)", re.I)
_RELATIVE = re.compile(r"^\s*(?:che|chi|cui|il quale|la quale|who|which|whom)\b", re.I)


def _speaker_of_clause(seg, names):
    """D-518 (her scene 8: "@Succubus si gira verso @huudis e dice" = Succubus; scene 3: "... distrutto da @Monstah, che cammina
    ..., @Succubus esclama" = Succubus): two names before a quote. Only the LAST clause (after the last , ; :) counts, and only
    when it names somebody; a name after a preposition (verso / a / da / to / at...) is who she talks TO, not who talks. Exactly
    one left = sure. A relative clause ("..., che dice") or two names still left = not sure: the writer decides."""
    clause = re.split(r"[,;:]", seg)[-1]
    if _RELATIVE.match(clause):
        return set()
    found = {n for n in names if re.search(r"@" + re.escape(n) + r"(?![\w])", clause, re.I)}
    objects = {x.lower() for x in _PREP_NAME.findall(clause)}
    who = {n for n in found if n.lower() not in objects}
    return who if len(who) == 1 else set()


def sure_lines(b):
    """D-504 (her: "the last name before the quote is nonsense"): only the quotes whose OWN sentence names exactly one speaker
    ("@Succubus says "Gib.. erm..."") -> [(quote, name)]. She / he, two names ("@A looks at @B and says"), "dice @A a @B" = not
    sure: the writer decides, the code neither repairs nor asks again.
    D-743: in a REQUEST that marks its sounds with `#Name [..]`, a quote outside every # block whose speech verb has its own
    subject that is no @Name ("... e una voce robotica risponde:") is a voice outside the CAST, whoever else the sentence names."""
    req, names = b.get("request") or "", list((b.get("speaker_names") or {}).values())
    out, last = [], 0
    for m in QUOTE.finditer(req):
        label = [n for n in names if re.search(r"(?:@" + re.escape(n) + r"\s*[:=]|(?:^|\n)[ \t]*@" + re.escape(n) + r")\s*$", req[last:m.start()].rstrip(), re.I)]
        if len(label) == 1 and _words(m[0][1:-1]):
            # D-532 (her prompt, 17/11): the script form `@Succubus: "line"` names its speaker ALONE right before the quote,
            # in any language; the sentence before it may name others ("... guarda @huudis e dice:").
            out.append((m[0][1:-1], label[0]))
            last = m.end()
            continue
        seg = req[last:m.start()].rstrip()        # D-518 (her scene 8): "... e dice\n\n"quote"" = the sentence before the blank line
        last = m.end()
        cut = max((i + len(sep) for sep in ("\n\n", ". ", "! ", "? ", ".\n", "!\n", "?\n") if (i := seg.rfind(sep)) >= 0),
                  default=0)
        seg = seg[cut:]
        own = _clause_subject(seg, names) if b.get("sounders") else None
        who = {own} if own else set() if own == "" else {n for n in names if re.search(r"@" + re.escape(n) + r"(?![\w])", seg, re.I)}
        if len(who) > 1:
            who = _speaker_of_clause(seg, names)
        q = m[0][1:-1]
        if len(who) == 1 and _words(q):
            out.append((q, who.pop()))
    return out


_SAYS = re.compile(                 # D-743: the verbs that carry words (a gasp or a laugh does not)
    r"\b(?:dic[eo]|parl[ao]|sussurr[ao]|rispond[eo]|esclam[ao]|mormor[ao]|bisbigli[ao]|annunci[ao]|dichiar[ao]|urla|grida"
    r"|says?|speaks?|whispers?|answers?|replies|reply|responds?|exclaims?|mutters?|murmurs?|announces?|declares?|shouts?)\b", re.I)
_SAYING = re.compile(              # D-746: "..., saying <d>": voice_id only (the REQUEST's own verbs stay _SAYS')
    r"\b(?:saying|speaking|announcing|responding|replying|answering|declaring|stating|whispering|shouting|muttering|murmuring"
    r"|calling|exclaiming)\b", re.I)
_SAY_CLAUSE = re.compile(r"[,;:]|\b(?:e|ed|poi|mentre|and|then|as|while)\b", re.I)
_SAY_NOBODY = re.compile(r"\b(?:she|he|they|it|lei|lui|loro|\w+ly|\w+mente|poi|then|ora|now|subito)\b|[^\w@]+", re.I)


def _clause_subject(seg, names):
    """D-743: who says the quote after `seg`, by its speech verb: the @Name in the verb's own clause; None = no speech verb, or
    the verb has no subject of its own (pronoun, adverb, nothing: the sentence's); "" = its subject is words that are no @Name
    (a voice outside the CAST)."""
    verbs = list(_SAYS.finditer(seg))
    if not verbs:
        return None
    head = _SAY_CLAUSE.split(seg[:verbs[-1].start()])[-1]
    tags = [n for n in names if re.search(r"@" + re.escape(n) + r"(?![\w])", head, re.I)]
    if tags:
        return tags[0] if len(tags) == 1 else None
    return "" if _SAY_NOBODY.sub("", head) else None


_VOCAL_VERB = re.compile(
    r"\b(?:dic[eo]|parl[ao]|rid[eo]|sussurr[ao]|cant[ao]|rispond[eo]|esclam[ao]|mormor[ao]|bisbigli[ao]|chiam[ao]"
    r"|says?|speaks?|whispers?|sings?|answers?|replies|reply|exclaims?|mutters?|murmurs?|calls?|" + VOCAL_SOUNDS + r")\b", re.I)


QUIET_VOICES_HOME = False    # D-632 (A): True = a voiced person her story never makes heard sends no voice. Off after her Run
                             # 21/11: it changes the refs, so every scene with a silent voiced person is rewritten; on again alone, for one Run
VOICES_BY_SPEECH = True      # D-605: False = the voices in the CAST order again (before 20/11), if a relay with sound minds it
FX_NOT_TRACK = True          # D-650: a ticked FX is a one-shot effect, separate from generated ambience; retain H3's "directly reused" copy wording.


def fx_owner(acts, aliases):
    """D-644: who makes the effect: the one person whose `#Name [..]` names it (sound_acts' "sound", the file's own
    @tag) -> "Name" or None (a #scene block, a word inside a line, two people). Whose bottom is it, darling? The story says."""
    aliases = {str(x).lower() for x in aliases if x}
    who = [w for w, a in (acts or {}).items() if any(str(t).lower() in aliases for t in a.get("sound") or [])]
    return who[0] if len(who) == 1 else None


_VOCAL_NOUN = re.compile(r"\b(?:grid[oai]|url[oai]|lament[oi]|risat[ae]|pianto|gemit[oi]|sussurr[oi]|cant[oi]|voce|voci|verso"
                         r"|screams?|shouts?|cry|cries|laugh\w*|groans?|moans?|whispers?|song|voice|voices)\b", re.I)


def voice_named(story, name):
    """D-632: her story leaves a person's voice in use even without a line: `@Name.voice`, or a sentence naming @Name with a vocal
    noun anywhere in it ("il grido di @Monstah", "the voice of @Bo"), or a `#Name [..]`. -> bool. A whisper counts, darling."""
    story = str(story or "")
    if re.search(r"(?<![\w@])[@#]" + re.escape(name) + r"(?:\.voice\b|\s*\[)", story, flags=re.I):
        return True
    for c in re.finditer(r"[^.!?\n]+", story):
        if re.search(r"(?<![\w@])@" + re.escape(name) + r"(?![\w-])", c.group(0), flags=re.I) and \
                _VOCAL_NOUN.search(c.group(0)):       # a verb is speech_order's (its subject only: "@Bo dice a @Ann" is Bo's)
            return True
    return False


def speech_order(story, names):
    """D-605 (her: "I won't sort them in the scene"; H3's guide 5.4: (Sx) by the order of the actual vocal events): the people
    of `names` who make a sound with their voice in her story, in the order of their FIRST vocal event -> [name]. A vocal
    event = a `#Name [ ... ]` holding a quote or a word that is not a @file (a line, a laugh, a groan; `#Name [@fart]` alone is
    a sound effect, not a voice), a sure script line (`@Name: "..."`, sure_lines) or her prose (`@Name` and a voice
    verb in the same clause: "@Monstah grida", "@Bo laughs"). Who never speaks is not in the list."""
    story, first = str(story or ""), {}
    for name in sorted(names, key=len, reverse=True):
        for m in re.finditer(r"#" + re.escape(name) + r"(?![\w])\s*" + _BRACKET, story, flags=re.I | re.S):
            inner = m.group(1)
            if _QUOTED.search(inner) or _ATTAG.sub(" ", inner).strip(" ,;.\n\t"):
                first.setdefault(name, m.start())
                break
    hashed = bool(first)                         # D-743: with # blocks, a quote outside them is nobody's of the CAST
    # her prose: "@Monstah grida per il dolore" (her scene 5 of 16/11) is a vocal event of the clause's FIRST @Name, its subject:
    # "@Succubus si gira verso @huudis e dice" (her scene 8) = Succubus speaks, not huudis
    by_low = {n.lower(): n for n in names}
    for c in re.finditer(r"[^.!?\n]+", story):
        lead = re.search(r"(?<![\w@])@([A-Za-z_][\w-]*)", c.group(0))
        who = by_low.get(lead.group(1).lower()) if lead else None
        # the verb AFTER its subject: "il grido di @Monstah" (a cry named before him) is not him speaking in her order
        if who and _VOCAL_VERB.search(_QUOTED.sub(" ", c.group(0)[lead.end():])):
            first[who] = min(first.get(who, c.start()), c.start())
    at = 0
    for q, who in sure_lines({"request": story, "speaker_names": dict(enumerate(names)), "sounders": hashed}):
        i = story.find(q, at)
        if i >= 0:
            at = i + len(q)
            first[who] = min(first.get(who, i), i)
    return sorted(first, key=first.get)


def _sure_owner(b, words, k=None):
    """The sure speaker of a written line (the longest matching quote wins) -> (quote, name) or (None, None). k: see _paired."""
    pair = _paired(b, words, k)
    if pair is not None:
        return (pair["text"], pair["speaker"][1:]) if pair["speaker"] else (None, None)
    hits = [(q, w) for q, w in sure_lines(b) if same_line(words, _words(q))]
    if len({owner.lower() for _, owner in hits}) > 1:
        return None, None  # The same words said by two people do not identify either speaker.
    return max(hits, key=lambda h: len(_words(h[0]))) if hits else (None, None)


TRACK_CUE = "[Track lyrics/cue: "              # director_run: the Track slice's note, what its audio already says


def quote_inventory(b):
    """Keep every quoted utterance, including quotes separated from their speaker by a blank paragraph.

    An uncertain owner stays unassigned; never guess from the last name in a paragraph.
    Audit 09 / 10: classified once (brief() keeps the result in b["lines"]): a quote that is seen (quote_kind) or that the
    track already says (a Track cue, a # line lip-synced on a Sync track: b["cues"]) is no line to generate. `outside` = a
    line of a # REQUEST that a voice says and no CAST person owns (D-743).
    """
    if "lines" in b:
        return b["lines"]
    lines, previous = [], 0
    req, cues = b.get("request") or "", {_words(q) for q in b.get("cues") or ()}
    for match in re.finditer(r'"([^"\n]+)"|“([^”\n]+)”|«([^»\n]+)»', req):
        quote = next(x for x in match.groups() if x is not None)
        kind = quote_kind(req[:match.start()])
        cue = req.rfind(TRACK_CUE, 0, match.start()) > req.rfind("]", 0, match.start()) or _words(quote) in cues
        locked = sure_lines({**b, "request": req[previous:match.end()]}) if kind != "shown" and not cue else []
        previous = match.end()
        if kind == "shown" or cue:
            continue
        owners = {owner for text, owner in locked if _words(text) == _words(quote)}
        speaker = "@" + next(iter(owners)) if len(owners) == 1 else ""
        lines.append({"id": f"line_{len(lines) + 1}", "text": quote, "speaker": speaker,
                      **({"outside": True} if not speaker and kind == "said" and b.get("sounders") else {})})
    return lines


def line_owners(b, got):
    """L19 (D-491, her scene 1: "@Succubus says "Gib.. erm..."" written as Gibson's off-screen line): a quoted line of her
    REQUEST spoken by somebody else in the text = asked again (soft: yellow after the last try)."""
    sx_of = {nm.lower(): sx for sx, nm in (b.get("speaker_names") or {}).items()}
    names = b.get("speaker_names") or {}
    said = [(_words(t), sx) for t, sx in _dlg_speakers(got, b)]
    out = []
    for q, who in sure_lines(b):                    # D-504: only where her sentence names one speaker
        w = _words(q)
        hit = next((sx for t, sx in said if sx and same_line(t, w) and _sure_owner(b, t)[0] == q), None)
        if hit and hit != sx_of.get(who.lower()):
            out.append(soft(note("L19", "block", f"The REQUEST gives \"{q.strip()[:60]}\" to {who} ({sx_of.get(who.lower())}): "
                                                 f"your text gives it to {names.get(hit, hit)} ({hit}). Give each line to who "
                                                 "the REQUEST says.")))
    # L20 (her scene 1, 15/11: Gibson "speaks from off-screen: <d>(a line)</d>" copied from the NEXT SCENE hint, H3 made him
    # say "fine"): a placeholder line, or a line her REQUEST never wrote while it does write its lines, is asked again
    req = b.get("request") or ""
    mine = [w for w in (_words(m[0][1:-1]) for m in QUOTE.finditer(req)) if w]
    same = same_line
    for t, sx in said:
        who = f"{names.get(sx, sx)} ({sx})" if sx else "somebody"
        if not t or t == "a line":
            out.append(soft(note("L20", "block", f"{who} says a placeholder (\"(a line)\" or nothing): that is not a line. Write only "
                                                 "the lines of THIS scene's REQUEST; if nobody speaks there, nobody speaks.")))
        elif (mine or (b.get("track") or {}).get("sing")) and not any(same(t, w) for w in mine):
            out.append(soft(note("L20", "block", f"{who} says \"{t[:60]}\": the REQUEST does not write it. Only the REQUEST's own "
                                                 "lines are spoken (never one of the next scene's).")))
    return out



PAIR = re.compile(r"(<Subject (\d+)>\s*)?\((S\d+)\)")
VOICE_WORDS = re.compile(r"(?:,\s*|\s+(?=(?:with|in)\b))(?:with|in)?\s*[^,<.()]*\b(?:voice|accent)\b[^,<.()]*(?=,|\s*$)", re.I)


def _subject_people(b, got):
    """D-514 (her 8 scenes, 16/11: her definitions never name anybody — "<Subject 3> is a grotesque humanoid figure ... defined
    by <Picture 7>, <Picture 8>"): <Subject N> -> the person it is. The first name of a person on its line, else whose its
    pictures are (all the same person), else None (a place, or nobody can tell)."""
    people = b.get("people") or list((b.get("speaker_names") or {}).values())
    owners, out = b.get("owners") or {}, {}
    for ln in (got or {}).get("subject_definitions", "").splitlines():
        m = re.match(r"\W*<Subject (\d+)>", ln)
        if not m or m.group(1) in out:
            continue
        nxt = re.search(r"<(?:Subject|Audio) \d+>", ln[m.end():])     # a one-line answer (D-467 bis): only this subject's part
        ln = ln[:m.end() + nxt.start()] if nxt else ln
        whose = {owners.get(t) for t in (f"<Picture {x}>" for x in re.findall(r"<Picture (\d+)>", ln)) if t in owners}
        if whose:                                  # her pictures first: a name in a description ("facing Succubus") is not hers
            if len(whose) == 1 and None not in whose and next(iter(whose)) not in (b.get("props") or {}):   # D-740: a thing is nobody
                out[m.group(1)] = whose.pop()
            continue
        hits = [(h.start(), p) for p in people for h in [re.search(r"(?<!\w)" + re.escape(p) + r"(?!\w)", ln[:200], re.I)] if h]
        if hits:
            out[m.group(1)] = min(hits)[1]
    return out


def _subject_of(got, name, b=None):
    """The <Subject N> number subject_definitions gives a person (with the brief: her pictures first, then her name on its
    line; without: her name), or None."""
    if b:
        return next((n for n, p in _subject_people(b, got).items() if p.lower() == (name or "").lower()), None)
    for ln in (got.get("subject_definitions") or "").splitlines():
        m = re.match(r"\W*<Subject (\d+)>", ln)
        if m and re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", ln[:200], re.I):
            return m.group(1)
    return None


TRACK_WORDS = re.compile(r"\b(?:audio track|soundtrack|track|music|score|song|beat)\b", re.I)


def audio_map(b, got):
    """D-515 (her scenes 3 and 8, 16/11): told "do not mention a silent voice's <Audio N>", the writer numbered the audios
    WITHOUT Gibson's (silent): its <Audio 2> was Monstah / huudis, its <Audio 3> the track — ours are <Audio 3> and <Audio 4>.
    Every later repair read the wrong tag (the track became a voice, a voice line vanished). Each <Audio k> defined in
    subject_definitions is read for what it is — the voice of a person (her <Subject M> by her pictures, her (Sx), her name) or
    the scene's track — and every tag in every field is renamed to ours at once. Only an unambiguous map (one target each).
    -> (got, notes). Counting is the code's job, darling; the writer just names the throats."""
    if not got or not isinstance(got.get("subject_definitions"), str):
        return got, []
    names, voice_of = b.get("speaker_names") or {}, {(v.get("who") or "").lower(): v["tag"] for v in b.get("voices") or []}
    track, people = (b.get("track") or {}).get("tag"), b.get("people") or list(names.values())
    who_of = _subject_people(b, got)
    found = {}
    for ln in got["subject_definitions"].splitlines():
        m = re.match(r"^\W*(<Audio \d+>)", ln)
        if not m or AUD_LINE.match(ln) or m.group(1) in found:
            continue
        rest = ln[m.end():]
        pm = re.search(r"<Subject (\d+)>", rest)
        sm = re.search(r"\((S\d+)\)", rest)
        nm = [p for p in people if re.search(r"(?<!\w)" + re.escape(p) + r"(?!\w)", rest, re.I)]
        person = (who_of.get(pm.group(1)) if pm else None) or (names.get(sm.group(1)) if sm else None) or (nm[0] if len(nm) == 1 else None)
        if re.search(r"\bvoice\b", rest, re.I) and person and person.lower() in voice_of:
            found[m.group(1)] = voice_of[person.lower()]
        elif track and TRACK_WORDS.search(rest) and not re.search(r"\bvoice\b", rest, re.I):
            found[m.group(1)] = track
        else:
            found[m.group(1)] = None
    targets = [t for t in found.values() if t]
    ren = {k: t for k, t in found.items() if t and targets.count(t) == 1 and k != t}
    if not ren:
        return got, []
    out = {}
    for f, txt in got.items():
        out[f] = (re.sub(r"<Audio \d+>", lambda m: ren.get(m.group(0), m.group(0)), txt) if isinstance(txt, str) else txt)
    return out, [note("L2", "warn", "L2 fixed: the audios were numbered by the writer, renamed to the scene's own: " +
                      ", ".join(f"{k} -> {t}" for k, t in sorted(ren.items())) + ".")]


def voice_defs(b, got):
    """D-514 (her scenes 3, 7, 8 of 16/11): the voice's line in subject_definitions is the code's, in H3's own form, never the
    name: "<Audio 1> is huudis's voice, a timbre reference" and "<Audio 2> is the voice-timbre reference for <Subject 2> (S3)"
    (Subject 2 = Gibson, the voice Monstah's) both become "<Audio N> is the voice-timbre reference for <Subject M> (Sx)." with
    M = whose voice it is (by name or by her pictures) and Sx = the code's. Nobody to point at = left as written. -> (got, notes)
    Every throat signed with its owner's tag, darling — names are for the credits."""
    if not got or not isinstance(got.get("subject_definitions"), str) or not b.get("voices"):
        return got, []
    rows, notes = got["subject_definitions"].splitlines(), []
    for v in b["voices"]:
        n = _subject_of(got, v.get("who") or "", b) if v.get("sx") else None
        if not n:
            continue
        want = f"{v['tag']} is the voice-timbre reference for <Subject {n}> ({v['sx']})."
        at = next((i for i, r in enumerate(rows) if re.match(r"^\W*" + re.escape(v["tag"]) + r"(?!\d)", r) and not AUD_LINE.match(r)),
                  None)
        if at is None or rows[at].strip() == want:
            continue
        was = re.search(r"<Subject (\d+)>\s*\((S\d+)\)", rows[at])
        if was and (was.group(1), was.group(2)) != (n, v["sx"]):
            notes.append(note("L19", "warn", f"L19 fixed: {v['tag']} is {v['who']}'s voice: <Subject {n}> ({v['sx']}), not "
                                             f"<Subject {was.group(1)}> ({was.group(2)})."))
        rows[at] = want
    out = {**got, "subject_definitions": "\n".join(rows)}
    return (out, notes) if out != got else (got, [])


def pair_owners(b, got):
    """D-514 (her rule, 16/11): "<Subject N> (Sx)" where <Subject N> and Sx are two different people = repaired. N may differ
    from x (H3's own "<Subject 3> (S1)": a place first): only the PEOPLE must match. The owner: the REQUEST's speaker when the
    pair says one of her sure lines (D-504), else the person of <Subject N> (the body the sentence moves) gets her own Sx.
    Unknown people = untouched. -> (got, notes)"""
    names = b.get("speaker_names") or {}
    if not got or not names or not isinstance(got.get("subject_definitions"), str):
        return got, []
    who_of = _subject_people(b, got)
    sx_of = {nm.lower(): sx for sx, nm in names.items()}
    n_of = {}
    for n, p in sorted(who_of.items(), key=lambda x: int(x[0])):
        n_of.setdefault(p.lower(), n)
    out, notes = dict(got), []
    for f, txt in got.items():
        if f in ("subject_definitions", "retention_analysis") or not isinstance(txt, str):
            continue
        lines = [(d, _sentence_start(txt, d.start())) for d in DLG.finditer(txt)]
        orig = txt
        for m in reversed(list(re.finditer(r"<Subject (\d+)>\s*\((S\d+)\)", txt))):
            p_n, p_x = who_of.get(m.group(1)), names.get(m.group(2))
            if not p_n or not p_x or p_n.lower() == p_x.lower():
                continue
            d = next((d for d, st in lines if st <= m.start() < d.start()), None)
            _q, said = _sure_owner(b, _words(d.group(1)), _nth(orig, d.start(), _words(d.group(1)))) if d else (None, None)
            owner = said if said and said.lower() in (p_n.lower(), p_x.lower()) else p_n
            n, sx = n_of.get(owner.lower()), sx_of.get(owner.lower())
            if not n or not sx:
                continue
            txt = txt[:m.start()] + f"<Subject {n}> ({sx})" + txt[m.end():]
            notes.append(note("L19", "warn", f"L19 fixed: <Subject {m.group(1)}> is {p_n} and {m.group(2)} is {p_x}: one person "
                                             f"per pair, <Subject {n}> ({sx}) ({owner})."))
        out[f] = txt
    return (out, notes) if notes else (got, [])


def fix_line_owners(b, got):
    """D-502 (L19 the third time, her rule: patch): each <d> that is one of her REQUEST's quoted lines gets the speaker the
    REQUEST says — in its own sentence the wrong "<Subject N> (Sx)" becomes hers (and "from off-screen" goes, when she has a
    picture here), a missing (Sx) is put after her <Subject N> / "She ...". Her scene 2 (16/11): "<Subject 1> turns and replies
    <d>Oh.. fuck you Gibson...</d>" had no (S1), was read as Gibson's (the (S2) before it) and her voice was taken out.
    Before silent_voices (who speaks keeps her voice), before check (no asking again). -> (got, notes)
    Every line back in the right mouth, darling — the code dubs what the writer mumbles."""
    owners = sure_lines(b)                          # D-504: only the lines her sentence is sure of
    if not got or not owners:
        return got, []
    sx_of = {nm.lower(): sx for sx, nm in (b.get("speaker_names") or {}).items()}
    names, bare = b.get("speaker_names") or {}, {n.lower() for n in b.get("bare") or []}
    out, notes = dict(got), []
    for f, txt in got.items():
        if f in ("subject_definitions", "retention_analysis") or not isinstance(txt, str) or "<d>" not in txt.lower():
            continue
        orig = txt
        for d in reversed(list(DLG.finditer(txt))):
            t = _words(d.group(1))
            q, who = _sure_owner(b, t, _nth(orig, d.start(), t))
            sx = sx_of.get((who or "").lower())
            n = _subject_of(got, who, b) if sx else None
            if not n:
                continue                                # her person unknown here: the soft L19 asks
            st = _sentence_start(txt, d.start())
            span = txt[st:d.start()]
            pairs = list(PAIR.finditer(span))
            if f"({sx})" in span:
                continue                                # she is in her line's sentence with her (Sx): hers (_dlg_speakers)
            was = None
            mine = list(re.finditer(rf"<Subject {n}>(?!\s*\(S\d+\))", span))
            if mine:                                    # she is in the sentence without her (Sx): add it, touch nobody else
                at = mine[0].end()
                span = span[:at] + f" ({sx})" + span[at:]
            elif pairs:
                m = pairs[-1]
                was = m.group(3)
                head, tail = span[:m.start()] + f"<Subject {n}> ({sx})", span[m.end():]
                if who.lower() not in bare:
                    tail = re.sub(r"\s+(?:from\s+)?off-screen\b", "", tail, flags=re.I)
                # D-503 (her Run 16/11: "<Subject 1> (S1) speaks, his voice deep with an intense Russian accent, <d>Gib..")
                # the voice words were the other one's: a clause about a voice / accent leaves with him — only AFTER the
                # pair, from a comma or "with / in" (D-504: never the tag itself)
                tail = VOICE_WORDS.sub("", tail)
                span = head + tail
            elif re.match(r"\s*(She|He|They)\b", span):
                span = re.sub(r"^(\s*)(She|He|They)\b", rf"\1<Subject {n}> ({sx})", span, count=1)
            else:
                continue
            txt = txt[:st] + span + txt[d.start():]
            if not any(q.strip()[:60] in x["text"] for x in notes):
                notes.append(note("L19", "warn", f"L19 fixed: \"{q.strip()[:60]}\" is {who}'s line ({sx}), as the REQUEST says" +
                                  (f" (the text gave it to {names.get(was, was)})." if was else " (the text named no speaker).")))
        out[f] = txt
    return (out, notes) if notes else (got, [])


def voice_owners(b, got):
    """D-491 (her scene 3: Gibson's voice off, <Audio 2> = Monstah's, the writer copied "<Audio 2> is Gibson's voice" from scene
    2): on a line that starts with a voice's tag (definition / retention), a wrong person's name becomes the owner's. -> (got, notes).
    Wrong throat, sweetheart: the demon keeps his own growl."""
    people, notes, out = b.get("people") or [], [], dict(got or {})
    nm = lambda p: r"(?<![\w@])" + re.escape(p) + r"(?!\w)"
    for f in ("subject_definitions", "retention_analysis"):
        if not isinstance(out.get(f), str):
            continue
        rows = out[f].splitlines()
        for i, ln in enumerate(rows):
            for v in b.get("voices") or []:
                who = v.get("who")
                if who not in people or not re.match(r"^\W*" + re.escape(v["tag"]) + r"(?!\d)", ln):
                    continue
                if re.search(nm(who), ln, re.I):
                    sx = v.get("sx")
                    if sx and re.search(r"\bS\d+\b", ln) and re.sub(r"\bS\d+\b", sx, ln) != ln:
                        rows[i] = re.sub(r"\bS\d+\b", sx, ln)
                        notes.append(note("L19", "warn", f"L19 fixed: {v['tag']} is {who}'s voice: its speaker is {sx}."))
                    continue
                sx = v.get("sx")                # D-503 (her scene 3: "<Audio 3> is Monstah's voice ... for S2"): its owner's Sx
                if sx and re.search(r"\bS\d+\b", ln):
                    fixed_sx = re.sub(r"\bS\d+\b", sx, ln)
                    if fixed_sx != ln:
                        rows[i] = ln = fixed_sx
                        notes.append(note("L19", "warn", f"L19 fixed: {v['tag']} is {who}'s voice: its speaker is {sx}."))
                wrong = [p for p in people if re.search(nm(p), ln, re.I)]
                for p in wrong:
                    ln = re.sub(nm(p), who, ln, flags=re.I)
                if wrong:
                    rows[i] = ln
                    if not any(v["tag"] in x["text"] for x in notes):
                        notes.append(note("L19", "warn", f"{v['tag']} is {who}'s voice: the text said {', '.join(wrong)} "
                                                         "(copied from the scene before?), corrected."))
        out[f] = "\n".join(rows)
    return (out, notes) if notes else (got, [])


def silent_voices(b, got):
    """D-464 (her 13/11: a voice reference with no line in the scene = H3 recites the voice sample itself): a voice whose owner
    (Sx) says no <d> here (a laugh alone does not keep it: D-467, measured — H3 recites the sample) — an owner-less voice: no <d> in the whole scene — leaves the prompt: the lines / sentences that cite
    it go, the <Audio k> after it move down one (the core's slots are compact: drop_refs takes it out of the segment the same
    way). -> (got, dropped [{tag, who, ref}])."""
    vs = b.get("voices") or []
    if not vs or not got:
        return got, []
    lines = _dlg_speakers(got, b)
    said, any_line = {sx for _t, sx in lines if sx}, bool(lines)
        # D-467 tried "her (Sx) anywhere = she vocalizes (a laugh), keep the voice": her Run 14/11, scene 2 with only a laugh and
        # the voice = H3 recited the sample ("1 2 3 prova") after the laugh, like D-463. Only words keep the voice.
    dropped = [v for v in vs if (v["sx"] not in said if v.get("sx") else not any_line)]
    if not dropped:
        return got, []
    out = dict(got)
    for v in sorted(dropped, key=lambda v: -int(TAG.match(v["tag"]).group(2))):
        tag, num = v["tag"], int(TAG.match(v["tag"]).group(2))
        for f, txt in out.items():
            if f in ("subject_definitions", "retention_analysis"):
                txt = "\n".join(ln for ln in txt.splitlines() if tag not in ln)
            else:
                bits = re.split(r"(?<=[.!?])(\s+)", txt)
                txt = "".join(x.replace(tag, "the voice") if "<d>" in x else ("" if tag in x else x) for x in bits)
                txt = re.sub(r"[ \t]{2,}", " ", txt).strip()
            out[f] = re.sub(r"<Audio (\d+)>", lambda m: f"<Audio {int(m.group(1)) - 1}>" if int(m.group(1)) > num else m.group(0),
                            txt)
    return out, [{"tag": v["tag"], "who": v.get("who") or "a voice", "ref": v.get("ref")} for v in dropped]


def drop_refs(seg, project, dropped):
    """The voices silent_voices took out of the prompt leave the segment too (its `voice` / `sndN`), so the core's tags are the
    prompt's tags. A person in `voice` = her voice item."""
    gone = {d.get("ref") for d in dropped or [] if d.get("ref")}
    if not gone:
        return
    by_id = {c["id"]: c for c in project.get("cast") or []}
    for name, f in list((seg.get("fields") or {}).items()):
        if name != "voice" and not re.fullmatch(r"snd\d+", name):
            continue
        v = (f or {}).get("value")
        ref = v.get("ref") if isinstance(v, dict) else v
        ref = str(ref or "").partition(".")[0]
        it = by_id.get(ref) or {}
        if ref in gone or (it.get("kind") == "person" and it.get("voice") in gone):
            seg["fields"][name] = {"state": "own", "value": None}


def final(profile, scene, got, fields):
    """The prompt H3 reads: the alignment line (code) + a blank line + the fields, in order. A profile that compiles an edit of a
    source video (h3_profile.edit_source) writes its lines here, on every road (fresh, structured, cached); the audio types of
    the [task] follow its markers."""
    if hasattr(profile, "reference_intent"):
        got = profile.reference_intent(scene, got)
    edit = getattr(profile, "edit_source", None)
    if edit:
        done = edit(scene, got)
        got = got if done is got else audio_tasks(done)
    shots = [int(m.group(1)) for m in SHOT.finditer("\n".join(got.get(f, "") for f in fields))]
    line = profile.alignment_line(scene, last_shot=max(shots) if shots else 1)
    body = "\n\n".join((f"{f}:\n{got[f]}" if "\n" in got.get(f, "") else f"{f}: {got.get(f, '')}") for f in fields)
    return (line + "\n\n" + body) if line else body


def split_film(text):
    """=== SCENE N === blocks -> {n: text}."""
    marks = list(BLOCK.finditer(text or ""))
    return {int(m.group(1)): text[m.end():(marks[i + 1].start() if i + 1 < len(marks) else len(text))].strip()
            for i, m in enumerate(marks)}


# ---------------------------------------------------------------- the whole film --------------------------------------------
def explained():
    """The name-based writer guide, separate from the backend's official numbered-tag documentation."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Succy_H3", "systems", "h3_writer_names.md")
    with open(path, encoding="utf-8") as f:
        return re.sub(r"<!--.*?-->\s*", "", f.read(), flags=re.S).strip()


def system_for(profile, scene, chosen=SYSTEM_AUTO, text=""):
    """User text / a named prose preset / the profile's writer guide. A retired preset (D-518) = explained."""
    if not getattr(profile, "CAPS", {}).get("time", True):
        return profile.writer_guide(scene)
    if chosen in SYSTEM_RETIRED:
        chosen = SYSTEM_EXPLAINED
    if text and text.strip():
        return text.strip()
    if chosen == SYSTEM_COMPACT:
        return COMPACT
    if chosen == SYSTEM_EXPLAINED:
        return explained()
    if chosen and chosen != SYSTEM_AUTO:
        return chosen
    writer_guide = getattr(profile, "writer_guide", None)
    return writer_guide(scene) if writer_guide else profile.prompt_format(scene)["system"]


def targets(scenes, write=WRITE[0], scene_n=0):
    """Which scenes get written. A Text scene is hers: never."""
    out = []
    for s in scenes:
        src = s["values"].get("prompt_source") or "Text"
        if src == "Text":
            continue
        if write == "scene N":
            if s["n"] == int(scene_n):
                out.append(s)
        elif write == "all" or src == "LLM":
            out.append(s)
    return out



ASKED = " (asked again: still so)"


HARD = ("L1", "L2", "L5", "L18", "L21", "L23", "L24", "L25", "L26")


STRICT = False          # her call (17/11): nothing stops the sampler; a block asks the writer again, then turns yellow


def hard(x):
    """With STRICT on: structural, selection, presence and utterance-contract failures stay red after retries.

    STRICT off (now): every block is asked again, then becomes a warning and the Run goes on. She decides, not the gate.
    """
    return STRICT and x.get("level") == "block" and (bool(x.get("hard")) or (x.get("rule") in HARD and not x.get("soft")))


def soft_to_warn(notes):
    """D-464 / D-518: a block that is not `hard` still there after the last try = yellow, the Run goes on."""
    return [{**x, "level": "warn", "text": x["text"] + ASKED} if x["level"] == "block" and not hard(x) else x for x in notes]


def dropped_notes(dropped):
    return [note("voice", "warn", f"{d['tag']} ({d['who']}) taken out of the references: no <d> line of {d['who']} in this "
                                  "scene (H3 would recite the voice sample).") for d in dropped]


_SOUND_WORDS = re.compile(r"\b(?:audibl\w*|breath\w*|puff\w*|sound\w*|noise\w*|voice\w*|exhal\w*|inhal\w*|utter\w*|vocali[sz]\w*|let(?:s|ting)? out)\b", re.I)


def _mark_vocal_act(text, label, sx):
    """D-742: a person her `#Name [..]` makes sound, and nowhere in the text carries her (Sx) outside a line: the sentence of
    hers that speaks of a sound (else her first one) gets the mark, so the voice sample stays with her."""
    quoted = [m.span() for m in DLG.finditer(text)]
    if re.search(re.escape(label) + r"\s*\(S\d+\)", DLG.sub(" ", text)):
        return text
    spans = [m.span() for m in re.finditer(r"[^.!?\n]*" + re.escape(label) + r"(?!\s*\()(?!\s+is\b)[^.!?\n]*", text)
             if not any(a <= m.start() < z for a, z in quoted)]
    pick = next((s for s in spans if _SOUND_WORDS.search(text[s[0]:s[1]])), spans[0] if spans else None)
    if not pick:
        return text
    at = text.index(label, pick[0]) + len(label)
    return text[:at] + f" ({sx})" + text[at:]


def compile_names(b, got):
    """Compile the writer's @Names into H3 labels; the model never chooses reference numbers."""
    if b.get("still"):
        import director_image
        return director_image.compile_names(b, got)
    body = "\n".join(v for v in got.values() if isinstance(v, str))
    if re.search(r"<(?:Subject|Picture|Audio)\s+\d+>", body, re.I):
        return got, [note("L2", "block", "write @Names, never tags: use scene names for people, places and the track; the code assigns reference labels.")], None
    if re.search(r"<d\b[^>]*>.*?</d\s*>", DLG.sub("", body), re.S | re.I):
        return got, [note("L5", "block", "Write dialogue inside <d> and </d> with no attributes.")], None
    reference_mode = "subject_definitions" in got
    slots = [dict(slot) for slot in b.get("slots") or []]

    def actor_label(slot):
        return f"<Subject {slot['n']}>" if reference_mode else slot["name"]
    by_alias = {s["at"].lower(): s for s in slots}
    by_alias.update({s["name"].lower(): s for s in slots})
    role_errors = []
    presence = got.get("presence", "").strip()
    if not any(s["kind"] == "person" for s in slots):
        presence = ""                   # no people in the scene (a track and a mood): nothing to place, darling
    if presence:
        entries = [x.strip() for x in re.split(r"[;\n]+", presence) if x.strip()]
        seen_roles = set()
        for entry in entries:
            match = re.fullmatch(r"(@[A-Za-z_][\w-]*)\s*=\s*(on_screen|off_screen|voiceover)", entry)
            slot = by_alias.get(match.group(1).lower()) if match else None
            if match and (AUDIO_HANDLE.match(match.group(1)) or (slot and slot["kind"] != "person")):
                continue                        # a track or a place on stage: not a person, nothing to say about it
            if not slot or slot["kind"] != "person" or slot["at"].lower() in seen_roles:
                role_errors.append(note("L26", "warn", f"Presence map: '{entry[:40]}' ignored (use each scene person's "
                                       "@Name once with on_screen, off_screen or voiceover)."))
                continue
            seen_roles.add(slot["at"].lower())
            slot["presence"] = match.group(2)
        missing_roles = [s["at"] for s in slots if s["kind"] == "person" and s["at"].lower() not in seen_roles]
        if missing_roles:
            role_errors.append(note("L26", "warn", "No presence role for " + ", ".join(missing_roles) + ": the REQUEST decides."))
    scene_names = {str(s["name"]).lower() for s in slots if s.get("kind") == "person"}
    off_scene = {"@" + str(name).lower(): str(name) for name in b.get("people") or []
                 if str(name).lower() not in scene_names}
    active_file_aliases = {str(alias).lower() for alias in (b.get("at_tags") or {})}
    off_scene_files = {}
    for item in b.get("film_files") or []:
        alias = str(item.get("tag") or "").lower()
        if alias.startswith("@") and alias not in active_file_aliases:
            if alias != (b.get("track") or {}).get("alias"):     # D-523: the scene's music (mixed by the Collect) is not "away"
                off_scene_files[alias] = str(item.get("note") or alias[1:])
    pic_aliases, aliases = {}, dict(by_alias)
    for w in b.get("fx_windows") or []:             # an effect locked with no <Audio N>: it is here, in words
        if not w["tag"]:
            off_scene_files.pop(w["alias"], None)
            aliases[w["alias"]] = "the sound"
    aliases.update(off_scene_files)
    aliases.update(off_scene)                    # D-518: a film person out of this scene = the plain name + L18 (yellow)
    for alias, tag in (b.get("at_tags") or {}).items():
        aliases[alias.lower()] = tag
        owner = (b.get("owners") or {}).get(tag)
        slot = next((s for s in slots if owner and s["name"].lower() == owner.lower()), None)
        if slot:
            pic_aliases[alias.lower()] = (tag, slot)
    track_tag = (b.get("track") or {}).get("tag")
    track_file = (b.get("track") or {}).get("alias") or "@audio_1"
    track_alias = next((a for a, tag in (b.get("at_tags") or {}).items() if tag == track_tag), track_file) if track_tag else ""
    if track_tag:
        aliases[track_alias.lower()] = track_tag
    elif track_file not in (b.get("at_tags") or {}):   # D-518 (her scene 6): no track sent = words; check() says it in yellow
        aliases[track_file] = "the sound" if track_file in aliases or (b.get("track") or {}).get("window") else "the background"

    outside_dialogue = DLG.sub("", body)
    excluded = [name for name in off_scene.values()
                if re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", outside_dialogue, re.I)]
    early = []
    if excluded:                                 # D-518: asked again, then yellow: the text is compiled all the same
        early.append(note("L18", "block", f"{', '.join(excluded)} is not in this scene's CAST. Remove the extra actor; "
                          "writing its name without @ does not remove it from the scene."))
    found = {m.group(0).lower() for m in AT_WORD.finditer(outside_dialogue)}
    inactive = sorted(alias for alias in found if alias in off_scene_files and alias not in (b.get("read_only_tags") or []))
    if inactive:
        return got, [note("L2", "block", f"{inactive[0]} is not active in this scene. Do not resurrect an excluded file "
                                         "by replacing its alias with its description.")], None
    unknown = sorted(x for x in found if x not in aliases)
    if unknown:
        valid = [s["at"] for s in slots]
        if track_tag and track_alias not in valid:
            valid.append(track_alias)
        return got, [note("L2", "block", f"{unknown[0]} is not in this scene: use one of {', '.join(valid) or '(no @Names)'}.")], None

    definitions, resource_definitions = {}, {}
    sd = got.get("subject_definitions", "")
    for line in sd.splitlines():
        m = re.match(r"^\s*(@[A-Za-z_](?:[\w.-]*\w)?)\s*:\s*(.*)$", line)
        if not m:
            continue
        key, desc = m.group(1).lower(), m.group(2).strip()
        slot = by_alias.get(key)
        if not slot and key in pic_aliases:
            slot = pic_aliases[key][1]
        if slot and desc:
            definitions.setdefault(slot["n"], []).append(desc.rstrip(". "))
        elif desc and isinstance(aliases.get(key), str) and TAG.fullmatch(aliases[key]):
            resource_definitions[aliases[key]] = desc.rstrip(". ")

    notes = early + role_errors
    notes.extend(note("L2", "warn", f"{alias} is not in this scene: written in words")
                 for alias in off_scene_files if alias in found)
    rows = []
    fx = bool(FX_NOT_TRACK and track_tag and (b.get("track") or {}).get("fx"))
    fx_by = b.get("fx_by") if (fx and reference_mode) else None
    fx_by_done = False
    fx_label = (b.get("track") or {}).get("label")
    fx_label = f" ({fx_label})" if fx_label else ""
    for slot in slots:
        descriptions = definitions.get(slot["n"], [])
        if slot.get("presence") == "off_screen":
            descriptions = ["an off-screen speaker; not visible in this scene"]
        if not descriptions and slot["kind"] == "person":
            descriptions = [slot["name"]]
            notes.append(note("L2", "warn", f"{slot['at']} has no subject definition; the code added a minimal definition."))
        elif not descriptions and slot["kind"] not in ("person", "place"):      # D-740: an outfit, a prop, a background
            descriptions = [str((slot["pics"] or [{}])[0].get("note") or "") or slot["name"]]
        elif slot["kind"] == "place" and slot["pics"]:
            label = str(slot["pics"][0].get("note") or "")
            if not descriptions:
                descriptions = [label or slot["name"]]
            elif not speaks_of(label, " ".join(descriptions)):
                descriptions = [label]                                   # the writer's words share nothing with her label: it is not that thing
        if descriptions:
            descriptions = [d for d in descriptions if d.casefold() != slot["name"].casefold()]
            desc_text = "; ".join(descriptions)
            if slot["kind"] == "person" and desc_text:
                desc_text = desc_text[:1].lower() + desc_text[1:]
            label = (slot["name"] + (", " + desc_text if desc_text else "")) if slot["kind"] == "person" else (desc_text or slot["name"])
            line = f"<Subject {slot['n']}> is {label}"
            if slot["pics"]:
                refs = [f"<Picture {p['n']}>" + (f" ({p['note']})" if p.get("note") else "") for p in slot["pics"]]
                line += ", shown in " + ", ".join(refs)
            line += "."
            rows.append(line)
        for voice in b.get("voices") or []:
            if str(voice.get("who") or "").lower() == slot["name"].lower():
                rows.append(f"{voice['tag']} is the voice-timbre reference for <Subject {slot['n']}> ({voice['sx']}).")
        for sound in b.get("sounds") or []:
            if slot["kind"] != "person" and str(sound.get("who") or "").lower() == slot["name"].lower():
                rows.append(f"{sound['tag']} is the sound/ambience reference for <Subject {slot['n']}>.")
        if fx_by and slot["kind"] == "person" and slot["name"].lower() == fx_by.lower():
            rows.append(f"{track_tag} is the sound effect of <Subject {slot['n']}>{fx_label} and is directly reused in the target video.")
            fx_by_done = True

    # Video assets and their sounds keep distinct labels, independent of visible subject definitions.
    voice_tags = {v["tag"] for v in (b.get("voices") or []) + (b.get("sounds") or [])}
    for resource in b.get("manifest") or []:
        tag, role = resource["tag"], resource.get("role")
        if resource["kind"] not in ("video", "audio") or tag == track_tag or tag in voice_tags:
            continue
        about = next((f["defined"] for f in b.get("fx_more") or [] if f["tag"] == tag), "")
        fallback = (f"a sound reference for a sound effect of the scene ({about or 'no written notes'}), never copied" if resource.get("inspired") else
                    f"a sound effect of the scene ({about}), directly reused in the target video" if resource.get("fx") and about else
                    "a sound effect of the scene, directly reused in the target video" if resource.get("fx") else
                    f"the synchronized audio of {resource.get('of')}" if role == "video_sound" else
                    "the continuation source video" if role == "carry" else
                    "a video reference" if resource["kind"] == "video" else "a sound reference")
        hers = next((f["note"] for f in b.get("fx_more") or [] if f["tag"] == tag), "")     # her label never leaves an effect's definition
        rows.append(f"{tag} is {(not hers and resource_definitions.get(tag)) or fallback}.")

    # Preserve the writer's requested audio role, then let the existing L16 checks validate it.
    if track_tag:
        marker = ""
        track_line = re.compile(r"^\s*" + re.escape(track_alias) + r"\s*:?\s*(fully_copy|partially_copy|weak_reference|reference)\s*[-:–]?\s*(.*)$", re.I)
        for line in got.get("retention_analysis", "").splitlines():
            m = track_line.match(line)
            if m:
                marker = m.group(1).lower() + (" - " + m.group(2).strip().rstrip(".") if m.group(2).strip() else "")
                break
        request = b.get("request", "")
        reference_requested = bool(re.search(
            r"\b(?:in the style of|similar to|like the track|music like it|new music in (?:its|the) style)\b", request, re.I))
        if not marker:
            marker = "reference - the request asks for a new track in its style" if reference_requested else (
                "partially_copy - the sound effect is reused once, at its moment" if fx else
                "partially_copy - the scene track is reused as an audio layer or timeline slice")
        if (b.get("track") or {}).get("guide"):
            marker = ("weak_reference" if marker.startswith("weak_reference") else "reference") + f" - a new sound is made like {track_tag}, never a copy"
            rows.append(f"{track_tag} is the sound reference of the scene's background.")
        elif (b.get("track") or {}).get("sing"):
            rows.append(f"{track_tag} is the scene's song, its complete audio track.")
        elif not fx:
            rows.append(f"{track_tag} is the scene's audio track.")
        elif not fx_by_done:                     # D-644: nobody's (a #scene block, her FX tick alone): still an effect, not a track
            rows.append(f"{track_tag} is a sound effect of the scene{fx_label} and is directly reused in the target video.")

    out = dict(got)
    out.pop("presence", None)
    if reference_mode:
        out["subject_definitions"] = "\n".join(rows)
    if track_tag:
        retention = []
        for line in got.get("retention_analysis", "").splitlines():
            if re.match(r"^\s*" + re.escape(track_alias) + r"\b", line, re.I) or re.match(
                    r"^\s*" + re.escape(track_tag) + r"\b", line, re.I):
                continue
            retention.append(line)
        retention.append(f"{track_tag}: {marker}.")
        out["retention_analysis"] = "\n".join(retention)

    alias_patterns = [(alias, target) for alias, target in aliases.items() if alias.startswith("@")]
    alias_patterns.sort(key=lambda x: len(x[0]), reverse=True)
    def compile_outside(txt, before_dialogue=False, words="", k=None):
        if not txt:
            return txt
        speaker = None
        outside = outside_sx(b, _words(words), k) if before_dialogue else None
        if outside:
            who = _clause_subject(txt[_sentence_start(txt, len(txt)):], [s["at"][1:] for s in slots if s.get("sx")])
            if who:
                notes.append(note("L5", "block", f"\"{_words(words)[:60]}\" is not @{who}'s: it comes from the source the REQUEST "
                                                 "names for it; write that source in words right before the line."))
        if before_dialogue and not outside:
            start = _sentence_start(txt, len(txt))
            candidates = []
            for m in AT_WORD.finditer(txt[start:]):
                slot = by_alias.get(m.group(0).lower())
                if slot and slot.get("sx"):
                    candidates.append((start + m.start(), start + m.end(), slot))
            owners = {item[2]["name"].lower() for item in candidates}
            _quote, owner = _sure_owner(b, _words(words), k)
            if len(owners) > 1 and not owner:
                notes.append(note("L5", "block", "Ambiguous dialogue speaker: write a separate sentence, "
                                  "@Name says <d>...</d>, with only the speaking person's name."))
            elif candidates:
                speaker = next((item for item in candidates if owner and item[2]["name"].lower() == owner.lower()),
                               candidates[0])
        if speaker:
            a, z, slot = speaker
            token = f"\x03SPEAKER_{slot['n']}_{slot['sx']}\x04"
            txt = txt[:a] + token + txt[z:]
        for alias, target in alias_patterns:
            if alias.lower() in pic_aliases:
                replacement = target
            elif AUDIO_HANDLE.match(alias):
                replacement = target
            else:
                slot = by_alias.get(alias.lower())
                replacement = actor_label(slot) if slot else target
            txt = re.sub(r"(?<![\w@])" + re.escape(alias) + r"(?![\w-])", lambda _m, x=replacement: x, txt, flags=re.I)
        txt = re.sub(r"\x03SPEAKER_(\d+)_(S\d+)\x04", lambda m: actor_label(
            next(slot for slot in slots if str(slot["n"]) == m.group(1))) + f" ({m.group(2)})", txt)
        return voice_id(txt, outside) if outside else txt

    def compile_text(txt):
        if not isinstance(txt, str):
            return txt
        out_parts, last = [], 0
        for m in re.finditer(r"<d\b[^>]*>.*?</d\s*>", txt, re.I | re.S):
            words = DLG.search(m.group(0)).group(1)
            out_parts.append(compile_outside(txt[last:m.start()], before_dialogue=True, words=words,
                                             k=_nth(txt, m.start(), _words(words))))
            out_parts.append(m.group(0))
            last = m.end()
        out_parts.append(compile_outside(txt[last:]))
        return "".join(out_parts)

    out = {f: compile_text(v) for f, v in out.items()}
    # Bind explicit named nonverbal vocal events before numbering target-video voices.
    for slot in slots:
        if not slot.get("sx") or slot.get("kind") != "person":
            continue
        pattern = re.compile(re.escape(actor_label(slot)) +
                             r"(?!\s*\(S\d+\))(?=\s+(?:(?:then|suddenly|softly|loudly)\s+)?"
                             r"(?:(?:sings?|whispers?)\b|" + VOCAL_ACT + r"))", re.I)
        for field in ("detailed_description", "integrated_multimodal_description"):
            if field in out:
                out[field] = pattern.sub(lambda m: m.group() + f" ({slot['sx']})", out[field])
        # D-742: `#Name [vocal sound]` in the REQUEST is a vocal event whatever words the writer found for it
        if slot["name"].lower() in {w.lower() for w in b.get("vocal_acts") or {}}:
            for field in ("detailed_description", "integrated_multimodal_description"):
                if isinstance(out.get(field), str):
                    out[field] = _mark_vocal_act(out[field], actor_label(slot), slot["sx"])
    return out, notes, got


# D-598 (her relay scene 2, 20/11: "<Subject 2> stands on the left, <Subject 1> on the right" while the carried frames show huudis
# on the LEFT: H3 gave the line to whoever stands left = huudis). Where each person stands is a FACT of the scene before on a
# joined scene: its `stage:` goes into the brief, and a sentence that moves somebody to the other side is taken out (or, when it
# carries a line, the writer is asked again).
SIDE = re.compile(r"\b(?:on|at|to|in|from)\s+(?:the\s+)?(?:frame\s+|screen\s+|far\s+)?(left|right)(?:\s+side)?\b(?!\s+(?:of|hand|arm|leg|foot|"
                  r"eye|ear|shoulder|cheek|hip|knee))|\b(left|right)\s+(?:(?:side|edge)\s+)?of\s+(?:the\s+)?(?:frame|screen|shot|image|picture)\b"
                  r"|\b(?:frame|screen)[\s-](left|right)\b", re.I)
CLAUSE = re.compile(r"[,;.\n]|\s+(?:and|while|whereas|as)\s+", re.I)
# D-730 (her scene 1, 07/12: "...; @huudis enters from the left and ends on the right" -> scene 2 was told huudis stands LEFT,
# and her own "ends on the left" was lost): the side somebody comes in from is where they were, not where they stay.
WALKS_IN = re.compile(r"\b(?:enter(?:s|ed|ing)?|(?:come|comes|came|coming|walk(?:s|ed|ing)?|step(?:s|ped|ping)?|"
                      r"run(?:s|ning)?|ran|rush(?:es|ed|ing)?|sprint(?:s|ed|ing)?|charg(?:e|es|ed|ing)?|dash(?:es|ed|ing)?)(?:\s+in)?)\s+"
                      r"(?:(?:[a-z]+\s+){1,2}from\s+|(?:(?:the\s+)?(?:frame|shot|scene|screen)[\s-]+)?(?:from\s+)?)"
                      r"(?:the\s+)?(?:frame[\s-]+|screen[\s-]+|far\s+)?"
                      r"(?:left|right)(?:\s+side|\s+edge)?(?:\s+of\s+(?:the\s+)?(?:frame|screen|shot))?", re.I)
# D-744 (her scene 1, 11/12: "@Hachu enters from the dark brown tufted door on the right side of the room" -> Hachu was nailed
# RIGHT for the film): the door she comes in by is a place of the room, not the side she stands on. The gap never crosses a
# clause, so "enters through the door and stands on the right" keeps its end.
_ENTRY_GAP = r"\s+(?:from|through|via)\s+(?:(?!\b(?:and|while|whereas|as|then)\b)[^,;.\n]){1,80}?\b"
ENTERS_BY = re.compile(r"(?:\benter(?:s|ed|ing)?" + _ENTRY_GAP + r"(?:on|at|to)|\b(?:come|comes|came|coming|walk(?:s|ed|ing)?|"
                       r"step(?:s|ped|ping)?)(?:\s+in)?" + _ENTRY_GAP + r"(?:on|at))\s+(?:the\s+)?(?:left|right)(?:\s+(?:side|wall))?(?:\s+of\s+(?:the\s+)?(?:room|frame|screen|shot))?", re.I)
# her scene 1, 08/12: "@Succubus enters frame right walking left; ... @Succubus settles screen-left"
ENDS_ON = re.compile(r"\b(?:ends?\s+(?:up\s+)?(?:on|at)|settl(?:e|es|ed|ing)|(?:comes?|came)\s+to\s+(?:a\s+)?(?:stop|rest))\b", re.I)
# a clause with no name that only says where to stop still belongs to whoever just walked in
# D-744 (her scene 2, 11/12: "slow, smooth orbital movement around her" and Hachu stayed RIGHT against the photo where she is
# LEFT): a camera that orbits / turns around the set changes the side everybody is on screen, as a cut does. The ambiguous verbs
# ("rotates her wrist", "circles the table") count only with a camera word in the same sentence.
CAMERA_TURN = re.compile(r"\borbit\w*|\b(?:arc(?:s|ed|ing)?|rotat(?:e|es|ed|ing|ion)|circl(?:e|es|ed|ing)|revolv(?:e|es|ed|ing)|"
                         r"swing(?:s|ing)?\s+around|swung\s+around|mov(?:e|es|ed|ing)\s+(?:around\s+)?behind)\b", re.I)
CAMERA_WORD = re.compile(r"\b(?:camera|lens|pov|viewpoint|point of view|perspective|telecamera|inquadratura|mdp|"
                         r"macchina da presa|cinepresa|ripresa)\b", re.I)
REQUEST_TURN = re.compile(r"\borbit\w*|\b(?:ruot\w*|rotaz\w*|gir\w*\s+(?:\w+\s+){0,3}?(?:intorno|attorno)|360)\b", re.I)


def camera_turns(text, wide=False):
    """D-744: the sentence moves the camera around the set (wide: the REQUEST asked for it, any camera move counts)."""
    m = CAMERA_TURN.search(text or "")
    if m and (m.group().lower().startswith("orbit") or CAMERA_WORD.search(text)):
        return True
    return wide and bool(m or _CAMERA_MOVE_RX.search(text or "")) and bool(CAMERA_WORD.search(text or ""))


# D-747: "ends centered" = no side; "center-right" is a side and "the center of the table" a place of the room
ENDS_CENTERED = re.compile(r"\b(?:end(?:s|ed|ing)?|settl(?:e|es|ed|ing)|(?:comes?|came)\s+to\s+(?:a\s+)?(?:stop|rest))\b[^,;.]*?"
                           r"\bcent(?:er|re)(?:ed)?\b(?![\s-]+(?:left|right)\b)(?!\s+of\s+(?:the\s+)?(?!frame|screen|shot|image|picture)\w)", re.I)
# her scene 2, 13/12 ("<Subject 1> watches him without moving, ..., her body still and upright at the right edge of frame"): the
# frame's side of a nameless stretch opened by her pronoun is still hers; "a lamp at the right edge of frame" is the lamp's
FRAME_SIDE = re.compile(r"\b(?:left|right)\s+(?:(?:side|edge)\s+)?of\s+(?:the\s+)?(?:frame|screen|shot|image|picture)\b"
                        r"|\b(?:frame|screen)[\s-](?:left|right)\b", re.I)
HER_OPEN = re.compile(r"(?:she|he|they|her|his|their)\b", re.I)
THING_OPEN = re.compile(r"(?:a|an|the)\b", re.I)
STILL_HER = re.compile(r"(?:then\s+)?(?:(?:she|he|they)\s+)?(?:ends?|ending|stops?|stopping|stands?|standing|stays?|settles?|"
                       r"remains?|finish(?:es)?)\b", re.I)


_DIRECTIONAL_ACTION = re.compile(
    r"\b(?:look(?:s|ed|ing)?|glanc(?:e|es|ed|ing)|gaz(?:e|es|ed|ing)|peer(?:s|ed|ing)?|"
    r"point(?:s|ed|ing)?|exit(?:s|ed|ing)?|leav(?:e|es|ing)|left\s+(?:the\s+)?(?:frame|screen|shot)|(?:head|gaze|eyes?)\s+snaps?|"
    r"facing)"
    r"(?:\s+(?:the|through|toward|towards|to|at|off|out|of|screen|frame|shot))*\s*$", re.I)
# her scene 1, 13/12 ("ends at left of frame facing right toward @huudis" -> huudis was nailed LEFT): the one she turns to is
# not the one who stands there
FACED = re.compile(r"\b(?:(?:towards?|facing|(?:look(?:s|ed|ing)?|gaz(?:e|es|ed|ing)|glanc(?:e|es|ed|ing))\s+at)\s+)+"
                   r"(?:<Subject \d+>|@?[A-Za-z_][\w-]*)", re.I)
FINAL_FRAMING = re.compile(r"\bfinal\s+(?:camera\s+)?framing\s*:", re.I)


def stage_sides(text, people, tags=None):
    """`stage:` lines (or any text) -> {person lower: "left" / "right"}: a clause naming ONE person (@Name, Name, or a <Subject N>
    of `tags`) and ONE side. A clause with two people ("to the left of @Anna") says nothing. The side she enters from is not
    hers; a nameless "and ends on the left" is the last one named; a line that says "ends on", or comes after the camera turned
    around the set, beats an earlier side. D-747: the clause where the camera turns around the set drops every side said
    before it (measured from the old angle), and a person who ends centered has no side. The one a clause faces / walks toward
    is not its owner, and the `Final camera framing` beats what came before it."""
    out, turned, final = {}, False, False
    for piece in re.split(r"[;.\n]", re.sub(r"<d>.*?</d>", " ", str(text or ""), flags=re.S)):
        turns = camera_turns(piece)
        turned = turned or turns
        final = final or bool(FINAL_FRAMING.search(piece))
        last, owner, hers, ends = None, None, False, bool(ENDS_ON.search(piece)) or turned or final
        for cl in CLAUSE.split(WALKS_IN.sub(" ", ENTERS_BY.sub(" ", piece))):
            spin = CAMERA_TURN.search(cl) if turns else None
            if spin:
                out.clear()
            own = FACED.sub(" ", cl)
            if not re.sub(r"\bthen\b", " ", own).strip(" \t:"):
                continue                # "walks left" taken out: still the one who walked in
            who = {k.lower() for k in people if re.search(r"(?<![\w<])@?" + re.escape(k) + r"(?!\w)", own, re.I)}
            who |= {str(tags[t]).lower() for t in re.findall(r"<Subject (\d+)>", own) if (tags or {}).get(t)}
            hers = not who and (bool(HER_OPEN.match(cl.strip())) or hers and not THING_OPEN.match(cl.strip()))
            if not who and last and STILL_HER.match(cl.strip()):
                who = {last}
            elif hers and owner and FRAME_SIDE.search(cl):
                who = {owner}
            sides = {(m.group(1) or m.group(2) or m.group(3)).lower() for m in SIDE.finditer(cl)
                     if not _DIRECTIONAL_ACTION.search(cl[:m.start()]) and (not spin or m.start() >= spin.start())}
            if len(who) == 1 and not sides and ENDS_CENTERED.search(cl):
                out.pop(next(iter(who)), None)
            if len(who) == 1 and len(sides) == 1:
                if ends:
                    out[next(iter(who))] = next(iter(sides))
                else:
                    out.setdefault(next(iter(who)), next(iter(sides)))
            last = next(iter(who)) if len(who) == 1 else None
            owner = last if who else owner
    return out


def stage_fact(n_before, stage, people, active_people=None):
    """The brief's line on a joined scene: where scene n-1 left each person ('' when its stage says no side)."""
    target = active_people if active_people is not None else people
    sides = stage_sides(stage, target)
    if not sides:
        return ""
    names = {k.lower(): k for k in target}
    where = ", ".join(f"@{names.get(k, k)} on the {v}" for k, v in sides.items())
    return (f"STAGE AT THE END OF SCENE {n_before} (a FACT: the carried frames show it): {where}. Keep each person on that "
            "side; never write anybody on the other side unless the REQUEST moves them or the camera orbits / rotates around them (a camera that turns around the "
            "set changes the side each person is on screen from that moment on).")


_STAGE_FRAMING_RX = re.compile(
    r"\b(?:final\s+(?:camera\s+)?framing"
    r"|(?:medium[\s-]wide|wide[\s-]shot|medium[\s-]shot|medium\s+two[\s-]shot|two[\s-]shot|"
    r"(?:extreme|tight|medium)?\s*close[\s-]up|tight\s+close|full[\s-]body(?:\s+(?:shot|framing))?|"
    r"long\s+shot|wide\s+framing|close\s+framing))\b",
    re.I,
)

_CAMERA_MOVE_RX = re.compile(r"\b(?:rotates|rotating|orbits|orbiting|pans|panning|arcs|arcing|pivots|pivoting|swings|swinging|"
                             r"tilts|tilting|tracks|tracking|cranes|craning)\b", re.I)


def _stage_end_framing(stage):
    """Extract the previous scene's final camera framing clause from `stage:`, or '' if none or camera moves after it."""
    if not stage:
        return ""
    sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", str(stage).strip()) if x.strip()]
    picked = [s for s in sents if _STAGE_FRAMING_RX.search(s)]
    if not picked:
        return ""
    raw = picked[-1]
    scales = [m for m in _STAGE_FRAMING_RX.finditer(raw) if not m.group(0).lower().startswith("final")]
    if scales and _CAMERA_MOVE_RX.search(raw[scales[-1].end():]):
        return ""                       # her scene 8: "... to a medium two-shot; camera then rotates right": the end scale is unknown
    to = list(re.finditer(r"\b(?:to|into)\s+", raw))
    if len(scales) > 1 and to and scales[-1].start() >= to[-1].end():
        raw = re.split(r"[;,]", raw[to[-1].end():])[0]      # her scene 7: "begins tight on ... close-up, zoom-out ... to a medium two-shot"
    return raw.rstrip(" .;,")


def stage_scale(stage):
    """Final shot scale ('close-up'/'medium'/'wide') from `stage:`, ignoring the 'face' fallback; None if unknown."""
    raw = _stage_end_framing(stage)
    if not raw:
        return None
    for name, rx in SIZES:
        if rx.search(raw):
            return name
    return None


def framing_fact(n_before, stage, absent_names=()):
    """Carry the previous scene's final camera shot scale from its `stage:` field into the next joined scene,
    filtering any clause mentioning cast-OFF characters."""
    raw = _stage_end_framing(stage)
    if not raw:
        return ""
    if absent_names:
        absent_rx = proto._names_rx(absent_names)
        if absent_rx and absent_rx.search(raw):
            parts = [cl.strip() for cl in re.split(r"[,;]+", raw) if cl.strip() and not absent_rx.search(cl)]
            raw = ", ".join(parts).strip()
    raw = raw.rstrip(" .;,")
    if not raw or not _STAGE_FRAMING_RX.search(raw):
        return ""
    return (f"CAMERA FRAMING AT THE END OF SCENE {n_before} (a FACT: the carried frames show it): {raw}. "
            "Start [Shot 1] from this exact shot scale without cutting; use an explicit smooth zoom or camera move "
            "if the REQUEST changes scale, and never contradict your own camera move.")


def fix_stage(b, got):
    """D-598: on a joined scene, a sentence that puts a person on the other side than the scene before left them -> taken out
    (yellow note); when it carries a spoken line, a red note (the writer is asked again: a line is never cut). -> (got, notes)"""
    before = b.get("prev_stage") or {}
    if not before or not got:
        return got, []
    tags, sexes = _subject_people(b, got), subject_sexes(got, b)
    people = list(b.get("people") or [])
    # D-744: the carried frames decide only until a cut or a camera turning around the set; a REQUEST that asks for the turn
    # lets any camera move be it
    req = b.get("request") or ""
    # D-747: stage_sides drops the sides said before a turn; the guard judges only the text before one, so the REQUEST's sides
    # before its own turn are the ones it moves
    cut = next((p.start() + CAMERA_TURN.search(p.group()).start() for p in re.finditer(r"[^;.\n]+", req)
                if camera_turns(p.group())), len(req))
    req_sides = stage_sides(req[:cut], people)
    turn = REQUEST_TURN.search(req)
    asked = bool(turn and (turn.group().lower().startswith("orbit") or CAMERA_WORD.search(req))) or camera_turns(req)
    out, gone, red = dict(got), [], []
    for f in ("detailed_description", "integrated_multimodal_description"):
        txt = out.get(f)
        if not isinstance(txt, str) or not txt:
            continue
        sents = re.split(r"(?<=[.!?\u2026])(\s+)", txt)
        free = False
        for j in range(0, len(sents), 2):
            free = free or bool(re.search(r"\[Shot\s+(?:[2-9]|\d{2,})\]", sents[j], re.I)) or camera_turns(sents[j], wide=asked)
            if free:
                break
            here = stage_sides(sents[j], people, tags)
            wrong = [k for k, v in here.items() if before.get(k) and before[k] != v and req_sides.get(k) != v]
            if not wrong:
                continue
            what = f"@{wrong[0]} on the {here[wrong[0]]} (scene before: {before[wrong[0]]})"
            if "<d>" in sents[j]:
                red.append(what)
                continue
            # Never wipe [Shot 1] or the sole remaining sentence of the description
            other_nonempty = any(sents[k].strip() for k in range(0, len(sents), 2) if k != j)
            if re.match(r"^\s*\[Shot\s+1\]", sents[j], re.I) or not other_nonempty:
                gone.append((what, False))
                continue
            # her scene 2, 13/12 ("<Subject 1> stands still on the right, ... Her expression remains composed. She blinks": the
            # first sentence out, "Her / She" fell to the man of the paragraph before): the next sentence of the same paragraph
            # opening on her pronoun gets her tag; a pronoun nobody can tell is hers asks the writer again
            nxt = sents[j + 2] if j + 2 < len(sents) and "\n" not in sents[j + 1] else ""
            opener = re.match(r"(She|He|Her|His)\b", nxt)
            if opener:
                said = set(re.findall(r"<Subject (\d+)>", sents[j]))
                own = [n for n in said if sexes.get(n) == ("f" if opener.group(1) in ("She", "Her") else "m")]
                if len(own) > 1 or any(not sexes.get(n) for n in said):
                    red.append(what)
                    continue
                if own:
                    sents[j + 2] = f"<Subject {own[0]}>" + ("'s" if opener.group(1) in ("Her", "His") else "") + nxt[opener.end():]
            gone.append((what, True))
            sents[j] = ""
            if j + 1 < len(sents):
                sents[j + 1] = ""
        out[f] = re.sub(r"[ \t]{2,}", " ", "".join(sents)).strip()
    notes = []
    if gone:
        what, removed = gone[0]
        msg = (f"L30 fixed: a sentence moved {what}: taken out, the carried frames decide." if removed
               else f"L30: a sentence moved {what} (kept because it opens the shot; keep carried positions unless moved).")
        notes.append(note("L30", "warn", msg))
    if red:
        notes.append(note("L30", "block", f"Keep the places of the scene before: {red[0]}. Write each person on the side the "
                                          "scene before left them."))
    return out, notes


# her scene 10, 09/12: @Succubus left by the left edge in scene 8, the brief said "re-enter from left", the writer wrote
# "<Subject 1> enters from the right edge of frame". Only an entrance with its edge: never "her right knee", "walks right",
# "from the right side of the bed".
ENTERS = re.compile(r"\b(?:(?:re-?)?enter(?:s|ed|ing)?(?:\s+(?:back\s+)?(?:into\s+)?(?:the\s+)?(?:frame|shot|scene|view))?"
                    r"|(?:(?:walk|step|stride|run|rush|dash|slip|crawl|stagger|stumble|hurr(?:y|ie))\w*|(?:come|comes|came|coming))"
                    r"\s+(?:back\s+)?(?:in|into\s+(?:the\s+)?(?:frame|shot|view)))"
                    r"\s+(?:\w+ly\s+)?(?:back\s+)?"
                    r"(?:from\s+(?:the\s+)?(?:frame[\s-]+|screen[\s-]+|far\s+)?(left|right)\b"
                    r"(?!(?:[\s-]+(?:hand[\s-]+)?(?:edge|side))?\s+of\s+(?!(?:the\s+)?(?:frame|screen|shot|image)\b))"
                    r"(?=[\s-]+(?:hand[\s-]+)?(?:edge|side)\b|\s+of\b|\s*(?:[,;:.!?)\n]|$)|\s+(?:and|but|while|as|then|to|toward|towards|"
                    r"into|onto|at|with|in|on|across|behind|past|beside|near|carrying|holding)\b)"
                    r"|through\s+(?:the\s+)?(left|right)[\s-]+(?:edge|side)\b"
                    r"|(?:at\s+(?:the\s+)?)?(?:frame|screen)[\s-]+(left|right)\b(?!\s+of\b))", re.I)


def reentry_notes(b, got, stage):
    """Succy Protocol: a person who left by a side edge earlier in the sequence comes back in by that edge (`b["reenter"]`,
    the REQUEST already let off). Read on the first entrance of that person in [Shot 1] (else in `stage:`), in a clause that
    names only them with nothing but adverbs or a posture before the verb ("when he enters", "a stranger who enters" are not
    hers); anything less sure says nothing."""
    want = b.get("reenter") or {}
    if not want:
        return []
    tags = _subject_people(b, got)
    names = {str(p).lower(): str(p) for p in b.get("people") or []}
    who_rx = re.compile(r"<Subject (\d+)>|(?<![\w<])@?(" + "|".join(re.escape(n) for n in names.values()) + r")(?!\w)", re.I)
    texts = [got.get(f) for f in ("detailed_description", "integrated_multimodal_description")] + [stage]
    first = {}
    for txt in texts:
        if not isinstance(txt, str) or not txt or not names:
            continue
        txt = re.split(r"\[Shot\s+(?!1\])\d+\]", DLG.sub(" ", txt), flags=re.I)[0]     # after a cut the screen direction is new
        for m in ENTERS.finditer(txt):
            head = CLAUSE.split(txt[:m.start()])[-1]
            found = list(who_rx.finditer(head))
            who = {str(tags.get(x.group(1)) or "?" if x.group(1) else x.group(2)).lower() for x in found}   # "?": a tag nobody owns
            if found and re.search(r"\b(?:he|she|they|it|him|her|his|its|their|a|an|the|who|that|which|where|when|whom|whose)\b|'s\b",
                                   head[found[-1].end():], re.I):
                continue
            if len(who) == 1 and "?" not in who:
                first.setdefault(next(iter(who)), (m.group(1) or m.group(2) or m.group(3)).lower())
        if all(k in first for k in want):
            break
    return [note("L38", "block", f"@{names.get(k, k)} left the frame through the {side} edge earlier in this sequence: "
                                 f"write their entrance from the {side} edge, not from the other side.")
            for k, side in want.items() if first.get(k) == {"left": "right", "right": "left"}[side]]


def answer_of(profile, s, b, ans, prev, *, protocol=False):
    """One answer of the writer -> (final text, notes, dropped voices): every repair, then the checks. The same road for a
    fresh answer and for one replayed from the cache (D-502)."""
    if b.get("still"):
        import director_image
        return director_image.answer(profile, s, b, ans)
    extra = ["stage", "presence", "hold"] if protocol else ["stage", "presence"]
    got, order, align = parse(ans, list(b["fmt"]["fields"]) + extra)
    stage = got.pop("stage", "")                 # D-505: the writer's picture of the set, never to H3
    if protocol:
        got.pop("hold", None)
    order = [f for f in order if f not in ("stage", "presence", "hold")]
    for field in ("detailed_description", "integrated_multimodal_description"):
        if field in got:
            got[field] = re.sub(r"<(/?)d\s+>", r"<\1d>", got[field], flags=re.I)
    got, strays = stray_tags(b, got)
    got, worn = kept_cloths(b, got)
    got = unread_sounds(b, got)
    got, bare_named = bare_cast(b, got)
    got, quoted = quoted_lines(b, got)
    quoted = strays + worn + bare_named + quoted
    got, named_notes, named = compile_names(b, got)
    if named is None:
        clean = file_tags(b, shot_one_time(b, got))
        return final(profile, s, clean, b["fmt"]["fields"]), named_notes, [], stage, None
    named_text = "\n\n".join(f"{f}:\n{named[f]}" if "\n" in named.get(f, "") else f"{f}: {named.get(f, '')}"
                              for f in b["fmt"]["fields"] if named.get(f))
    got = file_tags(b, shot_one_time(b, got))   # D-467: no @tag to H3; a time on the opening of [Shot 1] = the start
    got, fake = fake_tags(b, got)               # D-508: "<Succubus>" = <Subject 1>; a marker line out of subject_definitions
    got, renum = audio_map(b, got)              # D-515: the writer's own audio numbering (a silent voice skipped) = ours
    fake = renum + fake
    got = speaker_ids(b, got)                   # D-467: a line without its (Sx) gets the speaker of its subject
    # D-490 first: bare_pictures drops a missing <Picture N> from a place's line, the evidence over_pictures reads
    got, fixed = over_pictures(b, got)          # D-490: a person given more pictures than she sends, the rest slid by one
    fixed = quoted + fake + fixed
    got, more = bare_pictures(b, got)           # D-488: no <Picture N> on the line of someone with no picture here
    fixed += more
    got, more = invented_voices(b, got)         # D-509: "<Audio 4>: Monstah's voice" when his voice is <Audio 2>
    fixed += more
    got, more = voice_owners(b, got)            # D-491: "<Audio 2> is Gibson's voice" when <Audio 2> is Monstah's
    fixed += more
    got, more = fix_line_owners(b, got)         # D-502: her quoted lines in the mouth the REQUEST says (before silent_voices)
    fixed += more
    got, more = pair_owners(b, got)             # D-514: "<Subject 2> (S3)" with two different people = one person
    fixed += more
    got, more = voice_defs(b, got)              # D-514: "<Audio N> is the voice-timbre reference for <Subject M> (Sx)."
    fixed += more
    got, more = track_marker(b, got)            # D-507: fully_copy under spoken lines = partially_copy (before check / L16)
    fixed += more
    got, more = dialogue_text(b, got)           # D-518: every <d> = [Language] + her exact words
    fixed += more
    got, more = fix_stage(b, got)               # D-598: a joined scene keeps the places of the scene before
    fixed += more
    if protocol:
        fixed += reentry_notes(b, got, stage)   # L38: back in by the edge they left through
    # D-518: L5 reads the text AFTER the owners' repairs ("She says" after a new paragraph gets her line's owner first)
    speaker_notes = []
    unnamed_song = (b.get("track") or {}).get("sing") and not b["speakers"]     # 🎤 no Character: no speaker id exists
    for field in () if unnamed_song else ("detailed_description", "integrated_multimodal_description"):
        description = got.get(field, "")
        for dialogue in DLG.finditer(description):
            start = _sentence_start(description, dialogue.start())
            if not SPEAKER.search(description[start:dialogue.start()]):
                speaker_notes.append(note("L5", "block", "Every line of dialogue must name its scene speaker in the same sentence: "
                                                              "every line: @Name says <d>... ."))
    current_lines = [(x["text"], x["speaker"]) for x in quote_inventory(b)]
    dialogue_notes, seen_dialogue_notes = [], set()
    voiced_speakers = {str(v.get("sx") or "") for v in b.get("voices") or []} | {(b.get("outside") or {}).get("sx")}
    for field in ("detailed_description", "integrated_multimodal_description"):
        description = got.get(field, "")
        for dialogue in DLG.finditer(description):
            start = _sentence_start(description, dialogue.start())
            before = description[start:dialogue.start()]
            spoken = _words(dialogue.group(1))
            if current_lines and not any(same_line(spoken, _words(quote)) for quote, _who in current_lines):
                line = re.sub(r"^\s*\[[^\]]*\]\s*", "", dialogue.group(1)).strip()
                message = f"line not in this scene's request: {line}"
                if message not in seen_dialogue_notes:
                    dialogue_notes.append(note("L19", "block", message))
                    seen_dialogue_notes.add(message)
            for number in sorted(set(SPEAKER.findall(before))):
                sx = f"S{number}"
                if sx not in voiced_speakers and not (b.get("track") or {}).get("sing"):      # 🎤: the voice is the song's
                    message = f"{sx} has no voice reference in this scene: H3 must synthesize a voice; it cannot preserve an excluded sample."
                    if message not in seen_dialogue_notes:
                        dialogue_notes.append(note("voice-reference", "warn", message))
                        seen_dialogue_notes.add(message)
    notes = named_notes + speaker_notes + fixed + dialogue_notes + check(b, got, order, align, prev)
    if any(hard(x) for x in notes):
        # A rejected answer is diagnostic only. Never remove files using an invalid dialogue plan.
        return final(profile, s, got, b["fmt"]["fields"]), notes, [], stage, named_text
    got = voice_lines(profile, b, got)
    got = pronouns_follow_definition(got, b)    # D-577: huudis "he" in his line = "he" in the shots, never "she"
    notes += they_notes(got, b)                 # D-578: "their" on one person with M / F = yellow, not swapped
    notes += pronoun_notes(got, b)              # L35: after the corrector, only what it could not swap
    got = audio_lines(b, got)                   # D-467: before silent_voices, which renumbers the <Audio k> after a voice
    # The Scene's selection is authoritative. A missing <d> does not mean a silent voice (screams, laughter, singing).
    dropped = []
    got = music_lines(b, got, profile)
    got = audio_tasks(summary_task(got, b))
    got = vocal_ids(got, b.get("voices"))
    acts = {w.lower() for w in b.get("vocal_acts") or {}}
    got = speaker_order(got, b.get("voices"), {v["sx"] for v in b.get("voices") or [] if v.get("sx") and str(v.get("who") or "").lower() in acts})
    got = voice_at_line(got, b)                 # D-731: every line says its owner's voice, as in the guide's example
    track_tag = (b.get("track") or {}).get("tag")
    if track_tag and not b["track"].get("guide") and audio_marker(got, track_tag) in ("reference", "weak_reference"):
        notes.append(note("audio", "warn", "The scene audio is used as a reference for new sound, not a copy of the supplied "
                          "track. Check that this matches the REQUEST."))
    validate_final = getattr(profile, "final_errors", None)
    if validate_final:
        notes += [note("L24", "block", message) for message in validate_final(b, got)]
    notes += _copy_once(b, got)
    text =final(profile, s, got, b["fmt"]["fields"]) if got else (ans or "").strip()
    return text, notes, dropped, stage, named_final(b, got, dropped)


def _copy_once(b, got):
    """L32: H3 plays a copied effect AND makes one more sound for each other place the timeline names it. Read on the final
    fields: the code writes audio tags too. Effects only: music may be named in several shots."""
    track = b.get("track") or {}
    effects = {x["tag"] for x in b.get("fx_more") or []} | ({track["tag"]} if track.get("fx") else set())
    text = DLG.sub("", got.get("detailed_description") or got.get("integrated_multimodal_description") or "")
    names = {tag: alias for alias, tag in (b.get("at_tags") or {}).items()}
    return [note("L32", "block", f"{names.get(tag, tag)} is a copied sound effect named {text.count(tag)} times in the timeline: name "
                                 "it once, in the sentence of the action at its time, and do not describe its sound in words.")
            for tag in sorted(effects)
            if text.count(tag) > 1 and audio_marker(got, tag) in ("fully_copy", "partially_copy")]


_VOCAL_EVENT = r"(?:softly |quietly |loudly )?" + VOCAL_ACT


SILENT_SIGH = re.compile(r"(<d>.*?</d>)|,?\s*\bsilent(?:ly)?(?=\s+(?:sigh|exhal))", re.I | re.S)  # a sigh is heard: "silent" mutes it; <d> = her words, kept


def vocal_ids(got, voices):
    """H3 numbers speakers in the order of vocal events: a sigh or laugh of a person with a voice sample carries her (Sx) like a line,
    or H3 gives it to whoever speaks (her sigh came out of the man who spoke 0.2 s later)."""
    got = {k: SILENT_SIGH.sub(lambda m: m.group(1) or "", v) if k != "subject_definitions" and isinstance(v, str) else v for k, v in got.items()}
    text = got.get("detailed_description")
    if not isinstance(text, str) or not voices:
        return got
    ids = {m.group(1): v["sx"] for m in re.finditer(r"(<Subject \d+>) is (?:@)?([^,.\n]+?)[,.]", got.get("subject_definitions", ""))
           for v in voices if v.get("sx") and str(v.get("who") or "").lower() == m.group(2).strip().lower()}
    given = set()

    def one(m):
        given.add(m.group(1))
        return f"{m.group(1)} ({ids[m.group(1)]})"
    text = re.sub(r"(?si:<d>.*?</d>)|(<Subject \d+>)(?! \(S\d+\))(?=,? " + _VOCAL_EVENT + ")",lambda m: one(m) if m.group(1) in ids else m.group(0), text)
    rows = re.sub(r"(voice-timbre reference for (<Subject \d+>))(?! \(S\d+\))", lambda m: f"{m.group(1)} ({ids[m.group(2)]})" if m.group(2) in given else m.group(1), got.get("subject_definitions", ""))
    return {**got, "detailed_description": text, **({"subject_definitions": rows} if "subject_definitions" in got else {})}


def speaker_order(got, voices=None, vocal_sx=()):
    """Number actual target-video vocal events, including named nonverbal sounds, in first-event order.

    Keep reference files in their original slots. Only target-video events establish speaker IDs.
    vocal_sx = the (Sx) of people a `#Name [vocal sound]` makes heard (D-742): their mark is a vocal event whatever its verb (D-746).
    """
    order = []
    for f in ("detailed_description", "integrated_multimodal_description"):
        txt = got.get(f)
        if not isinstance(txt, str):
            continue
        txt = DLG.sub("<d></d>", txt)
        for match in SPEAKER.finditer(txt):
            # IDs attached to nonverbal vocal events count too. Mere visual appearances do not.
            tail = txt[match.end():]
            event = re.match(r"\s*(?:[,;:]\s*)?(?:(?:then|suddenly|softly|loudly)\s+)?(?:(?:says?|speaks?|sings?|whispers?)\b|" + VOCAL_ACT + r")", tail, re.I)
            next_dialogue = DLG.search(tail)
            in_sentence = next_dialogue is not None and _sentence_start(txt, match.end() + next_dialogue.start()) <= match.start()
            if (event or in_sentence or f"S{match.group(1)}" in vocal_sx) and match.group(1) not in order:
                order.append(match.group(1))
    new = {old: str(i) for i, old in enumerate(order, 1)}
    if not SPEAKER.search(got.get("retention_analysis", "")) and all(k == v for k, v in new.items()) and not any(
            x not in new for v in got.values() if isinstance(v, str) for x in SPEAKER.findall(v)):
        return got

    def one(m):
        return f"(S{new[m.group(1)]})" if m.group(1) in new else ""
    out = {}
    for k, v in got.items():
        if isinstance(v, str):
            def renumber(v):
                v = SPEAKER.sub("", v) if k == "retention_analysis" else SPEAKER.sub(one, v)
                v = re.sub(r"[ \t]+([,.;:])", r"\1", re.sub(r"(<Subject \d+>) {2,}", r"\1 ", v))
                v = re.sub(r"(<Subject \d+>)\s+\.", r"\1.", v)
                return v
            parts = re.split(r"(?is)(<d>.*?</d>)", v)
            v = "".join(part if i % 2 else renumber(part) for i, part in enumerate(parts))
        out[k] = v
    return out


def music_lines(b, got, profile=None):
    """Let the selected model profile serialize its audio policy without inventing one for other profiles."""
    render = getattr(profile, "audio_prompt", None)
    return render(b, got) if render else got


def named_final(b, got, dropped):
    """Continuity reflects the accepted final action/music, after repairs and compacted audio slots."""
    aliases = {f"<Subject {s['n']}>": s["at"] for s in b.get("slots") or []}
    removed = sorted(int(TAG.match(v["tag"]).group(2)) for v in dropped)
    for alias, tag in (b.get("at_tags") or {}).items():
        match = TAG.fullmatch(tag)
        if match and match.group(1) == "Audio":
            n = int(match.group(2))
            if n in removed:
                continue
            tag = f"<Audio {n - sum(x < n for x in removed)}>"
        aliases.setdefault(tag, alias)
    for s in b.get("slots") or []:
        for pic in s["pics"]:
            aliases.setdefault(pic["tag"], s["at"])
    def named(txt):
        txt = re.sub(r"<Subject \d+>|<(?:Picture|Audio|Video) \d+>", lambda m: aliases.get(m.group(), "the reference"), txt)
        return SPEAKER.sub("", txt)
    fields = [f for f in ("detailed_description", "integrated_multimodal_description", "non_diegetic_music") if f in got]
    return "\n\n".join(f + ": " + named(got[f]) for f in fields)


def replay(profile, s, b, hit, prev, *, protocol=False):
    """D-502: an answer from the cache passes today's repairs and checks again. -> {text, notes, dropped} or {ask: [errors]}
    (a block the kept answer did not already have = written again, once; the same red as before stays: D-436, her seed).
    New entries keep the writer's answer (`ans`): the same road as a fresh one. Old ones (text only, already repaired: not
    safe to repair twice) get the line owners again + check() when no voice was taken out (with one taken out the <Audio k>
    after it were renumbered: no check); one that now needs a voice it lost = written again."""
    if hit.get("dropped"):
        return {"ask": ["This cached prompt removed selected voice references. Rebuild it with all currently selected files."]}
    old = hit.get("notes") or []
    if hit.get("ans"):
        text, notes, dropped, _stage, named = answer_of(profile, s, b, hit["ans"], prev, protocol=protocol)
        seen = {x["text"].removesuffix(ASKED) for x in old}
        new = [x["text"] for x in notes if x["level"] == "block" and x["text"] not in seen]
        if new:
            return {"ask": new}
        return {"text": text, "named": named, "notes": soft_to_warn(notes) + dropped_notes(dropped), "dropped": dropped}
    fields = b["fmt"]["fields"]
    got, order, align = parse(hit["text"], fields)
    fixed_got, fixed = fix_line_owners(b, got) if got and not b.get("still") else (got, [])
    dropped = hit.get("dropped") or []
    if got and not dropped:                             # no voice taken out = its tags are the brief's: check() reads it right
        seen = {x["text"].removesuffix(ASKED) for x in old}
        notes = check(b, fixed_got, order, align, prev)
        new = [x["text"] for x in notes if x["level"] == "block" and x["text"] not in seen]
        if new:
            return {"ask": new}
        text = final(profile, s, fixed_got, fields) if fixed else hit["text"]
        return {"text": text, "named": hit.get("named") or text, "notes": fixed + soft_to_warn(notes), "dropped": dropped}
    if not fixed:
        return {"text": hit["text"], "named": hit.get("named") or hit["text"], "notes": old, "dropped": dropped}
    said = {sx for _t, sx in _dlg_speakers(fixed_got, b) if sx}
    lost = [d for d in dropped if any(v.get("tag") == d.get("tag") and v.get("sx") in said for v in b.get("voices") or [])]
    if lost:
        return {"ask": [f"{d['who']} speaks in this scene: her voice ({d['tag']}) is needed." for d in lost]}
    keep = [x for x in old if x.get("rule") != "L19"]
    return {"text": final(profile, s, fixed_got, fields), "named": hit.get("named") or hit["text"],
            "notes": fixed + keep, "dropped": dropped}


def apply_reference_contract(profile, project, seg, scene, b, text, notes, dropped, ctx):
    """Commit reference removals only if final prompt and actual sampler manifest agree."""
    if any(n.get("level") == "block" for n in notes):
        return notes
    import copy
    original = copy.deepcopy(seg["fields"])
    expected, n = [], 0
    gone = {v["tag"] for v in dropped}
    for ref in b["manifest"]:
        if ref["tag"] in gone:
            continue
        ref = dict(ref)
        if ref["kind"] == "audio":
            n += 1
            ref["tag"] = f"<Audio {n}>"
        expected.append(ref)
    drop_refs(seg, project, dropped)
    try:
        actual_scene = next(s for s in profile.scenes(project, ctx) if s["uid"] == scene["uid"])
        actual = profile.refs(actual_scene)
        if canonical(actual) != canonical(expected):
            raise ValueError("Final reference files differ from the compiled manifest; no reference removals were applied.")
        tags = {r["tag"] for r in actual}
        outside = re.sub(r'(?is)<d>.*?</d>|"[^"]*"', "", text)
        used = {m.group() for m in TAG.finditer(outside)}
        if used - tags:
            raise ValueError("Final prompt names missing reference slots: " + ", ".join(sorted(used - tags)))
    except (ValueError, KeyError, StopIteration) as err:
        seg["fields"] = original
        return notes + [note("L25", "block", str(err))]
    return notes


def write(profile, project, server, model, *, system=SYSTEM_AUTO, system_text="", calls=CALLS[0], write_mode=WRITE[0],
          scene_n=0, hears=False, retries=1, read=None, cache=None, max_images=12, unload=UNLOAD[0], ctx=None, log=None,
          send_files=True, succy_protocol=None):
    """Write the prompts. -> {project (a copy, prompts inside), rows [{n, status, notes, text, cached}], lines, calls, unloaded}.
    status: cached · written · red · skipped. Nothing raises for one bad scene: it stays red (the Run stops there, R19)."""
    import copy
    log = log or (lambda *_: None)
    timed = getattr(profile, "CAPS", {}).get("time", True)
    if not timed:
        hears = succy_protocol = False
        system, system_text = SYSTEM_EXPLAINED, ""
    if timed and calls == CALLS[1]:
        log("whole film: using sequential scene calls so each scene sees only the previous accepted final prompt")
    cache = cache or Cache(None)
    import director_project as DP                       # audit A12: the Track's waveform is shared, not copied
    p = DP.copy_project(project)
    segs = {s["uid"]: s for s in p["segments"]}
    scenes = profile.scenes(p, ctx)
    todo = targets(scenes, write_mode, scene_n)
    rows, done, done_named, n_calls = [], {}, {}, 0
    done_worn = {}                                       # audit 11: each scene's worn Cloths (worn_in)
    done_stage = {}                                      # D-598: each scene's `stage:` (by @Name), for the scene joined after it
    done_hold = {}
    done_presence = {}
    raw_proto = bool(p.get("succy_protocol")) if succy_protocol is None else bool(succy_protocol)
    if raw_proto and system == structured.SYSTEM:
        proto_on = False
        log("Succy Protocol is inactive in H3 structured mode (v1): running standard structured writer.")
    else:
        proto_on = raw_proto
    diary = proto.SequenceDiary() if proto_on else None
    pname = f"{getattr(profile, 'NAME', 'profile')} v{getattr(profile, 'VERSION', 0)}"
    if system in SYSTEM_RETIRED:
        log(f"system \"{system}\" is retired (D-518): written with \"{SYSTEM_EXPLAINED}\"")
        system = SYSTEM_EXPLAINED

    def prev_text(s):
        if not timed:
            return ""
        i = s["n"] - 2
        if i < 0:
            return ""
        before = scenes[i]
        old = segs[before["uid"]].get("llm") or {}
        if any(r["n"] == before["n"] and r["status"] == "red" for r in rows) or old.get("red"):
            return ""
        return (done_named.get(before["uid"]) or old.get("named") or done.get(before["uid"]) or old.get("text")
                or (before.get("prompt") if ((before.get("values") or {}).get("prompt_source") or "Text") == "Text" else "") or "")

    people = [c["name"] for c in p.get("cast") or [] if actor(c) and c.get("name")]
    by_id = {c["id"]: c for c in p.get("cast") or []}

    def active_of(s):
        return [by_id[pid]["name"] for pid in (segs[s["uid"]].get("who") or [])
                if actor(by_id.get(pid)) and by_id[pid].get("name")]

    def absent_of(s):
        act = {nm.lower() for nm in active_of(s)}
        return [nm for nm in people if nm.lower() not in act]

    def joined(s):
        return s.get("attach") in ATTACHED and s["n"] > 1

    def is_ping_pong(s):
        return bool(segs[s["uid"]].get("ping_pong"))

    def prev_was_ping_pong(s):
        return joined(s) and bool(segs[scenes[s["n"] - 2]["uid"]].get("ping_pong"))

    def visual_source(s):
        text = prev_text(s)
        if prev_was_ping_pong(s):
            style = proto.extract_style_preamble(text)
            return f"detailed_description: {style} [Shot 1]" if style else ""
        return text

    def visible_active_of(s):
        act = active_of(s)
        if not proto_on or not joined(s) or diary.prev_scene_n <= 0:
            return act
        return [nm for nm in act if nm.lower() in diary.prev_visible]

    def _proto_request(s):
        req = str(_request_of(s) or "")
        if CORRECTION_LAST in req:
            req = req.split(CORRECTION_LAST, 1)[0]
        if CORRECTION_HEAD in req:
            req = req.replace(CORRECTION_HEAD, "")
        return req.strip()

    def prev_stage(s):
        """D-598: the stage the scene before ended on (this Run's answer, else the one kept in its segment)."""
        if not joined(s) or prev_was_ping_pong(s) or not prev_text(s):
            return ""
        before = scenes[s["n"] - 2]
        return done_stage.get(before["uid"]) or (segs[before["uid"]].get("llm") or {}).get("stage") or ""

    def bg_photos(s):
        """D-744: the photos each Background lights in this scene -> ((bg id, (photo ids...)), ...)."""
        lit = {}
        for r in profile.refs(s):
            c = by_id.get(r.get("ref")) or {}
            if r["kind"] == "image" and r["role"] == "reference" and c.get("subject_type") == "Background":
                imgs, k = c.get("images") or [], int(r.get("k") or 1)
                lit.setdefault(c["id"], []).append(imgs[k - 1] if 0 < k <= len(imgs) else k)
        return tuple(sorted((bg, tuple(sorted(map(str, ph)))) for bg, ph in lit.items()))

    def bg_changed(s):
        if not joined(s):
            return False
        before, now = bg_photos(scenes[s["n"] - 2]), bg_photos(s)
        return bool(before) and bool(now) and before != now

    def continued_cloths(s):
        """D-746: the Cloths a joined scene goes on wearing: on in this scene and in the one before. Audit 11: only one the scene
        before really had on a person (worn_in) and with the same photos lit in both; else the writer decides."""
        if not joined(s):
            return ()
        before = scenes[s["n"] - 2]

        def cloths(x):
            lit = {}
            for r in profile.refs(x):
                c = by_id.get(r.get("ref")) or {}
                if r["kind"] == "image" and c.get("subject_type") == "Cloth":
                    imgs, k = c.get("images") or [], int(r.get("k") or 1)
                    lit.setdefault(c["name"], []).append(imgs[k - 1] if 0 < k <= len(imgs) else k)
            return {by_id[pid]["name"]: sorted(map(str, lit.get(by_id[pid]["name"], ()))) for pid in segs[x["uid"]].get("who") or []
                    if (by_id.get(pid) or {}).get("subject_type") == "Cloth" and by_id[pid].get("name")}
        now, was = cloths(s), cloths(before)
        on = worn_in(before) if set(now) & set(was) else set()
        return tuple(sorted(nm for nm in now if nm in was and now[nm] == was[nm] and nm in on))

    def worn_in(x):
        """Audit 11: the Cloths scene x's own final text has on a person (red or unwritten: none)."""
        old = segs[x["uid"]].get("llm") or {}
        if old.get("red") or any(r["n"] == x["n"] and r["status"] == "red" for r in rows):
            return set()
        if x["uid"] not in done_worn:
            text = done.get(x["uid"]) or old.get("text") or ""
            done_worn[x["uid"]] = worn_cloths(brief(profile, p, x, send=False, protocol=proto_on,
                                                    continued_cloths=continued_cloths(x)), text) if text else set()
        return done_worn[x["uid"]]

    def extract(s):
        """The continuity extract alone: what the cache key and its diagnostics read."""
        if not timed:
            return ""
        if proto_on:
            return continuity(visual_source(s), "", attached=joined(s), absent=absent_of(s), present=active_of(s), protocol=True,
                              bg_changed=bg_changed(s))
        return continuity(visual_source(s), "", attached=joined(s), bg_changed=bg_changed(s))

    def edits(s):
        return any(r.get("clip_role") == "edit" for r in s["refs"])

    def cont_of(s, proto_block="", proto_info=None):
        if proto_on:
            act = active_of(s)
            abs_p = absent_of(s)
            cont = extract(s)
            fact = stage_fact(s["n"] - 1, prev_stage(s), people, active_people=visible_active_of(s)) if joined(s) else ""
            if fact:
                cont = (cont + "\n" if cont else "") + fact
            ffact = framing_fact(s["n"] - 1, prev_stage(s), absent_names=abs_p) if joined(s) else ""
            if ffact:
                cont = (cont + "\n" if cont else "") + ffact
            if proto_block:
                cont = (cont + "\n\n" + proto_block) if cont else proto_block
            info = proto_info or {}
            film = film_note(s["n"], len(scenes), people=people, attached=joined(s),
                             protocol=True, has_returning=bool(info.get("returning")),
                             has_unmentioned=bool(info.get("unmentioned")), edit=edits(s))
            return (cont + "\n\n" + film) if cont else film
        cont = extract(s)
        fact = stage_fact(s["n"] - 1, prev_stage(s), people) if joined(s) else ""
        if fact:
            cont = (cont + "\n" if cont else "") + fact
        ffact = framing_fact(s["n"] - 1, prev_stage(s)) if joined(s) else ""
        if ffact:
            cont = (cont + "\n" if cont else "") + ffact
        film = film_note(s["n"], len(scenes), people=people, attached=joined(s), edit=edits(s))
        return (cont + "\n\n" + film) if cont else film

    eng_set = settings_of(server)                        # D-436: her seed / sampling: changed = written again (her way to ask anew)
    api = SimpleNamespace(note=note, _mmss=_mmss, audio_tasks=audio_tasks, final=final, named_final=named_final,
                          outside_sx=outside_sx, _words=_words)

    def key_of(s, b, sysm, cont, proto_block=""):
        # D-469 (hers): the NEXT SCENE hint is read by the writer but is NOT in the key: touching scene 2 never rewrites scene 1
        if proto_on:
            cont = extract(s)
            return cache_key({"v": VERSION, "profile": pname, "model": model, "system": hashlib.sha256(sysm.encode()).hexdigest(),
                              "header": b["header"], "timing": b["timing"], "format": b["format"], "request": b["request"],
                              "cont": cont, "media": b["media"], "hears": bool(hears),
                              "protocol_v": proto.VERSION, "protocol": proto_block,
                              **({"stage_before": b["prev_stage"]} if b.get("prev_stage") else {}),
                              **({"settings": eng_set} if eng_set else {})})
        cont = extract(s)
        return cache_key({"v": VERSION, "profile": pname, "model": model, "system": hashlib.sha256(sysm.encode()).hexdigest(),
                          "header": b["header"], "timing": b["timing"], "format": b["format"], "request": b["request"],
                          "cont": cont, "media": b["media"], "hears": bool(hears),
                          **({"stage_before": b["prev_stage"]} if b.get("prev_stage") else {}),
                          **({"settings": eng_set} if eng_set else {})})

    def store(s, text, key, notes, status, named=None):
        seg = segs[s["uid"]]
        old = seg.get("llm") or {}
        hist = [h for h in (old.get("history") or []) if h != old.get("text")][-(HISTORY - 1):]
        if old.get("text"):
            hist.append(old["text"])
        red = any(x["level"] == "block" for x in notes)
        seg["llm"] = {"text": text, "named": named, "key": key, "model": model, "notes": notes, "red": red, "history": hist[-HISTORY:],
                      "at": time.strftime("%Y-%m-%d %H:%M"), "stage": done_stage.get(s["uid"], "")}
        if proto_on:
            seg["llm"]["hold"] = done_hold.get(s["uid"], "")
            seg["llm"]["presence"] = done_presence.get(s["uid"], {})
        if "refs" in s.get("recipe", {}):
            seg["llm"]["bound_refs"] = s["recipe"]["refs"]
        if (s["values"].get("prompt_source") or "Text") != "LLM":
            seg["fields"]["prompt_source"] = {"state": "own", "value": "LLM"}
        done[s["uid"]] = text
        done_named[s["uid"]] = named or text
        rows.append({"n": s["n"], "status": "red" if red else status, "notes": notes, "text": text, "cached": status == "cached"})

    def prepare(s):
        b = brief(profile, p, s, hears=hears, read=read, max_images=max_images, send=send_files, protocol=proto_on,
                  continued_cloths=continued_cloths(s))
        if not timed:
            sysm = system_for(profile, s, system, system_text)
            return b, {}, None, sysm, "", "", key_of(s, b, sysm, ""), "", {}
        prev_st = scenes[s["n"] - 2].get("soundtrack") or {} if s["n"] > 1 else {}
        b["prev_track"] = bool(s["n"] > 1 and s.get("attach") in ATTACHED and not (FX_NOT_TRACK and prev_st.get("fx")) and (
                                                                                                    (scenes[s["n"] - 2].get("soundtrack") or {}).get("tag")
                                                                                                    or (scenes[s["n"] - 2].get("soundtrack") or {}).get("mix")))
        b["prev_turn"] = prev_was_ping_pong(s)
        b["tail_quiet"] = tail_quiet_for(s, scenes)
        b["prev_stage"] = stage_sides(prev_stage(s), visible_active_of(s) if proto_on else people)   # D-598: fix_stage reads it (a joined scene keeps the places)
        b["prev_scale"] = stage_scale(prev_stage(s)) if joined(s) else None
        if b["tail_quiet"]:
            b["timing"] += "\n" + tail_quiet_line(b)           # D-568: in the timing text = in the key (OFF: byte-identical)
        options = {**structured.DEFAULTS, **(p.get("writer_switches") or {})}
        contract = structured.scene_contract(b, s, _request_of(s), options) if system == structured.SYSTEM else None
        sysm = structured.GUIDE if contract else system_for(profile, s, system, system_text)
        proto_block, proto_info = "", {}
        if proto_on:
            prev_has_style = bool(proto.extract_style_preamble(prev_text(s))) if joined(s) else False
            proto_block, proto_info = diary.render_block(
                s["n"],
                joined=joined(s),
                active_names=active_of(s),
                absent_names=absent_of(s),
                raw_request=_proto_request(s),
                bare_names=b.get("bare") or (),
                prev_has_style=prev_has_style,
                is_sync=bool((b.get("track") or {}).get("sing")),
                skip_carried=prev_was_ping_pong(s),
                is_edit=edits(s),
            )
            b["reenter"] = proto_info.get("reenter_sides") or {}
        cont = cont_of(s, proto_block, proto_info)
        context_hash = hashlib.sha256(cont.encode("utf-8")).hexdigest()
        key = key_of(s, b, sysm, cont, proto_block)
        if contract:
            key = cache_key([key, contract[0], contract[1], options, cont])
        return b, options, contract, sysm, cont, context_hash, key, proto_block, proto_info

    def update_diary(s, *, named_text="", stage_text="", hold_text="", presence_map=None, is_red=False):
        if proto_on and not is_ping_pong(s):
            diary.update(
                s["n"],
                active_names=active_of(s),
                named_text=named_text,
                stage_text=stage_text,
                hold_text=hold_text,
                presence_map=presence_map or {},
                all_people=people,
                stage_sides_fn=stage_sides,
                is_red=is_red,
            )

    def one(s, first_answer=None, cache_only=False):
        nonlocal n_calls
        b, options, contract, sysm, cont, context_hash, key, proto_block, proto_info = prepare(s)
        if proto_on:
            say(diary.summary_line(s["n"], proto_info))
        hit = cache.get(key)
        if cache_only and not hit:
            log(f"scene {s['n']}: skipped, nothing written for its request as it is now")
            return
        key_cont = (cont if contract else
                    (extract(s), proto_block) if proto_on else
                    extract(s))
        parts = {"model": model, "system": sysm, "header": b["header"], "timing": b["timing"], "format": b["format"],
                 "request": b["request"], "continuity": key_cont, "files": b["media"], "seed / sampling": eng_set,
                 **({"stage before": b["prev_stage"]} if b.get("prev_stage") else {})}
        sig = {k: hashlib.sha256(canonical(v).encode("utf-8")).hexdigest()[:12] for k, v in parts.items()}
        last_key = f"last:{pname}:{s['uid']}"
        if not hit and first_answer is None:                # D-425: say WHY it is asked again (what changed since the last time)
            old = (cache.get(last_key) or {}).get("sig") or {}
            changed = [k for k in sig if old and old.get(k) != sig[k]]
            log(f"scene {s['n']}: not in the cache" + (f" — changed since the last time: {', '.join(changed)}" if changed else
                                                         (" — first time for this scene" if not old else " — same parts, the last answer was red")))
            if old and "header" in changed and old.get("header_text"):
                a, z = old["header_text"].splitlines(), b["header"].splitlines()
                diff = [f"- {x}" for x in a if x not in z][:3] + [f"+ {x}" for x in z if x not in a][:3]
                for d in diff:
                    log(f"scene {s['n']} header {d[:240]}")
        cache.put(last_key, {"sig": sig, "header_text": b["header"]})
        errors = None
        if hit and first_answer is None:
            # D-502: a kept answer passes today's repairs and checks again (an old wrong one never comes back as it was)
            if contract:
                try:
                    text, notes, dropped, stage, named = structured.compile_plan(
                        api, profile, s, b, contract, options, hit["ans"])
                    again = {"text": text, "notes": notes, "dropped": dropped, "named": named}
                except (KeyError, ValueError) as err:
                    old_notes = hit.get("notes") or []
                    if "ans" in hit and any(n.get("rule") == "plan" and n.get("level") == "block"
                                            and n.get("text") == str(err) for n in old_notes):
                        again = {"text": hit["text"], "notes": old_notes, "dropped": [], "named": hit.get("named")}
                    else:
                        again = {"ask": [str(err)]}
            else:
                again = replay(profile, s, b, hit, prev_text(s), protocol=proto_on)
            done_stage[s["uid"]] = hit.get("stage") or (parse(hit.get("ans") or "", ["stage"])[0].get("stage") or "")
            if proto_on:
                h_txt, p_map = proto.extract_meta(hit.get("ans") or "", people)
                done_hold[s["uid"]] = hit.get("hold") or h_txt
                done_presence[s["uid"]] = hit.get("presence") or p_map
            if again.get("ask"):
                errors = again["ask"]
                log(f"scene {s['n']}: cached, but today's checks say: " + " | ".join(errors)[:300] + " -> written again")
            else:
                text, notes, dropped, named = again["text"], again["notes"], again["dropped"], again.get("named")
                if hit.get("context_hash") and hit["context_hash"] != context_hash:
                    notes = [n for n in notes if n.get("rule") != "cache-context"] + [note("cache-context", "warn",
                        "Film-position context changed. The existing prompt was kept; change this scene's "
                        "request or writer seed to refresh its transition.")]
                if text != hit["text"] or notes != (hit.get("notes") or []):
                    upd = {**hit, "text": text, "named": named, "notes": notes, "dropped": dropped}
                    if proto_on:
                        upd["hold"] = done_hold.get(s["uid"], "")
                        upd["presence"] = done_presence.get(s["uid"], {})
                    cache.put(key, upd)
                    log(f"scene {s['n']}: cached, repaired by today's checks")
                notes = apply_reference_contract(profile, p, segs[s["uid"]], s, b, text, notes, dropped, ctx)
                done_worn[s["uid"]] = worn_cloths(b, text)
                store(s, text, key, notes, "cached", named)
                red = any(x.get("level") == "block" for x in notes)
                log(f"scene {s['n']}: cached" + (" (red: change the LLM's seed to have it written again)" if red else ""))
                update_diary(s, named_text=named or text, stage_text=done_stage.get(s["uid"], ""),
                             hold_text=done_hold.get(s["uid"], ""), presence_map=done_presence.get(s["uid"], {}), is_red=red)
                return
        if cache_only:                                  # today's checks want it written again: not here, never a call
            log(f"scene {s['n']}: skipped, its kept text fails today's checks")
            return
        notes, text, dropped, named = [], "", [], None
        tries = 1 + max(0, int(retries))
        ans = ""
        asked = set()
        for attempt in range(tries):
            if attempt == 0 and first_answer is not None:
                ans = first_answer
            else:
                ut = (structured.writer_request(contract, b, options, cont, errors, ans if errors else "")
                      if contract else user_text(b, cont, errors, ans if errors else ""))
                if b.get("still") and ut in asked:      # audit 14: a still asked the very same words again answers the same
                    log(f"scene {s['n']}: the same errors again: not asked a third time")
                    notes = soft_to_warn(notes)
                    break
                asked.add(ut)
                n_calls += 1
                log(f"scene {s['n']}: writing" + (" (again, with the errors)" if errors else ""))
                response = {"response_format": {"type": "json_schema", "json_schema": {
                    "name": "scene_plan", "strict": True, "schema": contract[0]}}} if contract else {}
                log(f"scene {s['n']} sent: prompt ~{(len(sysm) + len(ut)) // 4} tokens (system ~{len(sysm) // 4}), "
                    f"{len(b['parts'])} attachment(s), answer up to {SCENE_TOKENS} tokens")
                try:
                    ans = server.chat(model, messages(sysm, ut, b["parts"]), max_tokens=SCENE_TOKENS, **response)
                except LLMError as err:                 # D-432 (her rule): the LLM said no = the Run STOPS, never an empty prompt
                    log(f"scene {s['n']}: the LLM said no -> the Run stops here")
                    if n_calls and unload != "never":
                        server.unload(model)
                    ok = [r["n"] for r in rows if r["status"] in ("written", "cached")]
                    raise LLMError(f"scene {s['n']}: {err} The workflow stopped here: nothing empty was passed on." +
                                   (f" Scenes {', '.join(map(str, ok))} are written and cached (the next Run does not ask them "
                                     "again)." if ok else ""))
            if contract:
                try:
                    text, notes, dropped, stage, named = structured.compile_plan(
                        api, profile, s, b, contract, options, ans)
                except ValueError as err:
                    text, notes, dropped, stage, named = "", [note("plan", "block", str(err))], [], "", ""
            else:
                text, notes, dropped, stage, named = answer_of(profile, s, b, ans, prev_text(s), protocol=proto_on)
            done_stage[s["uid"]] = stage or ""
            if proto_on:
                h_txt, p_map = proto.extract_meta(ans, people)
                done_hold[s["uid"]] = h_txt
                done_presence[s["uid"]] = p_map
            if stage:
                log(f"scene {s['n']} stage: " + " / ".join(x.strip() for x in stage.splitlines() if x.strip())[:400])
            errors = [x["text"] for x in notes if x["level"] == "block"]
            if not errors:
                break
            if attempt == tries - 1:                    # D-464: a soft one still there after the last try = yellow, the Run goes on
                if not contract:
                    notes = soft_to_warn(notes)
                break
            log(f"scene {s['n']} has red notes, asking again: " + " | ".join(errors)[:300])
        notes = notes + dropped_notes(dropped)
        notes = apply_reference_contract(profile, p, segs[s["uid"]], s, b, text, notes, dropped, ctx)
        # D-436: a red answer is kept too (before: never cached = written again at EVERY Run, her "it never stays in the cache");
        # same request + same seed = the same answer; her way to ask anew is the LLM's seed (it is in the key)
        rec_cache = {"text": text, "named": named, "notes": notes, "model": model, "at": time.strftime("%Y-%m-%d %H:%M"), "dropped": dropped,
                     "ans": ans, "context_hash": context_hash, "stage": done_stage.get(s["uid"], "")}
        if proto_on:
            rec_cache["hold"] = done_hold.get(s["uid"], "")
            rec_cache["presence"] = done_presence.get(s["uid"], {})
        cache.put(key, rec_cache)
        done_worn[s["uid"]] = worn_cloths(b, text)
        store(s, text, key, notes, "written", named)
        red = any(x.get("level") == "block" for x in notes)
        update_diary(s, named_text=named or text, stage_text=done_stage.get(s["uid"], ""),
                     hold_text=done_hold.get(s["uid"], ""), presence_map=done_presence.get(s["uid"], {}), is_red=red)

    if not proto_on:
        for s in todo:
            one(s)
        if not timed:
            # audit 03: an Image scene stands alone (no scene before in its key). A skipped LLM scene takes back its text only
            # when kept for its request as it is now; else it stays empty and the Bridge stops before any sampling
            for s in scenes:
                if s not in todo and (s["values"].get("prompt_source") or "Text") == "LLM":
                    one(s, cache_only=True)
    else:
        max_todo_n = max((x["n"] for x in todo), default=0)
        for s in scenes:
            if s["n"] > max_todo_n:
                break
            if not joined(s):
                diary.reset(s["n"])
            if s in todo:
                one(s)
                continue
            # Skipped predecessor before a target in `todo`: warmup diary with 0 LLM calls
            if (s["values"].get("prompt_source") or "Text") == "Text":
                txt_sc = s.get("prompt") or ""
                done[s["uid"]] = txt_sc
                done_named[s["uid"]] = txt_sc
                update_diary(s, named_text=txt_sc)
                continue
            seg_llm = segs[s["uid"]].get("llm") or {}
            if seg_llm.get("text") or seg_llm.get("named"):
                named_t = seg_llm.get("named") or seg_llm.get("text") or ""
                st_t = seg_llm.get("stage") or ""
                h_t = seg_llm.get("hold") or ""
                p_m = seg_llm.get("presence") or {}
                is_r = bool(seg_llm.get("red"))
                done[s["uid"]] = seg_llm.get("text") or named_t
                done_named[s["uid"]] = named_t
                done_stage[s["uid"]] = st_t
                done_hold[s["uid"]] = h_t
                done_presence[s["uid"]] = p_m
                update_diary(s, named_text=named_t, stage_text=st_t, hold_text=h_t, presence_map=p_m, is_red=is_r)
                continue
            b_pre, _opts, _ct, _sm, _cnt, _ch, key_pre, _pb, _pi = prepare(s)
            hit = cache.get(key_pre)
            if hit:
                st_t = hit.get("stage") or (parse(hit.get("ans") or "", ["stage"])[0].get("stage") or "")
                h_txt, p_map = proto.extract_meta(hit.get("ans") or "", people)
                h_t = hit.get("hold") or h_txt
                p_m = hit.get("presence") or p_map
                named_t = hit.get("named") or hit.get("text") or ""
                is_r = any(x.get("level") == "block" for x in (hit.get("notes") or []))
                if hit.get("ans") and not hit.get("dropped"):
                    ag = replay(profile, s, b_pre, hit, prev_text(s), protocol=True)
                    if not ag.get("ask"):
                        named_t = ag.get("named") or ag.get("text") or named_t
                done[s["uid"]] = hit.get("text") or named_t
                done_named[s["uid"]] = named_t
                done_stage[s["uid"]] = st_t
                done_hold[s["uid"]] = h_t
                done_presence[s["uid"]] = p_m
                update_diary(s, named_text=named_t, stage_text=st_t, hold_text=h_t, presence_map=p_m, is_red=is_r)
            else:
                log(f"scene {s['n']}: not in cache during scene N warmup (diary keeps prior state)")
    lines = [f"scene {r['n']}: {r['status']}" + (f" · {len(r['notes'])} notes" if r["notes"] else "") for r in rows]
    unloaded = None
    if n_calls and unload != "never":
        unloaded = bool(server.unload(model)) and server.running() == []
        lines.append("LLM unloaded" if unloaded else "L9: The LLM is still in VRAM: H3 may run out of memory.")
    rows.sort(key=lambda r: r["n"])
    return {"project": p, "rows": rows, "lines": lines, "calls": n_calls, "unloaded": unloaded,
            "skipped": [s["n"] for s in scenes if s not in todo]}


# ---------------------------------------------------------------- the classic request (D-406) -------------------------------
# A normal LLM node: system + prompt + seed, pictures / sounds / videos, her Options. The Director's way (write()) is the
# other face of the same node. Options sampling idea (a switch per option, only what is on is sent) from Gibby's LLM Connect.
OPTIONS = {                                   # same keys and defaults as the JS (Succy_LLM_Request.js, packed `options`)
    "temperature_on": False, "temperature": 0.7, "top_p_on": False, "top_p": 0.95, "top_k_on": False, "top_k": 40,
    "min_p_on": False, "min_p": 0.05, "max_tokens_on": False, "max_tokens": 4096,
    "repeat_penalty_on": False, "repeat_penalty": 1.1, "presence_penalty_on": False, "presence_penalty": 0.0,
    "frequency_penalty_on": False, "frequency_penalty": 0.0, "stop_on": False, "stop": "",
    "reasoning_effort_on": False, "reasoning_effort": "medium", "json_on": False,
    "unload": UNLOAD[0], "key_env": "", "timeout_s": 180, "vram": VRAM[2],
    # D-413: where the model lives (Local = a server of this PC / LAN, API = a provider with a key) and the engine's fallback
    # flag (written by the face when the `engine` output is wired; the hidden PROMPT wins when ComfyUI hands it over)
    "kind": KINDS[0], "provider": PROVIDER_NAMES[0], "as_engine": False,
}
SAMPLING = (("temperature", float), ("top_p", float), ("top_k", int), ("min_p", float), ("max_tokens", int),
            ("repeat_penalty", float), ("presence_penalty", float), ("frequency_penalty", float))
EFFORTS = ("low", "medium", "high")
MANY_IMAGES = 16                              # past this, a small local model often chokes (a warning, not a stop)


def options_of(raw):
    """The packed `options` widget (JSON, only what differs from the default) -> every key, with its type. Never raises."""
    try:
        got = json.loads(raw) if isinstance(raw, str) and raw.strip() else (raw if isinstance(raw, dict) else {})
    except Exception:
        got = {}
    out = dict(OPTIONS)
    for k, v in (got or {}).items():
        if k not in OPTIONS:
            continue
        d = OPTIONS[k]
        try:
            out[k] = (v is True or str(v).lower() == "true") if isinstance(d, bool) else type(d)(v)
        except (TypeError, ValueError):
            pass
    if out["vram"] not in VRAM:
        out["vram"] = VRAM[2]
    out["unload"] = UNLOAD[0] if out["vram"] == VRAM[2] else UNLOAD[1]    # D-433: the old switch follows Clean VRAM
    return out


def free_comfy_vram():
    """D-433: ComfyUI's models out of the VRAM so the LLM can load (her pain: the LLM did not start, the VRAM was full).
    ComfyUI's own calls (the Succy Clean VRAM node's 'hard'). -> one line for the console, "" outside ComfyUI."""
    try:
        import gc
        import comfy.model_management as mm
    except Exception:
        return ""

    def free():
        try:
            import torch
            got = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() is True else None
            return got / 1024 ** 3 if isinstance(got, (int, float)) else None
        except Exception:
            return None
    a = free()
    try:
        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache()
    except Exception as e:
        return f"Clean VRAM before the LLM failed: {type(e).__name__}: {e}"
    b = free()
    return "ComfyUI's VRAM cleaned before the LLM" + (f": {a:.1f} -> {b:.1f} GB free" if a is not None and b is not None else "")


def sampling_body(opts, seed=None):
    """Her Options -> the extra fields of every chat: only what is switched on, plus the seed."""
    o = options_of(opts) if not isinstance(opts, dict) or set(opts) != set(OPTIONS) else opts
    body = {k: cast(o[k]) for k, cast in SAMPLING if o.get(k + "_on")}
    if o.get("stop_on"):
        stops = [x for x in re.split(r"[\r\n]+", o.get("stop") or "") if x]
        if stops:
            body["stop"] = stops[:4]
    if o.get("reasoning_effort_on") and o.get("reasoning_effort") in EFFORTS:
        body["reasoning_effort"] = o["reasoning_effort"]
    if o.get("json_on"):
        body["response_format"] = {"type": "json_object"}
    if seed is not None:
        body["seed"] = int(seed)
    return body


def spread_times(count, start, end):
    """count moments over start..end, first and last included, evenly in between; 1 = the middle."""
    if count <= 0:
        return []
    if count == 1:
        return [(start + end) / 2.0]
    if end <= start:
        return [start] * count
    return [start + (end - start) * i / (count - 1) for i in range(count)]


def pick_indices(n, count):
    """count frames of a batch of n: first and last included, evenly in between; 1 = the middle one (frame 0 is often black)."""
    if n <= 0 or count <= 0:
        return []
    if count == 1:
        return [n // 2]
    if count >= n:
        return list(range(n))
    return sorted({round(i * (n - 1) / (count - 1)) for i in range(count)})


def fit_mp(w, h, mp):
    """(w, h) shrunk to at most mp megapixels, shape kept (0 = as it is; never enlarged)."""
    if not mp or mp <= 0 or w * h <= mp * 1e6:
        return int(w), int(h)
    k = math.sqrt(mp * 1e6 / float(w * h))
    return max(1, int(w * k)), max(1, int(h * k))


def array_part(arr, max_mp=0.0):
    """One ComfyUI picture (H x W x C, floats 0..1, numpy) -> an image part."""
    import numpy as np
    from PIL import Image
    a = np.clip(np.asarray(arr, dtype=np.float32), 0.0, 1.0)
    if a.ndim == 2:
        a = a[..., None]
    if a.shape[-1] == 1:
        a = np.repeat(a, 3, axis=-1)
    return pil_part(Image.fromarray((a[..., :3] * 255.0 + 0.5).astype(np.uint8)), 0, max_mp)


def wav_from_samples(samples, rate):
    """Samples (channels x n, floats -1..1, numpy) -> 16-bit PCM WAV bytes, channels and rate as they are (D-406: sent as it is)."""
    import numpy as np
    a = np.asarray(samples, dtype=np.float32)
    if a.ndim == 1:
        a = a[None, :]
    pcm = (np.clip(a.T, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(int(a.shape[0]))
        w.setsampwidth(2)
        w.setframerate(int(rate))
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def classic_messages(system, prompt, parts):
    """system (may be empty) + the prompt + the attachments (pictures first, then sounds) -> messages."""
    msgs = [{"role": "system", "content": system}] if (system or "").strip() else []
    content = [{"type": "text", "text": prompt or ""}] + list(parts or [])
    msgs.append({"role": "user", "content": content if parts else (prompt or "")})
    return msgs


def classic(server, model, system, prompt, parts, *, unload=UNLOAD[0], log=None):
    """The classic request: one call -> {text, thinking, tokens, tps, unloaded, notes}. An empty answer = an error with its
    reason (never an empty text passed on as if it were fine)."""
    log = log or (lambda *_: None)
    if not (prompt or "").strip() and not parts:
        raise LLMError("Write a prompt (or connect one).")
    got = server.ask(model, classic_messages(system, prompt, parts))
    if not got["text"]:
        raise LLMError(empty_why(got))
    notes = []
    if got["finish"] == "length":
        notes.append("The answer was cut (max tokens): raise max_tokens in Options.")
    n_img = sum(1 for p in parts or [] if p.get("type") == "image_url")
    if n_img > MANY_IMAGES:
        notes.append(f"{n_img} pictures in one request: a small local model may choke (fewer frames per video?).")
    if server.cleaned:
        log(server.cleaned)
    got["unloaded"] = None
    if unload != "never":
        got["unloaded"] = bool(server.unload(model))
        if not got["unloaded"]:
            notes.append("L9: The LLM is still in VRAM.")
    got["notes"] = notes
    log(f"{model}: {got['tokens']} tokens · {got['tps']} tok/s" + (" · unloaded" if got["unloaded"] else ""))
    return got


# ---------------------------------------------------------------- the engine: Local / API, providers, keys (D-413) ---------
# SPEC_DIRECTOR 2.2-2.3. The `engine` wire carries a small dict (never a socket, NEVER the key): the Director turns it into a
# Server with server_of() and calls it as often as it likes in the same Run. Every provider speaks OpenAI chat/completions; what
# differs is the address, where the key comes from, and which fields it accepts (the rest is dropped, and said).
_COMMON = ("temperature", "top_p", "max_tokens", "presence_penalty", "frequency_penalty", "stop", "seed", "reasoning_effort",
           "response_format")
PROVIDERS = {
    # name: address, the usual key variable, the fields it takes (None = all), renames (ours -> theirs)
    "openai": {"label": "OpenAI", "url": "https://api.openai.com/v1", "env": "OPENAI_API_KEY", "fields": _COMMON,
               "rename": {"max_tokens": "max_completion_tokens"}},
    "openrouter": {"label": "OpenRouter", "url": "https://openrouter.ai/api/v1", "env": "OPENROUTER_API_KEY",
                   "fields": _COMMON + ("top_k", "min_p", "repeat_penalty"), "rename": {"repeat_penalty": "repetition_penalty"}},
    "gemini": {"label": "Gemini", "url": "https://generativelanguage.googleapis.com/v1beta/openai", "env": "GEMINI_API_KEY",
               "fields": ("temperature", "top_p", "max_tokens", "stop", "seed", "reasoning_effort", "response_format"),
               "rename": {}},
    "groq": {"label": "Groq", "url": "https://api.groq.com/openai/v1", "env": "GROQ_API_KEY", "fields": _COMMON, "rename": {}},
    "custom": {"label": "custom", "url": "", "env": "", "fields": None, "rename": {}},
}
ENGINE_SLOT = 2                               # the node's outputs: text, thinking, engine


def provider_of(name):
    return PROVIDERS.get(str(name or "").strip().lower()) or PROVIDERS["custom"]


def provider_body(provider, body):
    """Her Options for one provider -> (the fields it accepts, renamed its way; the names dropped). Local: all of them."""
    pv = provider_of(provider)
    keep, dropped = {}, []
    for k, v in (body or {}).items():
        if pv["fields"] is not None and k not in pv["fields"]:
            dropped.append(k)
            continue
        keep[pv["rename"].get(k, k)] = v
    return keep, dropped


def api_url(provider, url=""):
    """The address of an API: the provider's own; `custom` = the one she typed."""
    pv = provider_of(provider)
    return (pv["url"] or url or "").rstrip("/")


def mask(key):
    """A key as the face may show it: the last 4 characters only."""
    k = str(key or "")
    return ("•••• " + k[-4:]) if len(k) >= 8 else ("••••" if k else "")


class Keys:
    """Her API keys, ONLY on her PC (user/succy/llm/keys.json, {provider: key}). The workflow keeps the provider's name; the
    face sees mask() at most. Never read by a route that answers the browser with the key."""

    def __init__(self, path=None):
        self.path = path

    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                d = json.load(f)
                return {str(k): str(v) for k, v in d.items() if v} if isinstance(d, dict) else {}
        except Exception:
            return {}

    def get(self, provider):
        return self._load().get(str(provider or "").lower(), "") if self.path else ""

    def put(self, provider, key):
        """Empty key = forget it. -> the mask of what is kept now."""
        if not self.path:
            return ""
        d = self._load()
        p, k = str(provider or "").lower(), str(key or "").strip()
        if k:
            d[p] = k
        else:
            d.pop(p, None)
        _write_json(self.path, d)
        try:
            os.chmod(self.path, 0o600)            # hers alone, where the system allows it
        except OSError:
            pass
        return mask(d.get(p, ""))

    def masks(self):
        return {p: mask(k) for p, k in self._load().items()} if self.path else {}


def key_ref_of(kind, provider, key_env=""):
    """Where the key is (never the key): "env:NAME" when she named a variable, "provider:<name>" for an API (her file, then
    the provider's usual variable), "" for a local server."""
    if (key_env or "").strip():
        return "env:" + key_env.strip()
    return "provider:" + str(provider or "custom").lower() if kind == "API" else ""


def key_of(key_ref, keys=None):
    """key_ref -> the key itself, read at the last moment on her PC. "" when there is none."""
    ref = str(key_ref or "")
    if ref.startswith("env:"):
        return os.environ.get(ref[4:].strip(), "")
    if ref.startswith("provider:"):
        p = ref[9:]
        got = keys.get(p) if keys is not None else ""
        return got or (os.environ.get(provider_of(p)["env"], "") if provider_of(p)["env"] else "")
    return ""


def engine_of(opts, url, model, think, node_id="", seed=None):
    """Her node's settings -> the SUCCY_LLM dict on the `engine` wire. Only what is switched on, filtered for the provider."""
    o = opts if isinstance(opts, dict) and set(opts) == set(OPTIONS) else options_of(opts)
    kind = o["kind"] if o["kind"] in KINDS else KINDS[0]
    provider = str(o["provider"] or "custom").lower() if kind == "API" else ""
    body = sampling_body(o, seed)
    dropped = []
    if kind == "API":
        body, dropped = provider_body(provider, body)
    return {"url": (api_url(provider, url) if kind == "API" else (url or DEFAULT_URL).rstrip("/")),
            "model": str(model or "").strip(), "kind": kind, "provider": provider,
            "key_ref": key_ref_of(kind, provider, o["key_env"]), "think": bool(think) if kind == "Local" else None,
            "sampling": body, "dropped": dropped, "unload": o["unload"] if kind == "Local" else "never",
            "clean": kind == "Local" and o["vram"] != VRAM[0],
            "timeout_s": float(o["timeout_s"] or 180), "node_id": str(node_id or "")}


def server_of(engine, keys=None):
    """The SUCCY_LLM dict -> a Server ready to call. An API without a key = a clear error (never a silent 401)."""
    e = engine or {}
    key = key_of(e.get("key_ref"), keys)
    if e.get("kind") == "API":
        if not e.get("url"):
            raise LLMError("API custom: write the address of the server (it must speak OpenAI chat/completions).")
        if not key:
            p = provider_of(e.get("provider"))
            ref = str(e.get("key_ref") or "")
            where = (f"the variable {ref[4:]} is empty" if ref.startswith("env:")
                     else "🔑 Set key on the node" + (f", or the variable {p['env']}" if p["env"] else ""))
            raise LLMError(f"No key for {p['label']}: {where}.")
    s = Server(e.get("url") or DEFAULT_URL, key, timeout=e.get("timeout_s") or 180, extra=e.get("sampling") or {},
               think=e.get("think"))
    s.clean_before = bool(e.get("clean"))        # D-433: Clean VRAM (Local only, the dict says it)
    return s


def is_engine(prompt, unique_id, opts=None):
    """Is this node the Director's engine? The hidden PROMPT says it: some node takes [this id, ENGINE_SLOT]. Without a PROMPT
    (an old ComfyUI), the face's flag `as_engine`."""
    if isinstance(prompt, dict) and unique_id is not None:
        me = str(unique_id)
        for n in prompt.values():
            for v in ((n or {}).get("inputs") or {}).values() if isinstance(n, dict) else ():
                if isinstance(v, (list, tuple)) and len(v) == 2 and str(v[0]) == me and v[1] == ENGINE_SLOT:
                    return True
        return False
    return bool((opts or {}).get("as_engine"))


def hears_audio(server, model, listen, url, probes):
    """listen: off -> no; on -> yes; auto -> what this model proved (the probe runs once, then it is remembered). Kept here for
    the Director (D6): it asks its engine, the engine node never asks by itself."""
    if listen == "off":
        return False, "listen off"
    if listen == "on":
        return True, "listen on"
    got = probes.get(url, model)
    if got is not None and "hears_audio" in got:
        return bool(got.get("hears_audio")), f"tested {got.get('at', '?')}"
    hears, why = listen_probe(server, model)
    probes.put(url, model, hears, why)                     # None (empty answer) is not remembered
    return bool(hears), "tested now: " + why

# ====================================================================== #
#  Succy LLM — the node (D3 of SPEC_DIRECTOR, D-405; classic face D-406; #
#  engine + Local / API D-413). Glue only. Two forms of one node:        #
#    classic   `engine` not wired: a normal LLM node. System + prompt +  #
#              seed (+ think), pictures / sounds / videos, her Options   #
#              (only what is switched on goes) -> text + thinking        #
#    engine    `engine` wired (to the Director): NO call by itself. Out  #
#              comes the SUCCY_LLM dict (address, model, settings, where #
#              the key is — never the key); the Director calls it.       #
#  Local = a server of this PC / LAN (default: Ai_Cocktail / llama-swap  #
#  on 8080), unloaded after the Run so the video gets VRAM. API = a      #
#  provider (OpenAI, OpenRouter, Gemini, Groq, custom) with a key that   #
#  lives ONLY on her PC: an environment variable or user/succy/llm/      #
#  keys.json (🔑 Set key). Files: user/succy/llm/.                      #
#  She writes the wish; I whisper it to the machine, properly dressed.   #
# ====================================================================== #
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
H3 = os.path.join(os.path.dirname(HERE), "Succy_H3")
for _p in (HERE, H3):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import director_llm as L  # noqa: E402

from _succy_common import say  # noqa: E402

_TAG = "[Succy LLM]"
MORE = {"images": 8, "video": 4, "audio": 4}   # D-444: how far each socket grows (images, images_2..images_8; video_2..; audio_2..)
TEXT_MAX = 200000          # the whole answer goes to the face (D-414: it was cut at 600); a ceiling only for a runaway model


def _user_dir():
    return L.user_dir("llm")


def system_presets():
    """Her own systems: user/succy/llm/systems/*.md (D-437: the one reader, director_llm). Names without .md."""
    return L.system_presets()


def _keys():
    return L.Keys(os.path.join(_user_dir(), "keys.json"))


def _probes():
    return L.Probes(os.path.join(_user_dir(), "probes.json"))


# ---------------------------------------------------------------- ComfyUI media -> message parts (classic) -----------------
def _np(t):
    return t.detach().float().cpu().numpy() if hasattr(t, "detach") else t


def image_parts(images, max_mp):
    """IMAGE batch [N, H, W, C] -> one part per picture."""
    if images is None:
        return []
    a = _np(images)
    a = a if a.ndim == 4 else a[None]
    return [L.array_part(a[i], max_mp) for i in range(a.shape[0])]


def audio_parts(audio):
    """AUDIO {waveform [B, C, N], sample_rate} -> one WAV part per item of the batch, as it is."""
    if not isinstance(audio, dict) or audio.get("waveform") is None:
        return []
    w = _np(audio["waveform"])
    w = w if w.ndim == 3 else w[None]
    rate = int(audio.get("sample_rate") or 44100)
    return [L.audio_part(L.wav_from_samples(w[i], rate), "wav") for i in range(w.shape[0])]


def _trim(video):
    """The loader's cut (start, end) in seconds when the VIDEO knows one, else (0, None)."""
    f = getattr(video, "get_active_trim_window", None)
    try:
        got = f() if callable(f) else None
        if isinstance(got, (tuple, list)) and len(got) == 2:
            st = float(got[0] or 0.0)
            return st, (float(got[1]) if got[1] is not None else None)
    except Exception:
        pass
    return 0.0, None


def video_parts(video, count, max_mp):
    """frames_per_video frames of one video: a ComfyUI VIDEO (PyAV jumps through the file, the loader's cut kept; never the
    whole clip in RAM) or an IMAGE batch (by index). First and last included, 1 = the middle one. Way of doing it from Gibby's
    LLM Connect."""
    if video is None or count <= 0:
        return []
    if hasattr(video, "shape"):                                         # an IMAGE batch
        a = _np(video)
        a = a if a.ndim == 4 else a[None]
        return [L.array_part(a[i], max_mp) for i in L.pick_indices(a.shape[0], count)]
    src = getattr(video, "get_stream_source", None)
    if callable(src):
        try:
            s = src()
            if hasattr(s, "seek"):
                s.seek(0)
            start, end = _trim(video)
            got = L.video_frames(s, count, start, end, max_side=0, ends=True, max_mp=max_mp)
            if got:
                return got
        except Exception:
            pass
    comp = getattr(video, "get_components", None)                       # no PyAV / not a file: the frames ComfyUI hands out
    if callable(comp):
        imgs = getattr(comp(), "images", None)
        if imgs is not None:
            return video_parts(imgs, count, max_mp)
    raise ValueError(f"{_TAG} This video could not be read (not a VIDEO nor a batch of pictures).")


class Succy_LLM_Request:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "url": ("STRING", {"default": L.DEFAULT_URL,
                                   "tooltip": "Local: an OpenAI-compatible server (Ai_Cocktail / llama-swap, llama.cpp, LM Studio, "
                                              "Ollama /v1...). API custom: its address. Default: Ai_Cocktail on port 8080."}),
                "model": ("STRING", {"default": "", "tooltip": "The model id. Empty = the first one the server lists."}),
                "system": ("STRING", {"default": "", "multiline": True, "tooltip": "The system message (empty = none)."}),
                "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "What you ask."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF, "control_after_generate": False,
                                 "tooltip": "Same seed + same request = the same answer (on servers that honour it)."}),
                "think": ("BOOLEAN", {"default": False,
                                      "tooltip": "Let a model that reasons think first (its thoughts come out on 'thinking'). "
                                                 "Off = it answers at once (llama.cpp: enable_thinking). Local only."}),
                "image_mp": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 16.0, "step": 0.1,
                                       "tooltip": "Pictures and video frames are shrunk to this many megapixels (0 = as they are). As an engine: the "
                                                  "pictures the Character / Scene send to this model too."}),
                "frames_per_video": ("INT", {"default": 4, "min": 1, "max": 64,
                                             "tooltip": "How many frames of the video are sent: first and last included, "
                                                        "evenly in between (1 = the middle one)."}),
                "options": ("STRING", {"default": "{}", "tooltip": "Packed by the node: Local / API, the provider, Clean VRAM, the "
                                                                  "Options (sampling, key variable). Only what is switched on is sent."}),
            },
            "optional": {
                "images": ("IMAGE", {"tooltip": "Pictures sent with the prompt (each one of the batch)."}),
                "audio": ("AUDIO", {"tooltip": "A sound sent as it is (WAV). A model that does not hear refuses it."}),
                "video": ("IMAGE", {"tooltip": "A video as a batch of frames (IMAGE): frames_per_video of them are sent."}),
                # D-444: they grow (plug one, the next opens; the face shows them): all sent in order, pictures, videos, sounds
                **{f"images_{i}": ("IMAGE", {"tooltip": f"More pictures ({i})."}) for i in range(2, MORE["images"] + 1)},
                **{f"video_{i}": ("IMAGE", {"tooltip": f"Another video as a batch of frames ({i})."}) for i in range(2, MORE["video"] + 1)},
                **{f"audio_{i}": ("AUDIO", {"tooltip": f"Another sound ({i})."}) for i in range(2, MORE["audio"] + 1)},
            },
            "hidden": {"prompt_graph": "PROMPT", "unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("STRING", "STRING", "SUCCY_LLM")
    RETURN_NAMES = ("text", "thinking", "engine")
    OUTPUT_TOOLTIPS = ("The answer.", "The thoughts of a model that reasons.",
                       "Wired to the Director = this node is its engine: no call by itself, the Director calls it.")
    FUNCTION = "run"
    OUTPUT_NODE = True
    SUCCY_CACHE = "none"   # SmartCache (D-213): cached by its inputs; the Director keeps its own prompts' cache on disk
    CATEGORY = "Succy Pack"

    @classmethod
    def IS_CHANGED(cls, url=L.DEFAULT_URL, model="", options="{}", **_kw):
        """D-431: a 🔍 on this model changes what the engine wire carries (caps): the node runs again then, not before."""
        try:
            o = L.options_of(options)
            return "" if o.get("kind") == "API" or not model else json.dumps(_probes().get(url, model) or {}, sort_keys=True)
        except Exception:
            return ""

    def run(self, url=L.DEFAULT_URL, model="", system="", prompt="", seed=0, think=False, image_mp=1.0, frames_per_video=4,
            options="{}", images=None, audio=None, video=None, prompt_graph=None, unique_id=None, **more):
        o = L.options_of(options)
        if L.is_engine(prompt_graph, unique_id, o):
            return self._engine(url, model, think, o, unique_id, image_mp, frames_per_video, seed)
        eng = L.engine_of(o, url, model, think, unique_id, seed=seed)
        try:
            server = L.server_of(eng, _keys())
        except L.LLMError as e:
            raise ValueError(f"{_TAG} {e}")
        local = eng["kind"] == "Local"
        if local and not server.health():
            raise ValueError(f"{_TAG} The server at {server.url} does not answer. Is Ai_Cocktail running?")
        model = eng["model"]
        if not model:
            try:
                listed = server.models()
            except L.LLMError as e:
                raise ValueError(f"{_TAG} {e}")
            if not listed:
                raise ValueError(f"{_TAG} The server at {server.url} lists no model.")
            model = eng["model"] = listed[0]["id"]
        imgs, vids, auds = grown(images, video, audio, more)
        parts = ([p for x in imgs for p in image_parts(x, image_mp)] + [p for x in vids for p in video_parts(x, int(frames_per_video), image_mp)]
                 + [p for x in auds for p in audio_parts(x)])
        try:
            got = L.classic(server, model, system, prompt, parts, unload=eng["unload"], log=lambda m: say(f"{_TAG} {m}"))
        except L.LLMError as e:
            raise ValueError(f"{_TAG} {e}")
        n_img = sum(1 for p in parts if p.get("type") == "image_url")
        notes = list(got["notes"])
        if eng["dropped"]:
            notes.append(f"{L.provider_of(eng['provider'])['label']} does not take: {', '.join(eng['dropped'])} (not sent).")
        rep = {"mode": "classic", "kind": eng["kind"], "provider": eng["provider"], "url": eng["url"], "model": model,
               "tokens": got["tokens"], "tps": got["tps"], "thinking": len(got["thinking"]), "images": n_img,
               "audio": len(parts) - n_img, "unloaded": got["unloaded"], "cleaned": server.cleaned or "", "vram": o["vram"], "notes": notes, "text": got["text"][:TEXT_MAX]}
        return {"ui": {"llm_report": [json.dumps(rep)]}, "result": (got["text"], got["thinking"], eng)}

    def _engine(self, url, model, think, o, unique_id, image_mp=1.0, frames_per_video=4, seed=None):
        """The engine form: no call. The SUCCY_LLM dict goes to the Director (with what the model proved it can see / hear,
        D-414: the Director gives pictures to one that sees, voices to one that hears); an API without a key stops here."""
        eng = L.engine_of(o, url, model, think, unique_id, seed=seed)   # D-435b: her Seed holds for the Director's calls too
        eng["caps"] = _caps_for(eng)
        eng["image_mp"] = max(0.0, float(image_mp or 0.0))   # D-435: how big the pictures go to this model (0 = as they are)
        eng["frames_per_video"] = max(1, int(frames_per_video or 4))   # D-435b: frames of a clip, for the nodes that send clips
        try:
            L.server_of(eng, _keys())                    # only checks: address + key there (no request leaves)
        except L.LLMError as e:
            raise ValueError(f"{_TAG} {e}")
        rep = {"mode": "engine", "kind": eng["kind"], "provider": eng["provider"], "url": eng["url"],
               "model": eng["model"] or "(first listed)", "can": eng["caps"]["kind"], "caps": eng["caps"], "sampling": sorted(eng["sampling"]), "dropped": eng["dropped"],
               "unloaded": None, "notes": [], "text": ""}
        say(f"{_TAG} engine: {eng['kind']} · {eng['provider'] or eng['url']} · {rep['model']} (the Director calls it)")
        return {"ui": {"llm_report": [json.dumps(rep)]}, "result": ("", "", eng)}


def grown(images, video, audio, more):
    """D-444: the sockets that grow -> three lists in socket order (images, images_2.. / video, video_2.. / audio, audio_2..), the
    empty ones left out. Anything else in `more` (an old workflow's socket the Python no longer has) is ignored."""
    def take(first, name):
        out = [first] if first is not None else []
        for i in range(2, MORE[name] + 1):
            x = (more or {}).get(f"{name}_{i}")
            if x is not None:
                out.append(x)
        return out
    return take(images, "images"), take(video, "video"), take(audio, "audio")


def _caps_for(eng):
    """What the engine's model takes, for the Director: proven (🔍) > the server's metadata > the name. No chat, nothing loaded."""
    if not eng.get("model"):
        return caps_of(None)
    if eng["kind"] == "Local":
        s = L.Server(eng["url"], timeout=10)
        meta = L.meta_caps(s, [{"id": eng["model"]}], s.running()).get(eng["model"])
        return caps_of(_probes().get(eng["url"], eng["model"]), meta)
    g = L.name_caps(eng["model"])
    return caps_of(None, {**g, "from": "name" if (g["sees"] or g["hears"]) else ""})


# ---------------------------------------------------------------- the node's routes ---------------------------------------
def api_models(body):
    """POST /succy/llm/models {url, kind, provider} -> {health, models[{id, name, description, sees, hears, kind, from}], running,
    key}. sees / hears: proven by 🔍 > the server's metadata > the name (from = tested / server / name).
    Local: servers of this PC / LAN only. API: the provider's OWN address (never one from the browser) with her key."""
    if str(body.get("kind") or "") == "API":
        return _api_models(str(body.get("provider") or "custom").lower(), str(body.get("url") or ""))
    url = str(body.get("url") or L.DEFAULT_URL)
    if not L.local_host(url):
        return {"error": "Only a server on this PC or the LAN is listed here; type the model id by hand."}
    s = L.Server(url, timeout=10)
    if not s.health():
        return {"health": False, "models": [], "running": None}
    try:
        models = s.models()
    except L.LLMError as e:
        return {"health": True, "error": str(e), "models": [], "running": s.running()}
    pr = _probes()
    running = s.running()
    meta = L.meta_caps(s, models, running)
    for m in models:
        m.update(caps_of(pr.get(url, m["id"]), meta.get(m["id"])))
    return {"health": True, "models": models, "running": running, "systems": system_presets()}


def caps_of(got, meta=None):
    """A Probes row (proven by 🔍) + the metadata (the server's word, or a guess from the name) -> {hears, sees, kind, tested,
    from} for the face. What was proven wins; None = nobody knows."""
    got, meta = got or {}, meta or {}
    hears = bool(got["hears_audio"]) if "hears_audio" in got else meta.get("hears")
    sees = bool(got["sees"]) if "sees" in got else meta.get("sees")
    src = "tested" if ("hears_audio" in got or "sees" in got) else meta.get("from", "")
    return {"hears": hears, "sees": sees, "kind": L.kind_of(sees, hears), "tested": got.get("at", ""), "from": src}


def _api_models(provider, url=""):
    keys = _keys()
    pv = L.provider_of(provider)
    key = L.key_of("provider:" + provider, keys)
    out = {"api": True, "provider": provider, "key": L.mask(key), "key_from": ("file" if keys.get(provider) else
                                                                               ("env " + pv["env"]) if key else ""),
           "models": [], "running": None}
    # D-477: custom = the address she typed, listed like the others (with her key when she has one; some servers need none)
    base = L.api_url(provider, url)
    if provider == "custom" and not base:
        return {**out, "health": None, "error": "custom API: type its address in Server (…/v1), or the model id by hand."}
    if not key and provider != "custom":
        return {**out, "health": None}
    try:
        models = L.Server(base, key, timeout=15).models()
    except L.LLMError as e:
        return {**out, "health": False, "error": str(e)[:300]}
    models = sorted(models, key=lambda m: m["id"])[:500]
    for m in models:                                    # OpenRouter says it; the others: a guess from the name
        mods = m.get("input_modalities")
        if isinstance(mods, list):
            m.update(caps_of(None, {"sees": "image" in mods, "hears": "audio" in mods, "from": "server"}))
        else:
            g = L.name_caps(m["id"] + " " + m.get("name", ""))
            m.update(caps_of(None, {**g, "from": "name" if (g["sees"] or g["hears"]) else ""}))
    return {**out, "health": True, "models": models}


def api_systems(body):
    """POST /succy/llm/systems {open?} -> {systems, dir} (D-437: ⟳ reads the folder again, no restart; open = 📂 too)."""
    out = {"systems": system_presets(), "dir": L.systems_dir(), "ours": L.OUR_SYSTEM}
    if body.get("open"):
        out.update(L.open_systems_folder())
    return out


def api_key(body):
    """POST /succy/llm/key {provider, key} -> {provider, key: mask}. Empty key = forget it. The key never comes back."""
    provider = str(body.get("provider") or "").strip().lower()
    if provider not in L.PROVIDERS:
        return {"error": f"Unknown provider: {provider or '(none)'}."}
    return {"provider": provider, "key": _keys().put(provider, str(body.get("key") or ""))}


def api_test(body):
    """POST /succy/llm/test {url, model} -> does it see, does it hear, now (D-414; saved per model, then sent home)."""
    url, model = str(body.get("url") or L.DEFAULT_URL), str(body.get("model") or "").strip()
    if not L.local_host(url):
        return {"error": "Only a server on this PC or the LAN can be tested from here."}
    s = L.Server(url, timeout=120)
    s.clean_before = bool(body.get("clean"))   # D-433: her Clean VRAM holds for the test too (it loads the model)
    if not model:
        try:
            model = (s.models() or [{}])[0].get("id", "")
        except L.LLMError as e:
            return {"error": str(e)}
    if not model:
        return {"error": "No model to test."}
    try:                                    # D-431: never a bare 500 (the face says what happened, always)
        got = L.capabilities(s, model, _probes())
    except Exception as e:
        return {"model": model, "error": f"the test broke: {type(e).__name__}: {e}"[:300]}
    finally:
        s.unload(model)
    say(f"{_TAG} 🔍 {model}: {got['kind']} ({got['why']})")
    return {"model": model, **got}


try:                                        # the routes: only inside ComfyUI (the bank serves the same functions itself)
    from aiohttp import web
    from server import PromptServer
except Exception:                           # pragma: no cover
    PromptServer = None

if PromptServer is not None and not getattr(PromptServer.instance, "_succy_llm_routes", False):
    PromptServer.instance._succy_llm_routes = True
    _routes = PromptServer.instance.routes
    from _succy_common import refused, same_origin

    async def _json(request):
        try:
            j = await request.json()
            return j if isinstance(j, dict) else {}
        except Exception:
            return {}

    @_routes.post("/succy/llm/models")
    async def _llm_models(request):
        if not same_origin(request):
            return refused()
        import asyncio
        body = await _json(request)
        return web.json_response(await asyncio.get_running_loop().run_in_executor(None, api_models, body))

    @_routes.post("/succy/llm/systems")
    async def _llm_systems(request):
        if not same_origin(request):
            return refused()
        body = await _json(request)
        return web.json_response(api_systems(body))

    @_routes.post("/succy/llm/key")
    async def _llm_key(request):
        if not same_origin(request):
            return refused()
        body = await _json(request)
        return web.json_response(api_key(body))

    @_routes.post("/succy/llm/test")
    async def _llm_test(request):
        if not same_origin(request):
            return refused()
        import asyncio
        body = await _json(request)
        return web.json_response(await asyncio.get_running_loop().run_in_executor(None, api_test, body))

# Node names (and the class mapping) live ONLY in the pack's __init__.py (NODES).

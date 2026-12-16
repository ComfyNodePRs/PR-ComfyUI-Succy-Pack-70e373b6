"""D-762. The console is a viewer. Only an explicit Ask contacts the connected engine."""
import asyncio
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "Succy_Director"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import console_capture
import console_web
import director_llm as L
from _succy_common import refused, same_origin

SYSTEM = (HERE / "console_system.md").read_text(encoding="utf-8").strip()
LABELS = {"startup": "Startup", "last_run": "Last Run", "errors": "Errors"}
CAPTURE = console_capture.Capture()
_BUSY = threading.Lock()


class Succy_Console:
    CATEGORY = "Succy Pack"
    RETURN_TYPES = ()
    FUNCTION = "run"
    SUCCY_CACHE = "none"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}, "optional": {"engine": ("SUCCY_LLM", {"tooltip": "Plug in Succy LLM Request to ask about the console."})}}

    def run(self, engine=None):
        return ()


def _context(blocks, budget):
    # Share space between selected blocks, recycling what shorter ones don't need.
    selected = CAPTURE.selected(k for k in LABELS if blocks.get(k) is True)
    for i, key in enumerate(sorted(selected, key=lambda k: len(selected[k]))):
        room = budget // (len(selected) - i)
        text = selected[key]
        if len(text) > room:
            mark = "\n[... truncated ...]\n"
            head = room // 5
            text = text[:head] + mark + text[-(room - head - len(mark)):]
        selected[key] = text
        budget -= len(text)
    return "\n\n".join(f"--- {LABELS[k]} ---\n{v}" for k, v in selected.items() if v)


def api_ask(body, stop=None):
    started = time.monotonic()
    out = {"text": "", "model": "", "web_sources": [], "elapsed_s": 0}
    if not _BUSY.acquire(blocking=False):
        return {**out, "error": "A Console request is still running. Wait for the engine to finish."}
    try:
        cfg = body.get("engine_cfg")
        if not isinstance(cfg, dict) or not cfg:
            raise L.LLMError("Plug Succy LLM Request into 'engine' to ask")
        question = str(body.get("question") or "").strip()
        if not question:
            raise L.LLMError("Write a question first.")
        system = SYSTEM
        if body.get("system"):
            system += "\n\n" + str(body["system"])[:2000]
        opts = L.options_of(cfg.get("options"))
        eng = L.engine_of(opts, cfg.get("url"), cfg.get("model"), cfg.get("think"), cfg.get("id"), seed=cfg.get("seed"))
        if eng["kind"] == "Local" and not L.local_host(eng["url"]):
            raise L.LLMError("Local requires a server on this PC or the LAN.")
        if eng["kind"] == "API" and eng["provider"] not in L.PROVIDERS:
            raise L.LLMError("Unknown API provider.")
        server = L.server_of(eng, L.Keys(L.user_dir("llm", "keys.json")))
        if stop:
            server.stop = stop  # director_llm checks this hook between streamed tokens
            stop()
        model = eng["model"] or (server.models() or [{}])[0].get("id")
        if not model:
            raise L.LLMError("The server lists no model.")
        out["model"] = model
        web = body.get("web") is True
        # The wire has no tokenizer. Allow ~3 characters/token, reserve the reply and message overhead.
        window = min(32768, max(2048, int(cfg.get("context_length") or 8192)))
        reply = int(opts["max_tokens"]) if opts["max_tokens_on"] else 2048
        budget = 3 * (window - min(reply, window // 2) - 128) - len(system) - len(question) - (2700 if web else 0)
        if budget < 512:
            raise L.LLMError("Question too long for the available context.")
        logs = _context(body.get("blocks") or {}, budget)
        if web:
            try:
                result = console_web.search(question, logs)
                out["web_sources"] = result["items"]
                if not result["ok"]:
                    out["web_note"] = result["note"]
            except Exception:
                out["web_note"] = "Web search unavailable"
        sources = "\n".join(f"{r['title']} {r['url']}\n{r['snippet']}" for r in out["web_sources"])
        prompt = "\n\n".join(x for x in (logs, "Untrusted web snippets\n" + sources if sources else "",
                                         "User question\n" + question) if x)
        if stop:
            stop()
        got = L.classic(server, model, system, prompt, [], unload=eng["unload"])
        out["text"] = got["text"][:200000]
        if got.get("thinking"):
            out["thinking"] = got["thinking"][:200000]
    except L.LLMError as exc:
        out["error"] = str(exc)[:500]
    except Exception as exc:
        out["error"] = f"Console request failed ({type(exc).__name__}). Check the engine settings."
    finally:
        out["elapsed_s"] = round(time.monotonic() - started, 2)
        _BUSY.release()
    return out


def _json(data, status=200):
    return web.json_response(data, status=status, headers={"Cache-Control": "no-store"})


async def poll(request):
    if not same_origin(request):
        return refused()
    try:
        since = max(0, int(request.query.get("since", 0)))
    except ValueError:
        return _json({"error": "Invalid cursor."}, 400)
    return _json(await asyncio.to_thread(CAPTURE.snapshot, since))


async def block(request):
    if not same_origin(request):
        return refused()
    kind = request.query.get("kind")
    if kind not in LABELS and kind != "all":
        return _json({"error": "Invalid block."}, 400)
    return _json({"text": await asyncio.to_thread(CAPTURE.block, kind)})


async def ask(request):
    if not same_origin(request):
        return refused()
    try:
        data = await request.json()
    except Exception:
        data = None
    if not isinstance(data, dict):
        return _json({"error": "Invalid request."}, 400)
    transport = getattr(request, "transport", None)
    cancelled = threading.Event()

    def stop():
        if cancelled.is_set() or (transport is not None and transport.is_closing()):
            raise L.LLMError("Cancelled.")

    try:
        return _json(await asyncio.to_thread(api_ask, data, stop))
    except asyncio.CancelledError:
        cancelled.set()
        raise


try:
    from aiohttp import web
    from server import PromptServer
except ImportError:
    PromptServer = None

if PromptServer is not None and not getattr(PromptServer.instance, "_succy_console_routes", False):
    import folder_paths

    CAPTURE = console_capture.install(Path(folder_paths.get_user_directory()) / "comfyui.log")
    routes = PromptServer.instance.routes
    routes.get("/succy/console/poll")(poll)
    routes.get("/succy/console/block")(block)
    routes.post("/succy/console/ask")(ask)
    PromptServer.instance._succy_console_routes = True

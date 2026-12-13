"""Succy_Model_Patch — dynamic MODEL->MODEL patch stack + saved combo presets."""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
COMMON = os.path.join(os.path.dirname(HERE), "Succy_Common")
for _p in (HERE, COMMON):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import model_patch_core as MPC  # noqa: E402
from _succy_common import say  # noqa: E402  (D-699: what was applied, only with Console talk on)


class Succy_Model_Patch:
    """Stack and toggle ComfyUI MODEL->MODEL patches in one collapsible node."""

    SUCCY_CACHE = "none"
    CATEGORY = "Succy Pack"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Input diffusion MODEL to patch."}),
            },
            "optional": {
                "stack": (
                    "STRING",
                    {
                        "default": "[]",
                        "tooltip": "Packed JSON stack of patches, enabled flags, and parameters (managed by the node UI).",
                    },
                ),
            },
        }

    def apply(self, model, stack="[]"):
        out, report = MPC.apply_stack(model, stack)
        applied = [r["node"] for r in report if r.get("applied")]
        if applied:
            say(f"[Succy_Model_Patch] applied ({len(applied)}): {', '.join(applied)}")
        return (out,)


try:
    from aiohttp import web
    from server import PromptServer
except Exception:  # pragma: no cover (tests without ComfyUI server)
    PromptServer = None

if (
    PromptServer is not None
    and getattr(PromptServer, "instance", None) is not None
    and not getattr(PromptServer.instance, "_succy_model_patch_routes", False)
):
    PromptServer.instance._succy_model_patch_routes = True

    @PromptServer.instance.routes.get("/succy/model_patch/catalog")
    async def _model_patch_catalog_get(request):
        from _succy_common import refused, same_origin
        import asyncio

        if not same_origin(request):
            return refused()
        items = await asyncio.to_thread(MPC.discover_model_patches)
        return web.json_response({"ok": True, "items": items})

    @PromptServer.instance.routes.get("/succy/model_patch/presets")
    async def _model_patch_presets_get(request):
        from _succy_common import refused, same_origin
        import asyncio

        if not same_origin(request):
            return refused()
        presets = await asyncio.to_thread(MPC.list_presets)
        return web.json_response({"ok": True, "presets": presets})

    @PromptServer.instance.routes.post("/succy/model_patch/presets")
    async def _model_patch_presets_post(request):
        from _succy_common import refused, same_origin
        import asyncio

        if not same_origin(request):
            return refused()
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "bad JSON"}, status=400)
        body = body if isinstance(body, dict) else {}
        action = str(body.get("action") or "").strip()
        name = str(body.get("name") or "")
        try:
            if action == "save":
                await asyncio.to_thread(MPC.save_preset, name, body.get("stack"))
            elif action == "delete":
                await asyncio.to_thread(MPC.delete_preset, name)
            else:
                return web.json_response({"error": f"Unknown action: {action!r}"}, status=400)
            presets = await asyncio.to_thread(MPC.list_presets)
            return web.json_response({"ok": True, "presets": presets})
        except ValueError as err:
            return web.json_response({"error": str(err)}, status=400)

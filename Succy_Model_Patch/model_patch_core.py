"""Core discovery, execution, aimdo safeguard, and preset storage for Succy_Model_Patch."""

from __future__ import annotations

import inspect
import json
import os
import re
from typing import Any

BUILTIN_AIMDO_ID = "__succy_aimdo_safe__"
WIDGET_TYPES = ("INT", "FLOAT", "BOOLEAN", "STRING", "COMBO")
_PRESET_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.-]{0,63}$")


def needs_compiler_workaround() -> bool:
    """True on ComfyUI builds where aimdo malloc-graph crashes on patched H3 forwards."""
    try:
        import comfy.cli_args
        import comfy.model_prefetch

        cli_args = comfy.cli_args.args
        if not hasattr(cli_args, "disable_comfy_compiler"):
            return False
        aimdo = getattr(comfy.model_prefetch, "comfy_aimdo", None)
        if aimdo is None or not hasattr(aimdo, "malloc_graph"):
            return False
        return not bool(getattr(cli_args, "disable_comfy_compiler", False))
    except Exception:
        return False


def _without_comfy_compiler(executor, *args, **kwargs):
    """Temporarily disable comfy model compiler across the enclosing APPLY_MODEL call."""
    import comfy.cli_args

    cli_args = comfy.cli_args.args
    previous = bool(getattr(cli_args, "disable_comfy_compiler", False))
    cli_args.disable_comfy_compiler = True
    try:
        return executor(*args, **kwargs)
    finally:
        cli_args.disable_comfy_compiler = previous


def apply_aimdo_safeguard(model: Any) -> Any:
    """Clone model (if supported) and attach scoped aimdo malloc-graph bypass wrapper."""
    out = model.clone() if hasattr(model, "clone") else model
    if not needs_compiler_workaround():
        return out
    try:
        from comfy.patcher_extension import WrappersMP

        if hasattr(out, "add_wrapper_with_key"):
            out.add_wrapper_with_key(WrappersMP.APPLY_MODEL, "succy_h3_compiler_safe", _without_comfy_compiler)
    except Exception:
        pass
    return out


def builtin_aimdo_entry() -> dict[str, Any]:
    """Built-in safeguard entry always listed first in the catalog."""
    return {
        "id": BUILTIN_AIMDO_ID,
        "label": "Aimdo Safe Compiler",
        "category": "Succy Pack (Built-in)",
        "api": "builtin",
        "model_input": "model",
        "tooltip": "Bypass ComfyUI's aimdo malloc-graph compiler during H3 forwards so patched models run even without VDN.",
        "params": [],
    }


def _v1_param_spec(name: str, spec: Any, meta: dict[str, Any]) -> dict[str, Any] | None:
    if isinstance(spec, (list, tuple)):
        opts = [str(x) for x in spec]
        default = meta.get("default", opts[0] if opts else "")
        return {
            "name": name,
            "type": "COMBO",
            "default": str(default),
            "options": opts,
            "tooltip": str(meta.get("tooltip") or ""),
        }
    kind = str(spec or "").upper()
    if kind == "COMBO":
        opts = [str(x) for x in (meta.get("options") or ())]
        default = meta.get("default", opts[0] if opts else "")
        return {
            "name": name,
            "type": "COMBO",
            "default": str(default),
            "options": opts,
            "tooltip": str(meta.get("tooltip") or ""),
        }
    if kind == "INT":
        return {
            "name": name,
            "type": "INT",
            "default": int(meta.get("default", 0) or 0),
            "min": int(meta.get("min", 0) if meta.get("min") is not None else 0),
            "max": int(meta.get("max", 2048) if meta.get("max") is not None else 2048),
            "step": max(1, int(meta.get("step", 1) or 1)),
            "tooltip": str(meta.get("tooltip") or ""),
        }
    if kind == "FLOAT":
        return {
            "name": name,
            "type": "FLOAT",
            "default": float(meta.get("default", 0.0) if meta.get("default") is not None else 0.0),
            "min": float(meta.get("min", 0.0) if meta.get("min") is not None else 0.0),
            "max": float(meta.get("max", 10.0) if meta.get("max") is not None else 10.0),
            "step": float(meta.get("step", 0.01) or 0.01),
            "tooltip": str(meta.get("tooltip") or ""),
        }
    if kind == "BOOLEAN":
        return {
            "name": name,
            "type": "BOOLEAN",
            "default": bool(meta.get("default", False)),
            "tooltip": str(meta.get("tooltip") or ""),
        }
    if kind == "STRING":
        return {
            "name": name,
            "type": "STRING",
            "default": str(meta.get("default", "") or ""),
            "tooltip": str(meta.get("tooltip") or ""),
        }
    return None


def _inspect_v1(cls_name: str, cls: Any, display_name: str) -> dict[str, Any] | None:
    if not callable(getattr(cls, "INPUT_TYPES", None)):
        return None
    fn_name = getattr(cls, "FUNCTION", None)
    if not fn_name or not hasattr(cls, fn_name):
        return None
    if inspect.iscoroutinefunction(getattr(cls, fn_name, None)):
        return None
    ret = getattr(cls, "RETURN_TYPES", ())
    if tuple(ret) != ("MODEL",):
        return None
    if bool(getattr(cls, "OUTPUT_NODE", False)):
        return None

    try:
        raw = cls.INPUT_TYPES()
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None

    model_input = None
    params = []
    for section in ("required", "optional"):
        block = raw.get(section) or {}
        if not isinstance(block, dict):
            continue
        is_req = section == "required"
        for name, entry in block.items():
            if not isinstance(entry, (list, tuple)) or not entry:
                if is_req:
                    return None
                continue
            spec = entry[0]
            meta = entry[1] if len(entry) > 1 and isinstance(entry[1], dict) else {}
            if spec == "MODEL" and model_input is None:
                model_input = name
                continue
            if meta.get("forceInput"):
                if is_req:
                    return None
                continue
            ps = _v1_param_spec(name, spec, meta)
            if ps is None:
                if is_req:
                    return None
                continue
            params.append(ps)

    if model_input is None:
        return None
    return {
        "id": cls_name,
        "label": str(display_name or cls_name),
        "category": str(getattr(cls, "CATEGORY", "") or ""),
        "api": "v1",
        "model_input": model_input,
        "tooltip": str(getattr(cls, "DESCRIPTION", "") or ""),
        "params": params,
    }


def _v3_param_spec(inp: Any) -> dict[str, Any] | None:
    kind = str(getattr(inp, "io_type", "") or "").upper()
    name = str(getattr(inp, "id", "") or "")
    if not name or kind not in WIDGET_TYPES:
        return None
    label = str(getattr(inp, "display_name", None) or name)
    tip = str(getattr(inp, "tooltip", "") or "")
    if kind == "COMBO":
        opts = [str(x) for x in (getattr(inp, "options", None) or ())]
        default = getattr(inp, "default", None)
        if default is None:
            default = opts[0] if opts else ""
        return {"name": name, "label": label, "type": "COMBO", "default": str(default), "options": opts, "tooltip": tip}
    if kind == "INT":
        d = getattr(inp, "default", None)
        mn = getattr(inp, "min", None)
        mx = getattr(inp, "max", None)
        st = getattr(inp, "step", None)
        return {
            "name": name,
            "label": label,
            "type": "INT",
            "default": int(d if d is not None else 0),
            "min": int(mn if mn is not None else 0),
            "max": int(mx if mx is not None else 2048),
            "step": max(1, int(st if st is not None else 1)),
            "tooltip": tip,
        }
    if kind == "FLOAT":
        d = getattr(inp, "default", None)
        mn = getattr(inp, "min", None)
        mx = getattr(inp, "max", None)
        st = getattr(inp, "step", None)
        return {
            "name": name,
            "label": label,
            "type": "FLOAT",
            "default": float(d if d is not None else 0.0),
            "min": float(mn if mn is not None else 0.0),
            "max": float(mx if mx is not None else 10.0),
            "step": float(st if st is not None else 0.01),
            "tooltip": tip,
        }
    if kind == "BOOLEAN":
        return {"name": name, "label": label, "type": "BOOLEAN", "default": bool(getattr(inp, "default", False)), "tooltip": tip}
    return {"name": name, "label": label, "type": "STRING", "default": str(getattr(inp, "default", "") or ""), "tooltip": tip}


def _v3_dynamic_combo_specs(inp: Any) -> list[dict[str, Any]] | None:
    name = str(getattr(inp, "id", "") or "")
    opts = list(getattr(inp, "options", None) or ())
    if not name or not opts:
        return None
    option_keys = [str(getattr(o, "key", "") or "") for o in opts]
    if any(not k for k in option_keys):
        return None

    primary = {
        "name": name,
        "label": str(getattr(inp, "display_name", None) or name),
        "type": "COMBO",
        "default": option_keys[0],
        "options": option_keys,
        "tooltip": str(getattr(inp, "tooltip", "") or ""),
        "dynamic_combo": True,
    }
    sub_params = []
    for opt in opts:
        opt_key = str(getattr(opt, "key", "") or "")
        for sub in list(getattr(opt, "inputs", None) or ()):
            sub_opt = bool(getattr(sub, "optional", False))
            if getattr(sub, "force_input", False):
                if not sub_opt:
                    return None
                continue
            sub_spec = _v3_param_spec(sub)
            if sub_spec is None:
                if not sub_opt:
                    return None
                continue
            sub_name = sub_spec["name"]
            sub_spec["name"] = f"{name}.{opt_key}.{sub_name}"
            sub_spec["label"] = str(getattr(sub, "display_name", None) or sub_name)
            sub_spec["dynamic_parent"] = name
            sub_spec["dynamic_option"] = opt_key
            sub_spec["dynamic_sub"] = sub_name
            sub_params.append(sub_spec)
    return [primary, *sub_params]


def _inspect_v3(cls_name: str, cls: Any, display_name: str) -> dict[str, Any] | None:
    schema_fn = getattr(cls, "define_schema", None) or getattr(cls, "GET_SCHEMA", None)
    if not callable(schema_fn) or not callable(getattr(cls, "execute", None)):
        return None
    if inspect.iscoroutinefunction(getattr(cls, "execute", None)):
        return None
    try:
        schema = schema_fn()
    except Exception:
        return None
    if schema is None or bool(getattr(schema, "is_output_node", False)):
        return None
    outputs = list(getattr(schema, "outputs", None) or ())
    if len(outputs) != 1 or str(getattr(outputs[0], "io_type", "") or "").upper() != "MODEL":
        return None

    model_input = None
    params = []
    for inp in list(getattr(schema, "inputs", None) or ()):
        io_type = str(getattr(inp, "io_type", "") or "").upper()
        name = str(getattr(inp, "id", "") or "")
        is_opt = bool(getattr(inp, "optional", False))
        if io_type == "MODEL" and model_input is None:
            model_input = name
            continue
        if getattr(inp, "force_input", False):
            if not is_opt:
                return None
            continue
        if io_type == "COMFY_DYNAMICCOMBO_V3":
            dyn = _v3_dynamic_combo_specs(inp)
            if dyn is None:
                if not is_opt:
                    return None
                continue
            params.extend(dyn)
            continue
        ps = _v3_param_spec(inp)
        if ps is None:
            if not is_opt:
                return None
            continue
        params.append(ps)

    if model_input is None:
        return None
    label = str(getattr(schema, "display_name", None) or display_name or cls_name)
    return {
        "id": cls_name,
        "label": label,
        "category": str(getattr(schema, "category", "") or ""),
        "api": "v3",
        "model_input": model_input,
        "tooltip": str(getattr(schema, "description", "") or ""),
        "params": params,
    }


def _comfy_mappings():
    try:
        import nodes

        return dict(getattr(nodes, "NODE_CLASS_MAPPINGS", {}) or {}), dict(
            getattr(nodes, "NODE_DISPLAY_NAME_MAPPINGS", {}) or {}
        )
    except Exception:
        return {}, {}


def discover_model_patches(
    mappings: dict[str, Any] | None = None,
    display_names: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Return built-in Aimdo Safe Compiler followed by sorted V1/V3 pure MODEL->MODEL nodes."""
    if mappings is None:
        mappings, auto_names = _comfy_mappings()
        if display_names is None:
            display_names = auto_names
    display_names = display_names or {}

    found = []
    for cls_name, cls in (mappings or {}).items():
        if cls_name == "Succy_Model_Patch" or cls is None:
            continue
        disp = display_names.get(cls_name, cls_name)
        info = _inspect_v3(cls_name, cls, disp) or _inspect_v1(cls_name, cls, disp)
        if info is not None:
            found.append(info)

    found.sort(key=lambda x: (x["label"].lower(), x["id"].lower()))
    return [builtin_aimdo_entry(), *found]


def parse_stack(raw: Any) -> list[dict[str, Any]]:
    """Parse serialized JSON stack safely into clean normalized card items."""
    data = raw
    if isinstance(raw, str):
        if not raw.strip():
            return []
        try:
            data = json.loads(raw)
        except Exception:
            return []
    if not isinstance(data, list):
        return []
    out = []
    for item in data:
        if not isinstance(item, dict):
            continue
        node = str(item.get("node") or "").strip()
        if not node:
            continue
        vals = item.get("values")
        out.append(
            {
                "node": node,
                "enabled": bool(item.get("enabled", True)),
                "values": dict(vals) if isinstance(vals, dict) else {},
            }
        )
    return out


def _coerce_param(spec: dict[str, Any], value: Any) -> Any:
    kind = spec.get("type")
    if value is None:
        return spec.get("default")
    if kind == "INT":
        try:
            v = int(round(float(value)))
        except Exception:
            v = int(spec.get("default", 0) or 0)
        return max(int(spec.get("min", v)), min(int(spec.get("max", v)), v))
    if kind == "FLOAT":
        try:
            v = float(value)
        except Exception:
            v = float(spec.get("default", 0.0) or 0.0)
        return max(float(spec.get("min", v)), min(float(spec.get("max", v)), v))
    if kind == "BOOLEAN":
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    if kind == "COMBO":
        opts = spec.get("options") or ()
        s = str(value)
        return s if (not opts or s in opts) else str(spec.get("default", ""))
    return str(value)


def _invoke_patch(cls: Any, info: dict[str, Any], model: Any, raw_values: dict[str, Any]) -> Any:
    kwargs: dict[str, Any] = {info["model_input"]: model}
    sub_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for spec in info["params"]:
        parent = spec.get("dynamic_parent")
        if parent:
            sub_groups.setdefault((parent, str(spec.get("dynamic_option", ""))), []).append(spec)

    for spec in info["params"]:
        if spec.get("dynamic_parent"):
            continue
        name = spec["name"]
        val = raw_values[name] if name in raw_values else spec.get("default")
        if spec.get("dynamic_combo"):
            selected = _coerce_param(spec, val)
            combo_dict = {name: selected}
            for sub in sub_groups.get((name, str(selected)), ()):
                sub_key = sub["name"]
                sub_field = sub["dynamic_sub"]
                raw_v = raw_values[sub_key] if sub_key in raw_values else raw_values.get(sub_field, sub.get("default"))
                combo_dict[sub_field] = _coerce_param(sub, raw_v)
            kwargs[name] = combo_dict
        else:
            kwargs[name] = _coerce_param(spec, val)

    if info["api"] == "v3":
        res = cls.execute(**kwargs)
        tpl = getattr(res, "result", res)
    else:
        obj = cls()
        res = getattr(obj, cls.FUNCTION)(**kwargs)
        tpl = res
    if isinstance(tpl, (list, tuple)) and tpl:
        return tpl[0]
    return tpl


def _distilled_grid(model):
    """A PDD head is indexed by the checkpoint's own sigma grid."""
    base = getattr(model, "model", model)
    config = getattr(getattr(base, "model_config", None), "unet_config", None)
    if isinstance(config, dict) and config.get("pdd_sigmas") is not None:
        return True
    sampling = getattr(base, "model_sampling", None)
    getter = getattr(model, "get_model_object", None)
    if callable(getter):
        try:
            sampling = getter("model_sampling") or sampling
        except (AttributeError, KeyError):
            pass  # Some patchers expose only overrides here.
    return (getattr(sampling, "pdd_sigmas", None) is not None or
            any(cls.__name__ == "MiniMaxH3ImageModelSampling" for cls in type(sampling).__mro__))


def apply_stack(
    model: Any,
    stack_raw: Any,
    mappings: dict[str, Any] | None = None,
) -> tuple[Any, list[dict[str, Any]]]:
    """Execute enabled MODEL->MODEL patches in stack order and return (model, report)."""
    if mappings is None:
        mappings, _ = _comfy_mappings()
    items = parse_stack(stack_raw)
    # D-698 (A3-009, Astra): only the stack's own classes are inspected; the whole catalog asked every installed node's schema.
    catalog = {it["id"]: it for it in discover_model_patches(mappings={e["node"]: mappings.get(e["node"]) for e in items})}

    cur = model
    report = []
    for entry in items:
        nid = entry["node"]
        enabled = entry["enabled"]
        if nid == BUILTIN_AIMDO_ID:
            if enabled:
                cur = apply_aimdo_safeguard(cur)
                report.append({"node": nid, "applied": True, "status": "ok"})
            else:
                report.append({"node": nid, "applied": False, "status": "off"})
            continue

        info = catalog.get(nid)
        cls = (mappings or {}).get(nid)
        if info is None or cls is None:
            if enabled:
                raise RuntimeError(
                    f"Succy_Model_Patch: patch '{nid}' is missing or incompatible on this ComfyUI installation."
                )
            report.append({"node": nid, "applied": False, "status": "missing"})
            continue

        if not enabled:
            report.append({"node": nid, "applied": False, "status": "off"})
            continue

        # Identify an AV shift by its parameter contract, independent of the
        # registered node id. Never install an AV sampler over a PDD grid.
        if {"shift_video", "shift_audio"} <= {p["name"] for p in info["params"]} and _distilled_grid(cur):
            print(f"[Succy_Model_Patch] Warning: skipped {nid}. The model uses a distilled PDD sigma grid.")
            report.append({"node": nid, "applied": False, "status": "pdd_grid"})
            continue
        cur = _invoke_patch(cls, info, cur, entry["values"])
        report.append({"node": nid, "applied": True, "status": "ok"})

    return cur, report


def presets_dir(base_dir: str | None = None, create: bool = False) -> str:
    """Directory storing saved JSON combo presets (default: ComfyUI/user/succy/model_patches).
    D-511: only a save (her gesture) creates it; listing or deleting just looks. Keeps her disk untouched until she asks — Succubus."""
    if base_dir is not None:
        root = base_dir
    else:
        # D-688 (A17, her choice): ONE declared folder, ComfyUI/user/succy/model_patches — never a copy inside the pack
        # (an update would wipe it). No ComfyUI user folder = the save says so instead of hiding the file elsewhere.
        try:
            import folder_paths

            root = os.path.join(folder_paths.get_user_directory(), "succy", "model_patches")
        except Exception as e:
            raise ValueError(f"No ComfyUI user folder for the presets ({type(e).__name__}): nothing saved.") from e
    if create:
        try:
            os.makedirs(root, exist_ok=True)
        except OSError as e:
            raise ValueError(f"Cannot create the presets folder {root}: {e}") from e
    return root


def clean_preset_name(name: str) -> str:
    """Validate preset name strictly (no traversal, slashes, or leading dots)."""
    s = str(name or "").strip()
    if not s or ".." in s or "/" in s or "\\" in s or not _PRESET_NAME_RE.match(s):
        raise ValueError(
            "Invalid preset name (use 1-64 letters, digits, spaces, '-', '_', '.'; no slashes or '..')."
        )
    return s


def list_presets(base_dir: str | None = None) -> list[dict[str, Any]]:
    """Return sorted list of saved {name, stack} presets."""
    try:
        root = presets_dir(base_dir)
    except ValueError:
        return []
    out = []
    if not os.path.isdir(root):
        return out
    for fn in sorted(os.listdir(root), key=str.lower):
        if not fn.endswith(".json"):
            continue
        path = os.path.join(root, fn)
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            name = str(data.get("name") or fn[:-5])
            stack = parse_stack(data.get("stack"))
            out.append({"name": name, "stack": stack})
        except Exception:
            continue
    return out


def save_preset(name: str, stack_raw: Any, base_dir: str | None = None) -> dict[str, Any]:
    """Save or overwrite a JSON combo preset inside presets_dir."""
    clean = clean_preset_name(name)
    root = presets_dir(base_dir, create=True)
    target = os.path.realpath(os.path.join(root, f"{clean}.json"))
    if not target.startswith(os.path.realpath(root) + os.sep):
        raise ValueError("Preset path escaped presets directory.")
    stack = parse_stack(stack_raw)
    payload = {"name": clean, "stack": stack}
    staging = target + ".tmp"           # D-698 (A3-012, Astra): a failed write leaves the preset that was there
    try:
        with open(staging, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        os.replace(staging, target)
    except OSError as e:
        raise ValueError(f"Cannot write the preset in {root}: {e}") from e
    finally:
        if os.path.exists(staging):
            os.unlink(staging)
    return payload


def delete_preset(name: str, base_dir: str | None = None) -> bool:
    """Delete a saved preset by name; returns True if removed."""
    clean = clean_preset_name(name)
    root = presets_dir(base_dir)
    target = os.path.realpath(os.path.join(root, f"{clean}.json"))
    if not target.startswith(os.path.realpath(root) + os.sep):
        raise ValueError("Preset path escaped presets directory.")
    if os.path.isfile(target):
        os.remove(target)
        return True
    return False

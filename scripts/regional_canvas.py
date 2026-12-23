"""Regional Canvas: layers on the picture, each with its own prompt and LoRAs.

The panel is drawn by javascript/regional_canvas.js; it keeps everything in one
JSON textbox, which is also what the API and the PNG info carry (see README).
"""
import json
import os
import sys
import traceback

import gradio as gr
from fastapi.responses import JSONResponse

from modules import script_callbacks, scripts

EXT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if EXT_DIR not in sys.path:
    sys.path.append(EXT_DIR)

INFO = "Regional Canvas"
MAX_REGIONS = 8
MAX_LINKS = 6
BLENDS = {"soft": (0.55, 0.2), "balanced": (0.75, 0.35), "strict": (0.95, 0.7)}
_ACTIVE = set()  # couples with hooks on the UNet right now


def log(msg):
    print(f"[Regional Canvas] {msg}")


def _num(v, default, lo, hi):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return min(hi, max(lo, v)) if v == v else default


def _list(v):
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


def _text(d, key):
    return str(d.get(key) or "").strip()


def _loras(d):
    out = []
    for l in _list(d.get("loras")):
        lo, hi = _num(l.get("a"), 0, 0, 1), _num(l.get("b"), 1, 0, 1)
        if l.get("n") and hi > lo:
            out.append({"n": str(l["n"]), "w": _num(l.get("w"), 1.0, -4, 4), "r": str(l.get("r") or "other"), "a": lo, "b": hi})
    return out


def parse_state(text):
    """The panel's JSON as clean settings, or None when there is nothing to do.
    Everything but the regions' boxes has a default, so older PNG info still loads."""
    try:
        s = json.loads(text or "{}")
    except (TypeError, ValueError):
        return None
    if not isinstance(s, dict) or not s.get("on"):
        return None
    out = {"on": True, "until": _num(s.get("until"), 0.75, 0, 1), "end": _num(s.get("end"), 0.35, 0, 1), "feather": _num(s.get("feather"), 24, 0, 256)}
    whole = s.get("whole") if isinstance(s.get("whole"), dict) else {}
    bg = s.get("bg") if isinstance(s.get("bg"), dict) else {}
    out["whole"] = {"loras": _loras(whole)}
    out["bg"] = {"prompt": _text(bg, "prompt"), "neg": _text(bg, "neg"), "loras": _loras(bg)}
    out["regions"] = []
    for i, r in enumerate(_list(s.get("regions"))[:MAX_REGIONS]):
        x, y = _num(r.get("x"), 0, 0, 1), _num(r.get("y"), 0, 0, 1)
        w, h = _num(r.get("w"), 0, 0, 1 - x), _num(r.get("h"), 0, 0, 1 - y)
        if w <= 0 or h <= 0:
            continue
        q = {"id": str(r.get("id") or f"r{i + 1}"), "name": str(r.get("name") or f"Region {i + 1}"), "kind": str(r.get("kind") or "person"),
             "x": round(x, 4), "y": round(y, 4), "w": round(w, 4), "h": round(h, 4),
             "shape": r.get("shape") if r.get("shape") in ("ellipse", "paint") else "box",
             "prompt": _text(r, "prompt"), "neg": _text(r, "neg"), "s": _num(r.get("s"), 1, 0, 1), "loras": _loras(r)}
        if q["shape"] == "paint":
            q["m"] = str(r.get("m") or "")
        if isinstance(r.get("c"), int):
            q["c"] = r["c"]
        if r.get("f") is not None:
            q["f"] = _num(r["f"], out["feather"], 0, 256)
        if r.get("blend") in BLENDS:
            q["blend"] = r["blend"]
        if r.get("hide"):
            q["hide"] = True
        out["regions"].append(q)
    ids = {r["id"] for r in out["regions"]}
    out["links"] = []
    for i, k in enumerate(_list(s.get("links"))[:MAX_LINKS]):
        of = [m for m in dict.fromkeys(str(m) for m in (k.get("of") if isinstance(k.get("of"), list) else [])) if m in ids]
        if len(of) < 2:
            continue
        q = {"id": str(k.get("id") or f"k{i + 1}"), "name": str(k.get("name") or f"Interaction {i + 1}"), "of": of, "area": "meet" if k.get("area") == "meet" else "around",
             "prompt": _text(k, "prompt"), "neg": _text(k, "neg"), "s": _num(k.get("s"), 0.5, 0, 1), "loras": _loras(k)}
        if k.get("hide"):
            q["hide"] = True
        out["links"].append(q)
    if not any(_used(q) for q in [out["whole"], out["bg"]] + out["regions"] + out["links"]):
        return None
    return out


def _used(layer):
    return not layer.get("hide") and bool(layer.get("prompt") or layer.get("neg") or layer["loras"])


def on_app_started(_demo, app):
    routes = app.router.routes
    first_new = len(routes)

    @app.get("/regional-canvas-api/info")
    def _info():
        from lib_regional_canvas import host
        try:
            loras = host.list_loras()
        except Exception:
            traceback.print_exc()
            loras = []
        return JSONResponse({"model": host.loaded_model(), "loras": loras})

    # Ahead of any catch-all route the Gradio app registered.
    ours = routes[first_new:]
    del routes[first_new:]
    routes[0:0] = ours


script_callbacks.on_app_started(on_app_started)


class RegionalCanvasScript(scripts.Script):
    def title(self):
        return "Regional Canvas"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        tab = "img2img" if is_img2img else "txt2img"
        with gr.Accordion("Regional Canvas", open=False, elem_id=f"regional_canvas_{tab}"):
            gr.HTML(f'<div class="rcanvas" data-tab="{tab}">Loading Regional Canvas…</div>')
            # Hidden through CSS: Gradio 4+ does not render invisible components.
            state = gr.Textbox(value="{}", show_label=False, elem_id=f"regional_canvas_state_{tab}", elem_classes=["rcanvas-hidden"])
        # PNG info without regions switches the panel off and keeps what was drawn.
        self.infotext_fields = [(state, lambda d: d.get(INFO) or '{"on": false}')]
        self.paste_field_names = [INFO]
        return [state]

    # ------------------------------------------------------------ generation
    def process(self, p, state="{}", *args):
        self._stop()  # hooks an interrupted generation may have left
        s = parse_state(state)
        p._regional_canvas = {"settings": s, "cache": {}, "active": None} if s else None
        if s:
            p.extra_generation_params[INFO] = json.dumps(s, ensure_ascii=False, separators=(",", ":"))

    def process_before_every_sampling(self, p, *args, **kwargs):
        plan = getattr(p, "_regional_canvas", None)
        if not plan:
            return
        try:
            self._start(p, plan, kwargs.get("x"))
        except Exception as e:
            traceback.print_exc()
            log(f"off for this image: {e}")
            self._stop(plan)

    def postprocess_batch(self, p, *args, **kwargs):
        self._stop(getattr(p, "_regional_canvas", None))

    def postprocess(self, p, processed, *args):
        self._stop(getattr(p, "_regional_canvas", None))
        p._regional_canvas = None  # frees the LoRA tensors

    @staticmethod
    def _stop(plan=None):
        """Remove the hooks of this generation, or every hook left when plan is None."""
        for couple in [plan["active"]] if plan and plan["active"] else ([] if plan else list(_ACTIVE)):
            couple.remove()
            couple.latent_hw = None
            _ACTIVE.discard(couple)
        if plan:
            plan["active"] = None

    @staticmethod
    def _conflict(p, unet):
        """Another tool that also splits the cross-attention in this generation."""
        if getattr(p, "_marionette_cast", None):
            return "Marionette Cast"
        patches = (unet.model_options.get("transformer_options") or {}).get("patches") or {}
        for fn in patches.get("attn2_patch") or []:
            if "couple" in (getattr(fn, "__module__", "") or ""):
                return "Forge Couple"
        return None

    @staticmethod
    def _view(p):
        """Part of the whole picture being sampled: all of it, or the crop of
        "Only masked" inpainting. Regions are drawn on the whole picture."""
        full, crop = getattr(p, "mask_for_overlay", None), getattr(p, "paste_to", None)
        if full is None or not crop or not getattr(p, "inpaint_full_res", False):
            return 0.0, 0.0, 1.0, 1.0
        x, y, w, h = crop
        return x / full.width, y / full.height, (x + w) / full.width, (y + h) / full.height

    def _start(self, p, plan, x):
        from lib_regional_canvas import host
        from lib_regional_canvas.regional import Couple, Region, area, decode_paint, link_box, stack

        self._stop(plan)
        s, cache = plan["settings"], plan["cache"]
        unet = p.sd_model.forge_objects.unet
        other = self._conflict(p, unet)
        if other:
            log(f"paused: {other} is active in this generation. Switch one of them off.")
            return
        modules = host.unet_modules(unet)
        if not host.is_couple_unet(modules):
            log("this checkpoint is not supported yet, only SDXL and SD1. The main prompt is used alone.")
            return

        # ---- areas
        H, W = (x.shape[-2], x.shape[-1]) if x is not None else (p.height // 8, p.width // 8)
        view = self._view(p)

        def soft(box, px, shape="box", paint=None):
            f = (px / max(1, p.width) * (view[2] - view[0]), px / max(1, p.height) * (view[3] - view[1]))
            return area(box, (W, H), shape, paint, f, view)

        shown = [r for r in s["regions"] if not r.get("hide")]
        boxes = {r["id"]: (r["x"], r["y"], r["w"], r["h"]) for r in shown}
        links = [dict(k, of=[m for m in k["of"] if m in boxes]) for k in s["links"] if _used(k)]
        links = [k for k in links if len(k["of"]) > 1]
        at = {r["id"]: i for i, r in enumerate(shown)}
        pairs = {frozenset((at[a], at[b])) for k in links for a in k["of"] for b in k["of"] if a != b}
        masks, rest = stack([soft(boxes[r["id"]], r.get("f", s["feather"]), r["shape"], decode_paint(r.get("m")) if r["shape"] == "paint" else None) for r in shown], pairs)
        if rest is None:
            rest = soft((0, 0, 1, 1), 0)
        link_areas = [soft(link_box([boxes[m] for m in k["of"]], k["area"]), max(s["feather"], 24)) for k in links]
        keep = 1.0  # what interactions leave to the layers under them
        for k, m in zip(links, link_areas):
            keep = keep * (1 - k["s"] * m)

        # ---- prompts
        hires = bool(getattr(p, "is_hr_pass", False))
        prompts = (getattr(p, "hr_prompts", None) if hires else None) or getattr(p, "prompts", None) or [p.prompt]
        negatives = (getattr(p, "hr_negative_prompts", None) if hires else None) or getattr(p, "negative_prompts", None) or [getattr(p, "negative_prompt", "")]
        steps = int((getattr(p, "hr_second_pass_steps", 0) if hires else 0) or p.steps)
        main, _ = host.split_prompt(prompts[0])

        def encode(text, te):
            text = host.plain_text(text, steps)
            key = ("ctx", text, tuple(te), id(p.sd_model))
            if key not in cache:
                cache[key] = host.encode(p, text, te)
            return cache[key]

        def join(*texts):
            return ", ".join(t for t in (t.strip().strip(",").strip() for t in texts) if t)

        def load(layer):
            """Prompt without <lora:> tags, text encoder parts, UNet parts."""
            text, typed = host.split_prompt(layer.get("prompt") or "")
            te, parts = [], {}
            for name, wt, wu, lo, hi in [(*t, 0.0, 1.0) for t in typed] + [(l["n"], l["w"], l["w"], l["a"], l["b"]) for l in layer["loras"]]:
                path = host.find_lora(name)
                if path is None:
                    log(f"{layer.get('name')}: LoRA '{name}' not found")
                    continue
                if wt:
                    te.append((path, wt))
                if not wu:
                    continue
                key = ("lora", path, wu, id(unet.model))
                if key not in cache:
                    cache[key] = host.lora_deltas(unet, host.read_lora(path), wu, modules)
                if not cache[key]:
                    log(f"{layer.get('name')}: {os.path.basename(path)} does not fit this checkpoint, skipped")
                for mod, d in cache[key].items():
                    parts.setdefault(mod, []).append((d, lo, hi))
            return text, te, parts

        layers, scene = [], None
        _, whole_te, whole = load(dict(s["whole"], name="Whole picture"))
        whole_te = [t for t in whole_te if host.has_te(t[0])]
        if whole:
            layers.append(Region("Whole picture", soft((0, 0, 1, 1), 0), loras=whole, everywhere=True))
        if whole_te:  # their words must also reach the main prompt
            scene = encode(main, whole_te)

        def add(layer, mask, weight, until, end):
            if float(mask.max()) < 0.05:
                log(f"{layer['name']}: outside the sampled area or fully covered, skipped")
                return
            text, te, parts = load(layer)
            neg = layer.get("neg")
            layers.append(Region(layer["name"], mask, weight, encode(join(main, text), whole_te + te),
                                 encode(join(negatives[0], neg), []) if neg else None, parts, until, end))

        if _used(s["bg"]):
            add(dict(s["bg"], name="Background"), rest, rest * keep, s["until"], s["end"])
        for r, m in zip(shown, masks):
            if _used(r):
                until, end = BLENDS.get(r.get("blend"), (s["until"], s["end"]))
                add(r, m, m * r["s"] * keep, until, end)
        over = 1.0  # an interaction later in the list lies over the earlier ones
        for k, m in reversed(list(zip(links, link_areas))):
            add(k, m, m * k["s"] * over, s["until"], s["end"])
            over = over * (1 - k["s"] * m)
        if not layers:
            return

        couple = Couple(layers, scene=scene, progress=host.progress)
        couple.latent_hw = (H, W)
        unet = unet.clone()
        unet.set_model_attn2_patch(couple.attn2_patch)
        unet.set_model_attn2_output_patch(couple.attn2_output_patch)
        if hasattr(unet, "add_extra_preserved_memory_during_sampling"):  # the LoRAs sit beside the model
            seen = {id(d): d for k, v in cache.items() if k[0] == "lora" for d in v.values()}
            unet.add_extra_preserved_memory_during_sampling(sum(d.nbytes() for d in seen.values()))
        p.sd_model.forge_objects.unet = unet
        plan["active"] = couple
        _ACTIVE.add(couple)
        hooked = couple.install(modules)
        log(f"{', '.join(l.name for l in layers)}: {hooked} LoRA layers, latent {W}x{H}{', hires pass' if hires else ''}")

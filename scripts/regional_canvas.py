"""Regional Canvas: draw regions on the picture, give each its own prompt and LoRAs.

The panel is drawn by javascript/regional_canvas.js; it keeps everything in one
JSON textbox, which is also what the API and the PNG info carry:
{"on": true, "until": 0.75, "end": 0.35, "feather": 24,
 "regions": [{"name": "Knight", "x": 0.1, "y": 0.1, "w": 0.3, "h": 0.8,
              "prompt": "...", "loras": [{"n": "file_name", "w": 0.8}]}]}
Regions are listed back to front, in fractions of the picture.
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
_ACTIVE = set()  # couples with hooks on the UNet right now


def log(msg):
    print(f"[Regional Canvas] {msg}")


def _num(v, default, lo, hi):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return min(hi, max(lo, v)) if v == v else default


def parse_state(text):
    """The panel's JSON as clean settings, or None when there is nothing to do."""
    try:
        s = json.loads(text or "{}")
    except (TypeError, ValueError):
        return None
    if not isinstance(s, dict) or not s.get("on"):
        return None
    regions = []
    for i, r in enumerate((s.get("regions") or [])[:MAX_REGIONS]):
        if not isinstance(r, dict):
            continue
        x, y = _num(r.get("x"), 0, 0, 1), _num(r.get("y"), 0, 0, 1)
        w, h = _num(r.get("w"), 0, 0, 1 - x), _num(r.get("h"), 0, 0, 1 - y)
        loras = [{"n": str(l["n"]), "w": _num(l.get("w"), 1.0, -4, 4)} for l in r.get("loras") or [] if isinstance(l, dict) and l.get("n")]
        prompt = str(r.get("prompt") or "").strip()
        if w <= 0 or h <= 0 or not (prompt or loras):
            continue
        out = {"name": str(r.get("name") or f"Region {i + 1}"), "x": round(x, 4), "y": round(y, 4), "w": round(w, 4), "h": round(h, 4),
               "prompt": prompt, "loras": loras}
        if isinstance(r.get("c"), int):
            out["c"] = r["c"]
        regions.append(out)
    if not regions:
        return None
    return {"on": True, "until": _num(s.get("until"), 0.75, 0, 1), "end": _num(s.get("end"), 0.35, 0, 1),
            "feather": _num(s.get("feather"), 24, 0, 256), "regions": regions}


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
        from lib_regional_canvas.regional import Couple, Region, Sum, box_masks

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

        H, W = (x.shape[-2], x.shape[-1]) if x is not None else (p.height // 8, p.width // 8)
        view = self._view(p)
        fx = s["feather"] / max(1, p.width) * (view[2] - view[0])
        fy = s["feather"] / max(1, p.height) * (view[3] - view[1])
        masks = box_masks([(r["x"], r["y"], r["w"], r["h"]) for r in s["regions"]], (W, H), (fx, fy), view)

        hires = bool(getattr(p, "is_hr_pass", False))
        prompts = (getattr(p, "hr_prompts", None) if hires else None) or getattr(p, "prompts", None) or [p.prompt]
        steps = int((getattr(p, "hr_second_pass_steps", 0) if hires else 0) or p.steps)
        scene, _ = host.split_prompt(prompts[0])
        scene = scene.strip().rstrip(",")

        regions = []
        for r, mask in zip(s["regions"], masks):
            if float(mask.max()) < 0.05:
                log(f"{r['name']}: outside the sampled area or fully covered, skipped")
                continue
            text, typed = host.split_prompt(r["prompt"])
            files = []
            for name, te, un in typed + [(l["n"], l["w"], l["w"]) for l in r["loras"]]:
                path = host.find_lora(name)
                if path is None:
                    log(f"{r['name']}: LoRA '{name}' not found")
                elif te or un:
                    files.append((path, te, un))
            full = host.plain_text(", ".join(t for t in (scene, text.strip()) if t), steps)
            key = ("ctx", full, tuple((f, te) for f, te, _ in files), id(p.sd_model))
            if key not in cache:
                cache[key] = host.encode(p, full, [(f, te) for f, te, _ in files])
            layers = {}
            for path, _, un in files:
                if not un:
                    continue
                key2 = ("lora", path, un, id(unet.model))
                if key2 not in cache:
                    cache[key2] = host.lora_deltas(unet, host.read_lora(path), un, modules)
                if not cache[key2]:
                    log(f"{r['name']}: {os.path.basename(path)} does not fit this checkpoint, skipped")
                for name, d in cache[key2].items():
                    layers.setdefault(name, []).append(d)
            regions.append(Region(r["name"], mask, cache[key], {n: d[0] if len(d) == 1 else Sum(d) for n, d in layers.items()}))
        if not regions:
            return

        couple = Couple(regions, until=s["until"], final_prompt=0.0, final_lora=s["end"], progress=host.progress)
        couple.latent_hw = (H, W)
        unet = unet.clone()
        unet.set_model_attn2_patch(couple.attn2_patch)
        unet.set_model_attn2_output_patch(couple.attn2_output_patch)
        if hasattr(unet, "add_extra_preserved_memory_during_sampling"):  # the region LoRAs sit beside the model
            seen = {id(d): d for k, v in cache.items() if k[0] == "lora" for d in v.values()}
            unet.add_extra_preserved_memory_during_sampling(sum(d.nbytes() for d in seen.values()))
        p.sd_model.forge_objects.unet = unet
        plan["active"] = couple
        _ACTIVE.add(couple)
        hooked = couple.install(modules)
        log(f"{len(regions)} regions, {hooked} LoRA layers, latent {W}x{H}{', hires pass' if hires else ''}")

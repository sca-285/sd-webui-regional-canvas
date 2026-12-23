"""Regional prompts and regional LoRAs in one UNet pass (SD1 / SDXL).

Regional prompts (attention couple): in every cross-attention layer the image
tokens attend to the scene prompt and to each region's prompt as extra batch
groups; the outputs are blended with each region's mask.

Regional LoRAs: a region's LoRAs are never merged into the model weights. Each
patched layer gets a forward hook that adds the LoRA's output times the region's
mask (image layers) or only in that region's attention group (cross-attention
projections).

Final steps: from `until` on, the regions ease off (prompts to `final_prompt`,
LoRAs to `final_lora`) so the scene prompt evens out light and seams.

Torch only; everything that touches the WebUI is in host.py. The approach is
shared with Marionette Cast, but this package does not need Marionette.
"""
from __future__ import annotations

import math
import re

import torch
import torch.nn.functional as F

ATTN2_GROUP = re.compile(r"\.attn2\.(to_q|to_k|to_v|to_out\.0)$")


def lcm(a, b):
    return a * b // math.gcd(a, b)


def tile_tokens(t, length):
    """Repeat a (B, T, C) context along T to `length` (a multiple of T).
    Repeating every token the same number of times leaves attention unchanged."""
    if t.shape[1] == length:
        return t
    return t.repeat(1, length // t.shape[1], 1)


class Region:
    """One region: mask (H, W) in [0, 1] at latent size, its cross-attention
    context (1, T, C) and its LoRA layers {module name: LayerDelta}."""

    def __init__(self, name, mask, context=None, loras=None):
        self.name = name
        self.mask = mask
        self.context = context
        self.loras = loras or {}


class LayerDelta:
    """Output of one LoRA on one layer: low rank (down, up) or a full weight delta."""

    def __init__(self, scale, down=None, up=None, full=None):
        self.scale = scale
        self.down, self.up, self.full = down, up, full
        self._cache = {}

    def nbytes(self):
        return sum(t.numel() * 2 for t in (self.down, self.up, self.full) if t is not None)  # fp16

    def _get(self, t, like):
        k = (id(t), like.device, like.dtype)
        c = self._cache.get(k)
        if c is None:
            c = t.to(device=like.device, dtype=like.dtype)
            self._cache[k] = c
        return c

    def __call__(self, module, x):
        if isinstance(module, torch.nn.Conv2d) or x.dim() == 4:
            kw = dict(stride=module.stride, padding=module.padding, dilation=module.dilation)
            if self.full is not None:
                return F.conv2d(x, self._get(self.full, x), groups=module.groups, **kw) * self.scale
            h = F.conv2d(x, self._get(self.down, x), **kw)
            return F.conv2d(h, self._get(self.up, x)) * self.scale
        if self.full is not None:
            return F.linear(x, self._get(self.full, x)) * self.scale
        return F.linear(F.linear(x, self._get(self.down, x)), self._get(self.up, x)) * self.scale


class Couple:
    """Everything one sampling pass needs; patches and hooks read it."""

    def __init__(self, regions, until=0.75, final_prompt=0.0, final_lora=0.35, progress=None):
        self.regions = [r for r in regions if r.mask is not None]
        self.until = until
        self.final_prompt = final_prompt
        self.final_lora = final_lora
        self.progress = progress or (lambda: 0.0)
        self.latent_hw = None
        self._masks = {}
        self._batch = None
        self.hooks = []
        self.calls = 0

    # ------------------------------------------------------------- schedule
    def ease(self, final):
        """1 until `until`, then linearly down to `final` at the last step."""
        t = float(self.progress())
        if t <= self.until or self.until >= 1:
            return 1.0
        k = min(1.0, (t - self.until) / (1 - self.until))
        return 1.0 + (final - 1.0) * k

    # ---------------------------------------------------------------- masks
    def grid(self, tokens):
        """(h, w) of an image layer with `tokens` positions at this latent size."""
        H, W = self.latent_hw
        for k in range(6):
            h, w = math.ceil(H / 2 ** k), math.ceil(W / 2 ** k)
            if h * w == tokens:
                return h, w
        return None

    def masks(self, h, w, device, dtype):
        key = (h, w, device, dtype)
        m = self._masks.get(key)
        if m is None:
            stack = torch.stack([r.mask.float() for r in self.regions])[:, None]
            m = F.interpolate(stack, size=(h, w), mode="area" if h <= stack.shape[-2] else "bilinear", align_corners=None if h <= stack.shape[-2] else False)
            m = m[:, 0].clamp(0, 1).to(device=device, dtype=dtype)
            self._masks[key] = m
        return m

    def weights(self, h, w, device, dtype):
        """Blend weights (1 + N, h*w): common prompt first, then each region."""
        m = self.masks(h, w, device, dtype).flatten(1) * self.ease(self.final_prompt)
        total = m.sum(0, keepdim=True)
        m = m / total.clamp(min=1.0)
        base = (1 - m.sum(0, keepdim=True)).clamp(min=0)
        return torch.cat([base, m], 0)

    # ---------------------------------------------------- attention couple
    def attn2_patch(self, n, context, value, extra_options):
        if not self.regions or self.latent_hw is None or self.grid(n.shape[1]) is None:
            self._batch = None
            return n, context, value
        B = n.shape[0]
        G = 1 + len(self.regions)
        cou = extra_options.get("cond_or_uncond") or [0]
        chunk = B // len(cou) if B % len(cou) == 0 else B
        is_cond = torch.zeros(B, dtype=torch.bool)
        for i, c in enumerate(cou):
            if c == 0:
                is_cond[i * chunk:(i + 1) * chunk] = True
        L = context.shape[1]
        for r in self.regions:
            L = lcm(L, r.context.shape[1])
        if L > 77 * 64:  # absurd lengths: skip the couple rather than blow up memory
            self._batch = None
            return n, context, value
        own = tile_tokens(context, L)
        groups = [own]
        for r in self.regions:
            rc = tile_tokens(r.context.to(device=context.device, dtype=context.dtype), L).expand(B, -1, -1)
            groups.append(torch.where(is_cond.to(context.device)[:, None, None], rc, own))
        ctx = torch.cat(groups, 0)
        self._batch = (B, G)
        self.calls += 1
        return n.repeat(G, 1, 1), ctx, ctx

    def attn2_output_patch(self, out, extra_options):
        if self._batch is None:
            return out
        B, G = self._batch
        self._batch = None
        if out.shape[0] != B * G:
            return out
        h, w = self.grid(out.shape[1])
        wts = self.weights(h, w, out.device, out.dtype)  # (G, hw)
        out = out.view(G, B, out.shape[1], out.shape[2])
        return (out * wts[:, None, :, None]).sum(0)

    # ------------------------------------------------------- regional LoRA
    def install(self, modules):
        """Forward hooks on every layer a region's LoRA touches."""
        self.remove()
        names = set()
        for r in self.regions:
            names.update(r.loras)
        for name in names:
            mod = modules.get(name)
            if mod is None:
                continue
            group = bool(ATTN2_GROUP.search(name))
            self.hooks.append(mod.register_forward_hook(self._hook(name, group)))
        return len(self.hooks)

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def _hook(self, name, group):
        regions = [(i, r) for i, r in enumerate(self.regions) if name in r.loras]

        def hook(module, inputs, output):
            if self.latent_hw is None or not inputs:
                return output
            x = inputs[0]
            k = self.ease(self.final_lora)
            if k <= 0:
                return output
            if group:
                if self._batch is None:
                    return output
                B, G = self._batch
                if output.shape[0] != B * G:
                    return output
                out = output.clone()
                for i, r in regions:
                    s = slice((i + 1) * B, (i + 2) * B)
                    out[s] = out[s] + r.loras[name](module, x[s]) * k
                return out
            if x.dim() == 4:
                hw = tuple(output.shape[-2:])
                if self.grid(hw[0] * hw[1]) != hw:
                    return output
                m = self.masks(hw[0], hw[1], output.device, output.dtype)
                for i, r in regions:
                    output = output + r.loras[name](module, x) * (m[i] * k)[None, None]
                return output
            if x.dim() == 3:
                hw = self.grid(x.shape[1])
                if hw is None or output.shape[1] != x.shape[1]:
                    return output
                m = self.masks(hw[0], hw[1], output.device, output.dtype).flatten(1)
                for i, r in regions:
                    output = output + r.loras[name](module, x) * (m[i] * k)[None, :, None]
                return output
            return output  # no image positions (e.g. time embedding): left alone

        return hook


# ------------------------------------------------------------------ masks
def _profile(lo, hi, n, sigma, view):
    """Soft 0..1 profile of the interval [lo, hi] over n cells. `view` = (start,
    end) of the picture those cells show. A side on the picture's border does not
    fade out, or the border would fall back to the scene."""
    a, b = view
    x = a + (torch.arange(n, dtype=torch.float32) + 0.5) / n * (b - a)
    s = max(sigma, 0.25 * (b - a) / n) * math.sqrt(2)
    left = torch.ones(n) if lo <= 0.005 else 0.5 * (1 + torch.erf((x - lo) / s))
    right = torch.ones(n) if hi >= 0.995 else 0.5 * (1 + torch.erf((hi - x) / s))
    return (left * right).clamp(0, 1)


def box_masks(boxes, size, feather=(0.0, 0.0), view=(0.0, 0.0, 1.0, 1.0)):
    """Float masks (H, W) for boxes (x, y, w, h) in fractions of the picture,
    back to front: a box in front takes the area it shares with those behind.
    `feather` = edge softness as a fraction of the width and height."""
    W, H = size
    out = []
    for x, y, w, h in boxes:
        px = _profile(x, x + w, W, feather[0] / 2, (view[0], view[2]))
        py = _profile(y, y + h, H, feather[1] / 2, (view[1], view[3]))
        m = py[:, None] * px[None, :]
        out = [o * (1 - m) for o in out]
        out.append(m)
    return out


class Sum:
    """Several LoRAs on the same layer."""

    def __init__(self, parts):
        self.parts = parts

    def __call__(self, module, x):
        out = self.parts[0](module, x)
        for d in self.parts[1:]:
            out = out + d(module, x)
        return out


def layer_delta(adapter, weight_shape, strength):
    """LayerDelta for a host LoRA patch (comfy weight adapter or old tuple)."""
    v = getattr(adapter, "weights", None)
    kind = type(adapter).__name__
    if v is None and isinstance(adapter, tuple) and len(adapter) == 2 and isinstance(adapter[0], str):
        kind, v = adapter
        kind = "LoRAAdapter" if kind == "lora" else kind
    if kind == "LoRAAdapter" and v is not None and v[3] is None and v[4] is None and (len(v) < 6 or v[5] is None):
        up, down, alpha = v[0], v[1], v[2]
        scale = strength * ((float(alpha) / down.shape[0]) if alpha is not None else 1.0)
        if len(weight_shape) == 4:
            up = up.reshape(up.shape[0], up.shape[1], 1, 1) if up.dim() == 2 else up
            down = down.reshape(down.shape[0], down.shape[1], 1, 1) if down.dim() == 2 else down
        elif up.dim() == 4:  # linear layer stored as 1x1 conv
            up, down = up.flatten(1), down.flatten(1)
        return LayerDelta(scale, down=down, up=up)
    if hasattr(adapter, "calculate_weight"):
        zero = torch.zeros(weight_shape, dtype=torch.float32)
        full = adapter.calculate_weight(zero, "", strength, 1.0, None, lambda a: a)
        return LayerDelta(1.0, full=full)
    return None

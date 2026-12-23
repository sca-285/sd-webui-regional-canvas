"""Layered prompts and LoRAs in one UNet pass (SD1 / SDXL).

A picture is a stack of layers, each with its own area:
  whole picture   LoRAs everywhere (style, light, time of day)
  background      everything outside the regions
  regions         people, objects or areas
  interactions    what two or more regions do together, laid over their members

Prompts (attention couple): in every cross-attention layer the image tokens
attend to the main prompt and to each layer's prompt as extra batch groups; the
outputs are blended with each layer's area.

LoRAs are never merged into the model weights. Each patched layer gets a forward
hook that adds the LoRA's output times its layer's area (image layers) or only in
that layer's attention group (cross-attention projections). Every LoRA has its
own share of the steps.

Final steps: from `until` on, a layer eases off (prompt to 0, LoRAs to
`final_lora`) so the main prompt evens out light and seams.

Torch only; everything that touches the WebUI is in host.py.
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
    """One layer. `mask` (H, W) at latent size is where its LoRAs act; `weight`
    (H, W) is its share of the cross-attention. `context` / `negative` are (1, T, C)
    or None (then the main prompt's). `loras` = {module name: [(delta, from, to)]}
    with from / to in shares of the steps. `everywhere`: a whole-picture layer,
    with no attention group of its own."""

    def __init__(self, name, mask, weight=None, context=None, negative=None, loras=None, until=0.75, final_lora=0.35, everywhere=False):
        self.name = name
        self.mask = mask
        self.weight = mask if weight is None else weight
        self.context, self.negative = context, negative
        self.loras = loras or {}
        self.until, self.final_lora = until, final_lora
        self.everywhere = everywhere

    def ease(self, t, final):
        """1 until `until`, then linearly down to `final` at the last step."""
        if self.everywhere or t <= self.until or self.until >= 1:
            return 1.0
        return 1.0 + (final - 1.0) * min(1.0, (t - self.until) / (1 - self.until))


class LayerDelta:
    """Output of one LoRA on one layer: low rank (down, up) or a full weight delta."""

    def __init__(self, scale, down=None, up=None, full=None):
        self.scale = scale
        self.down, self.up, self.full = down, up, full
        self._cache = {}

    def fits(self, shape):
        """Whether it matches a weight of this shape (a LoRA of another model may
        share layer names, not sizes)."""
        if self.full is not None:
            return tuple(self.full.shape) == tuple(shape)
        return self.up.shape[0] == shape[0] and self.down.shape[1] == shape[1] and self.up.shape[1] == self.down.shape[0]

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

    def __init__(self, regions, scene=None, progress=None):
        self.groups = [r for r in regions if not r.everywhere]
        self.regions = self.groups + [r for r in regions if r.everywhere]
        self.scene = scene  # main prompt re-encoded with the whole-picture LoRAs, or None
        self.progress = progress or (lambda: 0.0)
        self.latent_hw = None
        self._maps = {}
        self._batch = None
        self.hooks = []

    # ---------------------------------------------------------------- areas
    def grid(self, tokens):
        """(h, w) of an image layer with `tokens` positions at this latent size."""
        H, W = self.latent_hw
        for k in range(6):
            h, w = math.ceil(H / 2 ** k), math.ceil(W / 2 ** k)
            if h * w == tokens:
                return h, w
        return None

    def maps(self, kind, h, w, device, dtype):
        """`mask` or `weight` of every layer, (N, h, w)."""
        key = (kind, h, w, device, dtype)
        m = self._maps.get(key)
        if m is None:
            m = torch.stack([getattr(r, kind).float() for r in self.regions])[:, None]
            m = F.interpolate(m, size=(h, w), mode="area") if h <= m.shape[-2] else F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)
            m = m[:, 0].clamp(0, 1).to(device=device, dtype=dtype)
            self._maps[key] = m
        return m

    def weights(self, h, w, device, dtype):
        """Blend weights (1 + groups, h*w): the main prompt first."""
        t = float(self.progress())
        n = len(self.groups)
        ease = torch.tensor([r.ease(t, 0.0) for r in self.groups], device=device, dtype=dtype)
        m = self.maps("weight", h, w, device, dtype)[:n].flatten(1) * ease[:, None]
        return torch.cat([(1 - m.sum(0, keepdim=True)).clamp(min=0), m], 0)

    # ---------------------------------------------------- attention couple
    def attn2_patch(self, n, context, value, extra_options):
        self._batch = None
        if self.latent_hw is None or self.grid(n.shape[1]) is None:
            return n, context, value
        B, G = n.shape[0], 1 + len(self.groups)
        cou = extra_options.get("cond_or_uncond") or [0]
        chunk = B // len(cou) if B % len(cou) == 0 else B
        is_cond = torch.zeros(B, dtype=torch.bool)
        for i, c in enumerate(cou):
            if c == 0:
                is_cond[i * chunk:(i + 1) * chunk] = True
        L = context.shape[1]
        for c in [self.scene] + [c for r in self.groups for c in (r.context, r.negative)]:
            if c is not None:
                L = lcm(L, c.shape[1])
        if L > 77 * 64:  # absurd lengths: skip the couple rather than blow up memory
            return n, context, value
        is_cond = is_cond.to(context.device)[:, None, None]
        own = tile_tokens(context, L)

        def pick(c, rows, other):
            if c is None:
                return other
            return torch.where(rows, tile_tokens(c.to(device=context.device, dtype=context.dtype), L).expand(B, -1, -1), other)

        main = pick(self.scene, is_cond, own)
        ctx = torch.cat([main] + [pick(r.negative, ~is_cond, pick(r.context, is_cond, main)) for r in self.groups], 0)
        self._batch = (B, G)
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

    # --------------------------------------------------------------- LoRAs
    def install(self, modules):
        """Forward hooks on every layer a LoRA touches."""
        self.remove()
        for name in {n for r in self.regions for n in r.loras}:
            mod = modules.get(name)
            if mod is not None:
                self.hooks.append(mod.register_forward_hook(self._hook(name, bool(ATTN2_GROUP.search(name)))))
        return len(self.hooks)

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def _active(self, layers):
        """(index, layer, [deltas], strength) of the layers that act at this step."""
        t = float(self.progress())
        out = []
        for i, r, parts in layers:
            k = r.ease(t, r.final_lora)
            on = [d for d, lo, hi in parts if lo <= t + 1e-6 and (t < hi - 1e-6 or hi >= 1)]
            if on and k > 0:
                out.append((i, r, on, k))
        return out

    def _hook(self, name, group):
        layers = [(i, r, r.loras[name]) for i, r in enumerate(self.regions) if name in r.loras]

        def hook(module, inputs, output):
            if self.latent_hw is None or not inputs:
                return output
            x = inputs[0]
            active = self._active(layers)
            if not active:
                return output
            if group:
                if self._batch is None or output.shape[0] != self._batch[0] * self._batch[1]:
                    return output
                B = self._batch[0]
                out = output.clone()
                for i, r, deltas, k in active:
                    s = slice(None) if r.everywhere else slice((i + 1) * B, (i + 2) * B)
                    for d in deltas:
                        out[s] = out[s] + d(module, x[s]) * k
                return out
            if x.dim() == 4:
                hw = tuple(output.shape[-2:])
                if self.grid(hw[0] * hw[1]) != hw:
                    hw = None
                shape = (1, 1, *hw) if hw else None
            elif x.dim() == 3:
                hw = self.grid(x.shape[1]) if output.shape[1] == x.shape[1] else None
                shape = (1, -1, 1)
            else:
                hw = None  # no image positions (e.g. time embedding)
            for i, r, deltas, k in active:
                if r.everywhere:
                    area = k
                elif hw is None:
                    continue
                else:
                    area = self.maps("mask", *hw, output.device, output.dtype)[i].reshape(shape) * k
                for d in deltas:
                    output = output + d(module, x) * area
            return output

        return hook


# ------------------------------------------------------------------ areas
def _profile(lo, hi, n, sigma, view):
    """Soft 0..1 profile of the interval [lo, hi] over n cells. `view` = (start,
    end) of the picture those cells show. A side on the picture's border does not
    fade out, or the border would fall back to the main prompt."""
    a, b = view
    x = a + (torch.arange(n, dtype=torch.float32) + 0.5) / n * (b - a)
    s = max(sigma, 0.25 * (b - a) / n) * math.sqrt(2)
    left = torch.ones(n) if lo <= 0.005 else 0.5 * (1 + torch.erf((x - lo) / s))
    right = torch.ones(n) if hi >= 0.995 else 0.5 * (1 + torch.erf((hi - x) / s))
    return (left * right).clamp(0, 1)


def _blur(m, sx, sy):
    """Gaussian blur of (H, W), sigmas in cells; the border is repeated."""
    for sigma, dim in ((sx, 1), (sy, 0)):
        if sigma < 0.3:
            continue
        size = m.shape[dim]
        r = min(int(math.ceil(3 * sigma)), size - 1)
        if r < 1:
            continue
        k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float32) / sigma) ** 2)
        k = k / k.sum()
        t = m if dim == 1 else m.T
        t = F.conv1d(F.pad(t[:, None], (r, r), mode="replicate"), k[None, None])[:, 0]
        m = t if dim == 1 else t.T
    return m


def decode_paint(text):
    """Hand-painted shape: "cols,rows,runs" with run lengths in base 36, joined by
    dots, that start with an empty run. (rows, cols) of 0 / 1, or None."""
    try:
        cols, rows, runs = str(text).split(",", 2)
        cols, rows = int(cols), int(rows)
        if not (0 < cols <= 256 and 0 < rows <= 256):
            return None
        flat, pos, on = torch.zeros(cols * rows), 0, False
        for r in runs.split("."):
            r = int(r, 36)
            if on:
                flat[pos:pos + r] = 1
            pos, on = pos + r, not on
            if pos >= cols * rows:
                break
        return flat.view(rows, cols)
    except ValueError:
        return None


def area(box, size, shape="box", paint=None, feather=(0.0, 0.0), view=(0.0, 0.0, 1.0, 1.0)):
    """Soft area (H, W) of a box, ellipse or painted shape. `box` = (x, y, w, h) in
    fractions of the picture, `feather` = edge softness in the same unit."""
    W, H = size
    x, y, w, h = box
    if shape == "paint" and paint is None:
        shape = "box"
    if shape == "box":
        return _profile(y, y + h, H, feather[1] / 2, (view[1], view[3]))[:, None] * _profile(x, x + w, W, feather[0] / 2, (view[0], view[2]))[None]
    S = 4  # supersampling
    u = (view[0] + (torch.arange(W * S) + 0.5) / (W * S) * (view[2] - view[0]) - x) / w
    v = (view[1] + (torch.arange(H * S) + 0.5) / (H * S) * (view[3] - view[1]) - y) / h
    if shape == "ellipse":
        m = ((2 * u - 1)[None] ** 2 + (2 * v - 1)[:, None] ** 2 <= 1).float()
    else:
        rows, cols = paint.shape
        iu, iv = (u * cols).floor().long(), (v * rows).floor().long()
        m = paint[iv.clamp(0, rows - 1)][:, iu.clamp(0, cols - 1)]
        m = m * ((iu >= 0) & (iu < cols))[None] * ((iv >= 0) & (iv < rows))[:, None]
    m = F.avg_pool2d(m[None, None], S)[0, 0]
    return _blur(m, feather[0] / 2 / (view[2] - view[0]) * W, feather[1] / 2 / (view[3] - view[1]) * H).clamp(0, 1)


def link_box(boxes, where="around"):
    """Box of an interaction: around its members, or where they meet (their
    overlap, or the gap between them, with some room)."""
    x0, y0, x1, y1 = zip(*[(x, y, x + w, y + h) for x, y, w, h in boxes])
    if where != "meet":
        return min(x0), min(y0), max(x1) - min(x0), max(y1) - min(y0)
    out = []
    for lo, hi in ((max(x0), min(x1)), (max(y0), min(y1))):
        lo, hi = min(lo, hi) - 0.06, max(lo, hi) + 0.06
        out.append((max(0.0, lo), min(1.0, hi)))
    (a, b), (c, d) = out
    return a, c, b - a, d - c


def stack(areas, linked=()):
    """Regions back to front: one in front takes the area it shares with those
    behind, unless both belong to one interaction (then they share it). Returns
    the areas and what is left over for the background."""
    out = []
    for i, m in enumerate(areas):
        out = [o if frozenset((j, i)) in linked else o * (1 - m) for j, o in enumerate(out)] + [m]
    if not out:
        return [], None
    total = torch.stack(out).sum(0)
    return [o / total.clamp(min=1.0) for o in out], (1 - total).clamp(min=0)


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

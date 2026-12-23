"""The whole script on the WebUI's own UNet class, sampler code and LoRA loader.

    cd <webui root>; <that webui's python> <this extension>/tests/test_in_host.py

No checkpoint needed: the UNet is tiny and has random weights. Text encoding is
stubbed; everything else (LoRA file, key mapping, attention patches, hooks) is real.
"""
import importlib.util
import json
import pathlib
import sys
import tempfile
import types
import uuid

EXT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(EXT / "tests"), str(EXT)]
from _boot import KIND  # noqa: E402  (boots the WebUI)

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

torch.set_num_threads(1)
torch.manual_seed(0)
fails = []


def ok(name, cond, extra=""):
    print(("PASS  " if cond else "FAIL  ") + name + (f"   {extra}" if extra != "" else ""), flush=True)
    if not cond:
        fails.append(name)


CTX = 32
CFG = dict(in_channels=4, model_channels=32, out_channels=4, num_res_blocks=1, channel_mult=(1, 2), num_head_channels=16,
           use_spatial_transformer=True, transformer_depth=[1, 1], transformer_depth_output=[1, 1, 1, 1],
           transformer_depth_middle=1, context_dim=CTX, use_linear_in_transformer=True)
if KIND == "reforge":
    from comfy.ldm.modules.diffusionmodules.openaimodel import UNetModel
    import comfy.ops
    from comfy import samplers as rs
    from modules_forge.forge_sampler import cond_from_a1111_to_patched_ldm
    from modules_forge.unet_patcher import UnetPatcher
    dm = UNetModel(image_size=16, operations=comfy.ops.disable_weight_init, **CFG)

    def conds(t):  # the sampler adds the ids before sampling_function
        return [{**c, "uuid": uuid.uuid4()} for c in cond_from_a1111_to_patched_ldm(t)]
else:
    from backend.nn.unet import IntegratedUNet2DConditionModel
    from backend.patcher.unet import UnetPatcher
    from backend.sampling import sampling_function as sf
    from backend.sampling.condition import compile_conditions as conds
    dm = IntegratedUNet2DConditionModel(**CFG)
for n, prm in dm.named_parameters():
    torch.nn.init.normal_(prm, std=0.5 if "attn2" in n else 0.12 if "attn" in n or "proj" in n else 0.06)
dm.eval()
if KIND == "neo":
    dm.config = {**CFG, "num_res_blocks": [1, 1]}  # the loader sets it; the LoRA key map reads it


class Model(torch.nn.Module):
    """Stands in for the WebUI's model wrapper."""

    def __init__(self):
        super().__init__()
        self.diffusion_model = dm
        self.model_config = types.SimpleNamespace(unet_config={**CFG, "num_res_blocks": [1, 1]})
        self.passes = 0

    def apply_model(self, x, t, c_crossattn=None, transformer_options={}, **kw):
        self.passes += 1
        return x - 0.5 * dm(x, timesteps=t, context=c_crossattn, transformer_options=transformer_options)

    def memory_required(self, shape, **kw):
        return 0

    def extra_conds_shapes(self, **kw):
        return {}

    def model_dtype(self):
        return torch.float32


model = Model()
model.config = types.SimpleNamespace(huggingface_repo="stabilityai/stable-diffusion-xl-base-1.0")  # Neo checks its type for other model families
cpu = torch.device("cpu")
base = UnetPatcher(model, load_device=cpu, offload_device=cpu, **({"current_device": cpu} if KIND == "neo" else {}))
object.__setattr__(model, "current_patcher", base)

# ------------------------------------------------ a LoRA file on real key names
names = [n for n, m in dm.named_modules() if isinstance(m, torch.nn.Linear) and ("attn" in n or "ff.net" in n)]
tmp = pathlib.Path(tempfile.mkdtemp())


def make_lora(file, seed, layers=names, conv=True):
    g = torch.Generator().manual_seed(seed)
    sd = {}
    mods = dict(dm.named_modules())
    for n in list(layers) + ([k for k, m in mods.items() if k.endswith("proj_in")] if conv else []):
        w = mods[n].weight
        k = "lora_unet_" + n.replace(".", "_")
        sd[k + ".lora_down.weight"] = torch.randn(4, w.shape[1], generator=g) * 0.2
        sd[k + ".lora_up.weight"] = torch.randn(w.shape[0], 4, generator=g) * 0.2
        sd[k + ".alpha"] = torch.tensor(2.0)
    save_file(sd, str(tmp / f"{file}.safetensors"))


make_lora("knight", 1)
make_lora("witch", 2)
save_file({"lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight": torch.zeros(4, 8),
           "lora_unet_double_blocks_0_img_attn_qkv.lora_up.weight": torch.zeros(8, 4)}, str(tmp / "flux_one.safetensors"))

from modules import shared  # noqa: E402
from modules.processing import create_infotext  # noqa: E402,F401
from lib_regional_canvas import host, regional  # noqa: E402

spec = importlib.util.spec_from_file_location("regional_canvas_script", EXT / "scripts" / "regional_canvas.py")
script_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script_mod)
script = script_mod.RegionalCanvasScript()

ctx_of = {}


def fake_encode(p, text, loras):
    encoded.append((text, loras))
    return ctx_of.setdefault(text, torch.randn(1, 77, CTX, generator=torch.Generator().manual_seed(len(ctx_of) + 9)))


encoded = []
host.encode = fake_encode
host.find_lora = lambda n: str(tmp / f"{n}.safetensors") if (tmp / f"{n}.safetensors").exists() else None

B, H, W = 2, 16, 24
x = torch.randn(B, 4, H, W)
sigma = torch.tensor([2.0] * B)
pos, neg = torch.randn(B, 77, CTX), torch.randn(B, 77, CTX)
ctx_of["scene"] = pos[:1]


def predict(patcher, c, cfg=1.0):
    o = patcher.model_options
    if KIND == "reforge":
        return rs.sampling_function(model, x, sigma, conds(neg), conds(c), cfg, o, seed=0)
    return sf.sampling_function_inner(model, x, sigma, conds(neg), conds(c), cfg, o, 0)


def region(x_, y, w, h, prompt="", loras=(), name="r"):
    return dict(name=name, x=x_, y=y, w=w, h=h, prompt=prompt, loras=[{"n": n, "w": s} for n, s in loras])


def run(regions, cfg=1.0, active=True, step=0, until=1.0, end=1.0, feather=0, c=pos, more=None, **kw):
    shared.state.sampling_steps, shared.state.sampling_step = 20, step
    p = types.SimpleNamespace(sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=base, clip=None)), width=W * 8, height=H * 8,
                              prompt="scene", prompts=["scene"] * B, negative_prompt="bad", steps=20, extra_generation_params={}, is_hr_pass=False, **kw)
    script.process(p, json.dumps(dict(on=True, until=until, end=end, feather=feather, regions=regions, **(more or {}))))
    script.process_before_every_sampling(p=p, x=x, noise=x, c=None, uc=None)
    if active != bool(p._regional_canvas["active"]):
        fails.append("active state")
        print("FAIL  expected active =", active)
    model.passes = 0
    out = predict(p.sd_model.forge_objects.unet, c, cfg)
    p.n_passes = model.passes
    script.postprocess_batch(p)
    script.postprocess(p, None)
    return out, p


def merged(files, c, cfg=1.0):
    """Reference: the LoRA merged into the weights by hand, plain UNet."""
    mods, saved = dict(dm.named_modules()), {}
    from safetensors.torch import load_file
    for f, s in files:
        sd = load_file(str(tmp / f"{f}.safetensors"))
        for n in mods:
            k = "lora_unet_" + n.replace(".", "_")
            if k + ".alpha" in sd:
                m = mods[n]
                saved.setdefault(n, m.weight.data.clone())
                m.weight.data += s * (2.0 / 4) * sd[k + ".lora_up.weight"] @ sd[k + ".lora_down.weight"]
    try:
        return predict(base, c, cfg)
    finally:
        for n, w in saved.items():
            mods[n].weight.data = w


def err(a, b):
    return (a - b).abs().max().item()


# ------------------------------------------------ text encoder part of a LoRA
import networks  # noqa: E402  (the WebUI's own Lora extension)


def text_encoder():
    lin = torch.nn.Linear(8, 8)
    tree = lin
    for part in reversed("transformer.text_model.encoder.layers.0.self_attn.q_proj".split(".")):
        m = torch.nn.Module()
        m.add_module(part, tree)
        tree = m
    if KIND == "neo":
        from backend.patcher.clip import CLIP
        return CLIP({"clip_l": tree}, {})
    from comfy.sd import CLIP
    from comfy.model_patcher import ModelPatcher
    c = CLIP(no_init=True)
    c.cond_stage_model = torch.nn.Module()
    c.cond_stage_model.add_module("clip_l", tree)
    c.patcher = ModelPatcher(c.cond_stage_model, cpu, cpu)
    c.tokenizer = c.layer_idx = None
    c.tokenizer_metadata = {}
    c.use_clip_schedule, c.apply_hooks_to_conds, c.tokenizer_options = False, None, {}
    return c


def te_file(file, unet_layers):
    k = "lora_te1_text_model_encoder_layers_0_self_attn_q_proj"
    sd = {k + ".lora_down.weight": torch.ones(2, 8), k + ".lora_up.weight": torch.ones(8, 2)}
    for n in unet_layers:
        sd["lora_unet_" + n.replace(".", "_") + ".lora_down.weight"] = torch.ones(2, 8)
        sd["lora_unet_" + n.replace(".", "_") + ".lora_up.weight"] = torch.ones(8, 2)
    save_file(sd, str(tmp / f"{file}.safetensors"))
    return str(tmp / f"{file}.safetensors")


te_clip = text_encoder()
got = host.with_te_loras(te_clip, [(te_file("te", names), 0.7)])
ok("text encoder part of a LoRA with many UNet layers is applied", got is not te_clip and len(got.patcher.patches) == 1 and not te_clip.patcher.patches, len(got.patcher.patches))
ok("te strength 0 leaves the text encoder alone", host.with_te_loras(te_clip, [(te_file("te", names), 0)]) is te_clip)

with torch.no_grad():
    plain = predict(base, pos)
    full = (0, 0, 1, 1)
    out, p = run([region(*full, prompt="red armor")])
    red = ctx_of["scene, red armor"].expand(B, -1, -1)
    ref = predict(base, red)
    ok("full-frame region == its prompt alone", err(out, ref) < 1e-4 < err(out, plain), f"error {err(out, ref):.1e}, effect {err(ref, plain):.1e}")

    out, _ = run([region(*full, prompt="red armor", loras=[("knight", 0.8)])])
    ref = merged([("knight", 0.8)], red)
    ok("full-frame region LoRA == the LoRA merged into the model", err(out, ref) < 1e-3 * err(ref, predict(base, red)) + 1e-5, f"error {err(out, ref):.1e}")

    out, _ = run([region(*full, prompt="red armor", loras=[("knight", 0.8), ("witch", 0.5)])])
    ref = merged([("knight", 0.8), ("witch", 0.5)], red)
    ok("two LoRAs in one region add up", err(out, ref) < 1e-3 * err(ref, plain) + 1e-5, f"error {err(out, ref):.1e}")

    # one LoRA only reaches its own side: compare against the same split without it
    both = [region(0, 0, .5, 1, "red armor", name="L"), region(.5, 0, .5, 1, "blue robe", name="R")]
    none, _ = run(both)
    withl = [dict(both[0], loras=[{"n": "knight", "w": .8}]), both[1]]
    out, p = run(withl, cfg=5.0)
    ok("one model pass for all regions", p.n_passes == 1, p.n_passes)

    uncond_only = predict(base, neg, 1.0)
    out2, _ = run(withl, c=pos, cfg=0.0)
    ref2 = predict(base, pos, 0.0)
    ok("sanity: CFG 0 returns the negative prediction", err(ref2, uncond_only) < 1e-4)

    out, _ = run([region(*full, prompt="red armor", loras=[("knight", 0.8)])], step=20, until=0.5, end=0.0)
    ok("last step at 0 / 0 == the main prompt alone", err(out, plain) < 1e-4, f"error {err(out, plain):.1e}")
    a, _ = run([region(*full, prompt="red armor", loras=[("knight", 0.8)])], step=9, until=0.5, end=0.0)
    b, _ = run([region(*full, prompt="red armor", loras=[("knight", 0.8)])])
    ok("before `until` nothing eases off", err(a, b) < 1e-6)

    # the LoRA term itself, layer by layer
    size = (W, H)
    whole, left, right = (0, 0, 1, 1), (0, 0, .5, 1), (.25, 0, .75, 1)
    m, rest = regional.stack([regional.area(left, size), regional.area(right, size)])
    ok("front region takes the shared area", m[0][:, W // 4 + 1:].max() < 0.02 and m[1][:, W // 4 + 1:].min() > 0.98 and m[0][:, :W // 4 - 1].min() > 0.98 and rest.max() < .6)
    m, _ = regional.stack([regional.area(left, size), regional.area(right, size)], {frozenset((0, 1))})
    ok("members of an interaction share it evenly", abs(m[0][8, 9] - .5) < .02 and abs(m[1][8, 9] - .5) < .02 and m[0][8, 0] > .98)
    ok("no fade at the picture's border", all(regional.area(whole, size, k, torch.ones(4, 4), (.2, .2)).min() > .999 for k in ("box", "paint")))
    ok("\"Only masked\" crop inside a region is all region", all(regional.area((.5, 0, .5, 1), size, k, torch.ones(4, 4), view=(.5, 0, 1, 1))[:, 1:].min() > .97 for k in ("box", "paint")))
    e = regional.area((.25, .25, .5, .5), size, "ellipse")
    ok("ellipse covers pi / 4 of its box", abs(e.sum() / (W * H * .25) - .785) < .03 and e[8, 12] == 1 and e[4, 6] < .5, float(e.sum()))
    pm = regional.decode_paint("4,2,1.2.2.1.2")
    ok("painted shape decodes", pm.tolist() == [[0, 1, 1, 0], [0, 1, 0, 0]], pm.tolist())
    a_ = regional.area((.5, 0, .5, 1), size, "paint", pm)
    ok("painted shape lands in its box", a_[2, 16] == 1 and a_[2, 13] == 0 and a_[12, 19] == 0 and a_[:, :12].max() == 0)
    ok("bad painted shapes don't break", all(regional.decode_paint(t) is None for t in ("", "x", "4,2", "0,0,1", "4,2,1.!")))
    around = regional.link_box([(.1, .2, .2, .6), (.6, .1, .3, .5)])
    ok("interaction area: around its members", all(abs(g - want) < 1e-6 for g, want in zip(around, (.1, .1, .8, .7))), around)
    gx, gy, gw, gh = regional.link_box([(.1, .2, .2, .6), (.6, .1, .3, .5)], "meet")
    ok("interaction area: the gap where they meet", abs(gx - .24) < 1e-6 and abs(gx + gw - .66) < 1e-6 and abs(gy - .14) < 1e-6 and abs(gy + gh - .66) < 1e-6)

    layer = next(n for n in names if n.endswith("attn1.to_q"))
    mod = dict(dm.named_modules())[layer]
    grabbed = {}

    def grab(tag):
        def fn(module, i, o):
            grabbed.setdefault(tag, (i[0].detach().clone(), o.detach().clone()))
        return fn
    parts = {k: [(d, 0, 1)] for k, d in host.lora_deltas(base, host.read_lora(str(tmp / "knight.safetensors")), .8, host.unet_modules(base)).items()}
    c = regional.Couple([regional.Region("r", regional.area(left, size), context=pos[:1], loras=parts, until=1.0)])
    c.latent_hw = (H, W)
    n_hooks = c.install(host.unet_modules(base))
    ok("hooks land on every layer of the LoRA", n_hooks == len(names) + sum(k.endswith("proj_in") for k, _ in dm.named_modules()), n_hooks)
    h1 = mod.register_forward_hook(grab("in"))
    predict(base, pos)
    h1.remove()
    c.remove()
    xi, yo = grabbed["in"]
    d = (yo - mod(xi)).abs().amax((0, 2)).view(*c.grid(xi.shape[1]))
    half = d.shape[1] // 2
    ok("LoRA adds nothing outside its region", d[:, half + 1:].max() == 0 or d[:, half + 1:].max() < 1e-3 * d[:, :half - 1].max(), f"in {d[:, :half - 1].max():.2e}, out {d[:, half + 1:].max():.2e}")

    # negative prompt: only touched by image-layer LoRAs, never by region prompts
    out, _ = run(both, cfg=0.0)
    ok("region prompts leave the negative prediction alone", err(out, uncond_only) < 1e-4, f"{err(out, uncond_only):.1e}")

    # ---- layers
    def lora(n, w=.8, a=0, b=1):
        return dict(n=n, w=w, a=a, b=b)
    knight = merged([("knight", .8)], pos)
    out, _ = run([], more=dict(whole=dict(loras=[lora("knight")])))
    ok("whole-picture LoRA == the LoRA merged into the model, no regions needed", err(out, knight) < 1e-3 * err(knight, plain) + 1e-5, f"error {err(out, knight):.1e}, effect {err(knight, plain):.1e}")
    out, _ = run([], more=dict(whole=dict(loras=[lora("knight")])), cfg=0.0)
    ref = merged([("knight", .8)], pos, 0.0)
    ok("whole-picture LoRA reaches the negative prediction too", err(out, ref) < 1e-3 * err(ref, uncond_only) + 1e-5)
    out, _ = run(both, more=dict(whole=dict(loras=[lora("knight")])))
    saved = {n: m_.weight.data.clone() for n, m_ in dm.named_modules() if n in names or n.endswith("proj_in")}
    for n, d in host.lora_deltas(base, host.read_lora(str(tmp / "knight.safetensors")), .8, host.unet_modules(base)).items():
        m_ = dict(dm.named_modules())[n[len("diffusion_model."):]]
        m_.weight.data += d.scale * (d.up.flatten(1) @ d.down.flatten(1)).view_as(m_.weight)
    ref, _ = run(both)
    for n, w_ in saved.items():
        dict(dm.named_modules())[n].weight.data = w_
    ok("whole-picture LoRA under regions == regions on the merged model", err(out, ref) < 1e-3 * err(ref, none) + 1e-5, f"error {err(out, ref):.1e}, effect {err(ref, none):.1e}")

    early = dict(whole=dict(loras=[lora("knight", b=.5)]))
    ok("a LoRA for the first half: on at step 9, off at step 10 of 20", err(run([], more=early, step=9)[0], knight) < 1e-4 and err(run([], more=early, step=10)[0], plain) == 0)
    late = dict(whole=dict(loras=[lora("knight", a=.5)]))
    ok("a LoRA for the second half: the other way round", err(run([], more=late, step=9)[0], plain) == 0 and err(run([], more=late, step=19)[0], knight) < 1e-4)

    out, _ = run([], more=dict(bg=dict(prompt="red armor")))
    ok("background alone fills the picture", err(out, predict(base, red)) < 1e-4)
    out, _ = run([region(*full, prompt="blue robe")], more=dict(bg=dict(prompt="red armor")))
    blue = ctx_of["scene, blue robe"].expand(B, -1, -1)
    ok("background stops at a region that covers it", err(out, predict(base, blue)) < 1e-4)

    two = [dict(region(0, 0, .5, 1, "red armor", name="L"), id="l"), dict(region(.5, 0, .5, 1, "blue robe", name="R"), id="r")]
    link = dict(of=["l", "r"], area="around", s=1.0, prompt="holding hands")
    out, p = run(two, more=dict(links=[link]))
    hands = ctx_of["scene, holding hands"].expand(B, -1, -1)
    ok("interaction at full strength around both == its prompt alone", err(out, predict(base, hands)) < 1e-4 and p.n_passes == 1)
    apart = [dict(two[0], w=.4), dict(two[1], x=.6, w=.4)]
    zero, _ = run(apart, more=dict(links=[dict(link, s=0.0)]))
    ok("interaction at strength 0 == without it", err(zero, run(apart)[0]) < 1e-4)
    half_, _ = run(two, more=dict(links=[dict(link, s=.5)]))
    ok("in between it does both", err(half_, none) > 1e-3 and err(half_, out) > 1e-3)
    out, _ = run(two, more=dict(links=[dict(link, of=["l", "gone"])]))
    ok("an interaction without its members is dropped", err(out, none) == 0)
    out, _ = run([dict(region(0, 0, 1, 1), id="l"), dict(region(0, 0, 1, 1), id="r")], more=dict(links=[link]))
    ok("members need no prompt or LoRA of their own", err(out, predict(base, hands)) < 1e-4)

    out, _ = run([dict(region(*full, prompt="red armor"), neg="hat")], cfg=0.0)
    badhat = ctx_of["bad, hat"].expand(B, -1, -1)
    ok("a region's own negative prompt reaches only the negative prediction", err(out, predict(base, badhat)) < 1e-4)
    out, _ = run([dict(region(*full, prompt="red armor"), neg="hat")])
    ok("... and leaves the positive one alone", err(out, predict(base, red)) < 1e-4)
    out, _ = run([dict(region(*full, prompt="red armor"), s=0)], cfg=1.0)
    ok("region prompt strength 0 == the main prompt", err(out, plain) < 1e-4)
    out, _ = run([dict(region(*full, prompt="red armor"), hide=True), region(*full, prompt="blue robe")])
    ok("a hidden region is left out", err(out, predict(base, blue)) < 1e-4)
    out, _ = run([dict(region(*full, prompt="red armor"), blend="soft"), ], step=14, until=1.0)
    ok("a region can ease off on its own schedule", err(out, predict(base, red)) > 1e-4)

    te_only = te_file("te_light", names[:1])
    encoded.clear()
    run([region(*full, prompt="red armor")], more=dict(whole=dict(loras=[lora("te_light", .6)])))
    ok("whole-picture LoRA's text encoder part reaches the main prompt and the regions", [e for e in encoded] == [("scene", [(te_only, .6)]), ("scene, red armor", [(te_only, .6)])], encoded)

    # nothing left behind
    ok("no hooks left after a generation", not any(m._forward_hooks for m in dm.modules()) and not script_mod._ACTIVE)
    ok("the plain model is unchanged", err(predict(base, pos), plain) == 0)
    out, _ = run([region(*full, prompt="red armor", loras=[("flux_one", 1.0), ("missing", 1.0)])])
    ok("a LoRA whose layers have other sizes is skipped", host.lora_deltas(base, host.read_lora(te_file("te", names)), 1, host.unet_modules(base)) == {})
    ok("LoRAs that don't fit or are missing are skipped, the prompt still works", err(out, predict(base, red)) < 1e-4)
    out, p = run([region(*full, prompt="red armor")], active=False, _marionette_cast={"characters": [1]})
    ok("pauses when Marionette Cast is active", err(out, plain) == 0)
    encoded.clear()
    run([region(*full, prompt="[cat:red armor:0.5] <lora:witch:0.4>")])
    ok("typed <lora:> and prompt editing in a region prompt", encoded and encoded[0][0] == "scene, red armor" and encoded[0][1] == [(str(tmp / "witch.safetensors"), .4)], encoded[:1])

    # PNG info
    _, p = run([dict(id="a", shape="paint", m="4,2,1.2.2.1.2", s=.5, f=8, blend="strict", c=2, **region(.1, .1, .3, .8, 'say "hi", {ok}: a\nb', [("knight", .8)], name="Kỵ sĩ"))], more=dict(bg=dict(prompt="đêm", loras=[lora("witch", b=.4)])))
    from modules.infotext_utils import parse_generation_parameters, quote
    text = "a cat\nNegative prompt: dog\nSteps: 20, " + ", ".join(f"{k}: {quote(v)}" for k, v in p.extra_generation_params.items()) + ", Seed: 1"
    back = parse_generation_parameters(text).get("Regional Canvas")
    ok("settings survive PNG info", script_mod.parse_state(back) == script_mod.parse_state(p.extra_generation_params["Regional Canvas"]), (back or "")[:80])
    ok("bad state text is ignored", all(script_mod.parse_state(t) is None for t in ("", None, "[]", "{", '{"on":true}', '{"on":true,"regions":[3]}')))

print(f"\n{KIND}: {'ALL PASS' if not fails else 'FAILED: ' + '; '.join(fails)}")
sys.exit(bool(fails))

# Regional Canvas

Draw regions on the picture and give each one its own prompt and LoRAs. No ratios to type, no `BREAK` keywords. For Forge Neo and reForge, txt2img and img2img. Works on its own; Marionette is not needed.

**Checkpoints:** SDXL and SD1. Flux is not supported yet: regions are skipped and only the main prompt is used.

<img src="docs/panel.webp" width="640" alt="Regional Canvas with two people, each with a prompt and a LoRA">

## Use

1. Open **Regional Canvas** under txt2img or img2img. Pick a layout to start from, press **+ Person**, **+ Object** or **+ Area**, or drag on the frame.
2. Select a layer in the list and write its prompt. LoRAs are optional in every layer. You can also type `<lora:name:0.8>` in a prompt.
3. Write the scene and quality tags in the main prompt as usual. It leads every region and fills everything that has no prompt of its own.
4. Generate. Settings are saved in the PNG info and come back with the paste button.

A tip: say how many people there are in the main prompt, such as "two women", so the picture has room for each region.

## Layers

| Layer | Acts on | Good for |
|---|---|---|
| Whole picture | everything | light, day or night, style, concept LoRAs |
| Background | everything outside the regions | scene and place, prompt or LoRA |
| Person, Object, Area | its own region | characters, outfits, things, a sky or a floor |
| Interaction | the regions you tick | hugging, holding, looking at: a prompt, a pose LoRA or both |

An interaction lies on top of its regions and shares them by its **Strength**, so each person keeps their own prompt and LoRA. It acts **around all of them** or only **where they meet**.

**Shapes and sizes.** Every region has its own size. Drag its edges and corners, type pixels, or use **Ellipse**, **Brush** and **Erase** for free shapes. The Box and Ellipse tools also draw on top of other regions.

**Per region:** prompt strength, edge softness, blend, negative prompt, order (the front one takes the shared area), hide, duplicate.

**Per LoRA:** weight, what it is for, and the steps it acts in. Choosing **Pose / action** sets 0 to 60% of the steps, so the pose is set early and leaves the details alone. You can change the steps afterwards. **Move to…** puts it in another layer.

**Save layout…** keeps all layers under a name in this browser.

## Blend back into one image

Regions stay apart until a share of the steps, then ease off so the main prompt evens out light and edges. A region can have its own setting.

| | Regions apart until | Region LoRAs at the last step |
|---|---|---|
| Soft | 55% | 20% |
| Balanced | 75% | 35% |
| Strict | 95% | 70% |

The **Steps** chart shows when each prompt and LoRA acts. Raise it when characters mix, lower it when seams show.

## Good to know

- Where two regions overlap, the one in front takes the shared area. An interaction lies over both of them.
- A region's LoRA adds nothing outside its region. Neighbours can still influence each other a little, because the model always sees the whole picture.
- The main negative prompt applies everywhere; a layer's own negative prompt is added to it there.
- Up to 8 regions and 6 interactions.
- In a batch, regions use the main prompt of the first image.
- "Only masked" inpainting: regions are matched to the crop. Draw them on the whole picture.
- It pauses when Marionette Cast or Forge Couple is active in the same generation, because they split the same layers. The console says so.
- Each layer with a prompt adds a cross-attention group, so generation gets a little slower per layer; the model still runs once per step.

## API

Pass one script argument, the panel's JSON:

```json
{"alwayson_scripts": {"Regional Canvas": {"args": ["{\"on\":true,\"until\":0.75,\"end\":0.35,\"feather\":24,\"regions\":[{\"name\":\"Knight\",\"x\":0.05,\"y\":0.1,\"w\":0.4,\"h\":0.85,\"prompt\":\"silver armor\",\"loras\":[{\"n\":\"my_lora\",\"w\":0.8}]}]}"]}}}
```

`x`, `y`, `w`, `h` are fractions of the picture; regions are listed back to front. Everything else is optional:

```
whole:   {loras}
bg:      {prompt, neg, loras}
regions: {id, name, kind, shape: box|ellipse, x, y, w, h, prompt, neg, s, f, blend: soft|balanced|strict, hide, loras}
links:   {name, of: [region ids], area: around|meet, s, prompt, neg, loras, hide}
loras:   {n: name, w: weight, a: from, b: to}   from and to are shares of the steps, 0 to 1
```

## Test

From a WebUI folder, with its Python: `python <this extension>/tests/test_in_host.py`. No checkpoint needed.

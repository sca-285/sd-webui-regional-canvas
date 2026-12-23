# Regional Canvas

Draw regions on the picture and give each one its own prompt and LoRAs. No ratios to type, no `BREAK` keywords. For Forge Neo and reForge, txt2img and img2img. Works on its own; Marionette is not needed.

**Checkpoints:** SDXL and SD1. Flux is not supported yet: regions are skipped and only the main prompt is used.

## Use

1. Open **Regional Canvas** under txt2img or img2img and drag on the frame to draw a region (or pick a layout). Drag a corner to resize it.
2. In the region's card, write its prompt and add LoRAs. You can also type `<lora:name:0.8>` in the prompt.
3. Write the scene, style and quality tags in the main prompt as usual. It leads every region and fills everything outside them. LoRAs in the main prompt apply to the whole picture.
4. Generate. Settings are saved in the PNG info and come back with the paste button.

A tip: say how many people there are in the main prompt, such as "two women", so the picture has room for each region.

## Blend back into one image

Regions stay apart until a share of the steps, then ease off so the main prompt evens out light and edges.

| | Regions apart until | Region LoRAs at the last step |
|---|---|---|
| Soft | 55% | 20% |
| Balanced | 75% | 35% |
| Strict | 95% | 70% |

Drag **Preview step** to see it. Raise it when characters mix, lower it when seams show.

## Good to know

- Where two regions overlap, the one in front takes the shared area (**To front**).
- A region's LoRA adds nothing outside its region. Neighbours can still influence each other a little, because the model always sees the whole picture.
- The negative prompt is shared by all regions.
- In a batch, regions use the main prompt of the first image.
- "Only masked" inpainting: regions are matched to the crop. Draw them on the whole picture.
- It pauses when Marionette Cast or Forge Couple is active in the same generation, because they split the same layers. The console says so.
- Each region adds a cross-attention group, so generation gets a little slower per region; the model still runs once per step.

## API

Pass one script argument, the panel's JSON:

```json
{"alwayson_scripts": {"Regional Canvas": {"args": ["{\"on\":true,\"until\":0.75,\"end\":0.35,\"feather\":24,\"regions\":[{\"name\":\"Knight\",\"x\":0.05,\"y\":0.1,\"w\":0.4,\"h\":0.85,\"prompt\":\"silver armor\",\"loras\":[{\"n\":\"my_lora\",\"w\":0.8}]}]}"]}}}
```

`x`, `y`, `w`, `h` are fractions of the picture; regions are listed back to front.

## Test

From a WebUI folder, with its Python: `python <this extension>/tests/test_in_host.py`. No checkpoint needed.

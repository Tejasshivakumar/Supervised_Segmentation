# CrackMark — Pipeline History

How this project got to where it is: every decision, problem, iteration, and why.

---

## Stage 1 — Starting Point: OpenCV-Only Tool

The original project (`Crack_Mark`, renamed to `Supervised_Segmentation`) was a pure OpenCV annotation tool with no deep learning.

### What it did

A hand-tuned image processing pipeline in `crack_segment.py`:

1. Load as grayscale (OpenCV, PIL fallback)
2. Denoise — `cv2.fastNlMeansDenoising` (h=10)
3. Remove uneven illumination — divide by Gaussian-blurred version (σ=100)
4. Gaussian top-hat at two scales (σ=8, σ=16) — isolates thin dark structures
5. Suppress bright regions (road markings, reflections) — dilated 31×31 rectangle
6. Hysteresis threshold — high = 30% of peak, low = 10%
7. Morphological closing disk(5) + fill holes ≤ 500px
8. Shape filter — keeps regions by eccentricity / solidity / area:
   - area ≥ 20,000 and solidity < 0.62
   - area ≥ 2,000 and eccentricity ≥ 0.92
   - area ≥ 400 and eccentricity ≥ 0.96
9. Mask out near-black pixels (gray < 15)

### Problems

- Hard-coded thresholds tuned empirically for one set of images
- Shape filter rejected valid cracks that didn't meet the geometric criteria
- Sensitivity slider only controlled the hysteresis high-threshold multiplier
- Missed faint cracks; produced false positives on road markings
- No learning — every image started from scratch

### What was kept

`crack_segment.py` functions `gaussian_tophat` and `remove_illumination` are still used by the server for pixel-fitting. The CLI batch processor is still available.

---

## Stage 2 — Replace OpenCV with a Trained Deep Learning Model

### The model

`HybridGraphUNet` from the GNN project at:
`/Users/tejasskamar/Practicum/PHASE 2/crack-topology-gnn/`

Architecture:
- **Encoder:** ResNet34d pretrained on ImageNet (`timm`, `features_only=True`) — 5 feature scales at strides 2, 4, 8, 16, 32
- **Bottleneck:** 2× `Grapher(k=9)` + 2× `FFN` — ViG-style graph neural network layers that model crack topology (connectivity, branching)
- **Decoder:** 4× UNet blocks (ConvTranspose2d + skip connections) + final Conv2d head
- **Output:** `[B, 2, H, W]` logits, class 1 = crack
- **Trained on:** DeepCrack dataset
- **Best checkpoint:** epoch=18, val crack-IoU = 0.7076

Why this model beats pure OpenCV:
- Pretrained ResNet34d already understands edges, textures, and curves from ImageNet
- GNN bottleneck captures crack topology — it understands that cracks are connected, elongated, branching
- Trained end-to-end on labeled crack data

### Checkpoint discovery issue

The user specified epoch=13 (`crack_iou=0.6746`). The epoch=13 folder existed but the `.ckpt` file inside was empty. The best available checkpoint was epoch=18 (`crack_iou=0.7076`). That was used instead.

### Loading quirk

The checkpoint was saved by PyTorch Lightning's `SegModule` which wraps the model as `self.model`. State dict keys have a `model.` prefix (`model.encoder.layer1.xxx`). The Lightning module also saves `criterion.*` keys. Loading:

```python
sd = ckpt['state_dict']
sd = {k[6:]: v for k, v in sd.items() if k.startswith('model.')}
model.load_state_dict(sd)
```

### Sensitivity slider repurposed

The slider now controls the **crack probability threshold** applied to the model's softmax output (not the hysteresis multiplier). Lower = more crack pixels pass through.

### Port issue

macOS AirPlay occupies port 5000. Server moved to **port 5001**.

---

## Stage 3 — Add Online Fine-Tuning

### Requirement

When the user saves a corrected mask, the model should learn from it — decoder updates, encoder stays stable.

### Implementation: `/finetune` endpoint

- Accepts: original image + corrected mask PNG
- Preprocesses: resize image to 512×512 + normalize; resize mask to 512×512 + threshold to 0/1
- Sets `MODEL.train()`, `MODEL.encoder.eval()` — encoder BN stats don't drift
- Adam optimizer with differential LR:
  - Encoder params: `lr × 0.1` (soft-frozen)
  - Decoder params: `lr × 1.0` (learns)
- Loss: `0.5 × FocalCE (crack_weight=10) + 0.5 × CrackDice` — same as original training
- Gradient clip 1.0, 5 steps per correction
- Saves `MODEL.state_dict()` to `crackmark_finetuned.pt`

### Why freeze encoder

The ResNet34d encoder holds ImageNet features. Fine-tuning it on a single sample causes catastrophic forgetting — features that generalize across all road images get overwritten with single-image-specific patterns. The decoder and GNN bottleneck are task-specific and benefit from corrections.

### UI flow

`doSave()` fires fine-tuning as **fire-and-forget** — `advance()` is called immediately. The user never waits. The model trains in the background while the next image loads. The `MODEL_LOCK` ensures inference for the next image waits until fine-tuning finishes before touching the model.

Toast notification on completion: `"Model updated from correction — loss: X.XXXX"`

---

## Stage 4 — Crack-Fitted Strokes (User Drawing → Actual Crack Shape)

### Problem

When the user draws a stroke over a missed crack, the stroke has a uniform width. Real cracks vary in width — some parts hairline-thin, some wider. The saved mask had a uniform blob rather than the actual crack shape.

### Solution: `/refine-stroke` endpoint

When the user finishes drawing a stroke on the left (raw) panel:

1. JS renders the stroke as a white-on-black PNG at full image resolution using `OffscreenCanvas`
2. POSTs it to `/refine-stroke` along with the original image
3. Server runs `_refine_stroke_mask`:
   - Dilates the stroke 25px — tolerates off-center drawing
   - Crops to bounding box + 15px padding
   - Denoises the crop (`fastNlMeansDenoising h=7`)
   - Removes illumination (`remove_illumination`, sigma scaled to patch)
   - Top-hat saliency at σ=4 and σ=8
   - Thresholds at **25% of local peak** — keeps actual dark crack pixels
   - Morphological close (5px) to bridge hairline breaks
   - Connected-component filter: keeps components overlapping original stroke
   - Fallback to original stroke if result < 10% of stroke area
4. JS decodes response into `Uint8Array` (refinedMask) + `ImageBitmap` (refinedBitmap)
5. Stroke object updated: `{ ...stroke, refinedMask, refinedBitmap }`
6. Mask re-renders — right panel shows pixel-accurate crack shape

### Why OpenCV not the ML model

`/refine-stroke` runs pure OpenCV — no PyTorch. This means:
- It never acquires `MODEL_LOCK`
- It can run concurrently while inference or fine-tuning is happening
- Response time ~100–300ms vs ~1–2s for model inference on a small crop
- The top-hat saliency is exactly the right tool for finding dark pixels relative to local background, which is what cracks are

### Rendering design

Two stroke types:
- **Refined strokes** (have `refinedBitmap`): rendered via `ctx.drawImage(bitmap)` on mask canvas
- **Vector strokes** (no `refinedBitmap`): rendered via canvas line-path

The raw overlay (left panel) always uses the vector path — shows the user's original teal outline.
The mask panel (right) uses the bitmap path for refined strokes — shows actual crack shape.

For export (`buildFinalMask`): refined strokes drawn at full `imgW × imgH` via `drawImage`; vector strokes via canvas `lineTo/stroke`.

Layering is correct: strokes in `strokes[]` array order, so an erase drawn after a refined stroke correctly paints black on top of the refined bitmap.

---

## Stage 5 — Apply Same Fitting to Model-Generated Mask

### Problem

The model generates mask blobs that are **wider than the actual crack**. The over-estimated border pixels are there because the model is uncertain near crack edges and the sigmoid/softmax output has a smooth gradient — pixels near the crack edge have intermediate probability values that fall above the 0.30 threshold but don't correspond to the actual crack surface.

### First attempt (wrong)

The first `_refine_model_mask` processed the entire model mask as one unit:
- One global bounding box
- One global threshold (25% of global peak)
- A lenient fallback (50% of original mask area) that often triggered

Result: **no visible change** — the global threshold was too lenient and the fallback reverted to the original mask.

### Second attempt (correct)

Process each connected blob independently with its own local threshold:

```python
norm     = remove_illumination(gray, sigma=100)
saliency = max(gaussian_tophat(norm, σ=4), gaussian_tophat(norm, σ=8))

for each connected blob in model_mask:
    search       = dilate(blob, 13px)
    local_peak   = saliency[search > 0].max()
    thresh       = local_peak * 0.40       ← tighter than stroke (40% not 25%)
    refined      = (saliency > thresh) AND inside search
    refined      = morphological_close(refined, 3px)
    keep sub-components overlapping original blob
    fallback per-blob (not whole mask) if result empty
```

### Why 40% threshold for model mask vs 25% for strokes

For strokes: the user drew the stroke ON the crack, so the stroke is already centered on it. The top-hat saliency is high in the stroke area because the user aimed correctly. A 25% threshold is lenient enough to recover the crack without being too noisy.

For model mask: the blob is wider than the crack. Within the blob region, the crack centerline has the highest saliency (darkest relative to background) but the blob border pixels also have moderate saliency. A tighter threshold (40%) is needed to separate crack core from blob border.

### Why no denoising for model mask

`fastNlMeansDenoising` on a full 1280×960 image adds ~200–500ms. For model mask refinement it's omitted to keep `/analyze` response time acceptable. For stroke refinement it's included because the crop is small (stroke region only) and denoising helps with noisy road textures in small patches.

---

## Current State Summary

```
Three integrated capabilities:

1. INFERENCE (/analyze)
   HybridGraphUNet → binary mask → _refine_model_mask (per-blob top-hat thinning)
   → pixel-accurate model mask shown

2. STROKE FITTING (/refine-stroke)
   User draws → _refine_stroke_mask (local top-hat, crop-based)
   → stroke snaps to actual crack shape

3. ONLINE LEARNING (/finetune)
   User saves correction → 5 gradient steps on decoder
   → model improves for next image
```

All three share the same underlying principle: **top-hat saliency identifies actual crack pixels** (dark relative to local background). The model provides the semantic detection; the top-hat provides the pixel-level precision.

---

## OpenCV & Image Processing Techniques

### What is available

| Technique | Library | Description |
|---|---|---|
| Edge detection (Canny, Sobel) | OpenCV | Finds sharp boundaries between crack and road surface |
| Adaptive thresholding | OpenCV | Local block-level threshold — handles non-uniform lighting within a blob |
| Active contours (Snakes) | scikit-image | Places a contour at blob boundary and shrinks it to crack edges via image gradients |
| Morphological ops (close, dilate, erode, skeleton) | OpenCV | Shape manipulation — bridging gaps, expanding regions, thinning |
| Connected components | OpenCV | Labels and filters discrete regions |
| Gabor filters | OpenCV + scikit-image | Texture-frequency descriptor — detects crack texture even at low contrast |
| LBP (Local Binary Patterns) | scikit-image | Texture descriptor — distinguishes crack surface from road surface by roughness |
| Gaussian top-hat | OpenCV (via crack_segment.py) | Finds pixels darker than local neighborhood |
| Illumination removal | OpenCV (via crack_segment.py) | Flattens uneven lighting by dividing by Gaussian-blurred version |
| fastNlMeansDenoising | OpenCV | Removes sensor noise while preserving edges |
| Soft probability map | PyTorch | Model's raw softmax output before binarisation — contains confidence per pixel |

---

### What our project uses right now

| Technique | Where used | Why |
|---|---|---|
| `remove_illumination` (Gaussian divide, σ=100) | Model mask thinning + stroke fitting | Flattens road lighting gradients so top-hat works consistently |
| `gaussian_tophat` (σ=4 and σ=8, max) | Model mask thinning + stroke fitting | Core fitting method — cracks are dark relative to surroundings |
| `morphological_close` (3px for model, 5px for stroke) | Both | Bridges hairline breaks caused by tightening the threshold |
| `dilate` (13px for model blobs, 25px for strokes) | Both | Creates a search region with tolerance for off-center drawing or blob boundary |
| `connectedComponents` | Both | Drops sub-regions that don't overlap the original stroke or blob |
| `fastNlMeansDenoising` (h=7) | Stroke fitting only | Crop is small — denoising helps; skipped for model mask to keep `/analyze` fast |

**Not used yet:** edge detection, adaptive thresholding, active contours, texture descriptors (Gabor/LBP), soft probability map.

---

### The single assumption the current fitting relies on

> **Crack pixels are darker than their local surroundings.**

Every technique currently used — top-hat, illumination removal, the 40%/25% thresholds — is a variation of this one idea. It works well when cracks are clearly dark (black cracks on grey road). It degrades when:
- Crack contrast is low (weathered road, wet surface, bright cracks)
- Road markings or shadows introduce competing dark regions
- The blob contains mixed-contrast sections

---

### What could be added for real-world robustness

**1. Edge-based fitting (Canny / Sobel)**
Cracks have sharp edges on both sides. Edge detection within the blob region finds the actual crack boundary regardless of whether the crack is dark or light. More robust to contrast variation.

**2. Model soft probability map**
The model's softmax output already contains per-pixel crack confidence. Storing and querying it with a spatially-varying threshold per blob — higher at blob centers, lower at edges — uses the model's own knowledge for fitting. Best fit for this project since the infrastructure is already there.

**3. Adaptive local thresholding**
`cv2.adaptiveThreshold` with a small block size (15–25px) handles non-uniform lighting within a blob better than the current global `remove_illumination → top-hat` approach.

**4. Texture descriptors (Gabor / LBP)**
Cracks have a different surface texture from road pavement — rougher, more granular. Gabor filters or LBP can identify crack pixels even when darkness contrast is low. Both are in scikit-image (already installed).

**5. Active contours (Snakes)**
`skimage.segmentation.active_contour` places a contour at the blob boundary and contracts it to crack edges guided by image gradients. Most accurate but slowest of all options.

---

## Decisions That Were Not Taken

### Why not use the ML model's probability map for stroke refinement?

The model's softmax probability at missed crack pixels is likely low (e.g. 0.05–0.20) — below the threshold, which is why they were missed. Recovering them from stored probabilities would require:
- Storing the full probability map in server memory per image (~1280×960 float32 = ~4MB)
- Mapping stroke coordinates back to probability map coordinates
- Choosing a threshold for "probably crack but missed"

The top-hat approach was simpler, faster, and produces good results for cracks visible as dark pixels. Probability map refinement would be better for cases where the model nearly detected something — a potential future improvement.

### Why not run the model on the stroke crop for refinement?

Local inference on a small crop would resize the crop to 512×512, which changes the scale relative to training. The model was trained on full 512×512 road images at a specific pixel-to-feature scale. A 100×200px crop stretched to 512×512 would look like a zoomed-in alien landscape to the model. Top-hat is scale-adaptive (sigma values can be tuned), making it more reliable for small patches.

### Why not use skeletonization for thinning?

Morphological skeletonization would produce a 1-pixel-wide centerline, which is too thin for a mask that needs to represent actual crack width. Top-hat thresholding naturally produces a width proportional to the actual crack darkness profile — thicker where the crack is wider, thinner where it's hairline.

# CrackMark — Project Understanding

## What It Does

CrackMark is a road crack annotation tool with three integrated capabilities:

1. **Deep learning inference** — `HybridGraphUNet` generates a binary crack mask per image
2. **Pixel-accurate fitting** — both the model mask and user-drawn strokes are fitted to actual crack pixels using OpenCV top-hat saliency
3. **Online supervised learning** — every saved correction fine-tunes the model decoder so it improves over time

Two usage modes:
- **Interactive + learning** — `python server.py` → Chrome at `http://localhost:5001`
- **Batch headless (OpenCV only)** — `python crack_segment.py --input "INPUT RAW" --output OUTPUT`

---

## Architecture

```
Browser (Chrome / Edge)
  annotator.html / annotator.js / annotator.css
        │
        │  POST /analyze        (image + sensitivity threshold)
        │  POST /refine-stroke  (image + uniform stroke mask)
        │  POST /finetune       (image + corrected mask)
        │  GET  /               (serves static files)
        ▼
  server.py  (Flask, threaded=True)
        │
        ├── HybridGraphUNet  (ResNet34d + GNN bottleneck + UNet decoder)
        │   crack_iou=0.7076.ckpt  →  crackmark_finetuned.pt (after first save)
        │
        └── crack_segment.py  (gaussian_tophat, remove_illumination)
            used by _refine_model_mask and _refine_stroke_mask
```

---

## Model: HybridGraphUNet

Defined in the external GNN project at:
`/Users/tejasskamar/Practicum/PHASE 2/crack-topology-gnn/segmentation/model.py`

| Component | Detail |
|---|---|
| Encoder | `timm` ResNet34d, ImageNet pretrained, `features_only=True`, 5 feature scales |
| Bottleneck | 2× `Grapher(k=9, dilation=1/2)` + 2× `FFN` — ViG-style graph convolutions capture crack topology |
| Decoder | 4× UNet blocks (ConvTranspose2d + skip concat) + final Conv2d head |
| Output | `[B, 2, H, W]` logits — class 0 = background, class 1 = crack |
| Input | RGB, 512×512, ImageNet-normalised (`mean=[0.485,0.456,0.406]`, `std=[0.229,0.224,0.225]`) |

**Checkpoint:** `crack_hybrid_gnn-epepoch=18-ciou=val/crack_iou=0.7076.ckpt`
Trained on DeepCrack dataset. Val crack-IoU = 0.7076.

**Loading:** Lightning checkpoint keys have `model.` prefix and include `criterion.*` keys.
Strip with: `{k[6:]: v for k, v in sd.items() if k.startswith('model.')}`.

**Fine-tuned weights** saved to `crackmark_finetuned.pt` (plain state dict, no `model.` prefix). Loaded on next startup if present.

---

## Server (`server.py`)

| Route | Method | Accepts | Returns |
|-------|--------|---------|---------|
| `/` | GET | — | `annotator.html` |
| `/annotator.css` | GET | — | CSS |
| `/annotator.js` | GET | — | JS |
| `/ping` | GET | — | `"ok"` |
| `/analyze` | POST | `image` (file), `sensitivity` (float) | PNG mask |
| `/refine-stroke` | POST | `image` (file), `stroke_mask` (PNG file) | PNG mask |
| `/finetune` | POST | `image` (file), `mask` (PNG file), `steps` (int), `lr` (float) | JSON `{loss, steps}` |

**Thread safety:** `MODEL_LOCK` (threading.Lock) serialises all model access. `/refine-stroke` uses pure OpenCV and never acquires the lock — it can run concurrently with inference.

---

## Pipeline 1 — Model Inference + Mask Refinement (`/analyze`)

```
image bytes
  → PIL.open().convert('RGB')
  → Resize(512,512) + ToTensor + ImageNet-normalise
  → MODEL(img_t)                    [1, 2, 512, 512]  (inside MODEL_LOCK)
  → softmax(dim=1)[0, 1]            crack probability map
  → (probs > sensitivity) * 255     binary uint8
  → cv2.resize(orig_w, orig_h, INTER_NEAREST)

  → _refine_model_mask(gray, mask)  pixel-fitting step
  → return PNG
```

### _refine_model_mask — how it works

The model blobs are wider than the actual crack. This function trims each blob to the actual dark crack pixels.

**Why per-blob?** Each crack region has different local contrast. A global threshold would under-fit bright-area cracks and over-fit dark-area cracks. Processing each blob independently with its own local peak gives consistent thinning across the whole image.

```python
norm     = remove_illumination(gray, sigma=100)
saliency = max(gaussian_tophat(norm, σ=4), gaussian_tophat(norm, σ=8))

for each connected blob in model_mask:
    search      = dilate(blob, 13px ellipse)
    local_peak  = saliency[search > 0].max()
    thresh      = local_peak * 0.40          # keep top 40% — strips border pixels
    refined     = (saliency > thresh) AND inside search
    refined     = morphological_close(refined, 3px)   # bridge hairline breaks
    keep sub-components that overlap original blob
    fallback to original blob if result empty
```

**What is top-hat saliency?**
```
gaussian_tophat(img, σ) = clip(GaussianBlur(img, σ) - img, 0)
```
Cracks are dark relative to their neighborhood. The Gaussian blur of the area around a crack is lighter than the crack pixel itself, so the subtraction is large (high saliency) at crack pixels and near-zero elsewhere. σ=4 captures hairline cracks; σ=8 captures wider ones. Taking the max gives a combined saliency map.

**The 40% threshold** means only pixels where the top-hat response is in the top 60% of that blob's local dynamic range survive. The softer, over-estimated border area has lower saliency and gets dropped.

---

## Pipeline 2 — Stroke Refinement (`/refine-stroke`)

When the user draws on the left panel, their uniform-width stroke is sent here to be fitted to the actual crack shape.

```
image bytes + stroke_mask PNG bytes
  → gray = cv2.imdecode(img, GRAYSCALE)
  → stroke_bin = (stroke_mask > 127)

  → dilate(stroke_bin, 25px)     → search region
  → bounding box + 15px padding  → crop
  In crop:
    → fastNlMeansDenoising(h=7)
    → remove_illumination(sigma = min(50, patch_size // 3))
    → saliency = max(tophat(σ=4), tophat(σ=8))
    → thresh = local_peak * 0.25
    → binary = (saliency > thresh) AND inside search
    → morphological_close(5px)
    → connectedComponents → keep components overlapping stroke_bin
    → fallback if result < 10% of stroke area
  → full-size PNG response
```

**Differences vs. model mask refinement:**
| | Model mask | Stroke |
|---|---|---|
| Dilation | 13px | 25px (stroke may be off-center) |
| Threshold | 40% of local peak | 25% (more lenient — stroke is already on the crack) |
| Denoising | None | fastNlMeansDenoising (stroke region is small) |
| Fallback trigger | per-blob if empty | if result < 10% of stroke area |

**Does not use MODEL_LOCK** — pure OpenCV, runs concurrently with inference.

---

## Pipeline 3 — Online Fine-Tuning (`/finetune`)

After every save, the corrected (image, mask) pair fine-tunes the model.

```
image bytes + mask PNG bytes
  → PIL.open().convert('RGB') → INFER_TF → img_t [1, 3, 512, 512]
  → cv2.resize(mask, 512×512, INTER_NEAREST)
  → (mask > 127).astype(int64) → mask_t [1, 512, 512]

  MODEL.train()
  MODEL.encoder.eval()   ← encoder BN stats frozen, no drift

  optimizer = Adam([
      encoder_params:  lr × 0.1,   ← soft-frozen
      decoder_params:  lr × 1.0,   ← learns from correction
  ])

  for 5 steps:
      logits = MODEL(img_t)
      loss   = CombinedLoss(logits, mask_t)
      loss.backward()
      clip_grad_norm_(decoder_params, 1.0)
      optimizer.step()

  MODEL.eval()
  torch.save(MODEL.state_dict(), crackmark_finetuned.pt)
  return {loss: avg, steps: 5}
```

**Loss function:**
```
CombinedLoss = 0.5 × FocalCE + 0.5 × CrackDice

FocalCE:    weighted cross-entropy, crack class weight = 10.0
            handles severe class imbalance (cracks are rare pixels)

CrackDice:  1 - (2·Σ(p·t) + ε) / (Σp + Σt + ε)
            drives overlap specifically on thin crack pixels
```

**Why freeze encoder?**
The ResNet34d encoder holds ImageNet features (edges, textures, curves) that generalise across all images. Fine-tuning it on one sample risks catastrophic forgetting. The decoder and GNN bottleneck are task-specific — they learn "this dark elongated pattern at this scale = crack" — and benefit from per-image corrections. A 10× lower LR on the encoder allows very slow drift if consistent corrections reinforce a pattern across many images.

---

## Frontend (`annotator.js`)

### Screen State Machine

```
s-import  →  s-loaded  →  s-editor  →  s-done
 (pick         (splash,     (main        (finish,
 folders)      1.4s)        editor)      restart)
```

### Key Global State

| Variable | Type | Purpose |
|---|---|---|
| `images` | `File[]` | All selected image files, sorted |
| `imageIndex` | `number` | Current image cursor |
| `strokes` | `StrokeObj[]` | All user drawing strokes — the undo stack |
| `mlBinary` | `Uint8Array\|null` | Flat pixel array from model mask (1=crack, 0=bg) |
| `outDirHandle` | `FileSystemDirectoryHandle\|null` | Output folder handle |
| `drawMode` | `'draw'\|'erase'` | Active tool |
| `brushSize` | `number` | Brush radius in canvas pixels |
| `rawIR / maskIR` | `{x,y,w,h}` | Letterboxed image rect in each canvas |

### Stroke Object

```javascript
{
  pts:            {x,y}[]       // points in full image-pixel space
  sz:             number        // brush size in image pixels
  mode:           'draw'|'erase'
  src:            'raw'|'mask'  // which panel stroke was drawn on
  refinedMask?:   Uint8Array    // crack-fitted pixels (1=crack), added by /refine-stroke
  refinedBitmap?: ImageBitmap   // GPU-ready bitmap for fast ctx.drawImage
}
```

Coordinates stored in image-pixel space, scaled to display at render time via `ir.w / imgW`. Resolution-independent.

### Canvas Layout

Left panel — two stacked canvases:
- `raw-c` — original image (never touched after initial paint)
- `stroke-c` — user overlay (teal draw / destination-out erase)

Right panel:
- `mask-c` — composited: black fill → mlBinary → all strokes in order

### ML Fetch Flow

```
loadImage()
  → setTimeout(fetchML, 80ms)        (lets canvas paint first)
      → mlFetchCtrl.abort()          (cancel any in-flight request)
      → POST /analyze { image, sensitivity }
      → decodeMaskBlob()
          → createObjectURL → <img> → OffscreenCanvas → getImageData
          → Uint8Array (1 = crack pixel)
      → mlBinary = mask
      → renderMaskFull()
```

Slider `input` events also call `fetchML`, replacing the in-flight request via AbortController.

### Stroke Refinement Flow

```
endStroke()  [draw stroke on raw panel]
  → strokes.push(stroke)             (uniform stroke → mask updates immediately)
  → refineLastStroke(idx, stroke)    (async, fire-and-forget)

refineLastStroke(idx, stroke):
  → OffscreenCanvas(imgW, imgH)      render stroke white-on-black at full res
  → convertToBlob('image/png')
  → POST /refine-stroke { image: currentFileObj, stroke_mask: blob }
  → decodeMaskBlob() → refinedMask (Uint8Array)
  → _maskToBitmap()  → refinedBitmap (ImageBitmap)
  → if strokes[idx] === stroke:      (guard: user might have undone)
      strokes[idx] = { ...stroke, refinedMask, refinedBitmap }
      redrawStrokeCanvas() + renderMaskFull()
```

### Rendering: Vector vs. Refined Strokes

`drawStrokeOnCanvas(ctx, stroke, ir)`:
- `stroke.refinedBitmap` AND `ir === maskIR` → `ctx.drawImage(bitmap, ir.x, ir.y, ir.w, ir.h)`
- otherwise → canvas line-path (vector)

Raw overlay (`stroke-c`) always uses vector path — shows teal outline of what user drew.
Mask panel (`mask-c`) uses bitmap path for refined strokes — pixel-accurate crack shape.

`buildFinalMask()` export at full `imgW × imgH`:
- Refined strokes → `ctx.drawImage(refinedBitmap, 0, 0, imgW, imgH)`
- Vector strokes → canvas lineTo/stroke at full resolution

### Save + Fine-Tune Flow

```
doSave()
  → saveMask()
      → buildFinalMask() at full res
      → canvas.toBlob('image/png')
      → outDirHandle.getFileHandle().createWritable().write()  (or <a download> fallback)
  → submitFinetune(currentFileObj, buildFinalMask())   fire-and-forget
  → advance()                                          next image immediately

submitFinetune(file, maskCanvas):
  → maskCanvas.toBlob()
  → POST /finetune { image, mask, steps=5 }
  → toast "Model updated from correction — loss: X.XXXX"
```

---

## Complete Data Flow

```
Road photo (JPG/PNG)
    │
    ├──► POST /analyze
    │       ResNet34d → 5 feature maps
    │       GNN bottleneck (Grapher k=9) → topology features
    │       UNet decoder → logits [1,2,512,512]
    │       softmax → crack probability → threshold
    │       resize to original
    │       _refine_model_mask():
    │         per-blob top-hat saliency → 40% local threshold
    │         strip over-estimated border pixels
    │       → PNG mask
    │
    │   mlBinary decoded → renderMaskFull() → right panel shown
    │
    ├──► User draws on LEFT panel
    │       uniform stroke → mask shows immediately
    │       refineLastStroke() async:
    │         POST /refine-stroke
    │           top-hat saliency → 25% local threshold
    │           components overlapping stroke kept
    │         → refinedBitmap → mask snaps to crack shape
    │
    ├──► User erases on either panel (vector, always)
    │
    └──► User hits Save
            buildFinalMask():
              black bg
              + mlBinary (ImageData)
              + refined draw strokes (drawImage bitmaps)
              + vector strokes (canvas line-paths)
            → {stem}_mask.png written to disk

            POST /finetune (fire-and-forget)
              5 gradient steps on decoder
              CombinedLoss (weighted-CE + Dice)
              → crackmark_finetuned.pt updated
              → next server startup loads improved weights
```

---

## File Roles

| File | Role |
|---|---|
| `server.py` | Flask server — model load, `/analyze` (inference + mask refinement), `/refine-stroke` (stroke fitting), `/finetune` (online learning) |
| `crack_segment.py` | Standalone OpenCV CLI; provides `gaussian_tophat` and `remove_illumination` imported by server |
| `annotator.html` | 4-screen UI shell — all structure, no logic |
| `annotator.js` | All frontend logic (~850 lines) — state machine, canvas rendering, ML fetch, stroke refinement, save, fine-tune |
| `annotator.css` | Dark theme design system (CSS custom properties) |
| `crackmark_finetuned.pt` | Auto-created after first save — plain state dict, gitignored |
| `PROJECT_UNDERSTANDING.md` | This file |
| `PIPELINE_HISTORY.md` | Full development history — decisions, iterations, reasoning |

---

## Dependencies

```
Python:   flask  opencv-python  numpy  scikit-image  pillow
          torch==2.9  torchvision  timm

External (not in this repo):
  /Users/tejasskamar/Practicum/PHASE 2/crack-topology-gnn/segmentation/model.py
  /Users/tejasskamar/Practicum/PHASE 2/crack-topology-gnn/segmentation/graph_layers/

Browser: Chrome / Edge  (OffscreenCanvas, showDirectoryPicker, createImageBitmap)
```

---

## Known Constraints & Gotchas

- **Chrome/Edge only** — `OffscreenCanvas`, `showDirectoryPicker`, `createImageBitmap` are Chromium APIs
- **Port 5001** — macOS AirPlay occupies 5000
- **Python binary** — must use `/opt/homebrew/opt/python@3.11/bin/python3.11`; system `python3` is 3.13 and does not have the ML packages
- **Model path hardcoded** in `server.py` at `CKPT_PATH`. Update if checkpoint moves
- **epoch=13 folder is empty** — the best checkpoint is epoch=18 (crack-IoU 0.7076)
- **Online fine-tuning, no replay buffer** — consistent corrections accumulate; contradictory corrections on similar images may partially cancel
- **Encoder soft-frozen** (10× lower LR) — prevents catastrophic forgetting on single-sample updates
- **Input fixed at 512×512** — changing `IMAGE_SIZE` requires a matching retrain
- **`/refine-stroke` never acquires MODEL_LOCK** — pure OpenCV, runs concurrently with inference or fine-tuning
- **Stroke refinement only on raw panel draw strokes** — mask panel strokes are assumed intentional
- **Refined stroke undo** — pops cleanly; `ImageBitmap` GC'd automatically

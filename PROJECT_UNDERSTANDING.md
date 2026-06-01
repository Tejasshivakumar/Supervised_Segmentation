# CrackMark — Project Understanding

## What It Does

CrackMark is a road crack annotation tool with online supervised learning. Given a folder of road photographs, it:
1. Runs a deep-learning model (`HybridGraphUNet`) to generate a binary crack mask per image.
2. Opens a browser UI where you review the mask side-by-side with the original, paint corrections, and save.
3. On every save, sends the corrected (image, mask) pair back to the server to fine-tune the model — so the model improves from your corrections over time.

Two usage modes:
- **Interactive + learning** — `python server.py` → open Chrome at `http://localhost:5001`
- **Batch headless (OpenCV only)** — `python crack_segment.py --input "INPUT RAW" --output OUTPUT`

---

## Architecture

```
Browser (Chrome / Edge)
  annotator.html / annotator.js / annotator.css
        │
        │  POST /analyze   (image + sensitivity threshold)
        │  POST /finetune  (image + corrected mask)
        │  GET  /           (serves static files)
        ▼
  server.py  (Flask, threaded=True)
        │
        │  loads at startup
        ▼
  HybridGraphUNet  (ResNet34d encoder + GNN bottleneck + UNet decoder)
  crack_iou=0.7076.ckpt  →  crackmark_finetuned.pt (after first correction)
        │
        │  imports pipeline functions for batch CLI only
        ▼
  crack_segment.py  (standalone OpenCV pipeline, not used by server)
```

---

## Model: HybridGraphUNet

Defined in `/segmentation/model.py` from the GNN project.

| Component | Detail |
|---|---|
| Encoder | `timm` ResNet34d pretrained on ImageNet, `features_only=True`, 5 scales |
| Bottleneck | 2× `Grapher(k=9)` + 2× `FFN` (ViG-style graph convolutions) |
| Decoder | 4× UNet blocks (ConvTranspose2d + skip connections) + final head |
| Output | `[B, 2, H, W]` logits — class 0 = background, class 1 = crack |
| Input | RGB, 512×512, ImageNet-normalised (`mean=[0.485,0.456,0.406]`) |

**Checkpoint used:** `crack_hybrid_gnn-epepoch=18-ciou=val/crack_iou=0.7076.ckpt`  
Trained on DeepCrack dataset, val crack-IoU = 0.7076.

**Checkpoint loading quirk:** Saved by PyTorch Lightning's `SegModule`, so state dict keys carry a `model.` prefix (`model.encoder.layer1.xxx`). Also contains `criterion.*` keys from the loss module. Loading strips `model.` and keeps only keys starting with `model.`.

---

## Server (`server.py`)

| Route | Method | Accepts | Returns |
|-------|--------|---------|---------|
| `/` | GET | — | `annotator.html` |
| `/annotator.css` | GET | — | CSS |
| `/annotator.js` | GET | — | JS |
| `/ping` | GET | — | `"ok"` |
| `/analyze` | POST | `image` (file), `sensitivity` (float 0.05–0.95) | PNG mask |
| `/finetune` | POST | `image` (file), `mask` (PNG file), `steps` (int), `lr` (float) | JSON `{loss, steps}` |

**Thread safety:** A single `threading.Lock` (`MODEL_LOCK`) serialises all model access. Flask runs `threaded=True`, so `/analyze` blocks on the lock if a `/finetune` is in progress. The UI is unaffected (it moves to the next image immediately).

**Checkpoint persistence:** After every `/finetune` call the updated `MODEL.state_dict()` is saved to `crackmark_finetuned.pt` (same directory as `server.py`). On next startup, if that file exists it is loaded instead of the original checkpoint.

### Inference flow (`/analyze`)

```
image bytes
  → PIL RGB
  → Resize(512,512) + ToTensor + ImageNet-normalise
  → MODEL(img_t)  [1, 2, 512, 512]
  → softmax(dim=1)[0, 1]  → crack probability map
  → threshold at sensitivity value
  → binary uint8 [0 or 255]
  → cv2.resize back to original resolution (INTER_NEAREST)
  → PNG response
```

The sensitivity slider (10–50 %) sends `sensitivity / 100` to the server. Lower threshold → more pixels classified as crack.

### Fine-tune flow (`/finetune`)

```
image bytes + mask PNG bytes
  → preprocess image same as inference
  → resize mask to 512×512 (INTER_NEAREST), threshold at 127 → int64 [0/1]
  → MODEL.train() ; MODEL.encoder.eval()  (encoder frozen)
  → Adam optimiser: decoder_params at lr, encoder_params at lr×0.1
  → N steps: forward → CombinedLoss → backward → grad clip 1.0 → step
  → MODEL.eval()
  → torch.save(MODEL.state_dict(), crackmark_finetuned.pt)
  → return {loss: avg, steps: N}
```

**Loss function (same as training):**
```
CombinedLoss = 0.5 × weighted-CE  +  0.5 × crack-Dice

weighted-CE: class weights [1.0 (bg), 10.0 (crack)]  — handles class imbalance
crack-Dice:  1 - (2·Σ(p·t) + ε) / (Σp + Σt + ε)    — drives overlap on thin cracks
```

**Why only decoder?** The encoder holds ImageNet features that generalise across all images. Fine-tuning it on a single sample risks catastrophic forgetting. The decoder/bottleneck learns task-specific crack topology, so it benefits from per-image corrections. Encoder gets a 10× lower LR as a soft freeze in case consistent patterns across many corrections warrant slow encoder adaptation.

---

## Frontend (`annotator.js`)

### Screens (state machine)

```
s-import  →  s-loaded  →  s-editor  →  s-done
 (pick         (brief       (main       (finish
 folders)      splash)      editor)     screen)
```

### Key global state

| Variable | Type | Purpose |
|----------|------|---------|
| `images` | `File[]` | All selected image files, sorted |
| `imageIndex` | `number` | Current image cursor |
| `strokes` | `{pts, sz, mode, src}[]` | All user drawing strokes (undo stack) |
| `mlBinary` | `Uint8Array \| null` | Flat pixel array from model mask (1 = crack) |
| `outDirHandle` | `FileSystemDirectoryHandle \| null` | Output folder (File System Access API) |
| `drawMode` | `'draw' \| 'erase'` | Active brush mode |
| `brushSize` | `number` | Brush radius in canvas pixels |
| `rawIR / maskIR` | `{x,y,w,h}` | Image rect within each canvas (letterboxed) |

### Canvas layout

Left panel — two stacked canvases:
- `raw-c` — original image (never modified)
- `stroke-c` — user draw overlay (teal = add crack, erase = remove)

Right panel — one canvas:
- `mask-c` — composites: black fill → model binary pixels → all strokes in order

All stroke coordinates are stored in **full image-pixel space**, scaled to display coordinates at render time via `ir.w / imgW`. This keeps undo/redo and final export resolution-independent.

### ML fetch flow

```
loadImage()
  → setTimeout(fetchML, 80ms)
      → AbortController cancels any in-flight /analyze request
      → POST /analyze  { image, sensitivity }
      → decodeMaskBlob() via OffscreenCanvas → Uint8Array (1 = crack)
      → mlBinary = mask  →  renderMaskFull()
```

Slider `input` events also call `fetchML`, replacing the previous in-flight request.

### Save + fine-tune flow

```
doSave()
  → saveMask()                         — writes PNG to output folder
  → capture currentFileObj + buildFinalMask()
  → submitFinetune(file, maskCanvas)   — fire-and-forget (not awaited)
  → advance()                          — move to next image immediately

submitFinetune(file, maskCanvas)
  → maskCanvas.toBlob('image/png')
  → POST /finetune  { image, mask, steps=5 }
  → on success: toast "Model updated from correction — loss: X.XXXX"
  → on failure: toast error
```

The fire-and-forget approach means the UI never blocks on training. The `/analyze` request for the next image queues behind the `/finetune` on the server's `MODEL_LOCK`.

---

## Data Flow Summary

```
Road photo (JPG/PNG)
    │
    │  [Resize 512×512 → ImageNet normalise → HybridGraphUNet]
    │  [softmax crack probability → threshold → resize back]
    ▼
Binary PNG mask
    │
    ├── shown in right panel for user review
    │
    │  User draws/erases corrections
    │
    ▼
buildFinalMask() composites at full resolution:
  black bg → model binary pixels → user strokes in order
    │
    ├──▶  {stem}_mask.png  (saved to output folder)
    │
    └──▶  POST /finetune  (image + corrected mask)
              │
              │  5 gradient steps on decoder
              ▼
          crackmark_finetuned.pt  (updated weights)
```

---

## File Roles

| File | Role |
|------|------|
| `server.py` | Flask server — loads model, serves static files, `/analyze` inference, `/finetune` online learning |
| `crack_segment.py` | Standalone CLI batch processor (OpenCV pipeline) — not used by the server |
| `annotator.html` | 4-screen UI shell |
| `annotator.js` | All frontend logic: state machine, canvas rendering, ML fetch, save, fine-tune submission |
| `annotator.css` | Dark theme design system (CSS custom properties) |
| `crackmark_finetuned.pt` | Auto-created after first save — stores accumulated fine-tuned weights |

---

## Dependencies

```
Python:   flask  opencv-python  numpy  scikit-image  pillow
          torch  torchvision  timm
          (albumentations — only needed for crack_segment.py training utils)

External: /segmentation/model.py + /segmentation/graph_layers/  (GNN project)

Browser:  Chrome / Edge  (OffscreenCanvas + showDirectoryPicker)
```

---

## Known Constraints & Gotchas

- **Chrome/Edge only** — `OffscreenCanvas` (mask decoding) and `showDirectoryPicker` (direct folder write) are Chromium-only APIs.
- **Port 5001** — macOS AirPlay occupies port 5000; server runs on 5001.
- **Model path is hardcoded** in `server.py` (`CKPT_PATH`). Change it at the top of the file if you move the checkpoint.
- **Fine-tuning is online (one sample at a time)** — no replay buffer. Consistent corrections accumulate over a session; contradictory corrections on very similar images may partially cancel out.
- **Encoder is soft-frozen** during fine-tuning (10× lower LR). Purely freezing it would prevent any long-term adaptation; a small LR allows gradual drift if a pattern appears repeatedly.
- **Input size fixed at 512×512** — the model was trained at this resolution. Changing `IMAGE_SIZE` in `server.py` requires a matching retrain or produces degraded results.
- **No server needed for manual-only work** — if `/analyze` fails the UI falls back gracefully and the user can draw masks entirely by hand.
- **`crack_segment.py`** still uses the old OpenCV pipeline and is useful for headless batch processing, but does not benefit from fine-tuning.

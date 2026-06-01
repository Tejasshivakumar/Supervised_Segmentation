# CrackMark

A road crack detection and annotation tool with online supervised learning. Load a folder of road surface photographs, get automatic crack masks from a trained deep-learning model, review and correct them manually, and save. Every correction fine-tunes the model so it gets better over time.

---

## Screenshots

### Import screen

![Import screen](Screenshots/import.png)

### Editor with detection

![Editor](Screenshots/editor.png)

---

## Requirements

- Python 3.11
- Google Chrome or Microsoft Edge (required for native folder save and OffscreenCanvas)
- A trained `HybridGraphUNet` checkpoint (ResNet34d encoder + GNN bottleneck)

Install Python dependencies:

```bash
pip install flask opencv-python numpy scikit-image pillow torch torchvision timm
```

---

## Getting Started

1. Clone the repository
2. Install the dependencies above
3. Run the server:

```bash
/opt/homebrew/opt/python@3.11/bin/python3.11 server.py
```

4. Open `http://localhost:5001` in Chrome or Edge

The terminal will print:

```text
  HybridGraphUNet ready  |  device=mps  |  weights=crack_iou=0.7076.ckpt

  CrackMark — open http://localhost:5001 in Chrome
```

> **Note:** macOS AirPlay occupies port 5000. CrackMark runs on **port 5001**.

---

## Model

CrackMark uses `HybridGraphUNet` — a pretrained ResNet34d CNN encoder fused with a GNN bottleneck (ViG-style Grapher layers) and a UNet decoder. Trained on the DeepCrack dataset.

| Checkpoint | Epoch | Val crack-IoU |
|---|---|---|
| `crack_iou=0.7076.ckpt` | 18 | **0.7076** (in use) |

The checkpoint path is configured at the top of `server.py`. On first startup it loads from the original checkpoint. After any fine-tuning session it loads from `crackmark_finetuned.pt` (saved alongside `server.py`).

---

## How to Use

### Step 1 — Select your source images

Click **Browse** next to **Source Images** on the import screen. Navigate to your folder of road photographs and click **Select Folder**. The tool scans for all supported image files and shows a count.

Supported formats: `.png` `.jpg` `.jpeg` `.bmp` `.tiff` `.tif` `.webp`

Images are sorted alphabetically with numeric ordering (`image2` before `image10`).

---

### Step 2 — Select your output folder

Click **Browse** next to **Save Masks To**. This is where finished mask PNG files will be written. If your browser doesn't support the folder picker, masks download through the browser instead.

---

### Step 3 — Start annotating

Click **Start Annotating**. Images load one by one into the editor.

---

## The Editor

The editor is split into two panels separated by a draggable divider.

**Left panel** — original photograph. Draw on it to add missed cracks.  
**Right panel** — crack mask. White = crack, black = background.

---

### Detection status chip

| Status | Meaning |
| --- | --- |
| Analyzing… | Model running inference on current image |
| AI Ready | Detection finished, mask showing |
| No server | `server.py` not running — draw manually |
| AI cleared | Auto-detection removed for this image |

Detection runs automatically on image load and re-runs when you move the Sensitivity slider.

---

### Sensitivity slider

Range 10%–50%, default 30%. Controls the **crack probability threshold** on the model's softmax output.

- **Lower** → lower threshold → more pixels classified as crack (more detections, more noise)
- **Higher** → higher threshold → only high-confidence pixels (fewer detections, cleaner)

Moving the slider cancels the previous request and fires a new one immediately.

---

### Drawing on the mask

**Draw mode** — paints white (crack) onto the mask. Drawing on the **left panel** shows a teal overlay and mirrors to the mask simultaneously.

> **Smart crack fitting:** Every stroke you draw on the left panel is automatically pixel-fitted to the actual crack shape. You draw with a uniform brush; within half a second the mask snaps to the real crack width — thin where the crack is hairline, wide where it is thicker. The teal overlay stays showing what you drew; the right panel shows the fitted result. If no crack is detectable in the drawn area the original stroke is kept as-is.

**Erase mode** — paints black (background) onto the mask, removing false detections. Works on both panels. Erase strokes layer correctly on top of refined crack strokes.

**Brush size** — set with the slider or the number input. Range 2–60 pixels.

---

### Toolbar buttons

**Undo** — removes the last stroke, one at a time.

**Reset Edits** — removes all manual strokes and returns to the AI prediction. Confirmation required.

**Remove AI Detections** — clears the model's output entirely. Mask goes black. Draw everything manually. Useful when the model is completely wrong for a particular image.

---

### How the model mask is refined

The model tends to produce blobs slightly wider than the actual crack. Before showing the mask, the server runs a pixel-fitting step on every detected blob:

1. Each blob is processed independently with its own local contrast threshold
2. Top-hat saliency (dark-relative-to-background) is computed in the blob region
3. Only the darkest 40% of local peak pixels survive — these are the actual crack core
4. Small morphological closing bridges hairline breaks
5. Components that don't overlap the original blob are discarded

This strips the over-estimated border pixels and leaves a thinner, more accurate mask.

---

### Saving and online learning

**Save and Next** composites your corrections on top of the model mask and writes `{original_stem}_mask.png` to your output folder. Then:

1. The tool moves to the next image **immediately**.
2. In the background, the corrected (image, mask) pair is sent to `/finetune`. The model runs 5 gradient steps — **decoder only, encoder soft-frozen** — and saves updated weights to `crackmark_finetuned.pt`.

When fine-tuning completes a toast appears:

```
Model updated from correction — loss: 0.3142
```

Updated weights apply to all subsequent images in the session and load automatically on next server restart.

**Skip** — moves to the next image without saving or training.

---

## Keyboard Shortcuts

| Key | Action |
| --- | --- |
| `D` | Draw mode |
| `E` | Erase mode |
| `Z` | Undo last stroke |
| `Shift + Z` | Reset all edits |
| `[` | Brush smaller |
| `]` | Brush larger |
| `Enter` or `Space` | Save and next |
| `S` | Skip image |
| `?` | Toggle shortcut panel |

---

## Output Format

Each saved mask is a grayscale PNG at the same resolution as the input image.

- **White (255)** — crack
- **Black (0)** — background

The output is a full-resolution composite of: model prediction → refined draw strokes → vector draw/erase strokes, applied in order.

---

## Batch Processing (CLI, no UI)

The original OpenCV pipeline is available as a standalone CLI:

```bash
python crack_segment.py --input "INPUT RAW" --output OUTPUT
```

> This uses the hand-tuned OpenCV pipeline, not the deep learning model, and does not benefit from fine-tuning. For model-based batch inference use `generate_masks.py` from the GNN project.

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| Model inference + fine-tuning | PyTorch 2.9, HybridGraphUNet (ResNet34d + GNN bottleneck), torchvision, timm |
| Mask + stroke pixel-fitting | OpenCV — top-hat saliency, connected-component filtering |
| Server | Python 3.11, Flask (threaded) |
| Frontend | Vanilla JavaScript, HTML5 Canvas API, CSS custom properties |
| Save to disk | File System Access API with browser-download fallback |

No frontend frameworks or bundlers. The entire UI is one HTML file, one JS file, and one CSS file served directly by Flask.

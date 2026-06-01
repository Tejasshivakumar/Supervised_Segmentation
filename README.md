# CrackMark

A road crack detection and annotation tool with online learning. Load a folder of road surface photographs, get automatic crack masks from a trained deep-learning model, refine them manually, and save. Every time you save a corrected mask the model fine-tunes itself on your correction — so it gets better the more you use it.

---

## Screenshots

### Import screen

![Import screen](Screenshots/import.png)

### Editor with detection

![Editor](Screenshots/editor.png)

---

## Requirements

- Python 3.11
- Google Chrome or Microsoft Edge (required for the native folder save feature)
- A trained `HybridGraphUNet` checkpoint (ResNet34d encoder + GNN bottleneck)

Install the Python dependencies:

```bash
pip install flask opencv-python numpy scikit-image pillow torch torchvision timm
```

---

## Getting Started

1. Clone the repository
2. Install the dependencies above
3. Run the server:

```bash
python server.py
```

4. Open `http://localhost:5001` in Chrome or Edge

The terminal will print:

```text
  HybridGraphUNet ready  |  device=mps  |  weights=crack_iou=0.7076.ckpt

  CrackMark — open http://localhost:5001 in Chrome
```

> **Note:** macOS reserves port 5000 for AirPlay. CrackMark runs on **port 5001**.

---

## Model

CrackMark uses `HybridGraphUNet` — a pretrained ResNet34d CNN encoder fused with a GNN bottleneck (ViG-style Grapher layers) and a UNet decoder. Trained on the DeepCrack dataset.

| Checkpoint | Epoch | Val crack-IoU |
|---|---|---|
| `crack_iou=0.7076.ckpt` | 18 | **0.7076** (in use) |

The checkpoint path is configured at the top of `server.py`. On first startup it loads from the original checkpoint. After any fine-tuning session it loads from `crackmark_finetuned.pt` (saved in the same folder as `server.py`).

---

## How to Use

### Step 1 — Select your source images

On the import screen, click **Browse** next to **Source Images**.

A file picker will open. Navigate into the folder that contains your road photographs and click **Select Folder**. The tool will scan for all supported image files inside it and show you a count.

Supported formats: `.png` `.jpg` `.jpeg` `.bmp` `.tiff` `.tif` `.webp`

Images are sorted alphabetically with numeric ordering, so `image2` comes before `image10`.

---

### Step 2 — Select your output folder

Click **Browse** next to **Save Masks To**.

This is the folder where your finished mask PNG files will be saved. You can create a new empty folder here if you want to keep masks separate from your source images.

If your browser does not support the folder picker (non-Chromium browsers), the tool will fall back to downloading each mask as a file through the browser instead.

---

### Step 3 — Start annotating

Click **Start Annotating**. The tool will load your images one by one into the editor.

---

## The Editor

The editor is split into two panels.

**Left panel** shows the original photograph. You can draw on it here too, and your strokes will mirror across to the mask on the right.

**Right panel** shows the crack mask. White pixels represent detected cracks. Black is background.

A thin draggable bar sits between the two panels. Drag it left or right to resize the panels.

---

### Detection status chip

The small pill in the header bar shows the current state of the automatic detection:

| Status | Meaning |
| --- | --- |
| Analyzing… | Model is running inference on the current image |
| AI Ready | Detection finished, mask is showing |
| No server | `server.py` is not running — work manually |
| AI cleared | You removed the auto detection for this image |

Detection runs automatically when each image loads and re-runs any time you move the Sensitivity slider.

---

### Sensitivity slider

Located in the header bar. Range is 10% to 50%. Default is 30%.

The slider controls the **crack probability threshold** applied to the model's softmax output.

**Lower value** — threshold is lower, so more pixels are classified as crack. More detections, including faint cracks, but also more false positives.

**Higher value** — only high-confidence crack pixels are kept. Cleaner result with fewer detections.

Moving the slider triggers a new detection pass immediately, cancelling the previous one.

---

### Drawing on the mask

Use the tools in the right panel toolbar to correct the auto-generated mask.

**Draw mode** paints white onto the mask, adding cracks. When drawing on the left (original) panel in draw mode, a teal overlay shows where you are drawing and the strokes appear as white on the mask simultaneously.

**Erase mode** paints black onto the mask, removing false detections. Works on both panels.

**Brush size** can be set with the slider or by typing a number directly into the number input. Range is 2 to 60 pixels.

---

### Toolbar buttons

**Undo** removes the last stroke you drew. You can undo multiple times, one stroke at a time.

**Reset Edits** removes all your manual strokes and returns the mask to the auto-detection result. A confirmation prompt will appear.

**Remove AI Detections** (in the header bar) clears the automatic detection entirely. The mask goes black and you can draw everything manually. Useful when the auto-detection is completely wrong for a particular image.

---

### Saving and online learning

**Save and Next** composites your manual strokes on top of the model's mask and writes the result to your output folder as `{original_stem}_mask.png`. Then two things happen:

1. The tool moves to the next image immediately.
2. In the background, the corrected (image, mask) pair is sent to the `/finetune` endpoint. The model runs 5 gradient steps on your correction — **decoder and bottleneck only, encoder frozen** — and saves the updated weights to `crackmark_finetuned.pt`.

When fine-tuning completes you will see a toast in the bottom-right corner:

```
Model updated from correction — loss: 0.3142
```

The updated weights are used for all subsequent inference in the same session and are loaded automatically on the next server restart.

**Skip** moves to the next image without saving or training.

---

## Keyboard Shortcuts

| Key | Action |
| --- | --- |
| `D` | Switch to Draw mode |
| `E` | Switch to Erase mode |
| `Z` | Undo last stroke |
| `Shift + Z` | Reset all edits |
| `[` | Make brush smaller |
| `]` | Make brush larger |
| `Enter` or `Space` | Save and next |
| `S` | Skip image |
| `?` | Toggle shortcut reference panel |

---

## Output format

Each saved mask is a grayscale PNG at the same resolution as the input image.

- **White pixels (255)** — crack
- **Black pixels (0)** — background

The output is the composite of the model's prediction and all your manual strokes applied in order.

---

## Batch processing without the UI

The original OpenCV-based pipeline is still available as a standalone CLI tool:

```bash
python crack_segment.py --input "INPUT RAW" --output OUTPUT
```

> Note: this uses the hand-tuned OpenCV pipeline, not the deep learning model. For model-based batch inference use `generate_masks.py` from the GNN project.

---

## Tech stack

| Layer | Technology |
| --- | --- |
| Detection + fine-tuning | PyTorch, HybridGraphUNet (ResNet34d + GNN), torchvision, timm |
| Server | Python, Flask |
| Frontend | Vanilla JavaScript, HTML5 Canvas, CSS |
| Save to disk | File System Access API with download fallback |

No frontend frameworks or bundlers. The entire UI is a single HTML file, one JS file, and one CSS file served directly by Flask.

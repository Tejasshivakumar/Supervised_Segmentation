from flask import Flask, request, Response, send_file
import cv2
import numpy as np
import io
import sys
import json
import threading
from pathlib import Path

# ── ML setup ───────────────────────────────────────────────────────────────────
SEG_DIR   = "/Users/tejasskamar/Practicum/PHASE 2/crack-topology-gnn/segmentation"
CKPT_PATH = ("/Users/tejasskamar/Practicum/PHASE 2/crack-topology-gnn/outputs/"
             "segmentation/checkpoints/crack_hybrid_gnn-epepoch=18-ciou=val/"
             "crack_iou=0.7076.ckpt")

sys.path.insert(0, SEG_DIR)

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image as PILImage
from model import HybridGraphUNet

IMAGE_SIZE    = 512
BASE          = Path(__file__).parent
FINETUNE_CKPT = BASE / "crackmark_finetuned.pt"

app = Flask(__name__, static_folder=None)
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024


def _get_device():
    if torch.backends.mps.is_available(): return torch.device('mps')
    if torch.cuda.is_available():         return torch.device('cuda')
    return torch.device('cpu')


def _load_model(path: str, device):
    net = HybridGraphUNet(encoder_name='resnet34d', pretrained=False, out_channels=2)
    raw = torch.load(path, map_location=device, weights_only=False)
    if 'state_dict' in raw:
        # Lightning checkpoint — keys like 'model.encoder.*'
        sd = {(k[6:] if k.startswith('model.') else k): v
              for k, v in raw['state_dict'].items() if k.startswith('model.')}
    else:
        # Fine-tuned plain state_dict saved by this server
        sd = raw
    net.load_state_dict(sd)
    return net.to(device).eval()


DEVICE     = _get_device()
_src       = str(FINETUNE_CKPT) if FINETUNE_CKPT.exists() else CKPT_PATH
MODEL      = _load_model(_src, DEVICE)
MODEL_LOCK = threading.Lock()

INFER_TF = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

print(f"\n  HybridGraphUNet ready  |  device={DEVICE}  |  weights={Path(_src).name}\n")


# ── Loss used during fine-tuning ───────────────────────────────────────────────

def _combined_loss(logits, targets):
    """0.5 × weighted-CE  +  0.5 × crack-Dice — same as training."""
    w    = torch.tensor([1.0, 10.0], device=DEVICE)
    ce   = F.cross_entropy(logits, targets, weight=w)
    p    = torch.softmax(logits, dim=1)[:, 1]
    t    = (targets == 1).float()
    dice = 1.0 - (2.0 * (p * t).sum() + 1e-6) / (p.sum() + t.sum() + 1e-6)
    return 0.5 * ce + 0.5 * dice


# ── Fine-tune one corrected sample ─────────────────────────────────────────────

def _run_finetune(pil_img, mask_gray_np, n_steps: int = 5, lr: float = 1e-4):
    """Gradient-descent the decoder on one user-corrected (image, mask) pair.

    Encoder stays frozen (eval mode) to preserve pretrained features.
    Decoder / bottleneck / head update at lr; encoder at lr*0.1 so it can
    adapt slowly if corrections are consistent across many images.
    """
    img_t  = INFER_TF(pil_img).unsqueeze(0).to(DEVICE)
    m      = cv2.resize(mask_gray_np, (IMAGE_SIZE, IMAGE_SIZE),
                        interpolation=cv2.INTER_NEAREST)
    mask_t = torch.from_numpy((m > 127).astype(np.int64)).unsqueeze(0).to(DEVICE)

    # Keep encoder in eval so its BN stats don't drift; decoder trains
    MODEL.train()
    MODEL.encoder.eval()

    enc_params = MODEL.encoder_params()
    dec_params = MODEL.decoder_params()
    opt = torch.optim.Adam([
        {'params': enc_params, 'lr': lr * 0.1},
        {'params': dec_params, 'lr': lr},
    ])

    losses = []
    for _ in range(n_steps):
        opt.zero_grad()
        logits = MODEL(img_t)
        loss   = _combined_loss(logits, mask_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dec_params, 1.0)
        opt.step()
        losses.append(loss.item())

    MODEL.eval()
    torch.save(MODEL.state_dict(), str(FINETUNE_CKPT))
    return float(np.mean(losses))


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return send_file(BASE / 'annotator.html')

@app.route('/annotator.css')
def serve_css():
    return send_file(BASE / 'annotator.css', mimetype='text/css')

@app.route('/annotator.js')
def serve_js():
    return send_file(BASE / 'annotator.js', mimetype='application/javascript')

@app.route('/ping')
def ping():
    return Response('ok', mimetype='text/plain')


@app.route('/analyze', methods=['POST'])
def analyze():
    if 'image' not in request.files:
        return Response('No image field', status=400)

    raw         = request.files['image'].read()
    sensitivity = float(request.form.get('sensitivity', 0.30))
    # sensitivity slider (10–50 %) → value 0.10–0.50 sent by JS.
    # Used directly as crack-probability threshold:
    #   lower  = more pixels classified as crack (more sensitive)
    #   higher = fewer pixels classified as crack (less sensitive)
    threshold = max(0.05, min(0.95, sensitivity))

    try:
        pil_img = PILImage.open(io.BytesIO(raw)).convert('RGB')
    except Exception as e:
        return Response(f'Cannot decode image: {e}', status=400)

    orig_w, orig_h = pil_img.size
    img_t = INFER_TF(pil_img).unsqueeze(0).to(DEVICE)

    with MODEL_LOCK:
        with torch.no_grad():
            logits = MODEL(img_t)                        # [1, 2, 512, 512]
            probs  = torch.softmax(logits, dim=1)[0, 1] # crack probability map
            binary = (probs > threshold).cpu().numpy().astype(np.uint8) * 255

    mask = cv2.resize(binary, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

    # Pixel-fit the model's detected regions to the actual crack edges
    gray = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
    mask = _refine_model_mask(gray, mask)

    _, png = cv2.imencode('.png', mask)
    return Response(png.tobytes(), mimetype='image/png')


def _refine_model_mask(gray: np.ndarray, model_mask: np.ndarray) -> np.ndarray:
    """Thin the model's mask blobs down to the actual crack pixels.

    The model tends to produce blobs wider than the real crack.
    This processes each detected blob independently so each region
    gets its own local contrast threshold — the darkest pixels
    (actual crack) survive, the surrounding over-estimated area is removed.
    """
    from crack_segment import gaussian_tophat, remove_illumination

    H, W      = gray.shape
    model_bin = (model_mask > 127).astype(np.uint8)

    if model_bin.sum() == 0:
        return model_mask

    # Compute saliency once for the full image
    norm     = remove_illumination(gray, sigma=100)
    saliency = np.maximum(
        gaussian_tophat(norm, sigma=4),
        gaussian_tophat(norm, sigma=8),
    )

    dil_k   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    num_labels, labels = cv2.connectedComponents(model_bin)
    result = np.zeros((H, W), np.uint8)

    for lbl in range(1, num_labels):
        blob   = (labels == lbl).astype(np.uint8)
        search = cv2.dilate(blob, dil_k)          # slight tolerance around blob

        region_sal = saliency[search > 0]
        if len(region_sal) == 0 or int(region_sal.max()) < 5:
            result |= blob                         # can't thin → keep as-is
            continue

        # Tight threshold: keep only the top 40% of local saliency peak.
        # This strips the over-estimated border pixels and keeps the dark crack core.
        thresh  = max(5, int(region_sal.max() * 0.40))
        refined = ((saliency > thresh) & (search > 0)).astype(np.uint8)

        # Small closing to reconnect hairline breaks caused by tightening
        refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, close_k)

        # Keep sub-components that overlap the original blob
        n, sub_labels = cv2.connectedComponents(refined)
        kept = np.zeros((H, W), np.uint8)
        for sub in range(1, n):
            sub_comp = (sub_labels == sub).astype(np.uint8)
            if (sub_comp & blob).sum() > 0:
                kept |= sub_comp

        if kept.sum() > 0:
            result |= kept
        else:
            result |= blob                         # per-blob fallback

    return result * 255


@app.route('/refine-stroke', methods=['POST'])
def refine_stroke():
    if 'image' not in request.files or 'stroke_mask' not in request.files:
        return Response('Missing image or stroke_mask', status=400)

    img_raw  = request.files['image'].read()
    mask_raw = request.files['stroke_mask'].read()

    gray = cv2.imdecode(np.frombuffer(img_raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        try:
            gray = np.array(PILImage.open(io.BytesIO(img_raw)).convert('L'))
        except Exception as e:
            return Response(f'Cannot decode image: {e}', status=400)

    stroke_mask = cv2.imdecode(np.frombuffer(mask_raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if stroke_mask is None:
        return Response('Cannot decode stroke_mask', status=400)

    result = _refine_stroke_mask(gray, stroke_mask)
    _, png  = cv2.imencode('.png', result)
    return Response(png.tobytes(), mimetype='image/png')


def _refine_stroke_mask(gray: np.ndarray, stroke_mask: np.ndarray) -> np.ndarray:
    """Fit a uniform brush stroke to the actual crack pixels in the image.

    Steps:
      1. Dilate the stroke → search region (tolerates off-center drawing).
      2. Top-hat saliency in the crop (same family as crack_segment.py).
      3. Threshold → keep only components that overlap the drawn stroke.
      4. Fall back to the original stroke if no crack is detectable.
    """
    from crack_segment import gaussian_tophat, remove_illumination

    H, W       = gray.shape
    stroke_bin = (stroke_mask > 127).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    search = cv2.dilate(stroke_bin, kernel)

    ys, xs = np.where(search > 0)
    if len(xs) == 0:
        return np.zeros((H, W), np.uint8)

    pad = 15
    x1, y1 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
    x2, y2 = min(W, int(xs.max()) + pad + 1), min(H, int(ys.max()) + pad + 1)

    gray_crop   = gray[y1:y2, x1:x2]
    search_crop = search[y1:y2, x1:x2]
    stroke_crop = stroke_bin[y1:y2, x1:x2]

    # Denoise then illumination removal with sigma scaled to patch size
    denoised = cv2.fastNlMeansDenoising(gray_crop, h=7, templateWindowSize=7, searchWindowSize=15)
    sigma    = max(10, min(50, min(gray_crop.shape) // 3))
    norm     = remove_illumination(denoised, sigma=sigma)

    # Top-hat at two scales — captures hairline and wider cracks
    saliency = np.maximum(
        gaussian_tophat(norm, sigma=4),
        gaussian_tophat(norm, sigma=8),
    )

    region_vals = saliency[search_crop > 0]
    if len(region_vals) == 0 or int(region_vals.max()) < 5:
        # No detectable crack — return original stroke unchanged
        result = np.zeros((H, W), np.uint8)
        result[y1:y2, x1:x2] = stroke_crop * 255
        return result

    thresh = max(5, int(region_vals.max() * 0.25))
    binary = ((saliency > thresh) & (search_crop > 0)).astype(np.uint8)

    # Bridge small gaps
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary  = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_k)

    # Keep only components that overlap the original stroke
    num_labels, labels = cv2.connectedComponents(binary)
    kept = np.zeros_like(binary)
    for lbl in range(1, num_labels):
        comp = (labels == lbl).astype(np.uint8)
        if (comp & stroke_crop).sum() > 0:
            kept |= comp

    # Fall back if the result is too sparse
    if kept.sum() < 0.10 * max(1, int(stroke_crop.sum())):
        kept = stroke_crop

    result = np.zeros((H, W), np.uint8)
    result[y1:y2, x1:x2] = kept * 255
    return result


@app.route('/finetune', methods=['POST'])
def finetune():
    if 'image' not in request.files or 'mask' not in request.files:
        return Response('Missing image or mask', status=400)

    n_steps = int(request.form.get('steps', 5))
    lr      = float(request.form.get('lr', 1e-4))

    try:
        pil_img = PILImage.open(io.BytesIO(request.files['image'].read())).convert('RGB')
    except Exception as e:
        return Response(f'Cannot decode image: {e}', status=400)

    mask_data = np.frombuffer(request.files['mask'].read(), np.uint8)
    mask_gray = cv2.imdecode(mask_data, cv2.IMREAD_GRAYSCALE)
    if mask_gray is None:
        return Response('Cannot decode mask', status=400)

    with MODEL_LOCK:
        avg_loss = _run_finetune(pil_img, mask_gray, n_steps=n_steps, lr=lr)

    return Response(
        json.dumps({'loss': avg_loss, 'steps': n_steps}),
        mimetype='application/json',
    )


if __name__ == '__main__':
    print('  CrackMark — open http://localhost:5001 in Chrome\n')
    app.run(host='127.0.0.1', port=5001, debug=False, threaded=True)

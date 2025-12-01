"""
DINO 单张图片推理脚本 (Inference Demo)
    在终端运行: python demo_infer.py
    (可以在脚本内的配置区修改图片路径、权重路径等参数)
"""
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw

# ==========================================================
#                        1. 配置区
# ==========================================================

IMAGE_REL_PATH = "dataset/val2017/000000000139.jpg"

CFG_REL_PATH = "DINO/config/DINO/DINO_4scale.py"
CKPT_REL_PATH = "checkpoints/checkpoint0011_4scale.pth"

OUTPUT_DIR_REL = "output"
OUTPUT_SUFFIX = "_dino"

SCORE_THRESH = 0.5

# ==========================================================

ROOT = Path(__file__).resolve().parent
DINO_DIR = ROOT / "DINO"

# 把 DINO_LAB 和 DINO_LAB/DINO 都加到 sys.path
for p in (ROOT, DINO_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from DINO.main import build_model_main
from DINO.util.slconfig import SLConfig
import DINO.datasets.transforms as T


def load_model(cfg_path: Path,
               ckpt_path: Path,
               device: str = "cuda"):
    args = SLConfig.fromfile(str(cfg_path))
    args.device = device

    model, criterion, postprocessors = build_model_main(args)
    model.to(device)

    ckpt = torch.load(str(ckpt_path), map_location=device)
    state_dict = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    bbox_post = postprocessors["bbox"]
    return model, bbox_post


def build_transform():
    return T.Compose([
        T.RandomResize([800], max_size=1333),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406],
                    [0.229, 0.224, 0.225]),
    ])


def run_inference():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")

    image_path = ROOT / IMAGE_REL_PATH
    cfg_path = ROOT / CFG_REL_PATH
    ckpt_path = ROOT / CKPT_REL_PATH
    output_dir = ROOT / OUTPUT_DIR_REL

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Loading model...")
    print(f"       cfg : {cfg_path}")
    print(f"       ckpt: {ckpt_path}")

    model, bbox_post = load_model(cfg_path, ckpt_path, device)
    transform = build_transform()

    image = Image.open(image_path).convert("RGB")
    orig_w, orig_h = image.size

    img_tensor, _ = transform(image, None)
    img_tensor = img_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        outputs = bbox_post(
            outputs,
            torch.tensor([[orig_h, orig_w]], device=device)
        )[0]

    scores = outputs["scores"]
    labels = outputs["labels"]
    boxes = outputs["boxes"]

    keep = scores > SCORE_THRESH
    scores = scores[keep]
    labels = labels[keep]
    boxes = boxes[keep]

    print(f"[INFO] Detected {len(boxes)} boxes with score > {SCORE_THRESH}")

    vis = image.copy()
    draw = ImageDraw.Draw(vis)

    for box, score, label in zip(boxes, scores, labels):
        x0, y0, x1, y1 = box.tolist()
        draw.rectangle([x0, y0, x1, y1], outline="red", width=3)
        caption = f"{int(label.item())}:{score:.2f}"
        draw.text((x0, y0), caption, fill="yellow")

    img_stem = image_path.stem
    output_path = output_dir / f"{img_stem}{OUTPUT_SUFFIX}.png"
    vis.save(output_path)

    print(f"[INFO] Saved result to: {output_path}")


if __name__ == "__main__":
    run_inference()

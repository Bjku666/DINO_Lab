"""
DINO Streamlit 可视化演示程序
使用方法:
    在终端运行: streamlit run app.py
"""
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw
import streamlit as st

# ==========================================================
#                     1. 配置区
# ==========================================================

DATASET_DIR_REL = "dataset/val2017"
CFG_REL_PATH = "DINO/config/DINO/DINO_4scale.py"
CKPT_REL_PATH = "checkpoints/checkpoint0011_4scale.pth"
OUTPUT_DIR_REL = "output"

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

DATASET_DIR = ROOT / DATASET_DIR_REL
CFG_PATH = ROOT / CFG_REL_PATH
CKPT_PATH = ROOT / CKPT_REL_PATH
OUTPUT_DIR = ROOT / OUTPUT_DIR_REL
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource
def load_model_and_transform():
    args = SLConfig.fromfile(str(CFG_PATH))
    args.device = DEVICE

    model, criterion, postprocessors = build_model_main(args)
    model.to(DEVICE)

    ckpt = torch.load(str(CKPT_PATH), map_location=DEVICE)
    state_dict = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    bbox_post = postprocessors["bbox"]

    transform = T.Compose([
        T.RandomResize([800], max_size=1333),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406],
                    [0.229, 0.224, 0.225]),
    ])
    return model, bbox_post, transform


def run_dino(image: Image.Image, score_thresh: float):
    model, bbox_post, transform = load_model_and_transform()

    orig_w, orig_h = image.size
    img_tensor, _ = transform(image, None)
    img_tensor = img_tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img_tensor)
        outputs = bbox_post(
            outputs,
            torch.tensor([[orig_h, orig_w]], device=DEVICE)
        )[0]

    scores = outputs["scores"]
    labels = outputs["labels"]
    boxes = outputs["boxes"]

    keep = scores > score_thresh
    scores = scores[keep]
    labels = labels[keep]
    boxes = boxes[keep]

    vis = image.copy()
    draw = ImageDraw.Draw(vis)
    for box, score, label in zip(boxes, scores, labels):
        x0, y0, x1, y1 = box.tolist()
        draw.rectangle([x0, y0, x1, y1], outline="red", width=3)
        caption = f"{int(label.item())}:{score:.2f}"
        draw.text((x0, y0), caption, fill="yellow")

    return vis, boxes, scores, labels


# ==========================================================
#                   3. Streamlit 界面
# ==========================================================

st.set_page_config(page_title="DINO 目标检测演示", layout="wide")

st.title("DINO 目标检测演示")

st.sidebar.header("参数设置")
score_thresh = st.sidebar.slider(
    "置信度阈值", min_value=0.1, max_value=0.9, value=0.5, step=0.05
)

st.sidebar.markdown("### 图片来源")

mode = st.sidebar.radio(
    "选择图片来源",
    ["COCO 数据集", "上传图片"],
    help="可以从 dataset/val2017/ 选择一张图片，或上传自己的图片。"
)

image = None
image_source = ""

uploaded_file = None

if mode == "COCO 数据集":
    if not DATASET_DIR.exists():
        st.error(f"COCO 目录不存在：{DATASET_DIR}")
    else:
        image_files = sorted(DATASET_DIR.glob("*.jpg"))
        if len(image_files) == 0:
            st.error(f"{DATASET_DIR} 下没有找到 .jpg 图片")
        else:
            choices = [f.name for f in image_files]
            selected_name = st.sidebar.selectbox(
                "选择一张 COCO 验证集图片：",
                choices
            )
            selected_path = DATASET_DIR / selected_name
            image = Image.open(selected_path).convert("RGB")
            image_source = f"COCO: {selected_name}"
else:
    uploaded_file = st.sidebar.file_uploader(
        "上传一张图片（JPG/PNG）",
        type=["jpg", "jpeg", "png"]
    )
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        image_source = f"上传图片：{uploaded_file.name}"
    else:
        st.info("请在左侧上传一张图片。")

if image is not None:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("原始图像")
        st.image(image, caption=image_source, use_container_width=True)

    run_button = st.button("开始检测", type="primary")

    if run_button:
        with st.spinner("正在运行 DINO 推理，请稍候..."):
            vis, boxes, scores, labels = run_dino(image, score_thresh)

        with col2:
            st.subheader("检测结果")
            st.image(vis, caption=f"score > {score_thresh:.2f}",
                     use_container_width=True)

        st.markdown("---")
        st.subheader("检测结果统计")

        st.write(f"共检测到 **{len(boxes)}** 个目标（score > {score_thresh:.2f}）。")

        if len(boxes) > 0:
            rows = []
            for i, (b, s, l) in enumerate(zip(boxes, scores, labels)):
                x0, y0, x1, y1 = [float(v) for v in b.tolist()]
                rows.append(
                    {
                        "idx": i,
                        "label_id": int(l.item()),
                        "score": float(s.item()),
                        "x0": round(x0, 1),
                        "y0": round(y0, 1),
                        "x1": round(x1, 1),
                        "y1": round(y1, 1),
                    }
                )
            st.table(rows[:50])

from collections import deque
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from src.preprocess import (
    otsu_threshold,
    ensure_dark_background,
    morph_closing_opening,
    fit_to_canvas,
)

SHAPE_LABELS = ["circle", "rectangle", "triangle"]
LABEL_VI = {
    "circle": "Hình tròn",
    "rectangle": "Hình chữ nhật",
    "triangle": "Hình tam giác",
}
LABEL_ASCII = {
    "circle": "Hinh tron",
    "rectangle": "Hinh chu nhat",
    "triangle": "Hinh tam giac",
}


def _load_font(size=18):
    for font_name in (
        "arial.ttf",
        "segoeui.ttf",
        "tahoma.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(font_name, size), True
        except Exception:
            continue
    return ImageFont.load_default(), False


def find_connected_components(binary_arr, min_pixels=60):
    """Tu cai dat gan nhan thanh phan lien thong (BFS 8 lan can) khong dung OpenCV."""
    h, w = binary_arr.shape
    visited = np.zeros((h, w), dtype=bool)
    ys, xs = np.where(binary_arr > 0)
    components = []

    for sy, sx in zip(ys, xs):
        if visited[sy, sx]:
            continue
        q = deque([(int(sy), int(sx))])
        visited[sy, sx] = True
        pts = []
        min_x = max_x = int(sx)
        min_y = max_y = int(sy)

        while q:
            cy, cx = q.popleft()
            pts.append((cy, cx))
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy
            for dy in (-1, 0, 1):
                ny = cy + dy
                if 0 <= ny < h:
                    for dx in (-1, 0, 1):
                        nx = cx + dx
                        if 0 <= nx < w and not visited[ny, nx] and binary_arr[ny, nx] > 0:
                            visited[ny, nx] = True
                            q.append((ny, nx))

        if len(pts) >= min_pixels:
            components.append((pts, (min_x, min_y, max_x + 1, max_y + 1)))
    return components


def detect_and_classify_shapes(pil_img, model, max_work_side=320, min_pixels=60):
    steps = {}
    orig_rgb = pil_img.convert("RGB")
    ow, oh = orig_rgb.size

    scale = min(1.0, max_work_side / max(ow, oh))
    work_w, work_h = max(1, int(ow * scale)), max(1, int(oh * scale))
    work_gray = orig_rgb.convert("L").resize((work_w, work_h), Image.Resampling.BILINEAR)
    steps["01_Grayscale"] = np.array(work_gray)

    blur_arr = np.array(work_gray.filter(ImageFilter.GaussianBlur(radius=1.0)), dtype=np.uint8)
    steps["02_GaussianBlur"] = blur_arr

    t = otsu_threshold(blur_arr)
    binary_arr = ensure_dark_background(np.where(blur_arr > t, 255, 0).astype(np.uint8))
    steps["03_Binary_Otsu"] = binary_arr

    clean_arr = morph_closing_opening(binary_arr)
    steps["04_Morphology"] = clean_arr

    components = find_connected_components(clean_arr, min_pixels=min_pixels)
    annotated = orig_rgb.copy()
    draw = ImageDraw.Draw(annotated)
    font_size = max(14, int(min(ow, oh) * 0.04))
    font, supports_unicode = _load_font(font_size)
    detections = []

    for pts, (x1, y1, x2, y2) in components:
        roi_arr = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        for py, px in pts:
            roi_arr[py - y1, px - x1] = 255

        canvas = fit_to_canvas(Image.fromarray(roi_arr, mode="L"), target_size=64, inner_ratio=0.78)
        inp = (np.array(canvas, dtype=np.float32) / 255.0).reshape(1, 64, 64, 1)

        probs = model.predict(inp, verbose=0)[0]
        idx = int(np.argmax(probs))
        label = SHAPE_LABELS[idx]
        conf = float(probs[idx])

        ox1, oy1 = int(x1 / scale), int(y1 / scale)
        ox2, oy2 = int(x2 / scale), int(y2 / scale)

        detections.append({
            "label": label,
            "label_vi": LABEL_VI[label],
            "confidence": conf,
            "bbox": (ox1, oy1, ox2 - ox1, oy2 - oy1),
        })

        draw.rectangle([ox1, oy1, ox2, oy2], outline=(0, 185, 40), width=3)
        lbl_txt = LABEL_VI[label] if supports_unicode else LABEL_ASCII[label]
        text = f"{lbl_txt} ({conf * 100:.1f}%)"
        ty = max(2, oy1 - font_size - 6)
        tb = draw.textbbox((ox1, ty), text, font=font)
        draw.rectangle([tb[0] - 2, tb[1] - 2, tb[2] + 3, tb[3] + 2], fill=(255, 255, 255))
        draw.text((ox1, ty), text, fill=(0, 145, 30), font=font)

    steps["05_Detected"] = np.array(annotated)
    return annotated, detections, steps

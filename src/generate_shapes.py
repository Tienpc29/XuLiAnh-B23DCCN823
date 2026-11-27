import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def draw_circle(img_size=64):
    img = Image.new("L", (img_size, img_size), 0)
    draw = ImageDraw.Draw(img)
    r = random.randint(12, img_size // 2 - 6)
    cx = random.randint(r + 3, img_size - r - 3)
    cy = random.randint(r + 3, img_size - r - 3)
    bbox = (cx - r, cy - r, cx + r, cy + r)
    if random.random() < 0.5:
        draw.ellipse(bbox, fill=255)
    else:
        draw.ellipse(bbox, outline=255, width=random.randint(2, 5))
    return img


def draw_rectangle(img_size=64):
    img = Image.new("L", (img_size, img_size), 0)
    draw = ImageDraw.Draw(img)
    w = random.randint(18, img_size - 16)
    h = random.randint(18, img_size - 16)
    cx = random.randint(img_size // 2 - 6, img_size // 2 + 6)
    cy = random.randint(img_size // 2 - 6, img_size // 2 + 6)
    angle = np.deg2rad(random.uniform(0, 180))
    corners = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    pts = [(float(x), float(y)) for x, y in (corners @ rot.T + np.array([cx, cy]))]
    if random.random() < 0.5:
        draw.polygon(pts, fill=255)
    else:
        draw.polygon(pts, outline=255, width=random.randint(2, 5))
    return img


def draw_triangle(img_size=64):
    img = Image.new("L", (img_size, img_size), 0)
    draw = ImageDraw.Draw(img)
    r = random.randint(16, img_size // 2 - 5)
    cx = random.randint(img_size // 2 - 5, img_size // 2 + 5)
    cy = random.randint(img_size // 2 - 5, img_size // 2 + 5)
    base = random.uniform(0, 360)
    angles = [base, base + random.uniform(95, 145), base + random.uniform(215, 265)]
    pts = [
        (
            float(np.clip(cx + r * np.cos(np.deg2rad(a)), 3, img_size - 4)),
            float(np.clip(cy + r * np.sin(np.deg2rad(a)), 3, img_size - 4)),
        )
        for a in angles
    ]
    if random.random() < 0.5:
        draw.polygon(pts, fill=255)
    else:
        draw.polygon(pts, outline=255, width=random.randint(2, 5))
    return img


def generate_dataset(output_dir="data/shapes", samples_per_class=2000, train_ratio=0.8):
    random.seed(42)
    np.random.seed(42)
    gens = {"circle": draw_circle, "rectangle": draw_rectangle, "triangle": draw_triangle}
    for cls_name, fn in gens.items():
        for split in ("train", "test"):
            os.makedirs(os.path.join(output_dir, split, cls_name), exist_ok=True)
        n_train = int(samples_per_class * train_ratio)
        for i in range(samples_per_class):
            img = fn(64)
            if random.random() < 0.3:
                img = img.filter(ImageFilter.GaussianBlur(radius=0.8))
            split = "train" if i < n_train else "test"
            img.save(os.path.join(output_dir, split, cls_name, f"{cls_name}_{i}.png"))
    print("Da tao xong 6.000 anh hinh hoc tai:", output_dir)


if __name__ == "__main__":
    generate_dataset()

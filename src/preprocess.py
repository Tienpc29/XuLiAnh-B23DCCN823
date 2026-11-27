import numpy as np
from PIL import Image, ImageFilter, ImageOps


def otsu_threshold(gray_arr):
    """Tu cai dat thuat toan phan nguong Otsu bang NumPy."""
    hist, _ = np.histogram(gray_arr.ravel(), bins=256, range=(0, 256))
    prob = hist / float(gray_arr.size)
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256))
    mu_t = mu[-1]

    denom = omega * (1.0 - omega)
    sigma_b2 = np.zeros(256, dtype=np.float64)
    valid = denom > 0
    sigma_b2[valid] = ((mu_t * omega[valid] - mu[valid]) ** 2) / denom[valid]

    max_val = sigma_b2.max()
    if max_val <= 0:
        return 127
    best = np.where(sigma_b2 == max_val)[0]
    return int(np.mean(best))


def ensure_dark_background(binary_arr):
    """Kiem tra 4 canh vien anh; neu nen sang (> 127) thi dao mau ve nen den, net trang."""
    border = np.concatenate([
        binary_arr[0, :], binary_arr[-1, :],
        binary_arr[:, 0], binary_arr[:, -1],
    ])
    if border.mean() > 127:
        return (255 - binary_arr).astype(np.uint8)
    return binary_arr


def morph_closing_opening(binary_arr):
    """Closing (Gian -> Co) noi net dut, sau do Opening (Co -> Gian) xoa dom nhieu."""
    img = Image.fromarray(binary_arr, mode="L")
    img = img.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    img = img.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    return np.array(img, dtype=np.uint8)


def fit_to_canvas(roi_img, target_size=28, inner_ratio=0.72):
    """Thu phong giu nguyen ty le khung hinh va can giua vao khung vuong nen den."""
    w, h = roi_img.size
    inner_size = max(1, int(target_size * inner_ratio))
    scale = min(inner_size / w, inner_size / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = roi_img.resize((nw, nh), Image.Resampling.BILINEAR)

    canvas = Image.new("L", (target_size, target_size), 0)
    canvas.paste(resized, ((target_size - nw) // 2, (target_size - nh) // 2))
    return canvas


def preprocess_character(pil_img, target_size=28):
    steps = {}
    gray = pil_img.convert("L")
    steps["01_Grayscale"] = np.array(gray)

    enhanced = ImageOps.autocontrast(gray, cutoff=1)
    steps["02_AutoContrast"] = np.array(enhanced)

    blur = enhanced.filter(ImageFilter.GaussianBlur(radius=1.2))
    blur_arr = np.array(blur, dtype=np.uint8)
    steps["03_GaussianBlur"] = blur_arr

    t = otsu_threshold(blur_arr)
    binary_arr = np.where(blur_arr > t, 255, 0).astype(np.uint8)
    binary_arr = ensure_dark_background(binary_arr)
    steps["04_Otsu_Inverted"] = binary_arr

    morph_arr = morph_closing_opening(binary_arr)
    steps["05_Morphology"] = morph_arr

    morph_img = Image.fromarray(morph_arr, mode="L")
    bbox = morph_img.getbbox()
    cropped = morph_img.crop(bbox) if bbox is not None else morph_img
    steps["06_Cropped"] = np.array(cropped)

    centered = fit_to_canvas(cropped, target_size=target_size, inner_ratio=0.72)
    smoothed = centered.filter(ImageFilter.GaussianBlur(radius=0.6))
    final_arr = np.array(smoothed, dtype=np.uint8)
    steps["07_Centered_Final"] = final_arr

    model_input = (final_arr.astype("float32") / 255.0).reshape(1, target_size, target_size, 1)
    return model_input, steps

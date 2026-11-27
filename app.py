import inspect
import os
import string
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

# Dam bao tuong thich streamlit-drawable-canvas tren nhieu phien ban Streamlit
try:
    import streamlit.elements.image as _st_img
    if not hasattr(_st_img, "image_to_url"):
        from streamlit.elements.lib.image_utils import image_to_url as _i2u
        _st_img.image_to_url = _i2u
except Exception:
    pass

from streamlit_drawable_canvas import st_canvas
from src.preprocess import preprocess_character
from src.shape_detector import detect_and_classify_shapes

st.set_page_config(page_title="Nhận dạng Chữ viết & Hình học CNN", layout="wide")
st.title("Hệ thống Nhận dạng Chữ số (0–9), Chữ cái (A–Z) & Phát hiện Hình học")
st.caption("Xử lý ảnh thuần Pillow + NumPy (không sử dụng OpenCV) kết hợp mạng nơ-ron tích chập CNN")

_IMG_SIG = inspect.signature(st.image).parameters


def show_img(container, img, caption=None):
    if "use_container_width" in _IMG_SIG:
        container.image(img, caption=caption, use_container_width=True)
    else:
        container.image(img, caption=caption, use_column_width=True)


@st.cache_resource
def load_model_safe(path):
    return keras.models.load_model(path)


mode = st.sidebar.radio(
    "Chọn chế độ nhận dạng:",
    [
        "Chữ số viết tay (0–9)",
        "Chữ cái viết tay (A–Z)",
        "Phát hiện Hình học (Tròn, Chữ nhật, Tam giác)",
    ],
)
show_steps = st.sidebar.checkbox("Hiển thị từng bước xử lý ảnh", value=True)
input_method = st.sidebar.radio("Nguồn ảnh đầu vào:", ["Vẽ trực tiếp", "Tải ảnh lên"])

pil_img = None
col_in, col_out = st.columns([1, 1.35])

with col_in:
    st.subheader("1. Đầu vào")
    if input_method == "Tải ảnh lên":
        uploaded = st.file_uploader("Chọn tệp ảnh (.png, .jpg, .jpeg)", type=["png", "jpg", "jpeg"])
        if uploaded is not None:
            pil_img = Image.open(uploaded).convert("RGB")
            show_img(st, pil_img, caption="Ảnh đầu vào")
    else:
        stroke_width = st.slider("Độ dày nét vẽ:", 4, 20, 12)
        canvas = st_canvas(
            stroke_width=stroke_width,
            stroke_color="#000000",
            background_color="#FFFFFF",
            height=300,
            width=300,
            drawing_mode="freedraw",
            key="canvas_draw",
        )
        if canvas.image_data is not None:
            pil_img = Image.fromarray(canvas.image_data.astype("uint8"), mode="RGBA").convert("RGB")

with col_out:
    st.subheader("2. Kết quả nhận dạng")
    run_btn = st.button("Nhận dạng", type="primary")

    if run_btn:
        if pil_img is None:
            st.warning("Vui lòng tải ảnh lên hoặc vẽ vào khung bên trái trước khi bấm Nhận dạng.")
        elif np.std(np.array(pil_img.convert("L"))) < 1.0:
            st.warning("Khung vẽ đang trống! Hãy vẽ chữ hoặc hình trước khi bấm Nhận dạng.")
        else:
            if mode.startswith("Phát hiện"):
                model_path = "models/shapes_cnn.keras"
                if not os.path.exists(model_path):
                    st.error(f"Không tìm thấy tệp mô hình: `{model_path}`. Hãy chép 3 tệp .keras từ Colab vào thư mục models/.")
                else:
                    model = load_model_safe(model_path)
                    annotated, detections, steps = detect_and_classify_shapes(pil_img, model)
                    show_img(st, annotated, caption="Kết quả phát hiện nhiều hình học")
                    if len(detections) == 0:
                        st.info("Không phát hiện được hình học nào (hãy vẽ nét đậm hơn hoặc ảnh rõ tương phản hơn).")
                    else:
                        st.success(f"Phát hiện được **{len(detections)}** hình học trong ảnh:")
                        for i, d in enumerate(detections, 1):
                            st.write(f"{i}. **{d['label_vi']}** — Độ tin cậy: `{d['confidence'] * 100:.1f}%`")
                    if show_steps:
                        st.markdown("---")
                        st.subheader("Các bước xử lý ảnh (Pillow + NumPy + BFS CCL)")
                        cols = st.columns(len(steps))
                        for c, (name, arr) in zip(cols, steps.items()):
                            show_img(c, arr, caption=name)
            else:
                is_digit = mode.startswith("Chữ số")
                model_path = "models/mnist_cnn.keras" if is_digit else "models/az_cnn.keras"
                labels = list("0123456789") if is_digit else list(string.ascii_uppercase)

                if not os.path.exists(model_path):
                    st.error(f"Không tìm thấy tệp mô hình: `{model_path}`. Hãy chép 3 tệp .keras từ Colab vào thư mục models/.")
                else:
                    model = load_model_safe(model_path)
                    inp, steps = preprocess_character(pil_img, target_size=28)
                    probs = model.predict(inp, verbose=0)[0]
                    top3 = np.argsort(probs)[::-1][:3]

                    st.success(f"Kết quả dự đoán: **{labels[top3[0]]}** (Độ tin cậy: **{probs[top3[0]] * 100:.2f}%**)")
                    st.write("**Top 3 dự đoán cao nhất:**")
                    for idx in top3:
                        st.write(f"- **{labels[idx]}**: {probs[idx] * 100:.2f}%")
                        st.progress(float(probs[idx]))

                    if show_steps:
                        st.markdown("---")
                        st.subheader("7 bước tiền xử lý ảnh ký tự (Pillow + NumPy)")
                        cols = st.columns(len(steps))
                        for c, (name, arr) in zip(cols, steps.items()):
                            show_img(c, arr, caption=name)

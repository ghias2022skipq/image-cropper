import io
import zipfile
from pathlib import Path

import cv2
import streamlit as st
import tifffile

from crop import CROP_H, CROP_W, crop, read_image

st.set_page_config(page_title="Pogo pin cropper", layout="wide")
st.title("Pogo pin cropper")
st.write(f"Upload camera images. Each bottom view is cropped to {CROP_W} × {CROP_H}.")

files = st.file_uploader("Images", type=["mim", "tif", "tiff"],
                         accept_multiple_files=True)
sensitivity = st.slider("Detection sensitivity (lower finds fainter pins)", 5, 80, 25)

if files and st.button(f"Crop {len(files)} images", type="primary"):
    buffer = io.BytesIO()
    done, failed, preview = 0, [], None
    bar = st.progress(0.0)
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, f in enumerate(files, 1):
            try:
                img = read_image(f.getvalue())
                result, (left, top) = crop(img, sensitivity)
                tif = io.BytesIO()
                tifffile.imwrite(tif, result, photometric="rgb")
                zf.writestr(f"{Path(f.name).stem}.tif", tif.getvalue())
                done += 1
                if preview is None:
                    cv2.rectangle(img, (left, top), (left + CROP_W, top + CROP_H),
                                  (255, 0, 0), 8)
                    preview = (f.name, img, result)
            except Exception as e:
                failed.append(f"{f.name}: {e}")
            bar.progress(i / len(files))
    st.session_state.out = (buffer.getvalue(), done, failed, preview)

if files and "out" in st.session_state:
    data, done, failed, preview = st.session_state.out
    for message in failed:
        st.error(message)
    if preview:
        name, full, result = preview
        st.subheader(name)
        st.image(full, caption="Detected area", width=700)
        st.image(result, caption="Cropped result")
        st.download_button(f"Download {done} cropped images", data,
                           "cropped.zip", "application/zip")

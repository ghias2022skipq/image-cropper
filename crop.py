"""Crop the bottom pogo pin view out of .mim / .tif images.

Folder mode:  python crop.py            (opens a folder picker)
              python crop.py D:/images  (uses that folder)
"""
import io
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile

CROP_W, CROP_H = 3365, 255


def read_image(source):
    """Read a path or bytes as 8-bit RGB. Matrox .mim files are normally TIFF inside."""
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    img = tifffile.imread(source)
    if img.ndim == 3 and img.shape[0] in (3, 4):   # planar: (bands, h, w)
        img = np.moveaxis(img, 0, -1)
    if img.dtype != np.uint8:                      # e.g. 10/12/16-bit cameras
        img = (img.astype(np.float32) * 255 / max(int(img.max()), 1)).astype(np.uint8)
    if img.ndim == 2:
        img = np.dstack([img] * 3)
    return img[..., :3].copy()


def find_bottom_view(rgb, sensitivity=25):
    """Return (x, y, w, h) of the lowest long object, i.e. the bottom view."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.int16)
    h, w = gray.shape
    side = int(w * 0.06)
    # Background level of each row, taken from the left and right margins
    edges = np.hstack([gray[:, :side], gray[:, -side:]])
    background = np.median(edges, axis=1, keepdims=True)
    mask = (np.abs(gray - background) > sensitivity).astype(np.uint8) * 255
    # Remove thin horizontal lines, then join the parts of one pin
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 201), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    pins = [s[:4] for s in stats[1:n] if s[2] > 0.4 * w and 30 < s[3] < CROP_H]
    if not pins:
        raise ValueError("No pin found. Try a lower sensitivity value.")
    return tuple(int(v) for v in max(pins, key=lambda s: s[1]))


def crop(rgb, sensitivity=25):
    """Return (cropped image, crop box). The output is always CROP_W x CROP_H."""
    x, y, w, h = find_bottom_view(rgb, sensitivity)
    H, W = rgb.shape[:2]
    if W < CROP_W or H < CROP_H:
        raise ValueError(f"Image {W}x{H} is smaller than the crop size.")
    if w > CROP_W:
        raise ValueError(f"Pin is {w}px long, wider than the {CROP_W}px crop.")
    left = min(max(x + w // 2 - CROP_W // 2, 0), W - CROP_W)
    top = min(max(y + h // 2 - CROP_H // 2, 0), H - CROP_H)
    return rgb[top:top + CROP_H, left:left + CROP_W], (left, top)


def main():
    if len(sys.argv) > 1:
        folder = sys.argv[1]
    else:
        from tkinter import Tk, filedialog
        Tk().withdraw()
        folder = filedialog.askdirectory(title="Choose the image folder")
    if not folder:
        return
    folder = Path(folder)
    out = folder / "cropped"
    out.mkdir(exist_ok=True)
    files = sorted(p for p in folder.iterdir()
                   if p.suffix.lower() in (".mim", ".tif", ".tiff"))
    for p in files:
        try:
            result, _ = crop(read_image(p))
            tifffile.imwrite(out / f"{p.stem}.tif", result, photometric="rgb")
            print("OK    ", p.name)
        except Exception as e:
            print("FAILED", p.name, "-", e)
    print(f"{len(files)} files processed. Results are in {out}")


if __name__ == "__main__":
    main()

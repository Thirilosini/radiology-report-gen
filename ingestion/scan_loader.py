import io
import numpy as np
from PIL import Image
import pydicom

def _to_uint8(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    low, high = float(np.min(arr)), float(np.max(arr))
    if high <= low:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip((arr - low) / (high - low) * 255.0, 0, 255).astype(np.uint8)

def load_scan_image(file_bytes: bytes, filename: str) -> tuple[Image.Image, dict]:
    meta = {"filename": filename, "modality": "Image", "slices": 1}
    if filename.lower().endswith(".dcm"):
        ds = pydicom.dcmread(io.BytesIO(file_bytes))
        meta["modality"] = str(getattr(ds, "Modality", "DICOM")).strip() or "DICOM"
        pixels = ds.pixel_array
        if pixels.ndim == 3:
            meta["slices"] = int(pixels.shape[0])
            pixels = pixels[pixels.shape[0] // 2]
        img = Image.fromarray(_to_uint8(pixels)).convert("RGB")
    else:
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    meta["width"], meta["height"] = img.size
    return img, meta

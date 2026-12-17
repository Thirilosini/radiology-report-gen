import io
import numpy as np
import pydicom
from PIL import Image


def _to_float_scalar(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, pydicom.multival.MultiValue):
        return float(value[0]) if len(value) > 0 else None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalize_slice_to_uint8(arr_2d: np.ndarray, ds: pydicom.Dataset | None = None) -> np.ndarray:
    img = arr_2d.astype(np.float32)

    if ds is not None:
        slope = _to_float_scalar(getattr(ds, "RescaleSlope", None))
        intercept = _to_float_scalar(getattr(ds, "RescaleIntercept", None))
        if slope is not None:
            img = img * slope
        if intercept is not None:
            img = img + intercept

        window_center = _to_float_scalar(getattr(ds, "WindowCenter", None))
        window_width = _to_float_scalar(getattr(ds, "WindowWidth", None))

        if window_center is not None and window_width is not None and window_width > 0:
            low = window_center - (window_width / 2.0)
            high = window_center + (window_width / 2.0)
            img = np.clip((img - low) / (high - low), 0.0, 1.0)
        else:
            vmin = float(np.min(img))
            vmax = float(np.max(img))
            if vmax > vmin:
                img = np.clip((img - vmin) / (vmax - vmin), 0.0, 1.0)
            else:
                img = np.zeros_like(img, dtype=np.float32)

        photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).strip().upper()
        if photometric == "MONOCHROME1":
            img = 1.0 - img
    else:
        vmin = float(np.min(img))
        vmax = float(np.max(img))
        if vmax > vmin:
            img = np.clip((img - vmin) / (vmax - vmin), 0.0, 1.0)
        else:
            img = np.zeros_like(img, dtype=np.float32)

    return (img * 255.0).astype(np.uint8)


def load_scan_stack(file_bytes: bytes, filename: str) -> tuple[list[Image.Image], dict]:
    """Load a DICOM volume/frame or standard image into RGB PIL slices plus metadata."""
    lower_name = (filename or "").lower()

    if lower_name.endswith(".dcm"):
        ds = pydicom.dcmread(io.BytesIO(file_bytes))
        pixel_array = ds.pixel_array

        if pixel_array.ndim == 2:
            raw_slices = [pixel_array]
        elif pixel_array.ndim == 3:
            raw_slices = [pixel_array[idx] for idx in range(pixel_array.shape[0])]
        else:
            raise ValueError(f"Unsupported DICOM pixel array shape: {pixel_array.shape}")

        pil_slices = [
            Image.fromarray(_normalize_slice_to_uint8(slice_2d, ds)).convert("RGB")
            for slice_2d in raw_slices
        ]

        pixel_spacing = getattr(ds, "PixelSpacing", None)
        orientation = getattr(ds, "ImageOrientationPatient", None)

        metadata = {
            "filename": filename,
            "modality": str(getattr(ds, "Modality", "DICOM")),
            "slices": len(pil_slices),
            "width": pil_slices[0].width,
            "height": pil_slices[0].height,
            "photometric_interpretation": str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")),
            "pixel_spacing": [float(v) for v in pixel_spacing] if pixel_spacing is not None else None,
            "image_orientation_patient": [float(v) for v in orientation] if orientation is not None else None,
        }
        return pil_slices, metadata

    pil_img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    metadata = {
        "filename": filename,
        "modality": "Image",
        "slices": 1,
        "width": pil_img.width,
        "height": pil_img.height,
    }
    return [pil_img], metadata


def load_scan_image(file_bytes: bytes, filename: str) -> tuple[Image.Image, dict]:
    """Return the middle slice (or single image) and metadata for backward compatibility."""
    slices, metadata = load_scan_stack(file_bytes, filename)
    middle_idx = len(slices) // 2
    return slices[middle_idx], metadata

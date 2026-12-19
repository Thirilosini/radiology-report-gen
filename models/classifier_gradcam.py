from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

DEFAULT_LABELS = [
    "No Finding / Normal",
    "Consolidation / Opacity",
    "Pleural / Structural Abnormality",
]


def unpack_checkpoint(checkpoint: object) -> tuple[dict, list[str] | None]:
    """Read both the current and legacy checkpoint formats."""
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a dictionary containing model weights.")

    state_dict = checkpoint.get("model_state_dict")
    if state_dict is None:
        state_dict = checkpoint.get("state_dict")
    if state_dict is None:
        # Also allow a raw state_dict saved directly by torch.save(model.state_dict()).
        if checkpoint and all(torch.is_tensor(value) for value in checkpoint.values()):
            state_dict = checkpoint
        else:
            raise ValueError(
                "Checkpoint has no 'model_state_dict' or 'state_dict' entry."
            )

    labels = checkpoint.get("classes")
    if labels is not None:
        labels = [str(label) for label in labels]
    return state_dict, labels


class CxRGradCamAnalyzer:
    def __init__(self, weights_path: str = "weights/cxr_resnet18.pt", labels: list[str] | None = None):
        self.device = torch.device("cpu")
        self.weights_path = Path(weights_path)
        self.has_custom_weights = self.weights_path.is_file()
        self.is_ready = False

        checkpoint = None
        if self.has_custom_weights:
            try:
                checkpoint = torch.load(self.weights_path, map_location=self.device)
                state_dict, checkpoint_labels = unpack_checkpoint(checkpoint)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not read classifier checkpoint at {self.weights_path}: {exc}"
                ) from exc
            self.labels = labels or checkpoint_labels or DEFAULT_LABELS
        else:
            self.labels = labels or DEFAULT_LABELS

        # Do not use ImageNet weights with a newly randomized medical-classification head.
        # Inference remains disabled until a compatible, trained checkpoint is available.
        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, len(self.labels))

        if checkpoint is not None:
            try:
                self.model.load_state_dict(state_dict, strict=True)
            except RuntimeError as exc:
                raise RuntimeError(
                    "Classifier checkpoint architecture or class count does not match "
                    f"the configured model: {exc}"
                ) from exc
            self.is_ready = True

        self.model.to(self.device)
        self.model.eval()

        self._activations = None
        self._gradients = None
        target_layer = self.model.layer4[-1]
        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _forward_hook(self, module, inputs, output):
        self._activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self._gradients = grad_output[0].detach()

    def analyze(self, image: Image.Image) -> dict:
        if not self.is_ready:
            raise RuntimeError(
                "No trained chest X-ray checkpoint is available. Train the model and "
                "place the compatible checkpoint at weights/cxr_resnet18.pt before "
                "running classification. No medical prediction was generated."
            )

        rgb_img = image.convert("RGB")
        input_tensor = self.preprocess(rgb_img).unsqueeze(0).to(self.device)
        input_tensor.requires_grad_(True)

        self.model.zero_grad()
        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1).squeeze(0)

        top_idx = int(torch.argmax(probs).item())
        top_score = float(probs[top_idx].item())

        logits[0, top_idx].backward()

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True)).squeeze().cpu().numpy()

        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam, dtype=np.float32)

        cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(
            rgb_img.size, Image.Resampling.BILINEAR
        )
        cam_norm = np.asarray(cam_img, dtype=np.float32) / 255.0

        heatmap = np.zeros((*cam_norm.shape, 3), dtype=np.float32)
        heatmap[..., 0] = np.clip(cam_norm * 1.4, 0.0, 1.0)
        heatmap[..., 1] = np.clip((cam_norm - 0.35) * 1.5, 0.0, 1.0)

        base_arr = np.asarray(rgb_img, dtype=np.float32) / 255.0
        alpha = (cam_norm * 0.45)[..., None]
        overlay_arr = np.clip((1.0 - alpha) * base_arr + alpha * heatmap, 0.0, 1.0)
        overlay_pil = Image.fromarray((overlay_arr * 255).astype(np.uint8))

        prob_map = {
            self.labels[i]: round(float(probs[i].item()), 4)
            for i in range(len(self.labels))
        }

        return {
            "top_label": self.labels[top_idx],
            "top_confidence": round(top_score, 4),
            "probabilities": prob_map,
            "gradcam_overlay": overlay_pil,
            "using_custom_weights": self.has_custom_weights,
        }

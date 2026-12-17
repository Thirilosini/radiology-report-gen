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


class CxRGradCamAnalyzer:
    def __init__(self, weights_path: str = "weights/cxr_resnet18.pt", labels: list[str] | None = None):
        self.device = torch.device("cpu")
        self.labels = labels or DEFAULT_LABELS
        self.weights_path = Path(weights_path)
        self.has_custom_weights = self.weights_path.exists()

        self.model = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT if not self.has_custom_weights else None
        )
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, len(self.labels))

        if self.has_custom_weights:
            state = torch.load(self.weights_path, map_location=self.device)
            if isinstance(state, dict) and "model_state_dict" in state:
                self.model.load_state_dict(state["model_state_dict"])
            else:
                self.model.load_state_dict(state)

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

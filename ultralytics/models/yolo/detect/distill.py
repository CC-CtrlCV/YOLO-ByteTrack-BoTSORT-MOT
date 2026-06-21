# Ultralytics YOLO, AGPL-3.0 license
"""Detection trainer with teacher-student feature distillation."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import LOGGER, RANK
from ultralytics.utils.torch_utils import unwrap_model


def _parse_layers(layers) -> list[int]:
    """Parse comma-separated layer ids or an existing list of ids."""
    if layers is None or layers == "":
        return []
    if isinstance(layers, int):
        return [layers]
    if isinstance(layers, (list, tuple)):
        return [int(x) for x in layers]
    return [int(x.strip()) for x in str(layers).split(",") if x.strip()]


def _feature_attention(x: torch.Tensor) -> torch.Tensor:
    """Convert a BCHW feature map to a normalized spatial attention map."""
    x = x.abs().mean(1, keepdim=True)
    return F.normalize(x.flatten(1), dim=1).view_as(x)


class DistillationTrainer(DetectionTrainer):
    """YOLO detection trainer that adds teacher-guided attention feature distillation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher = None
        self.teacher_features = {}
        self.student_features = {}
        self._distill_hooks = []

    def _setup_train(self):
        """Set up normal detection training, then attach distillation hooks and loss wrapper."""
        super()._setup_train()
        self._setup_distillation()

    def _setup_distillation(self):
        """Load the teacher model and wrap the student loss with feature distillation."""
        teacher_path = getattr(self.args, "teacher", None)
        if not teacher_path:
            raise ValueError("distill=True requires a trained teacher checkpoint, e.g. teacher=runs/.../best.pt")
        if Path(str(teacher_path)).suffix != ".pt":
            raise ValueError(f"teacher must be a .pt checkpoint, got: {teacher_path}")

        teacher, _ = load_checkpoint(teacher_path)
        self.teacher = teacher.to(self.device).eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

        self.teacher_layers = _parse_layers(getattr(self.args, "teacher_layers", "20,23,26,29"))
        self.student_layers = _parse_layers(getattr(self.args, "student_layers", "22,25,28,31"))
        if len(self.teacher_layers) != len(self.student_layers):
            raise ValueError(
                f"teacher_layers and student_layers must have the same length, got "
                f"{self.teacher_layers} and {self.student_layers}"
            )
        if not self.teacher_layers:
            raise ValueError("At least one distillation layer must be provided.")

        self.distill_weight = float(getattr(self.args, "distill_weight", 0.5))
        self._register_feature_hooks(unwrap_model(self.model), self.student_layers, self.student_features)
        self._register_feature_hooks(self.teacher, self.teacher_layers, self.teacher_features)

        student = unwrap_model(self.model)
        original_loss = student.loss

        def distillation_loss(batch, preds=None):
            with torch.no_grad():
                self.teacher_features.clear()
                self.teacher(batch["img"])

            loss, loss_items = original_loss(batch, preds)
            distill_loss = self._feature_distillation_loss()
            return loss + self.distill_weight * distill_loss, loss_items

        student.loss = distillation_loss
        if RANK in {-1, 0}:
            LOGGER.info(
                "Distillation enabled: "
                f"teacher={teacher_path}, weight={self.distill_weight}, "
                f"teacher_layers={self.teacher_layers}, student_layers={self.student_layers}"
            )

    def _register_feature_hooks(self, model, layers: list[int], store: dict[int, torch.Tensor]):
        """Register forward hooks for selected model layers."""
        modules = getattr(model, "model", None)
        if modules is None:
            raise TypeError(f"Expected a YOLO model with a .model Sequential, got {type(model).__name__}")
        for layer in layers:
            if layer < 0 or layer >= len(modules):
                raise IndexError(f"Layer {layer} is out of range for model with {len(modules)} layers.")

            def hook(_, __, output, layer_id=layer):
                if isinstance(output, torch.Tensor):
                    store[layer_id] = output
                elif isinstance(output, (list, tuple)) and output and isinstance(output[0], torch.Tensor):
                    store[layer_id] = output[0]

            self._distill_hooks.append(modules[layer].register_forward_hook(hook))

    def _feature_distillation_loss(self) -> torch.Tensor:
        """Compute attention-map distillation loss for all configured layer pairs."""
        loss = None
        valid_pairs = 0
        for student_layer, teacher_layer in zip(self.student_layers, self.teacher_layers):
            student_feature = self.student_features.get(student_layer)
            teacher_feature = self.teacher_features.get(teacher_layer)
            if student_feature is None or teacher_feature is None:
                continue
            student_attention = _feature_attention(student_feature)
            teacher_attention = _feature_attention(teacher_feature.detach())
            if student_attention.shape[-2:] != teacher_attention.shape[-2:]:
                student_attention = F.interpolate(
                    student_attention, size=teacher_attention.shape[-2:], mode="bilinear", align_corners=False
                )
            pair_loss = F.mse_loss(student_attention, teacher_attention)
            loss = pair_loss if loss is None else loss + pair_loss
            valid_pairs += 1

        if loss is None:
            return torch.zeros((), device=self.device)
        return loss / valid_pairs

    def __del__(self):
        for hook in getattr(self, "_distill_hooks", []):
            hook.remove()

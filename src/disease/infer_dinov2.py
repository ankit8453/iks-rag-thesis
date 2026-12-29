"""Vision-v2 disease engine — DINOv2-L fine-tuned at 448 (Phase 2 "P2", background-aware augmentation).

Drop-in alternative to :class:`src.disease.infer.DiseaseInferenceEngine` (same public surface:
``class_names``, ``num_classes``, ``image_size``, ``device``, ``predict``, ``predict_with_embedding``),
selected by ``app.config.DISEASE_ENGINE``. The C-PD engine and its HF repo are untouched.

Weights : ``ankit-iiitdmj/iks-disease-v2-phase2`` / ``p2_dinov2l_bgaug_best.pt`` (a plain state_dict).
Classes : ``ankit-iiitdmj/iks-disease-v2-dinov2l`` / ``classes.json`` (the Phase-1 order the P2 head was trained on).

Preprocessing matches the evaluation that produced the 79.66% official-PlantDoc number exactly:
bicubic resize to 448x448, ImageNet mean/std, prediction = mean of softmax(image) and softmax(h-flip).
``prediction.logits`` holds log(mean prob), so ``calibration.top_confidence(logits, T=1)`` returns the
same probability the evaluation used, and temperature scaling still works on it.

Grad-CAM (``gradcam``) is the Phase-2 recipe: gradient of the predicted class w.r.t. the tokens entering
the last DINOv2 block, channel-averaged gradient weights, ReLU, 32x32 patch grid upsampled to the image.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from src.disease.infer import InferenceResult
from src.disease.model import DiseasePrediction
from src.utils.logging_setup import get_logger

_LOGGER = get_logger(__name__)

DINO_ID = "facebook/dinov2-large"
IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)


def _build_net(num_classes: int):
    """Same module layout as the training notebook's DinoNet (weight names ``b.*`` / ``h.*``).

    Built from the config only (no pretrained download) — the checkpoint overwrites every weight.
    """
    import torch  # noqa: PLC0415
    from transformers import AutoConfig, AutoModel  # noqa: PLC0415

    class DinoNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.b = AutoModel.from_config(AutoConfig.from_pretrained(DINO_ID))
            self.h = torch.nn.Linear(2 * self.b.config.hidden_size, num_classes)

        def features(self, x):
            h = self.b(pixel_values=x).last_hidden_state
            return torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)

        def forward(self, x):
            return self.h(self.features(x))

    return DinoNet()


#: transformers renamed the DINOv2 attention weights between versions (same tensors, new names).
#: The checkpoint was saved on Colab with the q_proj/... layout; older local installs use the nested one.
_ATTN_RENAMES = (
    ("attention.q_proj.", "attention.attention.query."),
    ("attention.k_proj.", "attention.attention.key."),
    ("attention.v_proj.", "attention.attention.value."),
    ("attention.o_proj.", "attention.output.dense."),
)


def _match_attention_names(state: dict, model_keys: set) -> dict:
    """Rename checkpoint keys to whichever attention layout the installed transformers builds."""
    if set(state) == model_keys:
        return state
    for a, b in _ATTN_RENAMES:
        for src, dst in ((a, b), (b, a)):
            if any(src in k for k in state) and any(dst in k for k in model_keys):
                state = {k.replace(src, dst): v for k, v in state.items()}
    return state


class DinoV2DiseaseEngine:
    """Load the P2 DINOv2-L classifier from HF Hub and run single-image inference + Grad-CAM."""

    def __init__(
        self,
        model_repo: str,
        checkpoint: str,
        classes_repo: str,
        device: str = "cpu",
        image_size: int = 448,
        tta: bool = True,
        work_dir: Path | None = None,
    ) -> None:
        import torch  # noqa: PLC0415
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        self.device = device
        self.image_size = int(image_size)
        self.tta = bool(tta)
        cache = str((Path(work_dir) if work_dir else Path("_inference")) / ".hf_cache")

        self.class_names = json.loads(
            Path(hf_hub_download(classes_repo, "classes.json", cache_dir=cache)).read_text(encoding="utf-8")
        )
        self.num_classes = len(self.class_names)
        state = torch.load(hf_hub_download(model_repo, checkpoint, cache_dir=cache),
                           map_location="cpu", weights_only=True)
        if int(state["h.weight"].shape[0]) != self.num_classes:
            raise ValueError(f"checkpoint head has {state['h.weight'].shape[0]} classes, "
                             f"classes.json has {self.num_classes}")
        self.model = _build_net(self.num_classes)
        state = _match_attention_names(state, set(self.model.state_dict()))
        self.model.load_state_dict(state, strict=True)   # strict: any layout drift must fail loudly
        self.model.to(device).eval()
        _LOGGER.info("DinoV2DiseaseEngine ready: %s/%s device=%s classes=%d res=%d tta=%s",
                     model_repo, checkpoint, device, self.num_classes, self.image_size, self.tta)

    # ------------------------------------------------------------- #

    def _pil(self, image: Any):
        import numpy as np  # noqa: PLC0415
        from PIL import Image as PILImage  # noqa: PLC0415

        if isinstance(image, PILImage.Image):
            return image.convert("RGB")
        if isinstance(image, np.ndarray):
            return PILImage.fromarray(image).convert("RGB")
        if isinstance(image, (str, Path)):
            return PILImage.open(str(image)).convert("RGB")
        raise TypeError(f"Unsupported image type: {type(image).__name__}")

    def _to_tensor(self, image: Any):
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415
        from PIL import Image as PILImage  # noqa: PLC0415

        pil = self._pil(image).resize((self.image_size, self.image_size), PILImage.Resampling.BICUBIC)
        arr = (np.asarray(pil, dtype=np.float32) / 255.0 - np.array(IMNET_MEAN, np.float32)) / np.array(
            IMNET_STD, np.float32)
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device).float()

    def _probs_and_features(self, image: Any):
        import torch  # noqa: PLC0415

        x = self._to_tensor(image)
        with torch.no_grad():
            f = self.model.features(x)
            p = self.model.h(f).softmax(1)
            if self.tta:
                p = (p + self.model(torch.flip(x, dims=[3])).softmax(1)) / 2
        return p.squeeze(0).float().cpu(), f.squeeze(0).float().cpu()

    def _result(self, probs) -> InferenceResult:
        import torch  # noqa: PLC0415

        top1 = int(probs.argmax())
        k = min(5, self.num_classes)
        tp, ti = probs.topk(k)
        pred = DiseasePrediction(
            class_index=top1, class_name=self.class_names[top1], confidence=float(probs[top1]),
            logits=[float(v) for v in torch.log(probs.clamp_min(1e-12)).tolist()],
        )
        return InferenceResult(prediction=pred,
                               top_k=[(self.class_names[int(i)], float(q)) for i, q in zip(ti, tp)])

    # ------------------------------------------------------------- #

    def predict(self, image: Any, with_gradcam: bool = False) -> InferenceResult:
        probs, _ = self._probs_and_features(image)
        res = self._result(probs)
        if with_gradcam:
            res.gradcam_overlay = self.gradcam(image).overlay_rgb
        return res

    def predict_with_embedding(self, image: Any):
        """Prediction + the 2048-d CLS||mean-patch feature the head reads (un-flipped view)."""
        import numpy as np  # noqa: PLC0415

        probs, feat = self._probs_and_features(image)
        return self._result(probs), feat.numpy().astype(np.float32)

    def gradcam(self, image: Any):
        """Phase-2 token Grad-CAM for the predicted class -> ``src.explain.gradcam.GradCAMResult``."""
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415
        from torch.nn import functional as F  # noqa: PLC0415

        from src.explain.gradcam import GradCAMResult  # noqa: PLC0415

        pil = self._pil(image)
        pred = self.predict(pil).prediction             # same (TTA) label the farmer is shown
        x = self._to_tensor(pil)
        store: dict[str, Any] = {}

        def pre(_mod, args, kwargs):
            store["a"] = args[0] if args else kwargs["hidden_states"]

        hnd = self.model.b.encoder.layer[-1].register_forward_pre_hook(pre, with_kwargs=True)
        try:
            with torch.enable_grad():
                logits = self.model(x)
                g = torch.autograd.grad(logits[0, pred.class_index], store["a"])[0]
        finally:
            hnd.remove()
        a, g = store["a"][0, 1:].detach().float(), g[0, 1:].detach().float()
        n = int(round(math.sqrt(a.shape[0])))
        cam = torch.relu(a @ g.mean(0)).reshape(n, n)
        cam = cam / (cam.max() + 1e-8)
        r = self.image_size
        heat = F.interpolate(cam[None, None], size=(r, r), mode="bilinear",
                             align_corners=False)[0, 0].cpu().numpy().astype(np.float32)

        from pytorch_grad_cam.utils.image import show_cam_on_image  # noqa: PLC0415
        from PIL import Image as PILImage  # noqa: PLC0415

        rgb = np.asarray(pil.resize((r, r), PILImage.Resampling.BICUBIC), dtype=np.float32) / 255.0
        overlay = show_cam_on_image(rgb, heat, use_rgb=True)
        if overlay.dtype != np.uint8:
            overlay = (np.clip(overlay, 0, 1) * 255).astype(np.uint8) if overlay.max() <= 1.0 else overlay.astype(np.uint8)
        return GradCAMResult(overlay_rgb=overlay, heatmap=heat, pred_label=pred.class_name,
                             pred_conf=float(pred.confidence), pred_index=int(pred.class_index))


__all__ = ["DinoV2DiseaseEngine"]

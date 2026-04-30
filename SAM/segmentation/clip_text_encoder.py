"""CLIP text encoding with template ensembling."""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPTokenizerFast


PROMPT_TEMPLATES = (
    "a photo of a {}",
    "a close-up of a {}",
    "a rendering of a {}",
    "this is a {}",
)

BACKGROUND_CLASS = "background"


def _clip_text_feature_tensor(model: CLIPModel, tokens) -> torch.Tensor:
    """
    Newer Transformers return BaseModelOutputWithPooling from get_text_features
    (projected features live in .pooler_output); older versions return a plain tensor.
    """
    tokens = tokens.to(model.device)
    raw = model.get_text_features(
        input_ids=tokens["input_ids"],
        attention_mask=tokens.get("attention_mask"),
    )
    if torch.is_tensor(raw):
        return raw
    if hasattr(raw, "pooler_output") and raw.pooler_output is not None:
        return raw.pooler_output
    raise TypeError(f"Unexpected get_text_features return type: {type(raw)}")


class CLIPTextEncoder:
    """Encode class names with multi-template averaging + L2 normalize."""

    def __init__(self, model_name: str, device: str = "cuda") -> None:
        self.device = device
        self.model_id = _hf_vision_text_id(model_name)
        self._clip = CLIPModel.from_pretrained(self.model_id).to(device)
        self._tokenizer = CLIPTokenizerFast.from_pretrained(self.model_id)
        self._clip.eval()

    @torch.no_grad()
    def encode(self, class_names: List[str]) -> Dict[str, torch.Tensor]:
        """
        Encode each class (including implicit background handling by caller).

        For each class name, all prompt templates are encoded, averaged, then L2-normalized.
        """
        out: Dict[str, torch.Tensor] = {}
        for name in class_names:
            texts = [t.format(name) for t in PROMPT_TEMPLATES]
            tokens = self._tokenizer(
                texts,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            feats = _clip_text_feature_tensor(self._clip, tokens)
            feats = F.normalize(feats, dim=-1)
            pooled = feats.mean(dim=0)
            pooled = F.normalize(pooled.unsqueeze(0), dim=-1).squeeze(0)
            out[name] = pooled
        bg = BACKGROUND_CLASS
        if bg not in out:
            bg_texts = [t.format(bg) for t in PROMPT_TEMPLATES]
            tokens = self._tokenizer(
                bg_texts,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            feats = _clip_text_feature_tensor(self._clip, tokens)
            feats = F.normalize(feats, dim=-1)
            pooled = feats.mean(dim=0)
            pooled = F.normalize(pooled.unsqueeze(0), dim=-1).squeeze(0)
            out[bg] = pooled
        return out


def _hf_vision_text_id(short_name: str) -> str:
    """Map OpenAI-style CLIP names to HuggingFace model ids."""
    mapping = {
        "ViT-B/16": "openai/clip-vit-base-patch16",
        "ViT-B-16": "openai/clip-vit-base-patch16",
        "ViT-L/14": "openai/clip-vit-large-patch14",
        "ViT-L-14": "openai/clip-vit-large-patch14",
    }
    if short_name in mapping:
        return mapping[short_name]
    if "/" in short_name or short_name.startswith("openai/") or short_name.startswith("laion/"):
        return short_name
    raise ValueError(f"Unknown CLIP model_name: {short_name}")

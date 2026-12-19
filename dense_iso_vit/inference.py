"""Loading the trained checkpoint and running the model."""
import os

import torch

from .model import ImageSRTransformer

CHECKPOINT = "sr_best_v4_resumed.pt"
HUB_REPO = "Sathya77/Dense-Iso-ViT-SR"   # the 287 MB checkpoint lives on Hugging Face, not in git


def checkpoint_path(path: str = CHECKPOINT) -> str:
    """The local checkpoint if it exists, otherwise a cached download from the Hugging Face Space."""
    if os.path.exists(path):
        return path
    from huggingface_hub import hf_hub_download
    return hf_hub_download(HUB_REPO, CHECKPOINT, repo_type="space")


def load_model(path: str = CHECKPOINT, device: str = "cpu"):
    """Build the network, load the trained weights and return (model in eval mode, checkpoint dict)."""
    # weights_only: never run code hidden in a downloaded file
    checkpoint = torch.load(checkpoint_path(path), map_location="cpu", weights_only=True)
    model = ImageSRTransformer()
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), checkpoint

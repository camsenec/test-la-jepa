"""Frozen encoders: V-JEPA 2.1 ViT-L/16 (vision) and FLAN-T5-large (text), plus the image preparation they share.

Vision: each camera is encoded on its own as a 2-frame clip (the frame before and the current frame, one V-JEPA
tubelet). Frames are the dataset's 320x240 images resized to 320x256 (multiples of the 16-pixel patch; V-JEPA 2.1
uses RoPE and accepts non-square inputs), ImageNet-normalised. The 16x20 grid of final-layer features (1024-D, the
encoder's own last norm) is mean-pooled 2x2 into 8x10 observation tokens; future targets are pooled once more to 4x5.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VJEPA_DIR = os.path.join(REPO, "third_party", "vjepa2")
VJEPA_CKPT = os.path.join(VJEPA_DIR, "checkpoints", "vjepa2_1_vitl_dist_vitG_384.pt")
FLAN_T5 = os.path.join(REPO, "third_party", "hf", "flan-t5-large")


def resolve_feats(path: str) -> str:
    """The feature directory a checkpoint was trained on. Checkpoints record an absolute path; when that path does not
    exist (the checkpoint came from another machine), look for the same runs/... path inside this repository."""
    if os.path.isdir(path):
        return path
    i = path.find("/runs/")
    alt = os.path.join(REPO, path[i + 1:]) if i >= 0 else os.path.join(REPO, path)
    if not os.path.isdir(alt):
        raise FileNotFoundError(f"feature directory not found: {path} (also tried {alt})")
    return alt

IMG_WH = (320, 256)  # encoder input per camera (W, H)
GRID = (16, 20)  # patch grid (H, W) at IMG_WH
OBS_POOL, FUT_POOL = 2, 4  # obs tokens 8x10, future tokens 4x5
FEAT_DIM = 1024
TEXT_LEN = 32
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)


def load_vjepa(device="cuda", dtype=torch.bfloat16):
    """V-JEPA 2.1 ViT-L/16 (distilled from ViT-G, 384 px pretraining), EMA encoder weights, eval mode, frozen."""
    if VJEPA_DIR not in sys.path:
        sys.path.insert(0, VJEPA_DIR)
    from app.vjepa_2_1.models import vision_transformer as vit

    enc = vit.vit_large(
        patch_size=16, img_size=(384, 384), num_frames=64, tubelet_size=2, use_sdpa=True, use_SiLU=False,
        wide_SiLU=True, uniform_power=False, use_rope=True, img_temporal_dim_size=1, interpolate_rope=True,
    )
    sd = torch.load(VJEPA_CKPT, map_location="cpu", mmap=True, weights_only=False)["ema_encoder"]
    sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}
    missing, unexpected = enc.load_state_dict(sd, strict=False)
    assert not [k for k in missing if "pos_embed" not in k], missing
    enc.requires_grad_(False)
    return enc.to(device=device, dtype=dtype).eval()


def prep_frame(img) -> torch.Tensor:
    """uint8 HxWx3 (any size; the dataset stores 320x240) -> float CHW in [0,1] at IMG_WH."""
    im = Image.fromarray(img) if isinstance(img, np.ndarray) else img
    if im.size != IMG_WH:
        im = im.resize(IMG_WH, Image.BILINEAR)
    return torch.from_numpy(np.asarray(im.convert("RGB"))).permute(2, 0, 1).float().div(255.0)


@torch.no_grad()
def encode_clips(enc, prev: torch.Tensor, cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """prev, cur: (B, 3, H, W) in [0,1] -> (obs (B, 80, 1024), fut (B, 20, 1024)) float32, row-major tokens."""
    dev = next(enc.parameters()).device
    dtype = next(enc.parameters()).dtype
    x = torch.stack([prev, cur], dim=2).to(dev)  # (B, 3, 2, H, W)
    x = ((x - MEAN.to(dev)) / STD.to(dev)).to(dtype)
    # V-JEPA's RoPE rotates q/k in float32 while v stays in the weight dtype; autocast keeps the attention call in
    # one dtype (bf16 on the GPU).
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        z = enc(x).float()  # (B, 320, 1024)
    B = z.shape[0]
    g = z.view(B, GRID[0], GRID[1], FEAT_DIM).permute(0, 3, 1, 2)
    obs = F.avg_pool2d(g, OBS_POOL).flatten(2).transpose(1, 2)
    fut = F.avg_pool2d(g, FUT_POOL).flatten(2).transpose(1, 2)
    return obs, fut


def load_text_encoder(device="cuda"):
    from transformers import AutoTokenizer, T5EncoderModel

    tok = AutoTokenizer.from_pretrained(FLAN_T5)
    model = T5EncoderModel.from_pretrained(FLAN_T5, torch_dtype=torch.float32).to(device).eval()
    return tok, model


@torch.no_grad()
def encode_texts(tok, model, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """-> (emb (N, TEXT_LEN, 1024) float16, mask (N, TEXT_LEN) bool); padded positions are zero."""
    b = tok(texts, padding="max_length", truncation=True, max_length=TEXT_LEN, return_tensors="pt")
    dev = next(model.parameters()).device
    h = model(input_ids=b.input_ids.to(dev), attention_mask=b.attention_mask.to(dev)).last_hidden_state
    m = b.attention_mask.bool()
    h = h.float().cpu() * m[..., None]
    assert int(m.sum(1).max()) < TEXT_LEN, "instruction longer than TEXT_LEN tokens"
    return h.half().numpy(), m.numpy()

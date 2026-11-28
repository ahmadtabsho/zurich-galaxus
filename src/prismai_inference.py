"""PrismAI inference: unpack a model backup zip and classify product images, one by one or from a csv.

The preprocessing, prompt and model code below are copied verbatim from
src/apertus_siglip_dinov2_6heads_hf_v3.ipynb (marked "FROM THE NOTEBOOK"), so predictions match training.

Command line:
    python src/prismai_inference.py --zip prismai_models_20261128-1330.zip --image photo.jpg \
        --title "Bosch Serie 6 washing machine" --brand Bosch --category "Domestic Appliances (SDA/MDA)"
    python src/prismai_inference.py --zip prismai_models_20261128-1330.zip --csv data/dev.csv --out predictions.csv \
        --sample-submission data/sample_submission.csv

In a notebook:
    import sys; sys.path.insert(0, "src"); import prismai_inference as P
    P.load("prismai_models_20261128-1330.zip")            # or a folder that holds runs/<run>/...
    P.predict_image("photo.jpg", title="...", brand="...")
    P.predict_csv("data/dev.csv", "predictions.csv")

Needs: a CUDA GPU with bfloat16 (24 GB+, or --four-bit for less), the pinned packages of the notebook
(Swiss AI transformers branch, peft 0.22.0, accelerate, bitsandbytes for --four-bit), and access to the gated
swiss-ai/Apertus-v1.5-8B (log in with `hf auth login`; the token is never read or printed by this script).
"""
import argparse
import hashlib
import json
import math
import random
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

# ---------------------------------------------------------------- classes (metric.py of the competition)
VALID_CLASSES = {
    "subject": ["full_product", "detail_closeup", "accessories", "packaging", "package_and_product",
                "multipack_trade_unit", "delivery_scope", "product_grouping", "multiview", "energy_label",
                "infographic", "logo", "placeholder"],
    "background": ["white", "color", "scene_lifestyle"],
    "perspective": ["front_head_on", "front_angle_left", "front_angle_right", "back_head_on", "back_angle_left",
                    "back_angle_right", "left_side", "right_side", "top_down", "bottom_up"],
    "individuals": ["individual_present", "none"],
    "text_classification": ["certification_seal", "technical_specs", "promotional_text", "other",
                            "nutritional_info", "none"],
    "text_language": ["German", "English", "French", "Italian", "Dutch", "other", "none"],
}
DIMENSIONS = ["subject", "background", "perspective", "individuals", "text_classification", "text_language"]
CLASSES = {dim: sorted(VALID_CLASSES[dim]) for dim in DIMENSIONS}
CLASS_TO_IDX = {dim: {c: i for i, c in enumerate(CLASSES[dim])} for dim in DIMENSIONS}
NUM_CLASSES = {dim: len(CLASSES[dim]) for dim in DIMENSIONS}

# ---------------------------------------------------------------- settings (filled from MANIFEST.json by load())
APERTUS_NAME = "swiss-ai/Apertus-v1.5-8B"
SIGLIP_NAME = "google/siglip-so400m-patch14-384"
DINOV2_NAME = "facebook/dinov2-large"
SIGLIP_SIZE = 384
DINOV2_SIZE = 378
SPATIAL_POOL_GRID = 9
VISION_UNFREEZE_LAYERS = 2
USE_PRODUCT_CONTEXT = True
SCALE_JITTER_MIN = 0.85
COMPUTE_DTYPE = torch.bfloat16
TTA_DIMS = ["subject", "background", "perspective", "individuals"]  # mirror view averaged in; never text dims
HARD_NON_NUTRI_CATEGORIES = {
    "Computing", "Mobiles", "Office & Gaming", "Furniture",
    "Apparel & Baby", "Consumer Electronics", "Domestic Appliances (SDA/MDA)",
}

tokenizer = siglip = dinov2 = apertus = llm_backbone = embed_layer = head_module = None
D_LLM = None
RUNS = []  # [(run name, checkpoint dir, multipliers or None)]

# ================================================================ FROM THE NOTEBOOK: perspective mirror map
MIRRORED_PERSPECTIVES = {
    "front_angle_left": "front_angle_right",
    "front_angle_right": "front_angle_left",
    "back_angle_left": "back_angle_right",
    "back_angle_right": "back_angle_left",
    "left_side": "right_side",
    "right_side": "left_side",
}

FLIP_PERM = np.arange(NUM_CLASSES["perspective"])
for _a, _b in MIRRORED_PERSPECTIVES.items():
    FLIP_PERM[CLASS_TO_IDX["perspective"][_a]] = CLASS_TO_IDX["perspective"][_b]

# ================================================================ FROM THE NOTEBOOK: image preprocessing
SIGLIP_MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32)
SIGLIP_STD = np.array([0.5, 0.5, 0.5], dtype=np.float32)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def opaque_rgb_on_white(image: Image.Image):
    has_trans_flag = (image.mode in ("RGBA", "LA", "PA")) or ("transparency" in image.info)
    if not has_trans_flag:
        return image.convert("RGB"), 0.0
    rgba = image.convert("RGBA")
    alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
    trans_ratio = float((alpha < 255).sum()) / float(max(1, alpha.size))
    canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    canvas.alpha_composite(rgba)
    return canvas.convert("RGB"), trans_ratio

def pad_to_square_neutral(image: Image.Image, fill_rgb=(255, 255, 255)):
    w, h = image.size
    if w == h:
        return image
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill_rgb)
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    return canvas

def process_image_and_meta(image_file: str, mirrored: bool = False, scale_jitter: bool = False):
    raw_bytes = Path(image_file).read_bytes()
    file_md5 = hashlib.md5(raw_bytes).hexdigest()

    with Image.open(image_file) as im:
        orig_w, orig_h = im.size
        rgb, trans_ratio = opaque_rgb_on_white(im)
    if mirrored:
        rgb = ImageOps.mirror(rgb)

    # 16x16 RGB thumbnail hash for perceptual duplicate detection across resolutions
    thumb16 = np.asarray(rgb.resize((16, 16), Image.BILINEAR), dtype=np.uint8)
    thumb16_md5 = hashlib.md5(thumb16.tobytes()).hexdigest()

    arr = np.asarray(rgb, dtype=np.float32)
    h, w, _ = arr.shape
    mean_b = float(arr.mean())
    std_b = float(arr.std())

    patch = max(1, min(6, h // 4, w // 4))
    c_tl = float(arr[:patch, :patch].mean())
    c_tr = float(arr[:patch, -patch:].mean())
    c_bl = float(arr[-patch:, :patch].mean())
    c_br = float(arr[-patch:, -patch:].mean())
    corners = [c_tl, c_tr, c_bl, c_br]
    corner_mean = float(np.mean(corners))
    corners_ge_250 = sum(1 for c in corners if c >= 250.0)

    edge_top = float(arr[:2, :, :].mean())
    edge_bot = float(arr[-2:, :, :].mean())
    edge_left = float(arr[:, :2, :].mean())
    edge_right = float(arr[:, -2:, :].mean())
    edges_cut = sum(1 for e in (edge_top, edge_bot, edge_left, edge_right) if e < 242.0)

    # v2: light random zoom-out. Only when the border is clean white and nothing touches the frame, so the white
    # margin is invisible and every pixel rule feature above stays true. The margin keeps the aspect ratio.
    if scale_jitter and edges_cut == 0 and min(edge_top, edge_bot, edge_left, edge_right) >= 252.0 and min(orig_w, orig_h) >= 32:
        zoom = random.uniform(SCALE_JITTER_MIN, 1.0)
        canvas_w, canvas_h = round(rgb.width / zoom), round(rgb.height / zoom)
        canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
        canvas.paste(rgb, (round((canvas_w - rgb.width) * random.random()), round((canvas_h - rgb.height) * random.random())))
        rgb = canvas

    interp = Image.NEAREST if max(orig_w, orig_h) < 32 else Image.BICUBIC
    siglip_im = rgb.resize((SIGLIP_SIZE, SIGLIP_SIZE), interp)
    siglip_arr = (np.asarray(siglip_im, dtype=np.float32) / 255.0 - SIGLIP_MEAN) / SIGLIP_STD
    siglip_tensor = torch.from_numpy(siglip_arr).permute(2, 0, 1).contiguous()

    dino_im = pad_to_square_neutral(rgb).resize((DINOV2_SIZE, DINOV2_SIZE), interp)
    dino_arr = (np.asarray(dino_im, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    dino_tensor = torch.from_numpy(dino_arr).permute(2, 0, 1).contiguous()

    ar = float(orig_w) / float(max(1, orig_h))
    log_ar = math.log2(max(0.01, min(100.0, ar)))
    meta_vec = torch.tensor([
        orig_w / 2048.0,
        orig_h / 2048.0,
        log_ar / 4.0,
        1.0 if max(orig_w, orig_h) <= 16 else 0.0,
        1.0 if trans_ratio > 0.01 else 0.0,
        trans_ratio,
        corner_mean / 255.0,
        (corner_mean - 250.0) / 10.0,
        corners_ge_250 / 4.0,
        edges_cut / 4.0,
        mean_b / 255.0,
        std_b / 128.0,
    ], dtype=torch.float32)

    meta_info = {
        "orig_w": orig_w,
        "orig_h": orig_h,
        "ar": ar,
        "trans_ratio": trans_ratio,
        "corner_mean": corner_mean,
        "corners_ge_250": corners_ge_250,
        "edges_cut": edges_cut,
        "file_md5": file_md5,
        "thumb16_md5": thumb16_md5,
        "std_b": std_b,
    }
    return siglip_tensor, dino_tensor, meta_vec, meta_info

# ================================================================ FROM THE NOTEBOOK: prompt
SYSTEM_PROMPT = (
    "You classify one product image of an online shop along six dimensions: "
    "subject, background, perspective, individuals, text_classification, and text_language."
)

def build_prompt_text(row, meta_info, drop_context=False):
    visual_line = (
        f"Image specs: {meta_info['orig_w']}x{meta_info['orig_h']} px (aspect {meta_info['ar']:.2f}), "
        f"transparent_ratio={meta_info['trans_ratio']:.2f}, "
        f"corner_brightness={meta_info['corner_mean']:.1f}/255 ({meta_info['corners_ge_250']}/4 corners >=250 white threshold), "
        f"frame_edges_touched={meta_info['edges_cut']}/4."
    )
    if drop_context or not USE_PRODUCT_CONTEXT:
        user_text = f"{visual_line}\nClassify this product image along all six dimensions."
    else:
        user_text = (
            f"Product: {row['product_title']}\n"
            f"Brand: {row['brand']}\n"
            f"Product type: {row['product_type']}\n"
            f"Category: {row['category']} / {row['subcategory']}\n"
            f"{visual_line}\n"
            f"Classify this product image along all six dimensions."
        )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
    )

# ================================================================ FROM THE NOTEBOOK: projector and six heads
class DualVisionProjectorAndHeads(nn.Module):
    def __init__(self, d_siglip: int, d_dino: int, d_meta: int, d_llm: int, grid_out: int = 9):
        super().__init__()
        self.grid_out = grid_out
        d_fused = d_siglip + d_dino

        self.norm_siglip = nn.LayerNorm(d_siglip)
        self.norm_dino = nn.LayerNorm(d_dino)

        self.spatial_proj = nn.Sequential(
            nn.Linear(d_fused, d_llm),
            nn.GELU(),
            nn.LayerNorm(d_llm),
            nn.Linear(d_llm, d_llm),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(d_fused, d_llm),
            nn.GELU(),
            nn.LayerNorm(d_llm),
            nn.Linear(d_llm, d_llm),
        )
        self.meta_proj = nn.Sequential(
            nn.Linear(d_meta, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Linear(256, d_llm),
        )

        self.final_norm = nn.LayerNorm(d_llm)
        self.dim_queries = nn.ParameterDict({
            dim: nn.Parameter(torch.randn(1, 1, d_llm) * 0.02)
            for dim in DIMENSIONS
        })

        d_head = 512
        self.dim_bottlenecks = nn.ModuleDict({
            dim: nn.Sequential(
                nn.Linear(d_llm * 2 + d_meta, d_head),
                nn.GELU(),
                nn.LayerNorm(d_head),
                nn.Dropout(0.10),
            )
            for dim in DIMENSIONS
        })

        self.cond_proj = nn.Linear(d_head * 2, d_head)

        self.classifiers = nn.ModuleDict({
            dim: nn.Linear(d_head, NUM_CLASSES[dim])
            for dim in DIMENSIONS
        })

    def encode_visual_tokens(self, siglip_feats: torch.Tensor, dino_patch_feats: torch.Tensor, dino_cls: torch.Tensor, meta_vecs: torch.Tensor):
        B, N, _ = siglip_feats.shape
        H = W = int(math.isqrt(N))
        assert H * W == N, f"Expected square patch grid, got {N}"

        s_norm = self.norm_siglip(siglip_feats.float())
        d_norm = self.norm_dino(dino_patch_feats.float())
        d_cls_norm = self.norm_dino(dino_cls.float())

        fused_patches = torch.cat([s_norm, d_norm], dim=-1)
        spatial_2d = fused_patches.transpose(1, 2).reshape(B, -1, H, W)
        pooled_2d = F.adaptive_avg_pool2d(spatial_2d, (self.grid_out, self.grid_out))
        pooled_seq = pooled_2d.flatten(2).transpose(1, 2)

        spatial_tokens = self.spatial_proj(pooled_seq)
        global_feat = torch.cat([s_norm.mean(dim=1), d_cls_norm], dim=-1)
        global_token = self.global_proj(global_feat).unsqueeze(1)
        meta_token = self.meta_proj(meta_vecs.float()).unsqueeze(1)

        return torch.cat([global_token, meta_token, spatial_tokens], dim=1)

    def classify_hidden_states(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor, meta_vecs: torch.Tensor):
        H_norm = self.final_norm(hidden_states.float())
        last_hidden = H_norm[:, -1, :]
        mask_expanded = (attention_mask == 0).unsqueeze(1)

        dim_hidden = {}
        logits = {}

        for dim in DIMENSIONS:
            q = self.dim_queries[dim].expand(H_norm.size(0), -1, -1)
            attn_scores = torch.bmm(q, H_norm.transpose(1, 2)) / math.sqrt(H_norm.size(-1))
            attn_scores = attn_scores.masked_fill(mask_expanded, -1e4)
            attn_weights = F.softmax(attn_scores, dim=-1)
            attn_pooled = torch.bmm(attn_weights, H_norm).squeeze(1)

            combined = torch.cat([last_hidden, attn_pooled, meta_vecs.float()], dim=-1)
            dim_hidden[dim] = self.dim_bottlenecks[dim](combined)

        logits["subject"] = self.classifiers["subject"](dim_hidden["subject"])
        logits["background"] = self.classifiers["background"](dim_hidden["background"])

        cond_context = F.gelu(self.cond_proj(torch.cat([dim_hidden["subject"], dim_hidden["background"]], dim=-1)))
        for dim in ("perspective", "individuals", "text_classification", "text_language"):
            logits[dim] = self.classifiers[dim](dim_hidden[dim] + 0.25 * cond_context)

        return logits

# ================================================================ FROM THE NOTEBOOK: forward pass
def get_apertus_language_backbone(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(base, "model") and hasattr(base.model, "language_model"):
        return base.model.language_model
    if hasattr(base, "language_model"):
        return base.language_model
    return base.model


def extract_vision_features(siglip_pixels: torch.Tensor, dino_pixels: torch.Tensor):
    siglip_in = siglip_pixels.cuda().to(COMPUTE_DTYPE)
    dino_in = dino_pixels.cuda().to(COMPUTE_DTYPE)

    if VISION_UNFREEZE_LAYERS > 0 and (siglip.training or dinov2.training):
        s_out = siglip(pixel_values=siglip_in).last_hidden_state
        d_out = dinov2(pixel_values=dino_in).last_hidden_state
    else:
        with torch.no_grad():
            s_out = siglip(pixel_values=siglip_in).last_hidden_state
            d_out = dinov2(pixel_values=dino_in).last_hidden_state

    n_patches = s_out.shape[1]
    dino_cls = d_out[:, 0, :]
    dino_patches = d_out[:, -n_patches:, :]
    return s_out, dino_patches, dino_cls

def forward_batch(batch):
    s_feats, d_patches, d_cls = extract_vision_features(batch["siglip_pixels"], batch["dino_pixels"])
    meta_vecs = batch["meta_vecs"].cuda()
    vis_tokens = head_module.encode_visual_tokens(s_feats, d_patches, d_cls, meta_vecs).to(COMPUTE_DTYPE)

    bos_id = tokenizer.bos_token_id
    sequences = []
    for i, p_ids in enumerate(batch["prompt_ids"]):
        has_bos = (bos_id is not None and len(p_ids) > 0 and p_ids[0] == bos_id)
        head_len = 1 if has_bos else 0
        head_emb = embed_layer(torch.tensor(p_ids[:head_len], dtype=torch.long, device="cuda"))
        tail_emb = embed_layer(torch.tensor(p_ids[head_len:], dtype=torch.long, device="cuda"))
        seq = torch.cat([head_emb, vis_tokens[i], tail_emb], dim=0)
        sequences.append(seq)

    max_len = max(s.shape[0] for s in sequences)
    B = len(sequences)
    embeds = torch.zeros(B, max_len, D_LLM, dtype=COMPUTE_DTYPE, device="cuda")
    mask = torch.zeros(B, max_len, dtype=torch.long, device="cuda")
    for i, seq in enumerate(sequences):
        L = seq.shape[0]
        embeds[i, max_len - L:] = seq
        mask[i, max_len - L:] = 1
    positions = (mask.cumsum(dim=1) - 1).clamp(min=0)

    out = llm_backbone(
        inputs_embeds=embeds,
        attention_mask=mask,
        position_ids=positions,
        use_cache=False,
    )
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    logits = head_module.classify_hidden_states(hidden, mask, meta_vecs)
    return logits

# ================================================================ loading


def _unpack(source):
    """A zip is extracted next to itself (once); a folder is used as it is. Returns the folder holding runs/."""
    source = Path(source)
    if source.is_dir():
        return source
    target = source.with_suffix("")
    if not (target / "MANIFEST.json").exists():
        print(f"Extracting {source.name} -> {target} ...")
        with zipfile.ZipFile(source) as zf:
            zf.extractall(target)
    return target


def load(source, runs=None, four_bit=False):
    """Loads the base models once and finds the trained runs in source (zip or folder).
    runs: list of run names to average, None = every run in the backup."""
    global SIGLIP_SIZE, DINOV2_SIZE, SPATIAL_POOL_GRID, VISION_UNFREEZE_LAYERS, APERTUS_NAME, SIGLIP_NAME, DINOV2_NAME
    global tokenizer, siglip, dinov2, apertus, llm_backbone, embed_layer, head_module, D_LLM, RUNS, COMPUTE_DTYPE
    from peft import LoraConfig, get_peft_model
    from transformers import (Apertus1p5ForConditionalGeneration, AutoTokenizer, BitsAndBytesConfig, Dinov2Model,
                              SiglipVisionModel)

    root = _unpack(source)
    manifest = json.loads((root / "MANIFEST.json").read_text()) if (root / "MANIFEST.json").exists() else {}
    cfg = manifest.get("config", {})
    base = manifest.get("base_models", {})
    APERTUS_NAME, SIGLIP_NAME, DINOV2_NAME = base.get("apertus", APERTUS_NAME), base.get("siglip", SIGLIP_NAME), base.get("dinov2", DINOV2_NAME)
    SIGLIP_SIZE, DINOV2_SIZE = cfg.get("SIGLIP_SIZE", SIGLIP_SIZE), cfg.get("DINOV2_SIZE", DINOV2_SIZE)
    SPATIAL_POOL_GRID = cfg.get("SPATIAL_POOL_GRID", SPATIAL_POOL_GRID)
    VISION_UNFREEZE_LAYERS = cfg.get("VISION_UNFREEZE_LAYERS", VISION_UNFREEZE_LAYERS)

    run_dirs = sorted(p.parent for p in root.rglob("best_head_module.pt"))
    if runs:
        run_dirs = [d for d in run_dirs if d.name in runs]
    assert run_dirs, f"no trained run (best_head_module.pt) in {root}"
    assert torch.cuda.is_available(), "a CUDA GPU is needed"
    if torch.cuda.get_device_properties(0).major < 8:
        COMPUTE_DTYPE = torch.float16
        print("WARNING: no bfloat16 on this GPU; Apertus may overflow in float16 (NaN).")

    print("Loading tokenizer, SigLIP, DINOv2 and Apertus (first time: ~25 GB download) ...")
    tokenizer = AutoTokenizer.from_pretrained(APERTUS_NAME)
    siglip = SiglipVisionModel.from_pretrained(SIGLIP_NAME, dtype=COMPUTE_DTYPE).cuda().eval()
    dinov2 = Dinov2Model.from_pretrained(DINOV2_NAME, dtype=COMPUTE_DTYPE).cuda().eval()
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=COMPUTE_DTYPE, bnb_4bit_quant_type="nf4") if four_bit else None
    apertus = Apertus1p5ForConditionalGeneration.from_pretrained(
        APERTUS_NAME, dtype=COMPUTE_DTYPE, device_map="cuda", quantization_config=quant).eval()
    lora_dir = run_dirs[0] / "best_lora"
    if lora_dir.exists():
        apertus = get_peft_model(apertus, LoraConfig.from_pretrained(str(lora_dir)))
    apertus.eval()
    llm_backbone = get_apertus_language_backbone(apertus)
    embed_layer = apertus.get_input_embeddings()
    D_LLM = embed_layer.embedding_dim
    head_module = DualVisionProjectorAndHeads(
        d_siglip=siglip.config.hidden_size, d_dino=dinov2.config.hidden_size, d_meta=12, d_llm=D_LLM,
        grid_out=SPATIAL_POOL_GRID).cuda().eval()

    RUNS = []
    for d in run_dirs:
        mult = None
        if (d / "class_multipliers.npz").exists():
            z = np.load(d / "class_multipliers.npz")
            mult = {dim: z[dim] for dim in DIMENSIONS if dim in z.files}
        RUNS.append((d.name, d, mult))
    print("Runs to average:", [r[0] for r in RUNS])
    return [r[0] for r in RUNS]


@torch.no_grad()
def _load_run(run_dir):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    head_module.load_state_dict(torch.load(run_dir / "best_head_module.pt", map_location="cuda"))
    lora_dir = run_dir / "best_lora"
    if lora_dir.exists():
        f = lora_dir / "adapter_model.safetensors"
        state = load_file(str(f), device="cuda") if f.exists() else torch.load(lora_dir / "adapter_model.bin", map_location="cuda")
        result = set_peft_model_state_dict(apertus, state)
        assert not list(getattr(result, "unexpected_keys", []) or []), "LoRA keys do not match"
    if (run_dir / "best_siglip.pt").exists():
        siglip.load_state_dict(torch.load(run_dir / "best_siglip.pt", map_location="cuda"))
        dinov2.load_state_dict(torch.load(run_dir / "best_dinov2.pt", map_location="cuda"))
    head_module.eval(); apertus.eval(); siglip.eval(); dinov2.eval()


# ================================================================ prediction
def _context_row(row):
    return {k: str(row.get(k, "") or "") for k in ("product_title", "brand", "product_type", "category", "subcategory")}


def _items(rows, mirrored):
    items = []
    for row in rows:
        s, d, meta_vec, meta = process_image_and_meta(row["image_file"], mirrored=mirrored, scale_jitter=False)
        has_context = any(row[k] for k in ("product_title", "brand", "product_type", "category", "subcategory"))
        prompt = build_prompt_text(row, meta, drop_context=not has_context)
        items.append({"s": s, "d": d, "m": meta_vec, "ids": tokenizer(prompt, add_special_tokens=False)["input_ids"], "meta": meta})
    return items


@torch.no_grad()
def _probs(rows, batch_size, mirrored):
    out = {dim: [] for dim in DIMENSIONS}
    metas = []
    for i in range(0, len(rows), batch_size):
        items = _items(rows[i:i + batch_size], mirrored)
        batch = {
            "siglip_pixels": torch.stack([x["s"] for x in items]),
            "dino_pixels": torch.stack([x["d"] for x in items]),
            "meta_vecs": torch.stack([x["m"] for x in items]),
            "prompt_ids": [x["ids"] for x in items],
        }
        logits = forward_batch(batch)
        for dim in DIMENSIONS:
            out[dim].append(F.softmax(logits[dim].float(), dim=-1).cpu().numpy())
        metas += [x["meta"] for x in items]
    return {dim: np.concatenate(out[dim]) for dim in DIMENSIONS}, metas


def _rules(probs, rows, metas):
    """The notebook's guideline rules (the duplicate-image bank needs the training labels, so it is not used here)."""
    for i, (row, meta) in enumerate(zip(rows, metas)):
        if max(meta["orig_w"], meta["orig_h"]) <= 4:
            probs["subject"][i, :] = 1e-4
            probs["subject"][i, CLASS_TO_IDX["subject"]["placeholder"]] = 1.0
        if row["category"] in HARD_NON_NUTRI_CATEGORIES:
            probs["text_classification"][i, CLASS_TO_IDX["text_classification"]["nutritional_info"]] *= 0.02
        if row["subcategory"] == "Bekleidung":
            probs["perspective"][i, CLASS_TO_IDX["perspective"]["top_down"]] *= 0.05
            probs["perspective"][i, CLASS_TO_IDX["perspective"]["bottom_up"]] *= 0.05
    return probs


def predict_rows(rows, batch_size=16, tta=True, verbose=True):
    """rows: dicts with image_file and the context fields. Returns probabilities per dimension (averaged runs)."""
    assert RUNS, "call load() first"
    rows = [{"image_file": str(r["image_file"]), **_context_row(r)} for r in rows]
    total, metas = None, None
    for name, run_dir, mult in RUNS:
        _load_run(run_dir)
        start = time.time()
        probs, metas = _probs(rows, batch_size, mirrored=False)
        if tta and TTA_DIMS:
            flip, _ = _probs(rows, batch_size, mirrored=True)
            for dim in TTA_DIMS:
                f = flip[dim][:, FLIP_PERM] if dim == "perspective" else flip[dim]
                probs[dim] = 0.5 * (probs[dim] + f)
        if mult:
            for dim, m in mult.items():
                probs[dim] = probs[dim] * m[None, :]
        for dim in DIMENSIONS:
            probs[dim] = probs[dim] / probs[dim].sum(1, keepdims=True)
            total = total or {}
            total[dim] = total.get(dim, 0) + probs[dim] / len(RUNS)
        if verbose:
            print(f"{name}: {len(rows)} images, {len(rows) / (time.time() - start):.1f} images/s")
    return _rules(total, rows, metas)


def predict_image(image_file, title="", brand="", product_type="", category="", subcategory="", tta=True):
    """One image -> {dimension: (class, probability)}. Context fields are optional but help."""
    row = {"image_file": image_file, "product_title": title, "brand": brand, "product_type": product_type,
           "category": category, "subcategory": subcategory}
    probs = predict_rows([row], batch_size=1, tta=tta, verbose=False)
    result = {}
    for dim in DIMENSIONS:
        k = int(probs[dim][0].argmax())
        result[dim] = (CLASSES[dim][k], round(float(probs[dim][0, k]), 3))
    return result


def predict_csv(csv_path, out_path="predictions.csv", sample_submission=None, batch_size=16, tta=True, limit=None):
    """A csv like dev.csv / final.csv (image_id, image_path, product_title, brand, product_type, category,
    subcategory; image_path relative to the csv). Writes image_id + six classes; with sample_submission, writes
    the full Kaggle file (other rows unchanged) and checks it."""
    csv_path = Path(csv_path)
    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    if limit:
        frame = frame.head(limit)
    frame["image_file"] = [str(csv_path.parent / p) for p in frame["image_path"]]
    missing = [p for p in frame["image_file"] if not Path(p).exists()]
    assert not missing, f"{len(missing)} images missing, e.g. {missing[:3]}"
    probs = predict_rows(frame.to_dict("records"), batch_size=batch_size, tta=tta)
    pred = pd.DataFrame({"image_id": frame["image_id"].values})
    for dim in DIMENSIONS:
        pred[dim] = np.asarray(CLASSES[dim])[probs[dim].argmax(1)]
        pred[f"{dim}_confidence"] = probs[dim].max(1).round(4)
    if sample_submission:
        sample = pd.read_csv(sample_submission, dtype=str, keep_default_na=False)
        sub = sample.set_index("image_id")
        known = pred["image_id"].isin(sub.index)
        sub.loc[pred.loc[known, "image_id"], DIMENSIONS] = pred.loc[known, DIMENSIONS].values
        sub = sub.reset_index()
        assert sub["image_id"].tolist() == sample["image_id"].tolist()
        for dim in DIMENSIONS:
            assert sub[dim].isin(CLASSES[dim]).all(), dim
        sub.to_csv(out_path, index=False)
        print(f"Wrote {out_path}: {len(sub)} rows, {int(known.sum())} predicted, the rest as in {Path(sample_submission).name}")
    else:
        pred.to_csv(out_path, index=False)
        print(f"Wrote {out_path}: {len(pred)} rows (classes + confidence)")
    return pred


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zip", required=True, help="backup zip from Section 18, or its extracted folder")
    ap.add_argument("--runs", nargs="*", help="run names to average (default: all in the backup)")
    ap.add_argument("--image", nargs="*", help="one or more image files")
    ap.add_argument("--title", default=""); ap.add_argument("--brand", default=""); ap.add_argument("--product-type", default="")
    ap.add_argument("--category", default=""); ap.add_argument("--subcategory", default="")
    ap.add_argument("--csv", help="dev.csv / final.csv style file")
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--sample-submission", help="write a full Kaggle submission in this file's row order")
    ap.add_argument("--limit", type=int, help="only the first N rows of --csv (quick test)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--four-bit", action="store_true", help="4-bit Apertus for GPUs under ~24 GB")
    args = ap.parse_args()
    if not args.image and not args.csv:
        ap.error("give --image or --csv")

    load(args.zip, runs=args.runs, four_bit=args.four_bit)
    for image in args.image or []:
        result = predict_image(image, args.title, args.brand, args.product_type, args.category, args.subcategory,
                               tta=not args.no_tta)
        print(f"\n{image}")
        for dim, (cls, p) in result.items():
            print(f"  {dim:20s} {cls:22s} {p:.3f}")
    if args.csv:
        predict_csv(args.csv, args.out, args.sample_submission, args.batch_size, not args.no_tta, args.limit)


if __name__ == "__main__":
    main()

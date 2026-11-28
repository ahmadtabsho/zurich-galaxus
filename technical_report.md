# Technical report — Apertus image typer, PrismAI

A deeper write-up than the README: what we built, how it works, and what the numbers say. The PDF version
(6 pages) is [PrismAI_Report.pdf](PrismAI_Report.pdf); its LaTeX source is [report/](report/).

- **Challenge partner:** Digitec Galaxus
- **Challenge:** Hack Apertus x Galaxus: product image classification
- **Event:** On-site Zurich
- **Team:** PrismAI — Ahmad Tabsho (lead), Tacdin Ozmen, Daniela Muc, Christina Klochko
- **Demo:** `link to video` (to add once uploaded)

## 1. Summary

Galaxus labels every product image on six dimensions (subject, background, perspective, individuals, text type,
text language; 41 classes). We built two Apertus v1.5 8B methods:

1. **CLIP projector + LoRA, JSON generation:** frozen CLIP ViT-L/14 patch features become 256 image tokens
   in Apertus's embedding space, and Apertus writes the six labels as JSON. Holdout: 0.900 weighted / 0.750 macro F1.
2. **Dual encoders + six classification heads (our best):** SigLIP-SO400M-384 and DINOv2-Large features plus pixel
   statistics become 83 visual tokens. Apertus with LoRA runs one forward pass, and six heads output 41 logits, so
   every answer is a valid class. Holdout: **0.861 macro F1**. Kaggle public leaderboard: **0.88818**.

v3 (final day) adds a weight-loading fix, a second-seed ensemble, flip test-time augmentation and cross-checked
calibration on top of the method 2 checkpoint. **v4**, our final notebook, blends these probabilities with the
team's second pipeline (`src/Prism_AI_Apertus_Vision_Kaggle.ipynb`: fusion transformers on Apertus context +
SigLIP/DINOv2 grids, and an Apertus-lead model with SigLIP, DINOv2 and V-JEPA 2 soft tokens; five published runs,
0.894 on the public leaderboard).

## 2. Architecture

```
image ──► SigLIP-384 (27×27 patches) ─┐
      └─► DINOv2-L  (27×27 patches) ──┴► per-patch concat ► 9×9 pool ► projector ─┐
pixel statistics (size, alpha, corners, edges) ─────────────► meta token ──────────┤  83 visual tokens
product context (title, brand, type, category) ► Apertus chat template ► token embeddings
                                                                                   ▼
                      Apertus v1.5 8B + LoRA (one forward pass, bfloat16)
                                                                                   ▼
                 6 attention-pooling heads ► 41 logits ► guideline rules + duplicate lookup
                 + calibrated multipliers ► submission.csv
```

- **Projector and heads:** 78.3M parameters (fp32). Per dimension, a learned query attends over the hidden
  states; with the last hidden state and the pixel statistics it feeds a 512-d bottleneck and a classifier.
  Perspective and the text heads are conditioned on the subject and background bottlenecks.
- **Post-processing:** images of 4 px or less are placeholders; `nutritional_info` is suppressed outside food
  categories; `top_down` / `bottom_up` are suppressed for clothing (guideline); exact-MD5 and perceptual-hash
  matches to unanimous human labels are blended in (75 %).

### Target architecture (mandatory)

Deployable as **a) on-premise**, **b) air-gapped** and **c) sovereign Swiss cloud**. All model weights are
open and downloaded once at build time (Hugging Face Hub); at runtime the pipeline is a single GPU process
that reads images from disk and needs no network, no external API and no closed model.

- **Build time:** pip packages (Swiss AI's transformers branch at commit `3797303d`, accelerate 1.16.0,
  peft 0.22.0, bitsandbytes 0.50.2, torch 2.8.0), model weights from the Hub, competition data from Kaggle.
- **Runtime:** local weights only. The `LLM_NAME` / `LLM_BASE_URL` / `LLM_API_KEY` variables are not used,
  since Apertus runs from local weights, not through an endpoint.

## 3. Use of Apertus

- **Model:** `swiss-ai/Apertus-v1.5-8B`
- **How it is used:** fine-tuning (LoRA) and inference, as the core of a vision-language classifier
- **Where it runs:** local weights, one NVIDIA A100 80 GB, bfloat16

Loaded with `Apertus1p5ForConditionalGeneration`; with `inputs_embeds` and no `pixel_values` only its language
model runs. LoRA r = 32, α = 64, dropout 0.05 on q, k, v, o, gate, up and down projections (79.7M trainable).
The prompt uses Apertus's chat template with thinking disabled. No quantisation on 80 GB GPUs (4-bit NF4 is
used automatically below 30 GB). Apertus overflows in float16, so a bfloat16 GPU is required (not Kaggle's T4).

## 4. Data

The Kaggle competition data (train 11,876 images, dev 5,261, final 5,292), provided by Digitec Galaxus for the
hackathon only. It is not redistributable and never committed (`.gitignore` excludes the data folder, all
csv files and images). Product images may show people; we do not store or publish them.

- **Holdout:** 600 images of 378 whole products from train.csv (seed 3407), never trained on.
- **Loss weights:** human relevant labels 1.0, consistency-filtered model prelabels 0.35, irrelevant cells 0.
- **Label repairs** (training rows only): food packs labelled `packaging` → `full_product`, transparent PNGs
  labelled `color` → `white`, a few text-type and perspective corrections, six corrupted ≤ 2 px images dropped.
- **Balancing:** smoothed inverse-frequency class weights, focal loss (γ = 1), rare classes repeated up to 3×,
  mirrored copies of text-free left/right images, light zoom-out on white-background images.

## 5. Limitations

- **Single 600-image holdout:** rare classes (`Dutch`, `Italian`, `certification_seal`) have 1–5 holdout
  examples, so per-class numbers and differences of about 0.01 are noise.
- **Weakest dimension:** text_classification (0.717 macro F1 on the holdout).
- **Compute:** a full 10-epoch run of method 2 takes about 4.3 hours on an A100; v3's second model trains 3 epochs.
- **Not tested:** other GPUs than A100/L40S, cross-validation, the 70B model.

## 6. Reproducibility

1. Hugging Face JupyterLab Space with an A100 80 GB (or L40S 48 GB), persistent storage at `/data`.
2. Space secrets: `HF_TOKEN` (license of `swiss-ai/Apertus-v1.5-8B` accepted) and `KAGGLE_API_TOKEN`
   (or `KAGGLE_USERNAME` + `KAGGLE_KEY`).
3. Upload `src/apertus_siglip_dinov2_6heads_hf_v2.ipynb` and run it from the top: it installs the pinned
   packages, downloads the data, trains and writes `runs/apertus_siglip_dinov2_6heads_v2/`.
4. Then `src/apertus_siglip_dinov2_6heads_hf_v3.ipynb` in the same Space: it reuses that checkpoint, trains a
   second model for 3 epochs, and after the passphrase writes `submission_v3.csv`.
5. `src/apertus_siglip_dinov2_6heads_hf_v4.ipynb` runs the same pipeline on its own (or, with `BLEND_ONLY = True`,
   only blends cached probabilities) and blends with the team ensemble (`BLEND_ALPHA`) into `submission_v4.csv`.
   Section 18 packs the trained weights into a zip.
6. Local inference from that zip, one image or a csv: `python src/prismai_inference.py --zip <backup.zip> --image
   photo.jpg` or `--csv final.csv --sample-submission sample_submission.csv --out submission.csv`.
7. The team pipeline: `src/Prism_AI_Apertus_Vision_Kaggle.ipynb` (Kaggle notebook that launches a Hugging Face job
   with the published runs in `khrystynaklochko/prism-ai-apertus-vision`).

Seeds: holdout split 3407, v2 training 3407, v3 second model 1234. Hardware: 1× A100-SXM4-80GB, bfloat16.

## 7. Galaxus challenge: results and resources

- **Kaggle:** team PrismAI. Public scores: **0.88818** for method 2 (v2) alone, **0.894** for the team's
  fastfusion / Apertus-lead ensemble. Final selected submission: `submission_v4.csv` (blend of both), produced by
  `src/apertus_siglip_dinov2_6heads_hf_v4.ipynb`.
- **Per dimension (holdout, method 2, macro F1):** subject 0.848, background 0.930, perspective 0.812,
  individuals 0.968, text_classification 0.717, text_language 0.892; overall **0.861**.
  Method 1 on the same holdout: 0.754, 0.878, 0.576, 0.968, 0.707, 0.617; overall 0.750 (0.900 weighted).
- **What mattered:**
  - classification heads instead of JSON generation: 0.750 → 0.861 macro F1, no parsing failures;
  - SigLIP at 384 px + DINOv2 for perspective (0.576 → 0.812) and text language (0.617 → 0.892);
  - LoRA on the language model: method 1 went from 0.205 (projector only) to 0.750 macro F1;
  - tokenizing the JSON answer as one string (piecewise tokenization made 0 of 600 answers parseable).
- **What did not work:** float16 on Kaggle T4 (NaN loss), emulated bfloat16 (30× slower), piecewise
  tokenization, projector-only training, whole-JSON parsing, transformers extras that downgrade numpy.
  Details in Section 7 of the PDF.
- **Models:** `swiss-ai/Apertus-v1.5-8B` (core, LoRA); `google/siglip-so400m-patch14-384` and
  `facebook/dinov2-large` (image encoders, last 2 blocks fine-tuned); `openai/clip-vit-large-patch14`
  (method 1, frozen); `facebook/vjepa2-vitl-fpc64-256` (team pipeline, Apertus-lead run, frozen). Reference only: the organizers' Qwen 3.5 9B notebook.
- **Resources:** 1× A100-SXM4-80GB (80 GB VRAM). Method 2: batch 8 × 2 accumulation, about 1.7 s per step in
  the warm-up stage. Method 1: batch 4 × 4, 3.3 s per step, 5.4 images/s at inference, so 100,000 images a
  day need about 5.1 A100-hours. Method 2 uses one forward pass per image without generation; its images/s
  is printed by the notebook. `fill in method 2 images/s`
- **Commit and weights:** code commit __COMMIT__ (this repository). Team pipeline weights: public
  `khrystynaklochko/prism-ai-apertus-vision` (runs ff-dev-1, ff-dev-2, ff-dev-3, ff-lead-4, ff-dev-5). Weights of
  our six-head models: packed by Section 18 of the v4 notebook (`UPLOAD_TO_HF` pushes them to a Hugging Face
  model repo and prints the revision to add here).
- **Label errors sent to the hosts:** none sent as a csv; the repairs we applied are listed in Section 4.

## License

Creative Commons Attribution 4.0 (CC-BY-4.0). All HackApertus projects are open-sourced.

## References

- Apertus v1.5: https://huggingface.co/swiss-ai/Apertus-v1.5-8B
- SigLIP: Zhai et al., *Sigmoid Loss for Language Image Pre-Training*, 2023.
- DINOv2: Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, 2023.
- CLIP: Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, 2021.
- LoRA: Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021.
- Focal loss: Lin et al., *Focal Loss for Dense Object Detection*, 2017.

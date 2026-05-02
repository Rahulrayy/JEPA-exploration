# I-JEPA Feature Visualizer

This project explores what a self-supervised vision model actually learns — without
any labels, any contrastive pairs, or any downstream task. We load Meta's pretrained
I-JEPA (Image Joint Embedding Predictive Architecture) encoder, extract patch-level
representations, and visualize them in a few different ways to understand what the
model has learned to represent.

The core question we are trying to answer is simple: if you train a model by predicting
representations instead of pixels, does it learn anything semantically meaningful?
The answer, based on what we see here, is yes — and the difference from random
initialization is striking.

---

## Background

I-JEPA was introduced by Assran et al. (2023) and trained with a deceptively simple
objective: given some visible patches of an image, predict the *representations* of
the masked patches using a context encoder and a lightweight predictor. Crucially,
the target representations come from an exponential moving average (EMA) copy of the
encoder — never from raw pixels. This forces the model to learn high-level structure
rather than memorizing textures.

The architecture is a standard ViT (Vision Transformer). We use the ViT-H/14 variant
pretrained on ImageNet-1K for 300 epochs, accessed via the official
[facebook/ijepa_vith14_1k](https://huggingface.co/facebook/ijepa_vith14_1k)
HuggingFace release.

---

## What This Repo Does

Five scripts, each answering a different question about the learned representations.
If you want a quick overview of what each one produces before running anything,
`notebooks/full_walkthrough.ipynb` walks through all five steps with inline outputs
and commentary — good for getting oriented. Once you are ready to run on your own
images, use the scripts directly as described below.

---

## Scripts

**`src/extract_embeddings.py`**
Runs all images in `data/sample_images/` through the encoder and saves patch
embeddings as `.npz` files to `outputs/embeddings/`. This is the preprocessing step —
run it first before anything else.

**`src/visualize_pca.py`**
Projects patch embeddings to their first 3 principal components and maps them to RGB.
Patches the model considers similar get similar colors. Produces one plot per image
in `outputs/pca_plots/`.

The comparison below shows four images — three F1 cars and a Joshua tree. The third
row is the most telling: the Oracle Red Bull on a plain white background. Random init
produces a large uniform region for the background. I-JEPA separates the car body,
wheels, shadow, and background as distinct semantic regions — treating them as
different *kinds of things*, not just different positions.

![PCA coloring comparison: random init vs I-JEPA pretrained](outputs/pca_plots/notebook_pca_comparison.png)

**`src/visualize_umap.py`**
Reduces all patch embeddings from all images to 2D using UMAP. Each point is one
patch, colored by source image. With I-JEPA, images with semantically similar content
cluster together even when they look different at the pixel level. Output goes to
`outputs/umap_plots/`.

The plot below shows random init (left) vs I-JEPA (right). With I-JEPA, the three F1
cars (different teams, colors, backgrounds) cluster together in the bottom left — the
model grouped them by what they are, not what they look like pixel-by-pixel. Trees
and kitchens form their own separate groups.

![UMAP of patch embeddings: random init vs I-JEPA pretrained](outputs/umap_plots/notebook_umap_comparison.png)

**`src/similarity_heatmap.py`**
Selects a query patch (by row and column in the patch grid) and computes cosine
similarity to every other patch in the image. Highlights what the model considers
related to that patch. Output goes to `outputs/heatmaps/`.

**`src/compare_random_vs_pretrained.py`**
Runs the same image through both a randomly initialized encoder and the I-JEPA
pretrained encoder side by side, showing the PCA coloring for each. This is the most
direct visualization of what pretraining actually adds. Output goes to
`outputs/comparisons/`.

---

## Quantitative Result

Beyond the visualizations, we measure **embedding isotropy** — how uniformly spread
the representations are in high-dimensional space. Average pairwise cosine similarity
is a simple proxy: lower means more spread, which means richer representations.

```
Avg cosine sim (random init):  0.4941
Avg cosine sim (I-JEPA):       0.1179
```

I-JEPA representations are roughly four times more spread than random init. Collapsed
representations where embeddings cluster in similar directions are less useful
downstream — there is simply less information being encoded per dimension.

---

## File Structure

```
project1_ijepa_visualizer/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── checkpoints/                    # Pretrained weights go here (not tracked by git)
│   └── model.safetensors
│
├── data/
│   └── sample_images/              # Drop your images here before running
│
├── src/
│   ├── model_utils.py              # Encoder loading, embedding extraction, transforms
│   ├── extract_embeddings.py       # Batch forward pass, saves .npz files to disk
│   ├── visualize_pca.py            # PCA coloring overlaid on original images
│   ├── visualize_umap.py           # UMAP scatter of all patch embeddings
│   ├── similarity_heatmap.py       # Cosine similarity map for a query patch
│   └── compare_random_vs_pretrained.py
│
├── notebooks/
│   └── full_walkthrough.ipynb      # Quick reference — all steps with inline outputs
│
└── outputs/
    ├── embeddings/
    ├── pca_plots/
    ├── umap_plots/
    ├── heatmaps/
    └── comparisons/
```

---

## Setup

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Download the pretrained checkpoint:

```python
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id="facebook/ijepa_vith14_1k", filename="model.safetensors", local_dir="checkpoints/")
hf_hub_download(repo_id="facebook/ijepa_vith14_1k", filename="config.json", local_dir="checkpoints/")
```

---

## Running on Your Own Images

Drop your images (JPG, PNG, WebP) into `data/sample_images/`, then run the scripts
in order. For best results use 8-15 images with some variety in content — the UMAP
clustering is more interesting when there are a few distinct visual categories.

```bash
# Step 1 — always run this first
python src/extract_embeddings.py

# Step 2 — PCA coloring for all images
python src/visualize_pca.py

# Step 3 — UMAP of all patch embeddings
python src/visualize_umap.py

# Step 4 — heatmap for a specific image
# Change query_row and query_col to pick a different patch (default: center)
python src/similarity_heatmap.py -image "data/sample_images/your_image.jpg"

# Step 5 — side by side random vs pretrained
python src/compare_random_vs_pretrained.py \
    -image "data/sample_images/your_image.jpg" \
    -checkpoint_path "checkpoints/model.safetensors" \
    -arch vit_huge
```

If you want to see what the outputs look like before running on your own data, open
`notebooks/full_walkthrough.ipynb` — it has all five steps with pre-computed outputs
and notes on what to look for in each visualization.

---

## A Note on the Checkpoint

The ViT-H/14 encoder has 630M parameters and the SafeTensors file is 2.5GB. It runs
comfortably for inference on a 6GB GPU (tested on RTX 3060 Laptop). The checkpoint
is in HuggingFace's I-JEPA format — `model_utils.py` uses `AutoModel` to load it so
the architecture always matches the weights correctly.

---

## References

- Assran et al. (2023) — [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243)
- LeCun (2022) — [A Path Towards Autonomous Machine Intelligence](https://openreview.net/forum?id=BZ5a1r-kVsf)
- Dosovitskiy et al. (2020) — [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)
- Ethayarajh (2019) — [How Contextual are Contextualized Word Representations?](https://arxiv.org/abs/1909.00512)
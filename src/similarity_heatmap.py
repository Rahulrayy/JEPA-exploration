import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import argparse
from pathlib import Path
from PIL import Image
from model_utils import load_encoder, get_patch_embeddings, get_image_transform, get_device


@torch.no_grad()
def get_embeddings_for_image(image_path, arch, checkpoint_path, device):
    # runs a single image through the encoder and returns patch embeddings
    transform = get_image_transform(image_size=224)
    model, cfg = load_encoder(arch=arch, checkpoint_path=checkpoint_path, device=str(device))

    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)  # (1, 3, 224, 224)

    patch_embs, _ = get_patch_embeddings(model, tensor)  # (1, num_patches, embed_dim)
    patch_embs = patch_embs.squeeze(0)         # (num_patches, embed_dim)

    return patch_embs.cpu().numpy(), cfg


def cosine_similarity_map(patch_embs, query_idx):
    # computes cosine similarity between the query patch and every other patch
    # patch_embs: (num_patches, embed_dim)
    norms = np.linalg.norm(patch_embs, axis=1, keepdims=True) + 1e-8
    normed = patch_embs / norms  # (num_patches, embed_dim)

    query_vec = normed[query_idx]    # (embed_dim,)
    sims = normed @ query_vec   # (num_patches,)

    return sims


def plot_heatmap(image_path, sims, grid_size, query_row, query_col, output_path):
    img = Image.open(image_path).convert("RGB").resize((224, 224))

    # reshape flat similarity scores into a 2d grid
    sim_grid = sims.reshape(grid_size, grid_size)  # (grid, grid)

    # upsample to 224x224 so it overlays cleanly on the image
    patch_px = 224 // grid_size
    sim_upsampled = np.kron(sim_grid, np.ones((patch_px, patch_px)))  # (224, 224)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # left: original image with query patch highlighted
    axes[0].imshow(img)
    rect_x = query_col * patch_px
    rect_y = query_row * patch_px
    rect = plt.Rectangle(
        (rect_x, rect_y), patch_px, patch_px,
        linewidth=2, edgecolor="red", facecolor="none"
    )
    axes[0].add_patch(rect)
    axes[0].set_title(f"query patch ({query_row}, {query_col})")
    axes[0].axis("off")

    # right: cosine similarity heatmap
    heatmap = axes[1].imshow(sim_upsampled, cmap="viridis", vmin=-1, vmax=1)
    axes[1].set_title("cosine similarity to query patch")
    axes[1].axis("off")
    plt.colorbar(heatmap, ax=axes[1], fraction=0.046, pad=0.04)

    plt.suptitle(Path(image_path).stem, fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"saved {output_path}")


def run(image_path, output_dir, query_row, query_col, arch, checkpoint_path, device):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    patch_embs, cfg = get_embeddings_for_image(image_path, arch, checkpoint_path, device)

    grid_size = 224 // cfg["patch_size"]
    num_patches = grid_size * grid_size

    # convert (row, col) to flat index
    query_idx = query_row * grid_size + query_col
    if query_idx >= num_patches:
        raise ValueError(f"query patch ({query_row}, {query_col}) out of range for grid {grid_size}x{grid_size}")

    print(f"grid size: {grid_size}x{grid_size}, query patch index {query_idx}")

    sims = cosine_similarity_map(patch_embs, query_idx)

    stem = Path(image_path).stem
    out_path = output_dir / f"{stem}_heatmap_r{query_row}_c{query_col}.png"
    plot_heatmap(image_path, sims, grid_size, query_row, query_col, out_path)
    print("done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-image",            required=True, help="path to a single image")
    parser.add_argument("-output_dir",       default="outputs/heatmaps")
    parser.add_argument("-query_row",        type=int, default=7)
    parser.add_argument("-query_col",        type=int, default=7)
    parser.add_argument("-arch",             default="vit_base")
    parser.add_argument("-checkpoint_path",  default=None)
    args = parser.parse_args()

    device = get_device()

    run(
        image_path=args.image,
        output_dir=args.output_dir,
        query_row=args.query_row,
        query_col=args.query_col,
        arch=args.arch,
        checkpoint_path=args.checkpoint_path,
        device=device,
    )
import torch
import numpy as np
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
from PIL import Image

from model_utils import load_encoder, get_patch_embeddings, get_image_transform, get_device
from visualize_pca import pca_to_rgb, patches_to_image


@torch.no_grad()
def get_pca_coloring(image_path, arch, checkpoint_path, device):
    # runs one image through the encoder and returns a pca-colored patch grid
    transform = get_image_transform(image_size=224)
    model, cfg = load_encoder(arch=arch, checkpoint_path=checkpoint_path, device=str(device))

    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    patch_embs, _ = get_patch_embeddings(model, tensor)
    patch_embs = patch_embs.squeeze(0).cpu().numpy()  # (num_patches, embed_dim)

    grid_size = 224 // cfg["patch_size"]
    rgb_patches = pca_to_rgb(patch_embs)
    pca_grid = patches_to_image(rgb_patches, grid_size)  # (grid, grid, 3)

    pca_img = Image.fromarray((pca_grid * 255).astype(np.uint8)).resize(
        (224, 224), resample=Image.NEAREST
    )
    return pca_img, img.resize((224, 224))


def run(image_path, output_dir, arch, checkpoint_path, device):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("running random init ...")
    pca_random, original = get_pca_coloring(image_path, arch, None, device)

    print("running pretrained ...")
    pca_pretrained, _ = get_pca_coloring(image_path, arch, checkpoint_path, device)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(original)
    axes[0].set_title("original")
    axes[0].axis("off")

    axes[1].imshow(pca_random)
    axes[1].set_title("pca- random init")
    axes[1].axis("off")

    axes[2].imshow(pca_pretrained)
    axes[2].set_title("pca -ijepa pretrained")
    axes[2].axis("off")

    stem = Path(image_path).stem
    plt.suptitle(stem, fontsize=10)
    plt.tight_layout()

    out_path = output_dir / f"{stem}_comparison.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"saved {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-image",           required=True)
    parser.add_argument("-checkpoint_path", required=True)
    parser.add_argument("-output_dir",      default="outputs/comparisons")
    parser.add_argument("-arch",            default="vit_base")
    args = parser.parse_args()

    device = get_device()

    run(
        image_path=args.image,
        output_dir=args.output_dir,
        arch=args.arch,
        checkpoint_path=args.checkpoint_path,
        device=device,
    )
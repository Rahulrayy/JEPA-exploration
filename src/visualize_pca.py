import numpy as np
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
from PIL import Image
from sklearn.decomposition import PCA


def load_embeddings(embeddings_dir):
    # loads all .npz files from the embeddings folder
    embeddings_dir = Path(embeddings_dir)
    files = sorted(embeddings_dir.glob("*.npz"))

    if len(files) == 0:
        raise RuntimeError(f"no .npz files found in {embeddings_dir}")

    data = {}
    for f in files:
        npz = np.load(f)
        data[f.stem] = {
            "patch_embs": npz["patch_embs"],  # (num_patches, embed_dim)
            "patch_size": int(npz["patch_size"]),
        }

    print(f"loaded embeddings for {len(data)} images")
    return data


def pca_to_rgb(patch_embs):
    # project patch embeddings to first 3 pca components, rescale to 0-1 for rgb
    pca = PCA(n_components=3)
    components = pca.fit_transform(patch_embs)  # (num_patches, 3)

    # normalize each component to [0, 1] independently
    for i in range(3):
        col = components[:, i]
        components[:, i] = (col - col.min()) / (col.max() - col.min() + 1e-8)

    return components  # (num_patches, 3)


def patches_to_image(patch_colors, grid_size):
    # reshape flat patch colors back into a 2d grid
    # patch_colors: (num_patches, 3)
    # returns: (grid_size, grid_size, 3)
    return patch_colors.reshape(grid_size, grid_size, 3)


def visualize_single(image_path, patch_embs, patch_size, output_path):
    img = Image.open(image_path).convert("RGB").resize((224, 224))
    grid_size = 224 // patch_size  # 14 for patch_size=16, 16 for patch_size=14

    rgb_patches = pca_to_rgb(patch_embs)           # (num_patches, 3)
    pca_img = patches_to_image(rgb_patches, grid_size)  # (grid, grid, 3)

    # upsample pca map to 224x224 for side by side comparison
    pca_pil = Image.fromarray((pca_img * 255).astype(np.uint8)).resize(
        (224, 224), resample=Image.NEAREST
    )

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(img)
    axes[0].set_title("original")
    axes[0].axis("off")

    axes[1].imshow(pca_pil)
    axes[1].set_title("pca coloring (first 3 components)")
    axes[1].axis("off")

    plt.suptitle(output_path.stem, fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def run(embeddings_dir, image_dir, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_dir = Path(image_dir)
    data = load_embeddings(embeddings_dir)

    print(f"generating pca visualizations ")

    for name, d in data.items():
        # try common extensions to find the original image
        image_path = None
        for ext in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
            candidate = image_dir / f"{name}{ext}"
            if candidate.exists():
                image_path = candidate
                break

        if image_path is None:
            print(f"  skipping {name}, original image not found in {image_dir}")
            continue

        out_path = output_dir / f"{name}_pca.png"
        visualize_single(image_path, d["patch_embs"], d["patch_size"], out_path)
        print(f"  saved {out_path.name}")

    print(f"done,results in {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-embeddings_dir", default="outputs/embeddings")
    parser.add_argument("-image_dir",      default="data/sample_images")
    parser.add_argument("-output_dir",     default="outputs/pca_plots")
    args = parser.parse_args()

    run(args.embeddings_dir, args.image_dir, args.output_dir)
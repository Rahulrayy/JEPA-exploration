import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import argparse
from pathlib import Path
from umap import UMAP


def load_all_embeddings(embeddings_dir):
    # loads patch embeddings from all .npz files
    # returns stacked array and a label per patch indicating which image it came from
    embeddings_dir = Path(embeddings_dir)
    files = sorted(embeddings_dir.glob("*.npz"))

    if len(files) == 0:
        raise RuntimeError(f"no .npz files found in {embeddings_dir}")

    all_patches = []
    all_labels = []   # integer label per patch, one per source image
    image_names = []

    for idx, f in enumerate(files):
        npz = np.load(f)
        patches = npz["patch_embs"]   # (num_patches, embed_dim)
        all_patches.append(patches)
        all_labels.extend([idx] * len(patches))
        image_names.append(f.stem)

    all_patches = np.concatenate(all_patches, axis=0)  # (total_patches, embed_dim)
    all_labels = np.array(all_labels)

    print(f"loaded {len(files)} images, {len(all_patches)} patches total")
    return all_patches, all_labels, image_names


def run_umap(patches, n_neighbors=15, min_dist=0.1, random_state=42):
    print(f"running umap on {len(patches)} patches")
    reducer = UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=2,
        random_state=random_state,
        verbose=False,
    )
    embedding = reducer.fit_transform(patches)  # (total_patches, 2)
    print("umap done")
    return embedding


def plot_umap(embedding, labels, image_names, output_path):
    num_images = len(image_names)
    colors = cm.tab20(np.linspace(0, 1, num_images))

    fig, ax = plt.subplots(figsize=(10, 8))

    for idx, name in enumerate(image_names):
        mask = labels == idx
        ax.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            c=[colors[idx]],
            label=name,
            s=8,
            alpha=0.7,
        )

    ax.set_title("umap of patch embeddings (colored by source image)")
    ax.set_xlabel("umap dim 1")
    ax.set_ylabel("umap dim 2")

    # legend outside the plot so it does not overlap the scatter
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        fontsize=7,
        markerscale=2,
        frameon=False,
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"saved {output_path}")


def run(embeddings_dir, output_dir, n_neighbors, min_dist):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    patches, labels, image_names = load_all_embeddings(embeddings_dir)
    embedding = run_umap(patches, n_neighbors=n_neighbors, min_dist=min_dist)

    out_path = output_dir / "umap_all_patches.png"
    plot_umap(embedding, labels, image_names, out_path)

    # also save the raw umap coords in case we want to replot without rerunning umap
    np.save(output_dir / "umap_embedding.npy", embedding)
    np.save(output_dir / "umap_labels.npy", labels)
    print(f"done,results in {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-embeddings_dir", default="outputs/embeddings")
    parser.add_argument("-output_dir",     default="outputs/umap_plots")
    parser.add_argument("-n_neighbors",    type=int,   default=15)
    parser.add_argument("-min_dist",       type=float, default=0.1)
    args = parser.parse_args()

    run(args.embeddings_dir, args.output_dir, args.n_neighbors, args.min_dist)
import torch
import numpy as np
import argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm

from model_utils import load_encoder, get_patch_embeddings, get_image_transform, get_device

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_images_from_dir(image_dir, transform):
    # loads all supported images from a folder, returns list of (name, tensor) pairs
    image_dir = Path(image_dir)
    paths = [p for p in sorted(image_dir.iterdir()) if p.suffix.lower() in SUPPORTED_EXTS]

    if len(paths) == 0:
        raise RuntimeError(f"no supported images found in {image_dir}")

    print(f"found {len(paths)} images in {image_dir}")

    images = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        tensor = transform(img)  # (3, H, W)
        images.append((p.stem, tensor))

    return images


@torch.no_grad()
def extract_and_save(image_dir, output_dir, arch, checkpoint_path, device, batch_size=16):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    transform = get_image_transform(image_size=224)
    model, cfg = load_encoder(arch=arch, checkpoint_path=checkpoint_path, device=str(device))

    images = load_images_from_dir(image_dir, transform)

    print(f"extracting embeddings for {len(images)} images.")

    for i in tqdm(range(0, len(images), batch_size)):
        batch = images[i: i + batch_size]
        names = [name for name, _ in batch]
        tensors = torch.stack([t for _, t in batch]).to(device)  # (B, 3, 224, 224)

        patch_embs, cls_embs = get_patch_embeddings(model, tensors)

        # save one .npz per image with both patch and cls embeddings
        for j, name in enumerate(names):
            out_path = output_dir / f"{name}.npz"
            np.savez(
                out_path,
                patch_embs=patch_embs[j].cpu().numpy(),  # (num_patches, embed_dim)
                cls_embs=cls_embs[j].cpu().numpy(),       # (embed_dim,)
                embed_dim=cfg["embed_dim"],
                patch_size=cfg["patch_size"],
            )

    print(f"done, saved {len(images)} .npz files to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-image_dir",        default="data/sample_images")
    parser.add_argument("-output_dir",       default="outputs/embeddings")
    parser.add_argument("-arch",             default="vit_base")
    parser.add_argument("-checkpoint_path",  default=None)
    parser.add_argument("-batch_size",       type=int, default=16)
    args = parser.parse_args()

    device = get_device()

    extract_and_save(
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        arch=args.arch,
        checkpoint_path=args.checkpoint_path,
        device=device,
        batch_size=args.batch_size,
    )
import torch
import timm
from pathlib import Path
from torchvision import transforms


# used when loading via timm (random init or raw .pth checkpoints)
ARCH_CONFIGS = {
    "vit_huge":  {"timm_name": "vit_huge_patch14_224",  "embed_dim": 1280, "patch_size": 14},
    "vit_large": {"timm_name": "vit_large_patch16_224", "embed_dim": 1024, "patch_size": 16},
    "vit_base":  {"timm_name": "vit_base_patch16_224",  "embed_dim": 768,  "patch_size": 16},
}


def load_encoder(arch="vit_huge", checkpoint_path=None, device="cuda"):
    # builds a vit encoder and loads ijepa weights if a checkpoint is given
    # if checkpoint_path points to a .safetensors file, loads via transformers ViTModel
    # if checkpoint_path is None, returns random init via timm

    device = torch.device(device if torch.cuda.is_available() else "cpu")

    if checkpoint_path is not None and Path(checkpoint_path).suffix == ".safetensors":
        model, cfg = _load_hf_model(checkpoint_path, device)
    else:
        model, cfg = _load_timm_model(arch, checkpoint_path, device)

    model.eval()
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"encoder ready, {total_params:.1f}M params on {device}")

    return model, cfg


def _load_timm_model(arch, checkpoint_path, device):
    # random init or raw .pth checkpoint loaded via timm

    if arch not in ARCH_CONFIGS:
        raise ValueError(f"unknown arch {arch}, choose from {list(ARCH_CONFIGS.keys())}")

    cfg = ARCH_CONFIGS[arch]

    print(f"building {arch} via timm ...")
    model = timm.create_model(
        cfg["timm_name"],
        pretrained=False,   # we load our own weights
        num_classes=0,      # drop the classification head
        global_pool="",     # keep all patch tokens, no pooling
    )

    if checkpoint_path is not None:
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"checkpoint not found at {checkpoint_path}")

        print(f"loading {path.name} ...")
        raw = torch.load(checkpoint_path, map_location="cpu")

        if "encoder" in raw:
            state_dict = raw["encoder"]
        elif "target_encoder" in raw:
            state_dict = raw["target_encoder"]
        else:
            state_dict = raw

        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        missing, unexpected = model.load_state_dict(state_dict, strict=False)

        if missing:
            print(f"missing keys: {len(missing)}, first few: {missing[:3]}")
        if unexpected:
            print(f"unexpected keys: {len(unexpected)}, first few: {unexpected[:3]}")
        if not missing and not unexpected:
            print("weights loaded cleanly")
    else:
        print("no checkpoint given, using random init")

    return model, cfg


def _load_hf_model(checkpoint_path, device):
    # use AutoModel so transformers picks the correct ijepa model class
    # requires config.json to be in the same folder as model.safetensors
    from transformers import AutoModel

    folder = str(Path(checkpoint_path).parent)
    print(f"loading ijepa model from {folder} ...")

    # local_files_only=True so it never tries to re-download the weights
    model = AutoModel.from_pretrained(folder, local_files_only=True)

    cfg = {
        "embed_dim": model.config.hidden_size,
        "patch_size": model.config.patch_size,
    }

    print(f"ijepa model loaded, embed_dim={cfg['embed_dim']}, patch_size={cfg['patch_size']}")
    return model, cfg


@torch.no_grad()
def get_patch_embeddings(model, images):
    # works for timm models and hf ijepa/vit models
    # images shape: (B, 3, H, W), already normalized
    # patch_embs shape: (B, num_patches, embed_dim)
    # cls_embs shape: (B, embed_dim)

    if hasattr(model, "forward_features"):
        # timm model
        out = model.forward_features(images)       # (B, 1 + num_patches, embed_dim)
        cls_embs = out[:, 0, :]
        patch_embs = out[:, 1:, :]
    else:
        # hf model — ijepa and vit both expose last_hidden_state
        result = model(pixel_values=images)
        out = result.last_hidden_state             # (B, seq_len, embed_dim)
        # ijepa may not have a cls token, check sequence length
        num_patches = (model.config.image_size // model.config.patch_size) ** 2
        if out.shape[1] == num_patches:
            # no cls token
            patch_embs = out
            cls_embs = out.mean(dim=1)             # fallback: mean pool as cls
        else:
            # has cls token at position 0
            cls_embs = out[:, 0, :]
            patch_embs = out[:, 1:, :]

    return patch_embs, cls_embs


def get_image_transform(image_size=224):
    # standard imagenet normalization, use this in every script for consistency
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def get_device():
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        print(f"using gpu: {torch.cuda.get_device_name(0)}")
    else:
        dev = torch.device("cpu")
        print("no gpu found, using cpu")
    return dev


if __name__ == "__main__":
    device = get_device()

    model, cfg = load_encoder(arch="vit_base", checkpoint_path=None, device=str(device))

    dummy = torch.randn(2, 3, 224, 224).to(device)
    patch_embs, cls_embs = get_patch_embeddings(model, dummy)

    print(f"patch_embs: {patch_embs.shape}")
    print(f"cls_embs:   {cls_embs.shape}")
    print(f"embed_dim:  {cfg['embed_dim']}")
    print(f"patch_size: {cfg['patch_size']}")
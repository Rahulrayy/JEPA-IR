import torch
import torch.nn as nn
import timm
import torchvision.models as tvm
import torchvision.transforms as T
import clip
from pathlib import Path


ARCH_CONFIGS = {
    "vit_huge":  {"timm_name": "vit_huge_patch14_224",  "embed_dim": 1280, "patch_size": 14},
    "vit_large": {"timm_name": "vit_large_patch16_224", "embed_dim": 1024, "patch_size": 16},
    "vit_base":  {"timm_name": "vit_base_patch16_224",  "embed_dim": 768,  "patch_size": 16},
}


def load_ijepa(checkpoint_path, arch="vit_huge", device="cuda"):
    path = Path(checkpoint_path)

    if path.suffix == ".safetensors":
        model, cfg = _load_hf_model(checkpoint_path, device)
    else:
        model, cfg = _load_timm_model(arch, checkpoint_path, device)

    model = model.to(device).eval()
    print(f"ijepa loaded, embed_dim={cfg['embed_dim']}")
    return model, cfg


def _load_timm_model(arch, checkpoint_path, device):
    cfg = ARCH_CONFIGS[arch]
    model = timm.create_model(cfg["timm_name"], pretrained=False, num_classes=0, global_pool="")

    if checkpoint_path is not None:
        raw = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        # meta checkpoints nest weights under encoder or target_encoder
        if "encoder" in raw:
            state = raw["encoder"]
        elif "target_encoder" in raw:
            state = raw["target_encoder"]
        else:
            state = raw

        state = {k.replace("module.", ""): v for k, v in state.items()}
        missing, unexpected = model.load_state_dict(state, strict=False)

        if missing:
            print(f"missing keys: {len(missing)}, first few: {missing[:3]}")
        if unexpected:
            print(f"unexpected keys: {len(unexpected)}, first few: {unexpected[:3]}")

    return model, cfg


def _load_hf_model(checkpoint_path, device):
    import os
    os.environ["TRANSFORMERS_OFFLINE"] = "1"  # stop transformers from calling home
    from transformers import AutoModel

    folder = str(Path(checkpoint_path).parent)
    model = AutoModel.from_pretrained(folder, local_files_only=True)

    cfg = {
        "embed_dim": model.config.hidden_size,
        "patch_size": model.config.patch_size,
    }
    return model, cfg


def load_clip(device="cuda"):
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()
    print("clip vitb32 loaded")
    return model, preprocess


def load_resnet(device="cuda"):
    model = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V1)
    model = nn.Sequential(*list(model.children())[:-1])  # drop fc, keep 2048-d features
    model = model.to(device).eval()
    print("resnet50 loaded")
    return model


def get_device():
    if torch.cuda.is_available():
        print(f"using gpu: {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    print("no gpu found, using cpu")
    return torch.device("cpu")


def get_transform(image_size=224):
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


@torch.no_grad()
def get_ijepa_embedding(model, images, pool="mean"):
    if hasattr(model, "forward_features"):
        # timm model
        out = model.forward_features(images)  # (B, 1+N, D) or (B, N, D)
        num_patches = out.shape[1] - 1 if out.shape[1] > 1 else out.shape[1]

        if out.shape[1] == num_patches:
            patch_tokens = out
        else:
            patch_tokens = out[:, 1:]  # strip cls token
    else:
        # hf model
        result = model(pixel_values=images)
        out = result.last_hidden_state
        num_patches = (model.config.image_size // model.config.patch_size) ** 2

        if out.shape[1] == num_patches:
            patch_tokens = out  # no cls token
        else:
            patch_tokens = out[:, 1:]

    if pool == "cls":
        # fall back to mean if no cls token
        return out[:, 0] if out.shape[1] > patch_tokens.shape[1] else patch_tokens.mean(dim=1)

    return patch_tokens.mean(dim=1)


@torch.no_grad()
def get_clip_embedding(model, images):
    return model.encode_image(images).float()


@torch.no_grad()
def get_resnet_embedding(model, images):
    feats = model(images)  # (B, 2048, 1, 1)
    return feats.squeeze(-1).squeeze(-1)


if __name__ == "__main__":
    device = get_device()

    model, cfg = load_ijepa("checkpoints/model.safetensors", device=str(device))
    dummy = torch.randn(2, 3, 224, 224).to(device)
    out = get_ijepa_embedding(model, dummy)
    print(f"ijepa output shape {out.shape}")
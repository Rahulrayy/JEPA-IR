import argparse
import numpy as np
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from model_utils import (
    load_ijepa, load_clip, load_resnet,
    get_device, get_transform,
    get_ijepa_embedding, get_clip_embedding, get_resnet_embedding
)


class OxfordDataset(Dataset):
    def __init__(self, image_dir, transform):
        self.paths = sorted(Path(image_dir).glob("*.jpg"))
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        try:
            img = Image.open(path).convert("RGB")
            return self.transform(img), path.stem
        except Exception:
            # some paris6k images are corrupted, return a black placeholder
            print(f"skipping corrupted image: {path.name}")
            dummy = Image.new("RGB", (224, 224))
            return self.transform(dummy), f"CORRUPT_{path.stem}"


def extract_and_save(model, model_name, dataloader, embed_fn, output_dir, device, embed_kwargs={}):
    all_embeddings = []
    all_names = []

    for images, names in tqdm(dataloader, desc=f"extracting {model_name}"):
        images = images.to(device)
        embs = embed_fn(model, images, **embed_kwargs)
        all_embeddings.append(embs.cpu().numpy())
        all_names.extend(names)

    embeddings = np.concatenate(all_embeddings, axis=0)

    # filter out corrupted images before saving
    mask = [not n.startswith("CORRUPT_") for n in all_names]
    embeddings = embeddings[[i for i, m in enumerate(mask) if m]]
    all_names = [n for n, m in zip(all_names, mask) if m]

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    np.save(out_path / f"{model_name}_embeddings.npy", embeddings)

    # save image names so we know which row corresponds to which image
    with open(out_path / f"{model_name}_names.txt", "w") as f:
        f.write("\n".join(all_names))

    print(f"saved {embeddings.shape} embeddings to {out_path / f'{model_name}_embeddings.npy'}")
    return embeddings, all_names


def run(args):
    device = get_device()
    transform = get_transform(image_size=224)

    dataset = OxfordDataset(args.image_dir, transform)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    print(f"found {len(dataset)} images in {args.image_dir}")

    if "ijepa" in args.models:
        model, _ = load_ijepa(args.ijepa_checkpoint, arch="vit_huge", device=str(device))
        extract_and_save(
            model, "ijepa", dataloader,
            get_ijepa_embedding, args.output_dir, device,
            embed_kwargs={"pool": args.ijepa_pool}
        )
        del model
        torch.cuda.empty_cache()

    if "clip" in args.models:
        # clip has its own preprocessing so we reload the dataset with clip's transform
        clip_model, clip_preprocess = load_clip(device=str(device))
        clip_dataset = OxfordDataset(args.image_dir, clip_preprocess)
        clip_loader = DataLoader(clip_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

        extract_and_save(
            clip_model, "clip", clip_loader,
            get_clip_embedding, args.output_dir, device
        )
        del clip_model
        torch.cuda.empty_cache()

    if "resnet50" in args.models:
        model = load_resnet(device=str(device))
        extract_and_save(
            model, "resnet50", dataloader,
            get_resnet_embedding, args.output_dir, device
        )
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-image_dir", default="data/oxford5k/images")
    parser.add_argument("-ijepa_checkpoint", default="checkpoints/model.safetensors")
    parser.add_argument("-models",     nargs="+", default=["ijepa", "clip", "resnet50"])
    parser.add_argument("-ijepa_pool",  default="mean", choices=["mean", "cls"])
    parser.add_argument("-batch_size",  type=int, default=32)
    parser.add_argument("-output_dir",  default="outputs/embeddings")
    args = parser.parse_args()

    run(args)
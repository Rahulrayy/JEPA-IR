import argparse
import numpy as np
import faiss
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from PIL import Image


def load_index(indices_dir, model_name):
    index = faiss.read_index(str(Path(indices_dir) / f"{model_name}.index"))
    with open(Path(indices_dir) / f"{model_name}_names.txt") as f:
        names = f.read().splitlines()
    return index, names


def load_gt(gt_dir, query_stem):
    def read_file(suffix):
        path = Path(gt_dir) / f"{query_stem}_{suffix}.txt"
        if not path.exists():
            return set()
        with open(path) as f:
            return set(f.read().splitlines())

    relevant = read_file("good") | read_file("ok")
    junk     = read_file("junk")
    return relevant, junk


def get_queries(gt_dir):
    paths = sorted(Path(gt_dir).glob("*_query.txt"))
    queries = []
    for p in paths:
        with open(p) as f:
            line = f.read().strip()
        img_name = line.split()[0].replace("oxc1_", "")
        queries.append((p.stem, img_name))
    return queries


def get_query_embedding(embeddings_dir, model_name, img_name, all_names):
    embeddings = np.load(
        Path(embeddings_dir) / f"{model_name}_embeddings.npy"
    ).astype(np.float32)

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / (norms + 1e-8)

    name_to_idx = {n: i for i, n in enumerate(all_names)}
    if img_name not in name_to_idx:
        return None
    return embeddings[name_to_idx[img_name]]


def load_image(image_dir, name):
    path = Path(image_dir) / f"{name}.jpg"
    if not path.exists():
        # return a grey placeholder if image missing
        return Image.new("RGB", (224, 224), color=(128, 128, 128))
    return Image.open(path).convert("RGB")


def draw_result_grid(query_img, query_name, retrieved, relevant, junk, image_dir, k, output_path):
    # filter junk from retrieved list
    retrieved_clean = [r for r in retrieved if r not in junk][:k]

    fig, axes = plt.subplots(1, k + 1, figsize=(3 * (k + 1), 3.5))

    # query image on the left with a blue border
    axes[0].imshow(query_img)
    axes[0].set_title("query", fontsize=9)
    for spine in axes[0].spines.values():
        spine.set_edgecolor("blue")
        spine.set_linewidth(4)
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    for i, name in enumerate(retrieved_clean):
        ax = axes[i + 1]
        img = load_image(image_dir, name)
        ax.imshow(img)

        # green border if relevant, red if not
        color = "green" if name in relevant else "red"
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(4)

        ax.set_title(f"rank {i+1}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.suptitle(query_name, fontsize=10, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close()


def run(args):
    index, db_names = load_index(args.indices_dir, args.model)
    queries = get_queries(args.gt_dir)

    # pick a subset of queries to visualize
    queries = queries[:args.num_queries]

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for query_stem, img_name in queries:
        query_emb = get_query_embedding(args.embeddings_dir, args.model, img_name, db_names)
        if query_emb is None:
            print(f"skipping {img_name}, not in embeddings")
            continue

        # search for more than k to account for junk filtering
        _, indices = index.search(query_emb[None], args.k + 50)
        retrieved = [db_names[idx] for idx in indices[0] if db_names[idx] != img_name]

        base_stem = query_stem.replace("_query", "")
        relevant, junk = load_gt(args.gt_dir, base_stem)

        query_img = load_image(args.image_dir, img_name)

        output_path = out / f"{args.model}_{base_stem}_top{args.k}.jpg"
        draw_result_grid(query_img, base_stem, retrieved, relevant, junk, args.image_dir, args.k, output_path)
        print(f"saved {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-indices_dir",    default="outputs/indices")
    parser.add_argument("-embeddings_dir", default="outputs/embeddings")
    parser.add_argument("-gt_dir",   default="data/oxford5k/gt_files")
    parser.add_argument("-image_dir",default="data/oxford5k/images")
    parser.add_argument("-model",  default="ijepa", choices=["ijepa", "clip", "resnet50"])
    parser.add_argument("-num_queries", type=int, default=10)
    parser.add_argument("-k",   type=int, default=5)
    parser.add_argument("-output_dir", default="outputs/figures")
    args = parser.parse_args()

    run(args)
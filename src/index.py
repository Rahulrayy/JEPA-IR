import argparse
import numpy as np
import faiss
from pathlib import Path


def load_embeddings(embeddings_dir, model_name):
    emb_path  = Path(embeddings_dir) / f"{model_name}_embeddings.npy"
    name_path = Path(embeddings_dir) / f"{model_name}_names.txt"

    embeddings = np.load(emb_path).astype(np.float32)

    with open(name_path) as f:
        names = f.read().splitlines()

    print(f"loaded {embeddings.shape} embeddings for {model_name}")
    return embeddings, names


def normalize(embeddings):
    # l2 normalize so inner product becomes cosine similarity
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / (norms + 1e-8)


def build_index(embeddings, index_type="FlatIP"):
    dim = embeddings.shape[1]

    if index_type == "FlatIP":
        index = faiss.IndexFlatIP(dim)
    elif index_type == "FlatL2":
        index = faiss.IndexFlatL2(dim)
    else:
        raise ValueError(f"unknown index type {index_type}")

    index.add(embeddings)
    print(f"built {index_type} index with {index.ntotal} vectors, dim={dim}")
    return index


def save_index(index, output_dir, model_name):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{model_name}.index"
    faiss.write_index(index, str(path))
    print(f"saved index to {path}")


def run(args):
    for model_name in args.models:
        embeddings, names = load_embeddings(args.embeddings_dir, model_name)

        if args.normalize:
            embeddings = normalize(embeddings)

        index = build_index(embeddings, args.index_type)
        save_index(index, args.output_dir, model_name)

        # also copy names file into indices dir so evaluate.py can find everything in one place
        name_path = Path(args.output_dir) / f"{model_name}_names.txt"
        with open(name_path, "w") as f:
            f.write("\n".join(names))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-embeddings_dir", default="outputs/embeddings")
    parser.add_argument("-output_dir",   default="outputs/indices")
    parser.add_argument("-models", nargs="+", default=["ijepa", "clip", "resnet50"])
    parser.add_argument("-index_type", default="FlatIP", choices=["FlatIP", "FlatL2"])
    parser.add_argument("-normalize", action="store_true", default=True)
    args = parser.parse_args()

    run(args)
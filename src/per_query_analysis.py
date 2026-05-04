import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import faiss
from pathlib import Path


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


def compute_ap(ranked, relevant, junk):
    hits = 0
    sum_precision = 0
    rank = 0

    for name in ranked:
        if name in junk:
            continue
        rank += 1
        if name in relevant:
            hits += 1
            sum_precision += hits / rank

    if len(relevant) == 0:
        return 0.0
    return sum_precision / len(relevant)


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


def compute_per_query_ap(model_name, args, queries):
    index, db_names = load_index(args.indices_dir, model_name)
    results = []

    for query_stem, img_name in queries:
        query_emb = get_query_embedding(args.embeddings_dir, model_name, img_name, db_names)
        if query_emb is None:
            continue

        _, indices = index.search(query_emb[None], 500)
        retrieved = [db_names[idx] for idx in indices[0] if db_names[idx] != img_name]

        base_stem = query_stem.replace("_query", "")
        relevant, junk = load_gt(args.gt_dir, base_stem)

        if len(relevant) == 0:
            continue

        ap = compute_ap(retrieved, relevant, junk)

        # extract landmark name from query stem e.g. 'all_souls_1' -> 'all_souls'
        landmark = "_".join(base_stem.split("_")[:-1])

        results.append({
            "query":    base_stem,
            "landmark": landmark,
            "ap":       ap,
            "n_relevant": len(relevant),
        })

    return pd.DataFrame(results)


def plot_per_query_ap(dfs, models, output_dir):
    # merge all models into one df for easy comparison
    merged = dfs[models[0]][["query", "landmark"]].copy()
    for m in models:
        merged[m] = dfs[m]["ap"].values

    merged = merged.sort_values(models[0])

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(merged))
    width = 0.25

    colors = {"ijepa": "#e07b54", "clip": "#5b8db8", "resnet50": "#6abf6a"}

    for i, m in enumerate(models):
        ax.bar(x + i * width, merged[m], width, label=m, color=colors.get(m, "grey"), alpha=0.85)

    ax.set_xticks(x + width)
    ax.set_xticklabels(merged["query"], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("average precision")
    ax.set_title("per query ap — all models")
    ax.legend()
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "per_query_ap.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("saved per_query_ap.png")


def plot_landmark_ap(dfs, models, output_dir):
    # average ap per landmark across queries
    frames = []
    for m in models:
        grp = dfs[m].groupby("landmark")["ap"].mean().reset_index()
        grp["model"] = m
        frames.append(grp)

    df = pd.concat(frames)
    landmarks = df["landmark"].unique()

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(landmarks))
    width = 0.25
    colors = {"ijepa": "#e07b54", "clip": "#5b8db8", "resnet50": "#6abf6a"}

    for i, m in enumerate(models):
        vals = [df[(df["landmark"] == l) & (df["model"] == m)]["ap"].values[0] for l in landmarks]
        ax.bar(x + i * width, vals, width, label=m, color=colors.get(m, "grey"), alpha=0.85)

    ax.set_xticks(x + width)
    ax.set_xticklabels(landmarks, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("mean ap")
    ax.set_title("mean ap per landmark")
    ax.legend()
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "landmark_ap.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("saved landmark_ap.png")


def print_winners(dfs, model_a, model_b):
    # queries where model_a beats model_b and vice versa
    merged = dfs[model_a][["query", "ap"]].rename(columns={"ap": model_a})
    merged[model_b] = dfs[model_b]["ap"].values
    merged["diff"] = merged[model_a] - merged[model_b]

    a_wins = merged[merged["diff"] > 0.1].sort_values("diff", ascending=False)
    b_wins = merged[merged["diff"] < -0.1].sort_values("diff")

    print(f"\nqueries where {model_a} beats {model_b} by >0.1 ap:")
    print(a_wins[["query", model_a, model_b, "diff"]].to_string(index=False))

    print(f"\nqueries where {model_b} beats {model_a} by >0.1 ap:")
    print(b_wins[["query", model_a, model_b, "diff"]].to_string(index=False))


def run(args):
    queries = get_queries(args.gt_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    dfs = {}
    for m in args.models:
        print(f"computing per-query ap for {m}.")
        dfs[m] = compute_per_query_ap(m, args, queries)
        dfs[m].to_csv(out / f"{m}_per_query.csv", index=False)

    plot_per_query_ap(dfs, args.models, args.output_dir)
    plot_landmark_ap(dfs, args.models, args.output_dir)

    # compare ijepa vs clip since that's the interesting pair for the report
    if "ijepa" in args.models and "clip" in args.models:
        print_winners(dfs, "ijepa", "clip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-indices_dir", default="outputs/indices")
    parser.add_argument("-embeddings_dir", default="outputs/embeddings")
    parser.add_argument("-gt_dir", default="data/oxford5k/gt_files")
    parser.add_argument("-models",    nargs="+", default=["ijepa", "clip", "resnet50"])
    parser.add_argument("-output_dir", default="outputs/figures")
    args = parser.parse_args()

    run(args)
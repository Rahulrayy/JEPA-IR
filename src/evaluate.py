import argparse
import numpy as np
import faiss
from pathlib import Path


def load_index(indices_dir, model_name):
    index = faiss.read_index(str(Path(indices_dir) / f"{model_name}.index"))
    with open(Path(indices_dir) / f"{model_name}_names.txt") as f:
        names = f.read().splitlines()
    return index, names


def load_gt(gt_dir, query_name):
    # oxford5k has 4 relevance files per query: good, ok, junk, bad
    # good + ok = relevant, junk = ignore, bad = irrelevant
    def read_file(suffix):
        path = Path(gt_dir) / f"{query_name}_{suffix}.txt"
        if not path.exists():
            return set()
        with open(path) as f:
            return set(f.read().splitlines())

    good = read_file("good")
    ok   = read_file("ok")
    junk = read_file("junk")

    relevant = good | ok  # union of good and ok is what counts as relevant
    return relevant, junk


def load_query_embeddings(embeddings_dir, model_name, queries, all_names):
    embeddings = np.load(
        Path(embeddings_dir) / f"{model_name}_embeddings.npy"
    ).astype(np.float32)

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / (norms + 1e-8)

    name_to_idx = {n: i for i, n in enumerate(all_names)}
    query_embs = []
    found = []

    for query_stem, img_name in queries:
        if img_name in name_to_idx:
            query_embs.append(embeddings[name_to_idx[img_name]])
            found.append((query_stem, img_name))
        else:
            print(f"warning: {img_name} not found in database, skipping")

    return np.stack(query_embs), found


def compute_ap(ranked_list, relevant, junk):
    # standard ap computation with junk images removed
    hits = 0
    sum_precision = 0
    rank = 0  # rank counter that ignores junk

    for name in ranked_list:
        if name in junk:
            continue  # skip junk, dont count it as a rank position
        rank += 1
        if name in relevant:
            hits += 1
            sum_precision += hits / rank

    if len(relevant) == 0:
        return 0.0

    return sum_precision / len(relevant)


def recall_at_k(ranked_list, relevant, junk, k):
    # only count non-junk results up to rank k
    non_junk = [n for n in ranked_list if n not in junk][:k]
    hits = sum(1 for n in non_junk if n in relevant)
    if len(relevant) == 0:
        return 0.0
    return hits / len(relevant)


def get_query_names(gt_dir):
    # each _query.txt contains one line: 'oxc1_<image_name> x1 y1 x2 y2'
    # we return (query_file_stem, actual_image_name) pairs
    paths = sorted(Path(gt_dir).glob("*_query.txt"))
    queries = []
    for p in paths:
        with open(p) as f:
            line = f.read().strip()
        img_name = line.split()[0].replace("oxc1_", "")  # strip the oxc1_ prefix
        queries.append((p.stem, img_name))  # e.g. ('all_souls_1_query', 'all_souls_000013')
    return queries


def evaluate_model(model_name, args, query_names):
    index, db_names = load_index(args.indices_dir, model_name)

    query_embs, found_queries = load_query_embeddings(
        args.embeddings_dir, model_name, query_names, db_names
    )

    k_max = max(args.k_values) + 200  # fetch extra to account for junk removal
    _, indices = index.search(query_embs, k_max)

    aps = []
    recalls = {k: [] for k in args.k_values}

    for i, (query_stem, img_name) in enumerate(found_queries):
        ranked = [db_names[idx] for idx in indices[i]]

        # remove the query image itself from results
        ranked = [r for r in ranked if r != img_name]

        relevant, junk = load_gt(args.gt_dir, query_stem.replace("_query", ""))

        if len(relevant) == 0:
            continue

        ap = compute_ap(ranked, relevant, junk)
        aps.append(ap)

        for k in args.k_values:
            recalls[k].append(recall_at_k(ranked, relevant, junk, k))

    results = {
        "mAP": np.mean(aps),
        **{f"R@{k}": np.mean(recalls[k]) for k in args.k_values}
    }
    return results


def run(args):
    query_names = get_query_names(args.gt_dir)
    print(f"found {len(query_names)} queries in {args.gt_dir}")

    all_results = {}
    for model_name in args.models:
        print(f"\nevaluating {model_name}...")
        results = evaluate_model(model_name, args, query_names)
        all_results[model_name] = results

    # print results table
    k_cols = [f"R@{k}" for k in args.k_values]
    header = f"{'model':<12} {'mAP':<8}" + "".join(f"{c:<8}" for c in k_cols)
    print("\n" + header)
    print("-" * len(header))

    for model_name, res in all_results.items():
        row = f"{model_name:<12} {res['mAP']:.4f}  "
        row += "".join(f"{res[c]:.4f}  " for c in k_cols)
        print(row)

    # save per-model results to csv
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for model_name, res in all_results.items():
        import csv
        with open(out / f"{model_name}_metrics.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=res.keys())
            writer.writeheader()
            writer.writerow(res)

    print(f"\nsaved metrics to {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-indices_dir",   default="outputs/indices")
    parser.add_argument("-embeddings_dir",default="outputs/embeddings")
    parser.add_argument("-gt_dir",   default="data/oxford5k/gt_files")
    parser.add_argument("-models",  nargs="+", default=["ijepa", "clip", "resnet50"])
    parser.add_argument("-k_values",  nargs="+", type=int, default=[1, 5, 10])
    parser.add_argument("-output_dir", default="outputs/metrics")
    args = parser.parse_args()

    run(args)
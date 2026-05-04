import argparse
import numpy as np
import faiss
from pathlib import Path


def load_index(indices_dir, model_name):
    index = faiss.read_index(str(Path(indices_dir) / f"{model_name}.index"))
    with open(Path(indices_dir) / f"{model_name}_names.txt") as f:
        names = f.read().splitlines()
    return index, names


def load_embeddings(embeddings_dir, model_name):
    embeddings = np.load(
        Path(embeddings_dir) / f"{model_name}_embeddings.npy"
    ).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / (norms + 1e-8)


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


def alpha_qe(query_emb, top_k_embs, alpha=3.0, n_expand=5):
    # alpha query expansion — average query with top n results weighted by similarity^alpha
    # this is the standard aqe trick from the retrieval literature
    sims = top_k_embs[:n_expand] @ query_emb  # cosine similarities
    weights = sims ** alpha
    weights = weights / weights.sum()
    expanded = weights[:, None] * top_k_embs[:n_expand]
    new_query = query_emb + expanded.sum(axis=0)
    new_query = new_query / (np.linalg.norm(new_query) + 1e-8)
    return new_query


def rerank_with_dba(query_emb, top_k_indices, embeddings, top_k_rerank, alpha=3.0):
    # database-side augmentation — expand the query using top retrieved embeddings
    top_k_embs = embeddings[top_k_indices[:top_k_rerank]]
    expanded_query = alpha_qe(query_emb, top_k_embs, alpha=alpha)
    return expanded_query


def run(args):
    index, db_names = load_index(args.indices_dir, args.model)
    embeddings = load_embeddings(args.embeddings_dir, args.model)
    name_to_idx = {n: i for i, n in enumerate(db_names)}

    queries = get_queries(args.gt_dir)

    aps_before = []
    aps_after  = []

    for query_stem, img_name in queries:
        if img_name not in name_to_idx:
            continue

        query_emb = embeddings[name_to_idx[img_name]]

        # first pass retrieval
        _, indices = index.search(query_emb[None], args.top_k_rerank + 50)
        top_indices = indices[0]
        retrieved_before = [db_names[i] for i in top_indices if db_names[i] != img_name]

        base_stem = query_stem.replace("_query", "")
        relevant, junk = load_gt(args.gt_dir, base_stem)
        if len(relevant) == 0:
            continue

        ap_before = compute_ap(retrieved_before, relevant, junk)
        aps_before.append(ap_before)

        # expand query using top retrieved results
        expanded_query = rerank_with_dba(
            query_emb, top_indices, embeddings,
            top_k_rerank=args.top_k_rerank, alpha=args.alpha
        )

        # second pass retrieval with expanded query
        _, indices2 = index.search(expanded_query[None], args.top_k_rerank + 50)
        retrieved_after = [db_names[i] for i in indices2[0] if db_names[i] != img_name]

        ap_after = compute_ap(retrieved_after, relevant, junk)
        aps_after.append(ap_after)

    map_before = np.mean(aps_before)
    map_after  = np.mean(aps_after)

    print(f"model: {args.model}")
    print(f"mAP before reranking: {map_before:.4f}")
    print(f"mAP after  reranking: {map_after:.4f}")
    print(f"delta: {map_after - map_before:+.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-indices_dir",default="outputs/indices")
    parser.add_argument("-embeddings_dir", default="outputs/embeddings")
    parser.add_argument("-gt_dir", default="data/oxford5k/gt_files")
    parser.add_argument("-model",  default="ijepa", choices=["ijepa", "clip", "resnet50"])
    parser.add_argument("-top_k_rerank", type=int, default=10)
    parser.add_argument("-alpha",type=float, default=3.0)
    args = parser.parse_args()

    run(args)
"""
Restaurant review clustering experiments.

Reproduces the semantic MiniLM and TF-IDF comparison from the
original NRP notebook, using project-relative paths.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scipy.stats import kruskal, chi2_contingency
from sentence_transformers import SentenceTransformer
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
from sklearn.preprocessing import normalize
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent.parent
ML_DIR = ROOT / "ml"
OUTPUT_DIR = ML_DIR / "reproduction"

DATA_PATH = ROOT / "data" / "semantic_sample_50000.jsonl.gz"
EMBEDDING_PATH = ML_DIR / "embeddings_minilm.npy"
CHECKPOINT_PATH = ML_DIR / "embeddings_checkpoint.json"

SEMANTIC_RESULTS = OUTPUT_DIR / "semantic_cluster_results.csv"
COMPARISON_RESULTS = OUTPUT_DIR / "cluster_comparison_results.csv"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_SEQ_LENGTH = 256

N_CLUSTERS = 8
RANDOM_STATE = 42
BATCH_SIZE = 64
CHECKPOINT_EVERY = 2500
SILHOUETTE_SAMPLE_SIZE = 5000


def load_reviews(data_path):
    """Load and validate a 50,000-review experiment sample."""

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}\n"
            "Provide a prepared JSONL.GZ file with --data."
        )

    rows = []

    with gzip.open(data_path, "rt", encoding="utf-8") as file:
        for line in file:
            rows.append(json.loads(line))

    texts = [str(row.get("text", "")) for row in rows]
    ratings = np.array([int(row["rating"]) for row in rows])

    if len(texts) != 50000:
        raise ValueError(
            f"Expected 50,000 reviews, found {len(texts)}."
        )

    if not np.isin(ratings, [1, 2, 3, 4, 5]).all():
        raise ValueError("Ratings must be between 1 and 5.")

    if any(not text.strip() for text in texts):
        raise ValueError("The sample contains blank review text.")

    print("Reviews loaded:", len(texts))
    print("Rating distribution:")
    print(pd.Series(ratings).value_counts().sort_index())

    return texts, ratings


def fingerprint_sample(texts, ratings):
    """Create a stable fingerprint of ordered review text and ratings."""
    digest = hashlib.sha256()
    for text, rating in zip(texts, ratings, strict=True):
        encoded = text.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        digest.update(int(rating).to_bytes(8, "big", signed=True))
    return digest.hexdigest()


def generate_embeddings(texts, ratings, device):
    """Generate normalized MiniLM embeddings with safe checkpoint recovery."""

    sample_sha256 = fingerprint_sample(texts, ratings)
    model = SentenceTransformer(MODEL_NAME, device=device)
    model.max_seq_length = MAX_SEQ_LENGTH

    total = len(texts)
    dimensions = model.get_sentence_embedding_dimension()

    if CHECKPOINT_PATH.exists() and EMBEDDING_PATH.exists():
        with CHECKPOINT_PATH.open(encoding="utf-8") as file:
            checkpoint = json.load(file)

        expected = {
            "sample_sha256": sample_sha256,
            "model_name": MODEL_NAME,
            "max_seq_length": MAX_SEQ_LENGTH,
            "total_reviews": total,
            "dimensions": dimensions,
        }
        mismatches = [
            key for key, value in expected.items()
            if checkpoint.get(key) != value
        ]
        if mismatches:
            raise ValueError(
                "Existing embedding checkpoint is incompatible: "
                + ", ".join(mismatches)
                + ". Remove the old local checkpoint and embedding "
                "file to start a fresh run."
            )

        completed = int(checkpoint["completed"])

        if not 0 <= completed <= total:
            raise ValueError("Invalid embedding checkpoint position.")

        embeddings = np.lib.format.open_memmap(
            EMBEDDING_PATH, mode="r+"
        )

        if embeddings.shape != (total, dimensions):
            raise ValueError("Existing embedding array has wrong shape.")

        print(f"Resuming embedding generation at {completed:,}/{total:,}")

    else:
        embeddings = np.lib.format.open_memmap(
            EMBEDDING_PATH,
            mode="w+",
            dtype="float32",
            shape=(total, dimensions),
        )
        completed = 0
        print("Starting new embedding generation.")

    print("Embedding device:", device)
    print("Embedding dimensions:", dimensions)

    for chunk_start in tqdm(
        range(completed, total, CHECKPOINT_EVERY),
        desc="Embedding reviews",
    ):
        chunk_end = min(
            chunk_start + CHECKPOINT_EVERY, total
        )

        for batch_start in range(
            chunk_start, chunk_end, BATCH_SIZE
        ):
            batch_end = min(batch_start + BATCH_SIZE, chunk_end)

            batch_embeddings = model.encode(
                texts[batch_start:batch_end],
                batch_size=BATCH_SIZE,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            embeddings[batch_start:batch_end] = batch_embeddings

        embeddings.flush()

        with CHECKPOINT_PATH.open("w", encoding="utf-8") as file:
            json.dump(
                {
                    "completed": chunk_end,
                    "total_reviews": total,
                    "dimensions": dimensions,
                    "sample_sha256": sample_sha256,
                    "model_name": MODEL_NAME,
                    "max_seq_length": MAX_SEQ_LENGTH,
                },
                file,
            )

        print(f"Checkpoint saved: {chunk_end:,}/{total:,}")

    print("Embedding generation complete.")
    return np.load(EMBEDDING_PATH, mmap_mode="r")


def calculate_statistics(labels, ratings, method_name):
    """Calculate rating association and nonparametric effect sizes."""

    table = pd.crosstab(labels, ratings).reindex(
        columns=[1, 2, 3, 4, 5],
        fill_value=0,
    )

    groups = [
        ratings[labels == cluster]
        for cluster in np.unique(labels)
    ]

    h_statistic, p_kw = kruskal(*groups)
    chi2, p_chi, degrees_freedom, expected = chi2_contingency(table)

    n = table.to_numpy().sum()
    min_dimension = min(table.shape[0] - 1, table.shape[1] - 1)

    cramers_v = np.sqrt(chi2 / (n * min_dimension))

    epsilon_squared = max(
        0,
        (h_statistic - len(groups) + 1) / (n - len(groups)),
    )

    result = {
        "method": method_name,
        "kruskal_wallis_H": h_statistic,
        "kruskal_wallis_p": p_kw,
        "epsilon_squared": epsilon_squared,
        "chi_square": chi2,
        "chi_square_p": p_chi,
        "degrees_freedom": degrees_freedom,
        "cramers_v": cramers_v,
        "expected_counts_all_at_least_5": bool(
            (expected >= 5).all()
        ),
    }

    print(f"\n========== {method_name} STATISTICS ==========")
    for key, value in result.items():
        if key != "method":
            print(f"{key}: {value}")

    return result


def summarize_clusters(labels, ratings, method_name):
    """Build a compact aggregate table for each cluster."""

    rows = []

    for cluster in sorted(np.unique(labels)):
        selected = ratings[labels == cluster]

        row = {
            "method": method_name,
            "cluster": int(cluster),
            "count": len(selected),
            "mean_rating": float(np.mean(selected)),
            "median_rating": float(np.median(selected)),
            "low_rating_percentage": float(
                np.mean(selected <= 2) * 100
            ),
        }

        for rating in range(1, 6):
            row[f"star_{rating}_percentage"] = float(
                np.mean(selected == rating) * 100
            )

        rows.append(row)

    return rows


def save_charts(results):
    """Save the four comparison charts."""

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    charts = [
        (
            "cluster",
            "Average Rating by Semantic Cluster",
            "Average Star Rating",
            "semantic_average_ratings.png",
            5,
        ),
        (
            "tfidf_cluster",
            "Average Rating by TF-IDF Cluster",
            "Average Star Rating",
            "tfidf_average_ratings.png",
            5,
        ),
    ]

    for column, title, ylabel, filename, upper in charts:
        means = results.groupby(column)["rating"].mean()

        plt.figure(figsize=(9, 5))
        means.plot(kind="bar")
        plt.title(title)
        plt.xlabel("Cluster")
        plt.ylabel(ylabel)
        plt.ylim(0, upper)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / filename, dpi=300)
        plt.close()
        print("Saved:", filename)

    results = results.copy()
    results["low_rating"] = results["rating"].isin([1, 2])

    low_rating_charts = [
        (
            "cluster",
            "Low-Rating Share by Semantic Cluster",
            "semantic_low_rating_share.png",
        ),
        (
            "tfidf_cluster",
            "Low-Rating Share by TF-IDF Cluster",
            "tfidf_low_rating_share.png",
        ),
    ]

    for column, title, filename in low_rating_charts:
        shares = results.groupby(column)["low_rating"].mean() * 100

        plt.figure(figsize=(9, 5))
        shares.plot(kind="bar")
        plt.title(title)
        plt.xlabel("Cluster")
        plt.ylabel("Reviews Rated 1 or 2 Stars (%)")
        plt.ylim(0, 75)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / filename, dpi=300)
        plt.close()
        print("Saved:", filename)


def main():
    parser = argparse.ArgumentParser(
        description="Run semantic and TF-IDF restaurant review clustering."
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Embedding device. Default: automatically select GPU if available.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_PATH,
        help=(
            "Path to a prepared JSONL.GZ file containing exactly "
            "50,000 reviews. Defaults to data/semantic_sample_50000.jsonl.gz."
        ),
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    device = (
        "cuda" if torch.cuda.is_available() else "cpu"
    ) if args.device == "auto" else args.device

    print("=" * 65)
    print("RESTAURANT REVIEW CLUSTERING EXPERIMENT")
    print("=" * 65)
    print("Project directory:", ROOT)
    print("Device:", device)

    if device == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    texts, ratings = load_reviews(args.data)

    embeddings = generate_embeddings(texts, ratings, device)

    print("\n========== SEMANTIC CLUSTERING ==========")

    semantic_model = MiniBatchKMeans(
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_STATE,
        batch_size=2048,
        n_init=10,
    )

    semantic_labels = semantic_model.fit_predict(embeddings)

    semantic_results = pd.DataFrame(
        {
            "rating": ratings,
            "cluster": semantic_labels,
            "text": texts,
        }
    )

    semantic_results.to_csv(SEMANTIC_RESULTS, index=False)
    print("Saved:", SEMANTIC_RESULTS)

    print("\n========== TF-IDF BASELINE ==========")

    vectorizer = TfidfVectorizer(
        max_features=15000,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.95,
    )

    tfidf = vectorizer.fit_transform(texts)
    terms = np.array(vectorizer.get_feature_names_out())

    print("TF-IDF vocabulary size:", len(terms))

    tfidf_model = MiniBatchKMeans(
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_STATE,
        batch_size=2048,
        n_init=10,
    )

    tfidf_labels = tfidf_model.fit_predict(tfidf)

    comparison = semantic_results.copy()
    comparison["tfidf_cluster"] = tfidf_labels

    comparison.to_csv(COMPARISON_RESULTS, index=False)
    print("Saved:", COMPARISON_RESULTS)

    print("\n========== TOP TERMS BY CLUSTER ==========")

    for cluster in range(N_CLUSTERS):
        indices = np.where(tfidf_labels == cluster)[0]
        mean_scores = tfidf[indices].mean(axis=0).A1
        top_indices = mean_scores.argsort()[-12:][::-1]

        print(f"\nCluster {cluster}:")
        print(", ".join(terms[top_indices]))

    print("\n========== CLUSTERING AGREEMENT ==========")

    ari = adjusted_rand_score(semantic_labels, tfidf_labels)
    nmi = normalized_mutual_info_score(
        semantic_labels, tfidf_labels
    )

    print(f"Adjusted Rand Index: {ari:.4f}")
    print(f"Normalized Mutual Information: {nmi:.4f}")

    print("\n========== SILHOUETTE COMPARISON ==========")

    rng = np.random.default_rng(RANDOM_STATE)
    sample_indices = rng.choice(
        len(texts),
        size=SILHOUETTE_SAMPLE_SIZE,
        replace=False,
    )

    semantic_silhouette = silhouette_score(
        np.asarray(embeddings[sample_indices]),
        semantic_labels[sample_indices],
        metric="cosine",
    )

    tfidf_silhouette = silhouette_score(
        tfidf[sample_indices],
        tfidf_labels[sample_indices],
        metric="cosine",
    )

    print(f"Semantic: {semantic_silhouette:.4f}")
    print(f"TF-IDF:   {tfidf_silhouette:.4f}")

    statistics = [
        calculate_statistics(
            semantic_labels, ratings, "Semantic MiniLM"
        ),
        calculate_statistics(
            tfidf_labels, ratings, "TF-IDF"
        ),
    ]

    pd.DataFrame(statistics).to_csv(
        OUTPUT_DIR / "statistical_comparison.csv",
        index=False,
    )

    aggregate_rows = []
    aggregate_rows.extend(
        summarize_clusters(
            semantic_labels, ratings, "Semantic MiniLM"
        )
    )
    aggregate_rows.extend(
        summarize_clusters(
            tfidf_labels, ratings, "TF-IDF"
        )
    )

    pd.DataFrame(aggregate_rows).to_csv(
        OUTPUT_DIR / "aggregate_cluster_summary.csv",
        index=False,
    )

    pd.DataFrame(
        [
            {
                "semantic_silhouette": semantic_silhouette,
                "tfidf_silhouette": tfidf_silhouette,
                "adjusted_rand_index": ari,
                "normalized_mutual_information": nmi,
                "sample_size": len(texts),
                "silhouette_sample_size": len(sample_indices),
                "number_of_clusters": N_CLUSTERS,
                "random_state": RANDOM_STATE,
            }
        ]
    ).to_csv(
        OUTPUT_DIR / "clustering_comparison_metrics.csv",
        index=False,
    )

    save_charts(comparison)

    print("\n" + "=" * 65)
    print("EXPERIMENT COMPLETE")
    print("=" * 65)
    print("Review-level CSV files (local only):", OUTPUT_DIR)
    print("Aggregate tables:", OUTPUT_DIR)
    print("Charts:", ML_DIR)


if __name__ == "__main__":
    main()

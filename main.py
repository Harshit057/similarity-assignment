"""Semantic + lexical similarity pipeline for multilingual post_snippet data."""

import argparse
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

try:
    import faiss  # type: ignore
except Exception:
    faiss = None

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None


URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
MENTION_PATTERN = re.compile(r"[@#]\w+")
NON_TEXT_PATTERN = re.compile(r"[^a-z0-9\u0900-\u097F\s]")


def normalize_text(text: str) -> str:
    text = (text or "").lower()
    text = URL_PATTERN.sub(" ", text)
    text = MENTION_PATTERN.sub(" ", text)
    text = NON_TEXT_PATTERN.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def detect_header_row(path: str, sheet_name: str, text_column: str) -> int:
    for header_candidate in [0, 1, 2, 3]:
        try:
            preview = pd.read_excel(
                path,
                sheet_name=sheet_name,
                nrows=0,
                header=header_candidate,
                engine="openpyxl",
            )
            if text_column in preview.columns:
                return header_candidate
        except Exception:
            continue
    raise ValueError(
        f"Could not detect header row containing '{text_column}' in sheet '{sheet_name}'."
    )


def load_data(
    path: str,
    text_column: str,
    id_column: str,
    user_column: Optional[str],
    limit: Optional[int],
    sheet_name: Optional[str],
    all_sheets: bool,
    header_row: Optional[int],
) -> pd.DataFrame:
    xls = pd.ExcelFile(path, engine="openpyxl")
    target_sheets = xls.sheet_names if all_sheets else [sheet_name or xls.sheet_names[0]]

    dataframes: List[pd.DataFrame] = []
    remaining = limit

    for current_sheet in target_sheets:
        detected_header = (
            header_row
            if header_row is not None
            else detect_header_row(path, current_sheet, text_column)
        )
        preview = pd.read_excel(
            path,
            sheet_name=current_sheet,
            nrows=0,
            header=detected_header,
            engine="openpyxl",
        )

        if text_column not in preview.columns:
            continue

        usecols = [
            col
            for col in [id_column, text_column, user_column]
            if col and col in preview.columns
        ]
        sheet_df = pd.read_excel(
            path,
            sheet_name=current_sheet,
            usecols=usecols,
            nrows=remaining,
            header=detected_header,
            engine="openpyxl",
            dtype=str,
        )

        if sheet_df.empty:
            continue

        if id_column not in sheet_df.columns:
            sheet_df[id_column] = [f"{current_sheet}__{idx + 1}" for idx in range(len(sheet_df))]

        if user_column and user_column not in sheet_df.columns:
            sheet_df[user_column] = None

        sheet_df["source_sheet"] = current_sheet
        dataframes.append(sheet_df)

        if remaining is not None:
            remaining -= len(sheet_df)
            if remaining <= 0:
                break

    if not dataframes:
        raise ValueError(
            f"No rows loaded. Check text column '{text_column}', sheet selection, and header row."
        )

    df = pd.concat(dataframes, ignore_index=True)

    df[text_column] = df[text_column].fillna("").astype(str)
    df = df[df[text_column].str.strip() != ""].copy()
    df["clean_text"] = df[text_column].apply(normalize_text)
    df = df.drop_duplicates(subset=["clean_text"]).reset_index(drop=True)
    if df.empty:
        raise ValueError("No usable text rows after cleaning. Check column names and content.")
    return df


def compute_tfidf_matches(
    df: pd.DataFrame,
    text_column: str,
    clean_column: str,
    id_column: str,
    user_column: Optional[str],
    top_k: int,
    threshold: float,
):
    min_df = 2 if len(df) > 50 else 1
    vectorizer = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        min_df=min_df,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(df[clean_column])

    neighbors = NearestNeighbors(
        metric="cosine", algorithm="brute", n_neighbors=min(top_k + 1, len(df))
    )
    neighbors.fit(matrix)
    distances, indices = neighbors.kneighbors(matrix)

    matches = []
    for i in range(len(df)):
        pairs = []
        for dist, j in zip(distances[i], indices[i]):
            if int(j) == i:
                continue
            pairs.append((dist, j))
            if len(pairs) >= top_k:
                break

        for dist, j in pairs:
            score = 1 - float(dist)
            if score < threshold:
                continue
            matches.append(
                {
                    "method": "lexical_tfidf",
                    "source_sheet": df.at[i, "source_sheet"] if "source_sheet" in df.columns else None,
                    "source_id": df.at[i, id_column],
                    "source_user": df.at[i, user_column] if user_column else None,
                    "source_post_snippet": df.at[i, text_column],
                    "matched_sheet": df.at[j, "source_sheet"] if "source_sheet" in df.columns else None,
                    "matched_id": df.at[j, id_column],
                    "matched_user": df.at[j, user_column] if user_column else None,
                    "matched_post_snippet": df.at[j, text_column],
                    "similarity_score": round(score, 4),
                }
            )

    return matches, vectorizer, matrix


def encode_embeddings(
    texts: Sequence[str],
    model_name: str,
    batch_size: int,
) -> Tuple[Optional[object], np.ndarray]:
    if SentenceTransformer is not None:
        model = SentenceTransformer(model_name)
        embeddings = model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return model, embeddings.astype("float32")

    print("SentenceTransformer unavailable; using TF-IDF + SVD semantic fallback.")
    vectorizer = TfidfVectorizer(max_features=60000, ngram_range=(1, 2), min_df=2)
    matrix = vectorizer.fit_transform(list(texts))

    max_components = min(matrix.shape[0] - 1, matrix.shape[1] - 1, 256)
    if max_components < 2:
        embeddings = matrix.toarray().astype("float32")
    else:
        svd = TruncatedSVD(n_components=max_components, random_state=42)
        embeddings = svd.fit_transform(matrix).astype("float32")

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    embeddings = embeddings / norms
    return None, embeddings


def compute_embedding_matches(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    text_column: str,
    id_column: str,
    user_column: Optional[str],
    top_k: int,
    threshold: float,
):
    if faiss is not None:
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        faiss.normalize_L2(embeddings)
        index.add(embeddings)
        scores, neighbors = index.search(embeddings, min(top_k + 1, len(df)))
    else:
        nn = NearestNeighbors(
            metric="cosine", algorithm="brute", n_neighbors=min(top_k + 1, len(df))
        )
        nn.fit(embeddings)
        distances, neighbors = nn.kneighbors(embeddings)
        scores = 1 - distances
        index = nn

    matches = []
    for i in range(len(df)):
        pairs = []
        for score, j in zip(scores[i], neighbors[i]):
            if int(j) == i:
                continue
            pairs.append((score, j))
            if len(pairs) >= top_k:
                break

        for score, j in pairs:
            if score < threshold:
                continue
            matches.append(
                {
                    "method": "semantic_embedding",
                    "source_sheet": df.at[i, "source_sheet"] if "source_sheet" in df.columns else None,
                    "source_id": df.at[i, id_column],
                    "source_user": df.at[i, user_column] if user_column else None,
                    "source_post_snippet": df.at[i, text_column],
                    "matched_sheet": df.at[j, "source_sheet"] if "source_sheet" in df.columns else None,
                    "matched_id": df.at[j, id_column],
                    "matched_user": df.at[j, user_column] if user_column else None,
                    "matched_post_snippet": df.at[j, text_column],
                    "similarity_score": round(float(score), 4),
                }
            )

    return matches, index


def cluster_embeddings(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    text_column: str,
    clean_column: str,
    similarity_cutoff: float,
):
    if len(df) < 2:
        df["cluster_id"] = 0
        df["cluster_title"] = df[text_column]
        return df

    distance_threshold = max(1 - similarity_cutoff, 0.01)
    model = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=distance_threshold,
        metric="cosine",
        linkage="average",
    )
    labels = model.fit_predict(embeddings)

    df = df.copy()
    df["cluster_id"] = labels
    titles = derive_cluster_titles(df, labels, text_column, clean_column)
    df["cluster_title"] = df["cluster_id"].map(lambda x: titles.get(x, "unclustered"))
    return df


def derive_cluster_titles(
    df: pd.DataFrame,
    labels: np.ndarray,
    text_column: str,
    clean_column: str,
    top_n: int = 3,
) -> Dict[int, str]:
    titles: Dict[int, str] = {}
    unique_labels = sorted(set(labels))

    for label in unique_labels:
        if label == -1:
            continue
        cluster_texts = df.loc[df["cluster_id"] == label, clean_column]
        if cluster_texts.empty:
            continue

        vec = TfidfVectorizer(max_features=2000, ngram_range=(1, 2), min_df=1)
        matrix = vec.fit_transform(cluster_texts)
        scores = np.asarray(matrix.mean(axis=0)).ravel()
        if scores.size == 0:
            titles[label] = df.loc[df["cluster_id"] == label, text_column].iloc[0][:80]
            continue

        top_indices = scores.argsort()[::-1][:top_n]
        tokens = [vec.get_feature_names_out()[idx] for idx in top_indices]
        titles[label] = " / ".join(tokens)

    return titles


def save_matches(matches: List[dict], output_path: str):
    if not matches:
        print(f"No matches above threshold for {output_path}")
        return
    df = pd.DataFrame(matches)
    df = df.sort_values(by=["similarity_score"], ascending=False)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} rows -> {output_path}")


def save_cluster_user_groups(
    clustered: pd.DataFrame,
    id_column: str,
    text_column: str,
    user_column: Optional[str],
    output_path: str,
):
    group_cols = ["cluster_id", "cluster_title"]
    agg_dict = {
        id_column: "count",
        text_column: lambda values: " || ".join(list(values)[:3]),
    }

    if user_column and user_column in clustered.columns:
        agg_dict[user_column] = (
            lambda values: ", ".join(sorted({str(v) for v in values if pd.notna(v) and str(v).strip()}))
        )

    summary = (
        clustered.groupby(group_cols, dropna=False)
        .agg(agg_dict)
        .reset_index()
        .rename(
            columns={
                id_column: "cluster_size",
                text_column: "sample_posts",
                user_column if user_column else "": "grouped_usernames",
            }
        )
    )

    if "grouped_usernames" not in summary.columns:
        summary["grouped_usernames"] = None

    summary = summary[
        ["cluster_id", "cluster_title", "cluster_size", "grouped_usernames", "sample_posts"]
    ].sort_values(by=["cluster_size", "cluster_id"], ascending=[False, True])

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    summary.to_csv(output_path, index=False)
    print("Saved cluster user groups ->", output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Similar post matching pipeline")
    parser.add_argument("--input-path", required=True, help="Path to Excel file")
    parser.add_argument("--text-column", default="post_snippet", help="Text column name")
    parser.add_argument("--id-column", default="id", help="Row id column name")
    parser.add_argument("--user-column", default=None, help="Optional user/author column")
    parser.add_argument("--sheet-name", default=None, help="Optional sheet name")
    parser.add_argument(
        "--all-sheets",
        action="store_true",
        help="Process all workbook sheets",
    )
    parser.add_argument(
        "--header-row",
        type=int,
        default=None,
        help="Header row index (0-based). If omitted, auto-detects 0-3.",
    )
    parser.add_argument("--output-dir", default="output", help="Where to store outputs")
    parser.add_argument("--top-k", type=int, default=3, help="Neighbors to return per row")
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.35,
        help="Minimum similarity to keep a match",
    )
    parser.add_argument(
        "--cluster-similarity",
        type=float,
        default=0.65,
        help="Minimum similarity for clustering (Agglomerative)",
    )
    parser.add_argument(
        "--model",
        default="paraphrase-multilingual-mpnet-base-v2",
        help="SentenceTransformer model name",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Embedding batch size")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optionally cap rows for quick runs",
    )
    parser.add_argument(
        "--lexical-only",
        action="store_true",
        help="Skip embeddings and run only TF-IDF",
    )
    parser.add_argument(
        "--semantic-only",
        action="store_true",
        help="Skip TF-IDF and run only embeddings",
    )
    parser.add_argument(
        "--cluster",
        action="store_true",
        help="Enable clustering on embeddings",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.lexical_only and args.semantic_only:
        raise ValueError("Choose either lexical-only or semantic-only, not both.")

    df = load_data(
        path=args.input_path,
        text_column=args.text_column,
        id_column=args.id_column,
        user_column=args.user_column,
        limit=args.limit,
        sheet_name=args.sheet_name,
        all_sheets=args.all_sheets,
        header_row=args.header_row,
    )

    print(f"Loaded {len(df)} rows after cleaning and dedupe")

    all_matches: List[dict] = []

    if not args.semantic_only:
        lexical_matches, _, _ = compute_tfidf_matches(
            df,
            text_column=args.text_column,
            clean_column="clean_text",
            id_column=args.id_column,
            user_column=args.user_column,
            top_k=args.top_k,
            threshold=args.similarity_threshold,
        )
        all_matches.extend(lexical_matches)
        save_matches(lexical_matches, os.path.join(args.output_dir, "similarity_tfidf.csv"))

    embeddings: Optional[np.ndarray] = None
    if not args.lexical_only:
        _, embeddings = encode_embeddings(
            df["clean_text"],
            model_name=args.model,
            batch_size=args.batch_size,
        )
        semantic_matches, _ = compute_embedding_matches(
            df,
            embeddings=embeddings,
            text_column=args.text_column,
            id_column=args.id_column,
            user_column=args.user_column,
            top_k=args.top_k,
            threshold=args.similarity_threshold,
        )
        all_matches.extend(semantic_matches)
        save_matches(
            semantic_matches, os.path.join(args.output_dir, "similarity_embeddings.csv")
        )

    if args.cluster and embeddings is not None:
        clustered = cluster_embeddings(
            df,
            embeddings=embeddings,
            text_column=args.text_column,
            clean_column="clean_text",
            similarity_cutoff=args.cluster_similarity,
        )
        os.makedirs(args.output_dir, exist_ok=True)
        cols = [args.id_column, args.text_column]
        if args.user_column:
            cols.append(args.user_column)
        if "source_sheet" in clustered.columns:
            cols.insert(0, "source_sheet")
        cols.extend(["cluster_id", "cluster_title"])
        clustered[cols].to_csv(os.path.join(args.output_dir, "clusters.csv"), index=False)
        print("Saved clusters ->", os.path.join(args.output_dir, "clusters.csv"))
        save_cluster_user_groups(
            clustered=clustered,
            id_column=args.id_column,
            text_column=args.text_column,
            user_column=args.user_column,
            output_path=os.path.join(args.output_dir, "cluster_user_groups.csv"),
        )
    elif args.cluster and embeddings is None:
        print("Clustering skipped because embeddings were not computed.")

    if all_matches:
        save_matches(
            all_matches, os.path.join(args.output_dir, "similarity_all_methods.csv")
        )


if __name__ == "__main__":
    main()
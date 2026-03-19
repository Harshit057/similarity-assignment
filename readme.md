# Similar Post Text Matching and Clustering

This project identifies similar posts from large Excel data using open-source NLP methods, supports mixed English/Hindi/Hinglish text, and produces match-level and cluster-level outputs with similarity scores, grouped usernames, and cluster titles.

## 1) Objective

For each row in the input Excel file:
- find top similar rows (excluding self-match),
- return similarity scores,
- group similar posts into clusters,
- provide cluster titles,
- provide grouped usernames within each cluster.

The pipeline is designed for many rows, noisy text, multilingual content, and flexible Excel formats.

## 2) Project files

- `main.py` → end-to-end pipeline (loading, cleaning, matching, clustering, exporting).
- `requirements.txt` → dependencies for running the project.
- `output/` → generated CSV outputs.

## 3) Input format

Expected minimum input:
- one text column (for example `post_snippet` or `Content`).

Optional columns:
- id column (for example `id` or `record_id`),
- username/author column (for example `username` or `Author`).

If id is missing, the script auto-generates IDs.

Excel handling behavior:
- can process a specific sheet or all sheets,
- auto-detects header row (0 to 3) if not provided,
- reads only required columns,
- drops empty text rows,
- deduplicates exact cleaned text.

## 4) Methods used

### A. Lexical method (baseline)
- TF-IDF with unigram + bigram (`ngram_range=(1,2)`),
- cosine nearest neighbors,
- fast and interpretable,
- strong for near-duplicate/keyword overlap cases.

### B. Semantic method
- primary: multilingual sentence embeddings with `sentence-transformers` (when environment supports it),
- vector search by FAISS (if available) or cosine nearest neighbors,
- fallback: TF-IDF + TruncatedSVD semantic space when transformer stack is unavailable,
- stronger for paraphrase and mixed-language phrasing.

### Why two methods
- lexical improves precision on exact overlap,
- semantic improves recall on paraphrases,
- combined output gives broader coverage.

## 5) Text preprocessing

Applied once and reused:
- lowercasing,
- URL removal,
- mention/hashtag cleanup,
- punctuation/noise reduction,
- whitespace normalization,
- retains Devanagari range for Hindi text.

This improves matching quality across English, Hindi, and Hinglish content.

## 6) Clustering and titles

- Agglomerative clustering on semantic vectors with cosine distance,
- configurable cluster tightness via `--cluster-similarity`,
- each cluster gets a title from top TF-IDF keywords,
- grouped usernames are aggregated per cluster.

## 7) Output files

Generated in `output/`:
- `similarity_tfidf.csv`  
  lexical top-k matches with score.
- `similarity_embeddings.csv`  
  semantic top-k matches with score.
- `similarity_all_methods.csv`  
  merged matches from both methods.
- `clusters.csv`  
  row-to-cluster mapping with cluster title.
- `cluster_user_groups.csv`  
  cluster summary with `cluster_size`, `grouped_usernames`, and sample posts.

## 8) How to run

Install dependencies:

```bash
pip install -r requirements.txt
```

Generic run command:

```bash
python main.py --input-path data.xlsx --text-column post_snippet --id-column id --user-column username --output-dir output --top-k 5 --similarity-threshold 0.4 --cluster
```

Run for the provided workbook layout example:

```bash
python main.py --input-path MATRIX_Hierarchy_2026-03-09.xlsx --all-sheets --text-column Content --user-column Author --id-column record_id --output-dir output --top-k 5 --similarity-threshold 0.4 --cluster --cluster-similarity 0.7
```

## 9) Important CLI options

- `--top-k` → number of matches per source row.
- `--similarity-threshold` → minimum score filter.
- `--cluster` → enable cluster outputs.
- `--cluster-similarity` → cluster compactness.
- `--all-sheets` / `--sheet-name` → workbook selection.
- `--header-row` → manual header row when needed.
- `--limit` → quick test run on subset.
- `--lexical-only` / `--semantic-only` → run a single method.

## 10) Performance and scalability strategy

- Loads selected columns only,
- cleans text one time,
- removes duplicates early,
- computes vectors once and reuses them,
- avoids pairwise full brute-force matrix output,
- supports thresholding and top-k cutoffs to control output size.

Recommended for very large data:
- do dry run with `--limit`,
- tune threshold and top-k,
- then run full dataset.

## 11) Quality checks implemented

- self-match removal is enforced,
- similarity is configurable,
- multilingual text normalization is included,
- cluster title and grouped usernames are exported.

## 12) Limitations and improvements

- Very large Excel files are still memory-heavy because workbook loading is in-memory.
- Agglomerative clustering may become expensive for very large datasets.
- Transliteration-aware normalization can further improve cross-script Hinglish/Hindi matching.
- If Python/torch stack is incompatible, semantic fallback runs automatically; using Python 3.10/3.11 improves compatibility for transformer-based embeddings.

## 13) Assumptions

- Input text column is meaningful short/medium post content.
- Similarity is based on textual semantic closeness, not metadata.
- Cluster titles are keyword summaries, not human-written headlines.

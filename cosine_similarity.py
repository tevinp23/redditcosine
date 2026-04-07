"""
reddit_bot_detector.py
======================
Detect inauthentic accounts on Reddit via cosine similarity of text.


HOW TO RUN
----------
1. Install dependencies:
       pip install pandas numpy scikit-learn zstandard

2. Place your Reddit data files in the same folder:
       - Comments file:    fake_comments.csv   (or a Pushshift .zst file)
       - Submissions file: fake_submissions.csv (or a Pushshift .zst file)

3. Run:
       python reddit_bot_detector.py

4. Outputs written to the same folder:
       - similar_pairs.csv       : pairs of accounts posting near-identical content
       - flagged_accounts.csv    : accounts flagged as likely inauthentic
       - author_similarity.csv   : pairwise author-level similarity scores

HOW IT WORKS
------------
The core idea: genuine users write independently, so their posts should
not look similar to strangers' posts. If two accounts consistently post
nearly identical content across Reddit, that is a strong signal of
coordination — bot farms, scam rings, or information operations.

We use TF-IDF (Term Frequency - Inverse Document Frequency) to represent
each post as a vector. TF-IDF gives high weight to words that appear often
in a specific post but rarely across all posts — so generic words like "the"
get near-zero weight, while distinctive phrases like "DM me for signals"
get high weight. We then compute cosine similarity between every pair of
posts across different accounts. High similarity = likely coordinated.

We run this at two levels:
  1. Post level   — find specific posts that are near-identical
  2. Author level — combine all of an account's posts into one document,
                    then compare accounts overall. This catches accounts
                    that spread the same message thinly across many posts.

"""

import csv
import json
import os
import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ─────────────────────────────────────────────────────────────
# CONFIGURATION — adjust these to tune detection sensitivity
# ─────────────────────────────────────────────────────────────

# Minimum cosine similarity to flag two posts as similar.
# Range: 0.0 (anything) to 1.0 (identical). 0.5 is a good starting point.
SIMILARITY_THRESHOLD = 0.5

# Minimum number of cross-account matches for a post to flag its author.
# Setting this to 2 means an account needs to match at least 2 other
# accounts' posts — one match could be a coincidence.
MIN_MATCHES = 2

# Minimum number of characters in a post to include it.
# Short posts add noise — "lol" matching "lol" is not informative.
MIN_TEXT_LENGTH = 20

# Input files — change these to point at your data
COMMENTS_FILE    = "fake_comments.csv"
SUBMISSIONS_FILE = "fake_submissions.csv"

# Output files
OUT_PAIRS   = "similar_pairs.csv"
OUT_FLAGGED = "flagged_accounts.csv"
OUT_AUTHORS = "author_similarity.csv"


# ─────────────────────────────────────────────────────────────
# STEP 1: LOAD DATA
# ─────────────────────────────────────────────────────────────

def load_csv(path):
    """Load a CSV file and return a list of row dicts."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_zst(path, max_records=None):
    """
    Load a Pushshift .zst file (Zstandard compressed NDJSON).
    Each line inside is one Reddit post or comment as JSON.
    We read in 16MB chunks to handle large files without running out of memory.
    """
    import zstandard as zstd
    records = []
    dctx = zstd.ZstdDecompressor(max_window_size=2**31)
    with open(path, "rb") as f:
        with dctx.stream_reader(f) as reader:
            buf = ""
            while True:
                chunk = reader.read(2**24)
                if not chunk:
                    break
                buf += chunk.decode("utf-8", errors="ignore")
                lines = buf.split("\n")
                buf = lines[-1]
                for line in lines[:-1]:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
                    if max_records and len(records) >= max_records:
                        return records
    return records


def load_data(comments_path, submissions_path):
    """
    Load comments and submissions from either CSV or .zst format.
    Normalizes both into a single DataFrame with consistent columns.
    Submissions use 'title' + 'selftext'; comments use 'body'.
    We standardize both to a single 'text' column.
    """
    print(f"Loading {comments_path}...")
    if comments_path.endswith(".zst"):
        comments = load_zst(comments_path)
    else:
        comments = load_csv(comments_path)

    print(f"Loading {submissions_path}...")
    if submissions_path.endswith(".zst"):
        submissions = load_zst(submissions_path)
    else:
        submissions = load_csv(submissions_path)

    rows = []

    # Process comments — text is in the 'body' field
    for rec in comments:
        author = rec.get("author", "")
        if not author or author in ("[deleted]", "AutoModerator"):
            continue
        text = rec.get("body", "").strip()
        if len(text) < MIN_TEXT_LENGTH:
            continue
        rows.append({
            "author":    author,
            "text":      text,
            "subreddit": rec.get("subreddit", ""),
            "type":      "comment",
            "label":     rec.get("_label", "unknown"),   # ground truth if available
        })

    # Process submissions — text is title + selftext combined
    for rec in submissions:
        author = rec.get("author", "")
        if not author or author in ("[deleted]", "AutoModerator"):
            continue
        text = " ".join(filter(None, [
            rec.get("title", ""),
            rec.get("selftext", "")
        ])).strip()
        if len(text) < MIN_TEXT_LENGTH:
            continue
        rows.append({
            "author":    author,
            "text":      text,
            "subreddit": rec.get("subreddit", ""),
            "type":      "submission",
            "label":     rec.get("_label", "unknown"),
        })

    df = pd.DataFrame(rows).reset_index(drop=True)
    print(f"  {len(df)} usable posts from {df['author'].nunique()} authors\n")
    return df


# ─────────────────────────────────────────────────────────────
# STEP 2: BUILD TF-IDF MATRIX
# ─────────────────────────────────────────────────────────────

def build_tfidf(df):
    """
    Convert each post's text into a TF-IDF vector.

    TF-IDF works in two parts:
      - TF  (Term Frequency):          how often a word appears in THIS post
      - IDF (Inverse Doc Frequency):   how rare that word is across ALL posts

    A word that appears often in one post but rarely elsewhere gets a high
    TF-IDF score — it is distinctive to that post. Generic words like "the"
    appear everywhere, so their IDF score is near zero.

    ngram_range=(1,2) means we include both single words and two-word phrases.
    This helps catch phrases like "DM me" or "to the moon" as single features.

    sublinear_tf=True dampens very high term frequencies — a word repeated
    100 times shouldn't dominate the whole vector.

    min_df=2 ignores terms that appear in only one post (too rare to compare).
    """
    print("Building TF-IDF matrix...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        stop_words="english",
        max_features=10000,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(df["text"])
    print(f"  Matrix shape: {matrix.shape}  ({matrix.shape[0]} posts x {matrix.shape[1]} features)\n")
    return matrix, vectorizer


# ─────────────────────────────────────────────────────────────
# STEP 3: FIND SIMILAR POST PAIRS
# ─────────────────────────────────────────────────────────────

def find_similar_pairs(df, matrix, threshold, top_n=200):
    """
    Compute pairwise cosine similarity between all posts.

    Cosine similarity measures the angle between two TF-IDF vectors.
    If two posts use the same distinctive words in similar proportions,
    their vectors point in the same direction -> similarity close to 1.0.

    We skip same-author pairs — we want to find coordination BETWEEN
    accounts, not just an account that repeats itself.

    We only keep pairs above the threshold to avoid storing millions of
    near-zero similarities.
    """
    print(f"Computing pairwise cosine similarity (threshold={threshold})...")
    sim_matrix = cosine_similarity(matrix)
    np.fill_diagonal(sim_matrix, 0)  # zero out self-comparisons

    pairs = []
    n = sim_matrix.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            # Skip same-author pairs
            if df.iloc[i]["author"] == df.iloc[j]["author"]:
                continue
            score = sim_matrix[i, j]
            if score >= threshold:
                pairs.append({
                    "author_a":    df.iloc[i]["author"],
                    "author_b":    df.iloc[j]["author"],
                    "similarity":  round(float(score), 4),
                    "label_a":     df.iloc[i]["label"],
                    "label_b":     df.iloc[j]["label"],
                    "subreddit_a": df.iloc[i]["subreddit"],
                    "subreddit_b": df.iloc[j]["subreddit"],
                    "type_a":      df.iloc[i]["type"],
                    "type_b":      df.iloc[j]["type"],
                    "text_a":      df.iloc[i]["text"][:150],
                    "text_b":      df.iloc[j]["text"][:150],
                })

    if not pairs:
        print("  No similar pairs found at this threshold.\n")
        return pd.DataFrame()

    result = pd.DataFrame(pairs).sort_values("similarity", ascending=False)
    print(f"  Found {len(result)} similar post pairs\n")
    return result.head(top_n)


# ─────────────────────────────────────────────────────────────
# STEP 4: FLAG SUSPICIOUS ACCOUNTS (post-level)
# ─────────────────────────────────────────────────────────────

def flag_accounts(df, matrix, threshold, min_matches):
    """
    Flag accounts whose posts have many high-similarity matches
    across different accounts.

    An account with many matching posts is almost certainly part of a
    coordinated ring — one match could be coincidence, but 2+ matches
    to different accounts is a pattern.

    For each post i, we count how many OTHER accounts' posts score
    above the threshold. We zero out same-author comparisons first
    so an account doesn't flag itself.
    """
    print(f"Flagging accounts (min_matches={min_matches})...")
    sim_matrix = cosine_similarity(matrix)
    np.fill_diagonal(sim_matrix, 0)

    flagged_rows = []
    for i in range(len(df)):
        scores = sim_matrix[i].copy()

        # Zero out same-author comparisons
        same_author_idx = df[df["author"] == df.iloc[i]["author"]].index.tolist()
        scores[same_author_idx] = 0

        # Count matches above threshold from DIFFERENT accounts
        matches = np.where(scores >= threshold)[0]
        if len(matches) >= min_matches:
            flagged_rows.append({
                "author":        df.iloc[i]["author"],
                "label":         df.iloc[i]["label"],
                "subreddit":     df.iloc[i]["subreddit"],
                "post_type":     df.iloc[i]["type"],
                "n_matches":     len(matches),
                "avg_similarity":round(float(scores[matches].mean()), 4),
                "max_similarity":round(float(scores[matches].max()), 4),
                "text_preview":  df.iloc[i]["text"][:150],
            })

    if not flagged_rows:
        print("  No accounts flagged.\n")
        return pd.DataFrame()

    result = (
        pd.DataFrame(flagged_rows)
        .drop_duplicates(subset=["author"])
        .sort_values("avg_similarity", ascending=False)
    )
    print(f"  Flagged {len(result)} accounts\n")
    return result


# ─────────────────────────────────────────────────────────────
# STEP 5: AUTHOR-LEVEL SIMILARITY
# ─────────────────────────────────────────────────────────────

def author_level_similarity(df, threshold):
    """
    Aggregate all posts per author into one document, then compare authors.

    This catches accounts that spread the same message thinly across many
    posts — each individual post might not be similar enough to trigger
    the post-level check, but combined they reveal the pattern.

    Example: an account that posts "DM me for crypto signals" five times
    in five different threads won't match any single post above threshold,
    but their combined document will be very similar to another scam account's
    combined document.
    """
    print("Running author-level similarity...")

    # Concatenate all posts per author into one document
    author_docs = (
        df.groupby("author")
        .agg(combined_text=("text", " ".join), label=("label", "first"))
        .reset_index()
    )

    # Re-run TF-IDF on author-level documents (min_df=1 since fewer docs)
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        stop_words="english",
        max_features=10000,
        sublinear_tf=True,
    )
    auth_matrix = vec.fit_transform(author_docs["combined_text"])
    auth_sim = cosine_similarity(auth_matrix)
    np.fill_diagonal(auth_sim, 0)

    # Find similar author pairs
    pairs = []
    n = len(author_docs)
    for i in range(n):
        for j in range(i + 1, n):
            score = auth_sim[i, j]
            if score >= threshold:
                pairs.append({
                    "author_a":  author_docs.iloc[i]["author"],
                    "author_b":  author_docs.iloc[j]["author"],
                    "label_a":   author_docs.iloc[i]["label"],
                    "label_b":   author_docs.iloc[j]["label"],
                    "similarity":round(float(score), 4),
                })

    if not pairs:
        print("  No similar author pairs found.\n")
        return pd.DataFrame()

    result = pd.DataFrame(pairs).sort_values("similarity", ascending=False)
    print(f"  Found {len(result)} similar author pairs\n")
    return result


# ─────────────────────────────────────────────────────────────
# STEP 6: EVALUATE (if ground truth labels are available)
# ─────────────────────────────────────────────────────────────

def evaluate(flagged_df, all_authors_df):
    """
    If ground truth labels exist (e.g. on synthetic data), compute
    precision and recall of the flagging approach.

    Precision = of the accounts we flagged, what fraction are actually inauthentic?
    Recall    = of all inauthentic accounts, what fraction did we catch?

    On real Pushshift data there are no ground truth labels, so this
    section will be skipped automatically.
    """
    if "label" not in all_authors_df.columns:
        return
    known = all_authors_df[all_authors_df["label"] != "unknown"]
    if known.empty:
        return

    print("=== EVALUATION (ground truth available) ===")
    true_inauthentic = set(known[known["label"].isin(["scam","bot"])]["author"])
    flagged_set = set(flagged_df["author"].tolist()) if not flagged_df.empty else set()

    tp = len(flagged_set & true_inauthentic)
    fp = len(flagged_set - true_inauthentic)
    fn = len(true_inauthentic - flagged_set)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print(f"  True inauthentic accounts: {len(true_inauthentic)}")
    print(f"  Flagged accounts:          {len(flagged_set)}")
    print(f"  Precision: {precision:.3f}")
    print(f"  Recall:    {recall:.3f}")
    print(f"  F1:        {f1:.3f}\n")

    if not flagged_df.empty and "label" in flagged_df.columns:
        print("  Label breakdown of flagged accounts:")
        print(flagged_df["label"].value_counts().to_string())
        print()


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  Reddit Bot/Scam Detector — Text Cosine Similarity")
    print("=" * 60)
    print(f"  Similarity threshold: {SIMILARITY_THRESHOLD}")
    print(f"  Min matches to flag:  {MIN_MATCHES}")
    print(f"  Min text length:      {MIN_TEXT_LENGTH} chars")
    print()

    # Load data
    df = load_data(COMMENTS_FILE, SUBMISSIONS_FILE)

    # Build TF-IDF matrix
    matrix, vectorizer = build_tfidf(df)

    # Find similar post pairs
    pairs = find_similar_pairs(df, matrix, SIMILARITY_THRESHOLD)

    # Flag suspicious accounts
    flagged = flag_accounts(df, matrix, SIMILARITY_THRESHOLD, MIN_MATCHES)

    # Author-level similarity
    author_pairs = author_level_similarity(df, SIMILARITY_THRESHOLD)

    # Evaluate if ground truth is available
    all_authors = df[["author","label"]].drop_duplicates()
    evaluate(flagged, all_authors)

    # Print summaries
    print("=== TOP SIMILAR POST PAIRS ===")
    if not pairs.empty:
        print(pairs[["author_a","author_b","similarity","label_a","label_b"]].head(10).to_string(index=False))
    else:
        print("  None found")

    print("\n=== FLAGGED ACCOUNTS (top 15) ===")
    if not flagged.empty:
        print(flagged[["author","label","n_matches","avg_similarity"]].head(15).to_string(index=False))
    else:
        print("  None found")

    print("\n=== SIMILAR AUTHOR PAIRS (top 10) ===")
    if not author_pairs.empty:
        print(author_pairs.head(10).to_string(index=False))
    else:
        print("  None found")

    # Save outputs
    print("\n=== SAVING OUTPUTS ===")
    if not pairs.empty:
        pairs.to_csv(OUT_PAIRS, index=False)
        print(f"  Saved -> {OUT_PAIRS}")
    if not flagged.empty:
        flagged.to_csv(OUT_FLAGGED, index=False)
        print(f"  Saved -> {OUT_FLAGGED}")
    if not author_pairs.empty:
        author_pairs.to_csv(OUT_AUTHORS, index=False)
        print(f"  Saved -> {OUT_AUTHORS}")

    print("\nDone.")
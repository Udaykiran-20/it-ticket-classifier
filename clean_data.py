"""Step 1b - Data quality check, cleaning, and exploratory analysis."""
import re
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("data/raw_tickets.csv")

print("=" * 60)
print("DATA QUALITY REPORT (before cleaning)")
print("=" * 60)
print("Shape                :", df.shape)
print("Missing values       :\n" + df.isnull().sum().to_string())
print("Duplicate ticket IDs :", df.duplicated(subset="ticket_id").sum())

# ---- Cleaning ----
n0 = len(df)
df = df.drop_duplicates(subset="ticket_id")
df = df.dropna(subset=["text"])                      # text is required
df["priority"] = df["priority"].fillna("Medium")     # fill missing priority with the most common level
n1 = len(df)

# Common words to remove. Negations (not, no, cannot, unable) are kept on purpose.
STOP = {"a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for", "of",
        "with", "from", "by", "as", "is", "are", "was", "were", "be", "been", "am",
        "i", "me", "my", "we", "our", "you", "your", "he", "she", "it", "its", "they",
        "them", "their", "this", "that", "these", "those", "there", "here", "when",
        "where", "why", "how", "what", "which", "who", "will", "would", "can", "could",
        "should", "do", "does", "did", "have", "has", "had", "so", "than", "too",
        "very", "just", "also", "into", "out", "up", "down", "over", "after", "before",
        "again", "every", "some", "any", "all", "few", "more", "most", "other", "such",
        "only", "own", "same", "then", "once", "now", "even", "since", "while", "about"}

def clean_text(t: str) -> str:
    t = t.lower()
    t = re.sub(r"[^a-z\s]", " ", t)                   # remove punctuation and digits
    words = [w for w in t.split() if w not in STOP and len(w) > 1]
    return " ".join(words)

df["clean_text"] = df["text"].apply(clean_text)
df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)

print("\n" + "=" * 60)
print("CLEANING SUMMARY")
print("=" * 60)
print(f"Rows before : {n0}")
print(f"Rows after  : {len(df)}  (removed {n0 - len(df)} duplicate / empty rows)")

print("\nBefore / after text examples:")
for i in range(4):
    print(f"  RAW  : {df.loc[i, 'text']}")
    print(f"  CLEAN: {df.loc[i, 'clean_text']}\n")

print("=" * 60)
print("CLASS DISTRIBUTION")
print("=" * 60)
cat_counts = df["category"].value_counts()
pri_counts = df["priority"].value_counts().reindex(["Critical", "High", "Medium", "Low"])
print("Category:\n" + cat_counts.to_string())
print("\nPriority:\n" + pri_counts.to_string())

df["word_count"] = df["clean_text"].str.split().str.len()
print("\nWords per ticket (cleaned): mean = %.1f, min = %d, max = %d" %
      (df.word_count.mean(), df.word_count.min(), df.word_count.max()))

# ---- Charts ----
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
cat_counts.sort_values().plot.barh(ax=ax[0], color="#2E5C8A")
ax[0].set_title("Tickets by Category"); ax[0].set_xlabel("Count")
pri_counts.plot.bar(ax=ax[1], color=["#B03A2E", "#E67E22", "#2E86C1", "#7F8C8D"])
ax[1].set_title("Tickets by Priority"); ax[1].set_ylabel("Count"); ax[1].tick_params(axis="x", rotation=0)
plt.tight_layout(); plt.savefig("outputs/01_class_distribution.png", dpi=150); plt.close()

# Top words per category
from collections import Counter
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, (cat, g) in zip(axes.ravel(), df.groupby("category")):
    top = Counter(" ".join(g["clean_text"]).split()).most_common(8)
    ax.barh([w for w, _ in top][::-1], [c for _, c in top][::-1], color="#2E5C8A")
    ax.set_title(cat)
plt.suptitle("Top Words per Category"); plt.tight_layout()
plt.savefig("outputs/02_top_words.png", dpi=150); plt.close()

df.drop(columns="word_count").to_csv("data/clean_tickets.csv", index=False)
print("\nSaved: data/clean_tickets.csv, outputs/01_class_distribution.png, outputs/02_top_words.png")

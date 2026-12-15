"""Step 2 - Train and evaluate ticket classifiers (category + priority)."""
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

df = pd.read_csv("data/clean_tickets.csv")
print("Dataset:", df.shape)

# 1) Split: 80% train, 20% test (stratified keeps class ratios equal)
X_train, X_test, yc_train, yc_test, yp_train, yp_test = train_test_split(
    df["clean_text"], df["category"], df["priority"],
    test_size=0.2, random_state=42, stratify=df["category"])
print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)}")

# 2) TF-IDF: turn text into numbers (single words + 2-word phrases)
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
Xtr = tfidf.fit_transform(X_train)
Xte = tfidf.transform(X_test)
print("TF-IDF features:", Xtr.shape[1])

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Linear SVM": LinearSVC(class_weight="balanced"),
}
targets = {"Category": (yc_train, yc_test), "Priority": (yp_train, yp_test)}

best = {}
rows = []
for tname, (ytr, yte) in targets.items():
    for mname, model in models.items():
        model = clone(model)          # fresh copy, so Category and Priority never share one model
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        acc = accuracy_score(yte, pred)
        f1 = f1_score(yte, pred, average="macro")
        rows.append([tname, mname, round(acc, 4), round(f1, 4)])
        if tname not in best or f1 > best[tname][1]:
            best[tname] = (mname, f1, model, pred)

print("\n" + "=" * 60)
print("MODEL COMPARISON (test set)")
print("=" * 60)
print(pd.DataFrame(rows, columns=["Target", "Model", "Accuracy", "Macro F1"]).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, (tname, (_, yte)) in zip(axes, targets.items()):
    mname, f1, model, pred = best[tname]
    print("\n" + "=" * 60)
    print(f"BEST {tname.upper()} MODEL: {mname}")
    print("=" * 60)
    print(classification_report(yte, pred, digits=3))
    labels = sorted(yte.unique()) if tname == "Category" else ["Critical", "High", "Medium", "Low"]
    cm = confusion_matrix(yte, pred, labels=labels)
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=35)
    ax.set_title(f"{tname} - {mname}")
plt.tight_layout(); plt.savefig("outputs/03_confusion_matrices.png", dpi=150); plt.close()

# Top words the category model relies on (works for the linear models)
cat_model = best["Category"][2]
names = tfidf.get_feature_names_out()
print("=" * 60)
print("TOP WORDS PER CATEGORY (model coefficients)")
print("=" * 60)
for i, cls in enumerate(cat_model.classes_):
    top = cat_model.coef_[i].argsort()[-5:][::-1]
    print(f"{cls:18s}:", ", ".join(names[top]))

# 3) Save the trained pieces for the API (Step 3)
joblib.dump({"tfidf": tfidf, "category_model": best["Category"][2], "priority_model": best["Priority"][2]},
            "outputs/ticket_model.joblib")

# 4) Quick demo predictions
print("\n" + "=" * 60)
print("LIVE PREDICTION DEMO")
print("=" * 60)
samples = ["urgent my laptop screen is black and client meeting in 10 minutes",
           "i forgot my sap password please reset when possible",
           "received a suspicious phishing email asking for my password",
           "vpn is not working in the 3rd floor, entire team affected"]
X = tfidf.transform(samples)
for s, c, p in zip(samples, best["Category"][2].predict(X), best["Priority"][2].predict(X)):
    print(f"  Ticket  : {s}\n  Category: {c} | Priority: {p}\n")
print("Saved: outputs/03_confusion_matrices.png, outputs/ticket_model.joblib")

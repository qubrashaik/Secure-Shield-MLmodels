import os, re, json
import numpy as np, pandas as pd, joblib
import matplotlib.pyplot as plt
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             precision_recall_fscore_support)

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "model_artifacts")

model = joblib.load(os.path.join(ART, "email_model.pkl"))
tfidf = joblib.load(os.path.join(ART, "tfidf_vectorizer.pkl"))

df = pd.read_csv(os.path.join(HERE, "merged_email_dataset.csv"))
df["text"] = df["text"].fillna("")
_, test_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)

URGENT = ["urgent", "immediately", "verify", "suspend", "password",
          "click here", "act now", "limited time", "confirm", "expire"]

def feats(texts):
    rows = []
    for t in texts:
        low = t.lower()
        rows.append([1 if re.search(r"https?://|www\.", low) else 0,
                     len(t), t.count("!"),
                     1 if any(w in low for w in URGENT) else 0])
    return csr_matrix(np.array(rows, dtype=float))

Xt = tfidf.transform(test_df["text"])
F = feats(test_df["text"])
y_test = test_df["label"].to_numpy()
print("model expects", getattr(model, "n_features_in_", "?"),
      "features; tfidf gives", Xt.shape[1], "+ 4")

best = None
for name, X in {"tfidf+features": hstack([Xt, F]).tocsr(),
                "features+tfidf": hstack([F, Xt]).tocsr()}.items():
    try:
        pred = model.predict(X)
        acc = accuracy_score(y_test, pred) * 100
        print(name, "-> accuracy", round(acc, 2))
        if best is None or acc > best[0]:
            best = (acc, pred, name)
    except Exception as e:
        print(name, "failed:", e)
if best is None:
    raise SystemExit("Could not predict. Send me the lines above.")
acc, y_pred, used = best

reported = None
try:
    m = json.load(open(os.path.join(ART, "metrics.json")))
    print("metrics.json:", m)
    for k, v in m.items():
        if "acc" in k.lower() and isinstance(v, (int, float)):
            reported = v * 100 if v <= 1 else v
            break
except Exception as e:
    print("could not read metrics.json:", e)

if reported is not None and abs(acc - reported) > 0.5:
    raise SystemExit(f"Accuracy {acc:.2f} does not match metrics.json {reported:.2f}, "
                     "so the matrix was NOT saved. Send me your feature code.")

classes = sorted(np.unique(y_test))
names = {0: "Legitimate", 1: "Spam"}
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=[names.get(c, str(c)) for c in classes],
    cmap="Greys", colorbar=False)
plt.title("Email Model (XGBoost)")
plt.savefig(os.path.join(HERE, "cm_email.png"), dpi=200, bbox_inches="tight")

avg = "binary" if len(classes) == 2 else "weighted"
p, r, f, _ = precision_recall_fscore_support(y_test, y_pred, average=avg)
print("FINAL  Acc", round(acc, 2), "P", round(p*100, 2),
      "R", round(r*100, 2), "F1", round(f*100, 2), "| layout used:", used)
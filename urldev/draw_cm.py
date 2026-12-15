import json, sys
import numpy as np
import matplotlib.pyplot as plt

path, title, out = sys.argv[1], sys.argv[2], sys.argv[3]
labels = sys.argv[4].split(",") if len(sys.argv) > 4 else ["Legitimate", "Spam"]
cm = np.array(json.load(open(path))["confusion_matrix"])

fig, ax = plt.subplots(figsize=(5.6, 5.0), dpi=220)
ax.imshow(cm, cmap="Greys", vmin=0, vmax=cm.max() * 1.15)
ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
ax.set_xticklabels(labels, fontsize=12)
ax.set_yticklabels(labels, fontsize=12, rotation=90, va="center")
ax.set_xlabel("Predicted Class", fontsize=13); ax.set_ylabel("True Class", fontsize=13)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        v = cm[i, j]
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=17, fontweight="bold",
                color="white" if v > cm.max() * 0.5 else "black")
ax.set_title(title, fontsize=14, fontweight="bold")
fig.tight_layout(); fig.savefig(out, facecolor="white")
print("saved", out)
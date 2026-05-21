import matplotlib.pyplot as plt
import numpy as np

# Example data — replace with your actual stats
results = {
    "KGRec":     {"head": 0.82, "mid": 0.14, "tail": 0.04},
    "DisKG":     {"head": 0.71, "mid": 0.22, "tail": 0.07},
    "DisKG-Causal": {"head": 0.63, "mid": 0.27, "tail": 0.10},
}

models = list(results.keys())
head = [results[m]["head"] for m in models]
mid  = [results[m]["mid"]  for m in models]
tail = [results[m]["tail"] for m in models]

x = np.arange(len(models))
width = 0.22  # width per bar

plt.figure(figsize=(8, 5))
plt.bar(x - width, head, width, label="Head (Top 20%)")
plt.bar(x,        mid,  width, label="Mid (Middle 60%)")
plt.bar(x + width, tail, width, label="Tail (Bottom 20%)")

plt.xticks(x, models, fontsize=12)
plt.ylabel("Ratio in Top-K Recommendations", fontsize=13)
plt.title("Popularity Distribution of Recommended Items", fontsize=14)

plt.legend(fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.4)

plt.tight_layout()
plt.show()

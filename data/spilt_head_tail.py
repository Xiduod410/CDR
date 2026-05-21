import os
from collections import defaultdict
import numpy as np

DATASET = "mldata"

BASE_DIR = f"{DATASET}"

TRAIN_FILE = os.path.join(BASE_DIR, "train.txt")
TEST_FILE = os.path.join(BASE_DIR, "test.txt")

HEAD_FILE = os.path.join(BASE_DIR, "head_items.txt")
TAIL_FILE = os.path.join(BASE_DIR, "tail_items.txt")


def read_interactions(file_path):
    interactions = []

    with open(file_path, "r") as f:
        for line in f:
            arr = line.strip().split()

            if len(arr) <= 1:
                continue

            user = int(arr[0])
            items = list(map(int, arr[1:]))

            interactions.append((user, items))

    return interactions


# ============================================
# Count item popularity
# ============================================

item_counter = defaultdict(int)

train_data = read_interactions(TRAIN_FILE)
test_data = read_interactions(TEST_FILE)

for _, items in train_data:
    for item in items:
        item_counter[item] += 1

for _, items in test_data:
    for item in items:
        item_counter[item] += 1


# ============================================
# Popularity threshold
# Bottom 20% popularity -> tail
# ============================================

all_freq = list(item_counter.values())

threshold = np.percentile(all_freq, 20)

print("Popularity Threshold:", threshold)

head_items = []
tail_items = []

for item, freq in item_counter.items():

    if freq <= threshold:
        tail_items.append(item)
    else:
        head_items.append(item)

print("Head Items:", len(head_items))
print("Tail Items:", len(tail_items))

print("Avg Head Popularity:",
      np.mean([item_counter[i] for i in head_items]))

print("Avg Tail Popularity:",
      np.mean([item_counter[i] for i in tail_items]))


# ============================================
# Save
# ============================================

with open(HEAD_FILE, "w") as f:
    for item in sorted(head_items):
        f.write(f"{item}\n")

with open(TAIL_FILE, "w") as f:
    for item in sorted(tail_items):
        f.write(f"{item}\n")

print("Saved:")
print(HEAD_FILE)
print(TAIL_FILE)
import os
import numpy as np

def load_interactions(path):
    """读取用户-物品交互文件，格式: user item [rating/time]"""
    interactions = []
    users, items = set(), set()
    with open(path, 'r') as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            u, i = int(parts[0]), int(parts[1])
            users.add(u)
            items.add(i)
            interactions.append((u, i))
    return users, items, interactions


def load_kg(path):
    """读取知识图谱三元组文件，格式: head relation tail"""
    entities, relations, triples = set(), set(), []
    with open(path, 'r') as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            h, r, t = int(parts[0]), int(parts[1]), int(parts[2])
            entities.add(h)
            entities.add(t)
            relations.add(r)
            triples.append((h, r, t))
    return entities, relations, triples


def compute_density(n_users, n_items, n_interactions):
    """计算稀疏度 = 交互数 / (用户数 × 物品数)"""
    total_possible = n_users * n_items
    return n_interactions / total_possible if total_possible > 0 else 0


def dataset_statistics(data_dir):
    print(f"\n📊 Analyzing dataset in: {data_dir}")

    # ---------- user-item ----------
    train_path = os.path.join(data_dir, "train.txt")
    test_path  = os.path.join(data_dir, "test.txt")

    users_train, items_train, inter_train = load_interactions(train_path)
    users_test, items_test, inter_test = load_interactions(test_path)

    users_all = users_train | users_test
    items_all = items_train | items_test
    n_interactions = len(inter_train) + len(inter_test)

    # ---------- knowledge graph ----------
    kg_path = os.path.join(data_dir, "kg_final.txt")
    entities, relations, triples = load_kg(kg_path)

    # ---------- stats ----------
    n_users = len(users_all)
    n_items = len(items_all)
    n_entities = len(entities)
    n_relations = len(relations)
    n_triplets = len(triples)
    density = compute_density(n_users, n_items, n_interactions)

    print(f"users:        {n_users}")
    print(f"items:        {n_items}")
    print(f"interactions: {n_interactions}")
    print(f"density:      {density:.6f}")
    print(f"entities:     {n_entities}")
    print(f"relations:    {n_relations}")
    print(f"triplets:     {n_triplets}")


if __name__ == "__main__":
    # 例如 dataset = "mldata" / "alibaba-fashion"
    dataset = "last-fm"
    data_dir = f"./data/{dataset}"
    dataset_statistics(data_dir)

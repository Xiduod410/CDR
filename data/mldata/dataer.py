import os
import re
import random
from collections import defaultdict

random.seed(42)

# ========================
# 路径设置
# ========================
data_dir = "."
output_dir = os.path.join(data_dir, "output")
os.makedirs(output_dir, exist_ok=True)

# ========================
# 映射表初始化
# ========================
user2id, item2id, entity2id = {}, {}, {}
genre2id, year2id = {}, {}
relation2id = {
    "interact": 0,
    "has-genre": 1,
    "has-year": 2,
    "has-gender": 3,
    "has-age-group": 4,
    "has-occupation": 5,
}

user_hist = defaultdict(list)
kg_triples = []

# ========================
# Step 1: ratings.dat (交互)
# ========================
with open(os.path.join(data_dir, "ratings.dat"), "r", encoding="utf-8") as f:
    for line in f:
        user, movie, rating, _ = line.strip().split("::")
        if float(rating) < 4:  # 正反馈
            continue
        if user not in user2id:
            user2id[user] = len(user2id)
        if movie not in item2id:
            item2id[movie] = len(item2id)
        if movie not in entity2id:
            entity2id[movie] = len(entity2id)  # 电影也是实体
        user_hist[user2id[user]].append(item2id[movie])

# ========================
# Step 2: movies.dat (类型 + 年份)
# ========================
with open(os.path.join(data_dir, "movies.dat"), "r", encoding="ISO-8859-1") as f:
    for line in f:
        try:
            movie_id, title, genres = line.strip().split("::")
        except:
            continue
        if movie_id not in item2id:
            continue  # 忽略未在评分中出现的电影
        movie_ent_id = entity2id[movie_id]

        # ---- (a) 类型关系 ----
        for genre in genres.split("|"):
            if genre not in genre2id:
                genre2id[genre] = len(entity2id)
                entity2id[genre] = genre2id[genre]
            kg_triples.append((movie_ent_id, relation2id["has-genre"], genre2id[genre]))

        # ---- (b) 从标题中提取年份 ----
        match = re.search(r"\((\d{4})\)", title)
        if match:
            year = match.group(1)
            if year not in year2id:
                year2id[year] = len(entity2id)
                entity2id[year] = year2id[year]
            kg_triples.append((movie_ent_id, relation2id["has-year"], year2id[year]))

# ========================
# Step 3: users.dat (性别 + 年龄 + 职业)
# ========================
age_map = {
    "1": "Under18",
    "18": "18-24",
    "25": "25-34",
    "35": "35-44",
    "45": "45-49",
    "50": "50-55",
    "56": "56+",
}

occupation_map = {
    "0": "other",
    "1": "academic/educator",
    "2": "artist",
    "3": "clerical/admin",
    "4": "college/grad student",
    "5": "customer service",
    "6": "doctor/health care",
    "7": "executive/managerial",
    "8": "farmer",
    "9": "homemaker",
    "10": "K-12 student",
    "11": "lawyer",
    "12": "programmer",
    "13": "retired",
    "14": "sales/marketing",
    "15": "scientist",
    "16": "self-employed",
    "17": "technician/engineer",
    "18": "tradesman/craftsman",
    "19": "unemployed",
    "20": "writer",
}

with open(os.path.join(data_dir, "users.dat"), "r", encoding="utf-8") as f:
    for line in f:
        try:
            user_id, gender, age, occupation, _ = line.strip().split("::")
        except:
            continue
        if user_id not in user2id:
            continue
        uid = user2id[user_id]

        # ---- (a) 性别 ----
        gender_ent = f"Gender:{gender}"
        if gender_ent not in entity2id:
            entity2id[gender_ent] = len(entity2id)
        kg_triples.append((uid, relation2id["has-gender"], entity2id[gender_ent]))

        # ---- (b) 年龄段 ----
        age_label = f"AgeGroup:{age_map.get(age, 'Unknown')}"
        if age_label not in entity2id:
            entity2id[age_label] = len(entity2id)
        kg_triples.append((uid, relation2id["has-age-group"], entity2id[age_label]))

        # ---- (c) 职业 ----
        occ_label = f"Occupation:{occupation_map.get(occupation, 'other')}"
        if occ_label not in entity2id:
            entity2id[occ_label] = len(entity2id)
        kg_triples.append((uid, relation2id["has-occupation"], entity2id[occ_label]))

# ========================
# Step 4: 写文件
# ========================
with open(os.path.join(output_dir, "relation_list.txt"), "w") as f:
    for rel, idx in relation2id.items():
        f.write(f"{rel} {idx}\n")

with open(os.path.join(output_dir, "entity_list.txt"), "w") as f:
    for ent, idx in entity2id.items():
        f.write(f"{ent} {idx}\n")

with open(os.path.join(output_dir, "item_list.txt"), "w") as f:
    for item, idx in item2id.items():
        f.write(f"{item} {idx} {item}\n")

with open(os.path.join(output_dir, "user_list.txt"), "w") as f:
    for user, idx in user2id.items():
        f.write(f"{user} {idx}\n")

with open(os.path.join(output_dir, "kg_final.txt"), "w") as f:
    # 用户-物品交互
    for user_id, items in user_hist.items():
        for item_id in items:
            f.write(f"{user_id} {relation2id['interact']} {item_id}\n")
    # 语义关系
    for h, r, t in kg_triples:
        f.write(f"{h} {r} {t}\n")

# ========================
# Step 5: 训练/测试划分
# ========================
with open(os.path.join(output_dir, "train.txt"), "w") as f_train, \
     open(os.path.join(output_dir, "test.txt"), "w") as f_test:
    for user_id, items in user_hist.items():
        if len(items) < 2:
            continue
        random.shuffle(items)
        split = int(0.8 * len(items))
        f_train.write(f"{user_id} " + " ".join(map(str, items[:split])) + "\n")
        f_test.write(f"{user_id} " + " ".join(map(str, items[split:])) + "\n")

print("✅ 多语义 MovieLens 1M 知识图谱构建完成，输出路径:", output_dir)

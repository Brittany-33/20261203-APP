from pathlib import Path

import pandas as pd

CSV_PATH = Path(__file__).with_name("titanic_clean.csv")
TARGET = "survived"
NUMERIC = ["pclass", "age", "sibsp", "parch", "fare"]
PORTS = {"S": "南安普敦", "C": "瑟堡", "Q": "皇后鎮"}
SEXES = {"female": "女性", "male": "男性"}
FEATURES = [*NUMERIC, "sex_female", *(f"embarked_{port}" for port in PORTS)]


def encode_features(passengers):
    """將原始乘客欄位轉成模型使用的數值特徵。"""
    features = passengers[NUMERIC].copy()
    features["sex_female"] = passengers["sex"].eq("female").astype(int)
    for port in PORTS:
        features[f"embarked_{port}"] = passengers["embarked"].eq(port).astype(int)
    return features


def prepare_data():
    import seaborn as sns

    # 只選擇預測當下可取得的欄位，並移除這些欄位有缺值的紀錄。
    raw = sns.load_dataset("titanic", cache=False)
    selected = raw[[TARGET, *NUMERIC, "sex", "embarked"]].dropna()
    clean = encode_features(selected)
    clean.insert(0, TARGET, selected[TARGET].astype(int))
    clean.to_csv(CSV_PATH, index=False)
    print(f"已輸出 {len(clean)} 筆資料至 {CSV_PATH.name}")


if __name__ == "__main__":
    prepare_data()

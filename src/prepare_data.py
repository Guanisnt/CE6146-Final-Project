"""A：資料合併與切分。

執行（只需要跑一次）：
    python src/prepare_data.py

產生：
    data/processed/merged.csv
    data/processed/split_random.csv
    data/processed/split_unseen_cell.csv

組員在自己的程式裡這樣讀資料：
    from prepare_data import FEATURE_COLS, TARGET_COL, load_data

    train, val, test = load_data("random")        # 或 "unseen_cell"
    X_train, y_train = train[FEATURE_COLS], train[TARGET_COL]
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "archive"
OUT_DIR = ROOT / "data" / "processed"

SEED = 42
SCENARIOS = ["random", "unseen_cell"]
SPLITS = ["train", "val", "test"]
KEY_COLS = ["COSMIC_ID", "DRUG_ID"]
TARGET_COL = "LN_IC50"

# 模型的輸入欄位，全部當類別處理
CELL_COLS = [
    "COSMIC_ID",
    "GDSC Tissue descriptor 1",
    "GDSC Tissue descriptor 2",
    "TCGA_DESC",
    "Cancer Type (matching TCGA label)",
    "Microsatellite instability Status (MSI)",
    "Screen Medium",
    "Growth Properties",
]
DRUG_COLS = ["DRUG_ID", "PUTATIVE_TARGET", "PATHWAY_NAME"]
FEATURE_COLS = CELL_COLS + DRUG_COLS


def load_drug_response():
    return pd.read_csv(RAW_DIR / "GDSC2-dataset.csv", encoding="utf-8-sig")


def load_cell_lines():
    with warnings.catch_warnings():
        # openpyxl 看不懂檔案裡的某個格式設定，不影響資料
        warnings.filterwarnings("ignore", message="Unknown extension")
        cells = pd.read_excel(RAW_DIR / "Cell_Lines_Details.xlsx", sheet_name="Cell line details")

    # 欄名裡有換行
    cells.columns = [" ".join(str(c).split()) for c in cells.columns]
    cells = cells.rename(columns={"COSMIC identifier": "COSMIC_ID"})
    # 最後一列是 "TOTAL:" 統計列，沒有 COSMIC_ID
    cells = cells.dropna(subset=["COSMIC_ID"])
    return cells.astype({"COSMIC_ID": int})


def merge_data():
    response = load_drug_response()
    cells = load_cell_lines()

    excel_cols = [c for c in CELL_COLS if c not in response.columns]
    merged = response.merge(
        cells[["COSMIC_ID"] + excel_cols],
        on="COSMIC_ID",
        how="left",
        validate="many_to_one",
    )

    assert len(merged) == len(response), "合併後列數改變了"
    assert not merged.duplicated(KEY_COLS).any(), "有重複的（細胞株, 藥物）組合"
    assert merged["GDSC Tissue descriptor 1"].notna().all(), "有細胞株沒對到屬性"

    # 只留需要的欄位。AUC、Z_SCORE、RMSE 會洩漏答案，所以不放進來
    names = ["CELL_LINE_NAME", "DRUG_NAME"]
    merged = merged[FEATURE_COLS + names + [TARGET_COL]].copy()
    merged[FEATURE_COLS] = merged[FEATURE_COLS].fillna("MISSING")
    return merged.sort_values(KEY_COLS, ignore_index=True)


def assign_split(n, rng):
    """把 n 個單位隨機分成 70% train、10% val、20% test。"""
    order = rng.permutation(n)
    n_train = int(n * 0.7)
    n_val = int(n * 0.1)

    split = np.full(n, "test", dtype=object)
    split[order[:n_train]] = "train"
    split[order[n_train : n_train + n_val]] = "val"
    return split


def make_split(merged, scenario):
    rng = np.random.default_rng(SEED)
    result = merged[KEY_COLS].copy()

    if scenario == "random":
        # 逐筆隨機切
        result["split"] = assign_split(len(result), rng)
    elif scenario == "unseen_cell":
        # 先把細胞株分組，同一個細胞株的所有紀錄都在同一組
        cell_ids = np.sort(merged["COSMIC_ID"].unique())
        cell_split = pd.Series(assign_split(len(cell_ids), rng), index=cell_ids)
        result["split"] = result["COSMIC_ID"].map(cell_split)
        assert result.groupby("COSMIC_ID")["split"].nunique().max() == 1, "細胞株跨組了"
    else:
        raise ValueError(f"scenario 只能是 {SCENARIOS}")

    return result


def load_data(scenario):
    """回傳 (train, val, test) 三個 DataFrame。"""
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario 只能是 {SCENARIOS}")

    merged = pd.read_csv(OUT_DIR / "merged.csv")
    split = pd.read_csv(OUT_DIR / f"split_{scenario}.csv")
    data = merged.merge(split, on=KEY_COLS, validate="one_to_one")
    assert len(data) == len(merged), "切分檔和 merged.csv 對不起來，請重跑 prepare_data.py"

    return tuple(
        data[data["split"] == name].drop(columns="split").reset_index(drop=True)
        for name in SPLITS
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    merged = merge_data()
    merged.to_csv(OUT_DIR / "merged.csv", index=False)
    print(
        f"merged.csv: {len(merged):,} 列，"
        f"{merged['COSMIC_ID'].nunique()} 個細胞株，{merged['DRUG_ID'].nunique()} 個藥物"
    )

    for scenario in SCENARIOS:
        split = make_split(merged, scenario)
        split.to_csv(OUT_DIR / f"split_{scenario}.csv", index=False)

        counts = split["split"].value_counts()
        summary = "，".join(
            f"{name} {counts[name]:,} ({counts[name] / len(split):.1%})" for name in SPLITS
        )
        print(f"split_{scenario}.csv: {summary}")


if __name__ == "__main__":
    main()

"""A：彙整所有模型的結果。

執行（等 B、C、D 都產生預測檔之後）：
    python src/compare.py

讀取 outputs/predictions/<模型>_<情境>.csv，用 metrics.py 重新算指標，產生：
    outputs/model_comparison.csv               模型比較表
    outputs/figures/model_comparison_rmse.png  四個模型 × 兩種情境的 RMSE 長條圖

每個預測檔都會先檢查：test 的（細胞株, 藥物）組合要和切分檔完全一樣、
y_true 要是原本的 LN_IC50。不符合就報錯，避免把用錯切分的結果放進比較。
還沒交的模型會跳過，所以只有部分結果時也可以先跑。
"""

import matplotlib

matplotlib.use("Agg")  # 不開視窗，直接存檔

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metrics import PRED_DIR, compute_metrics
from prepare_data import KEY_COLS, ROOT, SCENARIOS, TARGET_COL, load_data

FIG_DIR = ROOT / "outputs" / "figures"
TABLE_PATH = ROOT / "outputs" / "model_comparison.csv"

MODELS = ["drug_mean", "lightgbm", "mlp", "two_tower"]
PRED_COLS = ["model", "scenario", "COSMIC_ID", "DRUG_ID", "y_true", "y_pred"]

# 圖上的名稱（英文）
MODEL_LABELS = {
    "drug_mean": "Drug mean",
    "lightgbm": "LightGBM",
    "mlp": "MLP",
    "two_tower": "Two-Tower",
}
SCENARIO_LABELS = {"random": "Random split", "unseen_cell": "Unseen cell line"}

# 每個模型固定一個顏色，少了某個模型時其他模型的顏色也不會變
MODEL_COLORS = {
    "drug_mean": "#257de0",
    "lightgbm": "#f47230",
    "mlp": "#00b894",
    "two_tower": "#f2a600",
}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def load_predictions(model, scenario, test):
    """讀一個預測檔，檢查格式後回傳和 test 對齊好的 DataFrame。"""
    path = PRED_DIR / f"{model}_{scenario}.csv"
    pred = pd.read_csv(path)
    name = path.name

    missing = [c for c in PRED_COLS if c not in pred.columns]
    if missing:
        raise ValueError(f"{name} 少了欄位 {missing}")
    if set(pred["model"]) != {model} or set(pred["scenario"]) != {scenario}:
        raise ValueError(f"{name} 裡的 model / scenario 欄位和檔名不一致")
    if pred[["y_true", "y_pred"]].isna().any().any():
        raise ValueError(f"{name} 有缺值")
    if pred.duplicated(KEY_COLS).any():
        raise ValueError(f"{name} 有重複的（細胞株, 藥物）組合")

    # 用切分檔的 test 當基準對齊，順便確認沒有多、沒有少
    merged = test[KEY_COLS + [TARGET_COL]].merge(
        pred, on=KEY_COLS, how="outer", indicator=True
    )
    if len(pred) != len(test) or (merged["_merge"] != "both").any():
        raise ValueError(
            f"{name} 的 test 組合和 split_{scenario}.csv 對不起來"
            f"（預測檔 {len(pred):,} 筆，test {len(test):,} 筆），是不是用了別的切分？"
        )
    if not np.allclose(merged[TARGET_COL], merged["y_true"]):
        raise ValueError(f"{name} 的 y_true 和原始 LN_IC50 不同，是不是忘了還原標準化？")

    return merged


def build_table():
    """回傳每個（模型, 情境）一列的指標表。"""
    rows = []
    for scenario in SCENARIOS:
        test = load_data(scenario)[2]
        for model in MODELS:
            if not (PRED_DIR / f"{model}_{scenario}.csv").exists():
                print(f"跳過 {model} / {scenario}：還沒有預測檔")
                continue
            pred = load_predictions(model, scenario, test)
            scores = compute_metrics(pred["y_true"], pred["y_pred"], pred["DRUG_ID"])
            rows.append({"model": model, "scenario": scenario, **scores})

    # 提醒檔名打錯、不會被讀到的預測檔
    expected = {f"{m}_{s}.csv" for m in MODELS for s in SCENARIOS}
    for path in sorted(PRED_DIR.glob("*.csv")):
        if path.name not in expected:
            print(f"注意：{path.name} 不是預期的檔名，沒有讀取")

    return pd.DataFrame(rows, columns=["model", "scenario", "rmse", "r2", "per_drug_pearson"])


def format_table(table):
    """給人看的版本：四位小數，算不出來的 per-drug Pearson 顯示「—」。"""
    shown = table.copy()
    for col in ["rmse", "r2", "per_drug_pearson"]:
        shown[col] = shown[col].map(lambda v: "—" if pd.isna(v) else f"{v:.4f}")
    return shown.rename(
        columns={"rmse": "RMSE", "r2": "R²", "per_drug_pearson": "Per-drug Pearson"}
    )


def plot_rmse(table):
    scenarios = [s for s in SCENARIOS if s in set(table["scenario"])]
    models = [m for m in MODELS if m in set(table["model"])]
    width = 0.8 / len(models)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, model in enumerate(models):
        rmse = (
            table[table["model"] == model]
            .set_index("scenario")["rmse"]
            .reindex(scenarios)
        )
        x = np.arange(len(scenarios)) + (i - (len(models) - 1) / 2) * width
        bars = ax.bar(
            x, rmse, width,
            color=MODEL_COLORS[model], edgecolor="white", linewidth=2,
            label=MODEL_LABELS[model],
        )
        # 每根長條上標數值：差距可能很小，只看長度分不出來
        ax.bar_label(bars, fmt="%.3f", padding=3, color=TEXT, fontsize=9)

    ax.set_xticks(np.arange(len(scenarios)), [SCENARIO_LABELS[s] for s in scenarios])
    ax.set_ylabel("Test RMSE (lower is better)")
    ax.set_title("Model comparison: test RMSE", color=TEXT, loc="left")
    ax.legend(
        frameon=False, ncol=len(models), loc="upper left",
        bbox_to_anchor=(0, -0.1), labelcolor=TEXT_2,
    )
    ax.margins(y=0.12)

    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=TEXT_2, length=0)
    ax.tick_params(axis="x", labelcolor=TEXT, labelsize=11)
    ax.yaxis.label.set_color(TEXT_2)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()

    path = FIG_DIR / "model_comparison_rmse.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main():
    table = build_table()
    if table.empty:
        print(f"{PRED_DIR.relative_to(ROOT)} 裡還沒有任何預測檔，先跑 baselines.py / mlp.py / two_tower.py")
        return

    shown = format_table(table)
    print()
    print(shown.to_string(index=False))
    print()

    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    shown.to_csv(TABLE_PATH, index=False)
    print(f"已存：{TABLE_PATH.relative_to(ROOT)}")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print(f"已存：{plot_rmse(table).relative_to(ROOT)}")


if __name__ == "__main__":
    main()

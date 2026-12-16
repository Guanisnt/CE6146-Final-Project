"""B：機器學習基線。（尚未實作）

要做：
1. 藥物平均：用訓練集中該藥的 LN_IC50 平均當預測值
2. LightGBM：num_leaves 試 31 和 127，用 validation 選

兩種情境（random、unseen_cell）都要跑。
要畫自己模型的「預測值 vs 實際值」散佈圖。
細節見 README 第 3 到 6 節。
"""

"""B：機器學習基線。

執行（要先跑過 prepare_data.py）：
    python src/baselines.py

產生：
    outputs/predictions/drug_mean_random.csv
    outputs/predictions/drug_mean_unseen_cell.csv
    outputs/predictions/lightgbm_random.csv
    outputs/predictions/lightgbm_unseen_cell.csv
    outputs/figures/baselines_pred_vs_actual.png

模型：
1. 藥物平均：用訓練集中該藥的 LN_IC50 平均當預測值。
2. LightGBM：FEATURE_COLS 全部指定為類別特徵（COSMIC_ID、DRUG_ID 是整數，
   不指定會被當成數字比大小）。num_leaves 試 31 和 127，用 validation RMSE 選。

這支程式不依賴 PyTorch，C、D 還沒完成時也可以單獨執行。
繪圖樣式與 eda.py、compare.py 一致。
"""

import matplotlib

matplotlib.use("Agg")  # 不開視窗，直接存檔

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metrics import evaluate, rmse
from prepare_data import FEATURE_COLS, ROOT, SCENARIOS, SEED, TARGET_COL, load_data

FIG_DIR = ROOT / "outputs" / "figures"

NUM_LEAVES_GRID = [31, 127]
MAX_ROUNDS = 8000
EARLY_STOPPING_ROUNDS = 100

# 顏色（與 compare.py 的 MODEL_COLORS 一致）
MODEL_COLORS = {"drug_mean": "#257de0", "lightgbm": "#f47230"}
MODEL_LABELS = {"drug_mean": "Drug mean", "lightgbm": "LightGBM"}
SCENARIO_LABELS = {"random": "Random split", "unseen_cell": "Unseen cell line"}

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


# --------------------------------------------------------------------------
# 模型 1：藥物平均
# --------------------------------------------------------------------------
def predict_drug_mean(train, target):
    """用訓練集中每個藥的 LN_IC50 平均當預測值。

    訓練集沒出現過的藥，退回訓練集的整體平均（兩種情境都不會發生，
    因為切分是按紀錄或按細胞株切，每個藥都還在訓練集裡；留著是保險）。
    """
    drug_mean = train.groupby("DRUG_ID")[TARGET_COL].mean()
    overall = float(train[TARGET_COL].mean())
    return target["DRUG_ID"].map(drug_mean).fillna(overall).to_numpy()


# --------------------------------------------------------------------------
# 模型 2：LightGBM
# --------------------------------------------------------------------------
def as_categorical(train, others):
    """把 FEATURE_COLS 轉成 pandas category。

    類別對照表只用訓練集建立（README 第 3 節）。val / test 裡沒看過的值
    會變成 NaN，交給 LightGBM 內建的缺值處理，相當於 UNK。
    三組資料共用同一份 categories，category code 才會對得起來。
    """
    categories = {col: pd.Index(train[col].astype(str).unique()) for col in FEATURE_COLS}

    def convert(df):
        out = pd.DataFrame(index=df.index)
        for col in FEATURE_COLS:
            values = df[col].astype(str)
            # 沒看過的值先明確轉成缺值，再建 Categorical
            values = values.where(values.isin(categories[col]), other=None)
            out[col] = pd.Categorical(values, categories=categories[col])
        return out

    return convert(train), [convert(df) for df in others]


def fit_lightgbm(X_train, y_train, X_val, y_val, num_leaves):
    model = lgb.LGBMRegressor(
        objective="regression",
        num_leaves=num_leaves,
        learning_rate=0.05,
        n_estimators=MAX_ROUNDS,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    # eval_X / eval_y 需要 lightgbm >= 4.7（requirements.txt 已指定 4.7.0）
    model.fit(
        X_train,
        y_train,
        eval_X=X_val,
        eval_y=y_val,
        eval_metric="rmse",
        callbacks=[
            lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
            lgb.log_evaluation(0),
        ],
    )
    return model


def tune_lightgbm(train, val, test):
    """num_leaves 試 31 和 127，用 validation RMSE 選，回傳對 test 的預測值。"""
    X_train, (X_val, X_test) = as_categorical(train, [val, test])
    y_train = train[TARGET_COL].to_numpy()
    y_val = val[TARGET_COL].to_numpy()

    best = None
    for num_leaves in NUM_LEAVES_GRID:
        model = fit_lightgbm(X_train, y_train, X_val, y_val, num_leaves)
        score = rmse(y_val, model.predict(X_val))
        rounds = model.best_iteration_ or MAX_ROUNDS
        print(f"    num_leaves = {num_leaves:>3d}：validation RMSE = {score:.4f}（{rounds} 棵樹）")
        if best is None or score < best["val_rmse"]:
            best = {"num_leaves": num_leaves, "val_rmse": score, "model": model, "rounds": rounds}

    print(f"    選 num_leaves = {best['num_leaves']}")
    return best["model"].predict(X_test), best


def report_unseen_categories(train, test):
    """印出 test 裡有多少值在訓練集沒出現過（README 第 3 節的 UNK 問題）。"""
    notes = []
    for col in FEATURE_COLS:
        known = set(train[col].astype(str))
        unseen = (~test[col].astype(str).isin(known)).sum()
        if unseen:
            notes.append(f"{col} {unseen:,} 筆（{unseen / len(test):.1%}）")
    if notes:
        print("    test 中訓練集沒看過的值：" + "；".join(notes))


# --------------------------------------------------------------------------
# 繪圖
# --------------------------------------------------------------------------
def style_axes(ax):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["bottom", "left"]:
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=TEXT_2, length=0)
    ax.xaxis.label.set_color(TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_pred_vs_actual(results, save_path):
    """每個模型一列、每種情境一欄的散佈圖（圖上文字用英文）。"""
    models = list(results.keys())
    scenarios = list(results[models[0]].keys())

    fig, axes = plt.subplots(
        len(models), len(scenarios),
        figsize=(5.0 * len(scenarios), 4.8 * len(models)), squeeze=False,
    )

    for row, model in enumerate(models):
        for col, scenario in enumerate(scenarios):
            ax = axes[row][col]
            res = results[model][scenario]
            y_true = np.asarray(res["y_true"], dtype=float)
            y_pred = np.asarray(res["y_pred"], dtype=float)

            low = float(min(y_true.min(), y_pred.min()))
            high = float(max(y_true.max(), y_pred.max()))
            pad = 0.04 * (high - low) if high > low else 1.0
            lims = (low - pad, high + pad)

            ax.scatter(y_true, y_pred, s=4, alpha=0.15,
                       color=MODEL_COLORS[model], edgecolors="none", rasterized=True)
            ax.plot(lims, lims, color=TEXT, linestyle="--", linewidth=1.2, label="y = x")
            ax.set_xlim(lims)
            ax.set_ylim(lims)
            ax.set_aspect("equal", adjustable="box")

            ax.set_title(f"{MODEL_LABELS[model]}: {SCENARIO_LABELS[scenario]}",
                         color=TEXT, loc="left")
            ax.set_xlabel("Actual LN_IC50")
            ax.set_ylabel("Predicted LN_IC50")

            scores = res["scores"]
            pearson = scores["per_drug_pearson"]
            label = f"RMSE = {scores['rmse']:.4f}\nR² = {scores['r2']:.4f}\n"
            label += "Per-drug r = —" if np.isnan(pearson) else f"Per-drug r = {pearson:.4f}"
            ax.text(0.04, 0.95, label, transform=ax.transAxes, va="top", ha="left",
                    fontsize=9.5, color=TEXT)
            ax.legend(frameon=False, loc="lower right", labelcolor=TEXT_2)
            style_axes(ax)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path


# --------------------------------------------------------------------------
def main():
    results = {"drug_mean": {}, "lightgbm": {}}

    for scenario in SCENARIOS:
        print(f"\n=== {scenario} ===")
        train, val, test = load_data(scenario)
        print(f"  train {len(train):,}／val {len(val):,}／test {len(test):,} 筆")
        report_unseen_categories(train, test)

        print("  藥物平均")
        y_pred = predict_drug_mean(train, test)
        scores = evaluate("drug_mean", scenario, test, y_pred)
        results["drug_mean"][scenario] = {
            "y_true": test[TARGET_COL].to_numpy(), "y_pred": y_pred, "scores": scores,
        }

        print("  LightGBM")
        y_pred, best = tune_lightgbm(train, val, test)
        scores = evaluate("lightgbm", scenario, test, y_pred)
        results["lightgbm"][scenario] = {
            "y_true": test[TARGET_COL].to_numpy(), "y_pred": y_pred, "scores": scores,
        }

        gain = results["drug_mean"][scenario]["scores"]["rmse"] - scores["rmse"]
        print(f"    LightGBM 比藥物平均低 {gain:.4f} RMSE")

    path = plot_pred_vs_actual(results, FIG_DIR / "baselines_pred_vs_actual.png")
    print(f"\n已存：{path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
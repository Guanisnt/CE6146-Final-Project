"""A：大家共用的指標函式。

在自己的模型程式裡，拿到 test 的預測值後呼叫：
    from metrics import evaluate

    evaluate("lightgbm", "random", test, y_pred)

它會印出指標，並把預測存到 outputs/predictions/lightgbm_random.csv。

- 模型名稱請用：drug_mean、lightgbm、mlp、two_tower
- y_pred 的順序要和 test 一樣
- y_pred 要是原本的 LN_IC50 尺度（訓練時有標準化的話要先還原）

直接執行 python src/metrics.py 會檢查指標算得對不對。
"""

from pathlib import Path

import numpy as np
import pandas as pd

PRED_DIR = Path(__file__).resolve().parents[1] / "outputs" / "predictions"

# test 樣本少於這個數量的藥，不計入 per-drug Pearson
MIN_SAMPLES = 10


def rmse(y_true, y_pred):
    error = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean(error**2)))


def r2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    residual = np.sum((y_true - np.asarray(y_pred, dtype=float)) ** 2)
    total = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - residual / total)


def per_drug_pearson(y_true, y_pred, drug_ids, min_samples=MIN_SAMPLES):
    """每個藥各算一次 Pearson 相關係數，回傳中位數。

    預測值固定不變的藥沒辦法算相關係數，會跳過。
    如果每個藥都這樣（例如藥物平均），回傳 nan。
    """
    data = pd.DataFrame(
        {
            "true": np.asarray(y_true, dtype=float),
            "pred": np.asarray(y_pred, dtype=float),
            "drug": np.asarray(drug_ids),
        }
    )

    scores = []
    for _, group in data.groupby("drug"):
        true, pred = group["true"].to_numpy(), group["pred"].to_numpy()
        if len(group) < min_samples or np.ptp(true) < 1e-8 or np.ptp(pred) < 1e-8:
            continue
        scores.append(np.corrcoef(true, pred)[0, 1])

    return float(np.median(scores)) if scores else float("nan")


def compute_metrics(y_true, y_pred, drug_ids):
    return {
        "rmse": rmse(y_true, y_pred),
        "r2": r2(y_true, y_pred),
        "per_drug_pearson": per_drug_pearson(y_true, y_pred, drug_ids),
    }


def evaluate(model, scenario, test, y_pred):
    """算指標、存預測檔。回傳指標的 dict。"""
    # 把 (n, 1) 的模型輸出攤平
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if len(y_pred) != len(test):
        raise ValueError(f"y_pred 有 {len(y_pred)} 筆，test 有 {len(test)} 筆")
    if not np.isfinite(y_pred).all():
        raise ValueError("y_pred 裡有 NaN 或無限大")

    scores = compute_metrics(test["LN_IC50"], y_pred, test["DRUG_ID"])

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "model": model,
            "scenario": scenario,
            "COSMIC_ID": test["COSMIC_ID"].to_numpy(),
            "DRUG_ID": test["DRUG_ID"].to_numpy(),
            "y_true": test["LN_IC50"].to_numpy(),
            "y_pred": y_pred,
        }
    ).to_csv(PRED_DIR / f"{model}_{scenario}.csv", index=False)

    print(
        f"{model} / {scenario}: RMSE = {scores['rmse']:.4f}，R² = {scores['r2']:.4f}，"
        f"per-drug Pearson = {scores['per_drug_pearson']:.4f}"
    )
    return scores


def self_test():
    """用手算得出答案的小例子檢查指標。"""
    y_true = [1, 2, 3, 4]
    y_pred = [1, 2, 3, 5]
    # 誤差是 0, 0, 0, 1 → RMSE = sqrt(1/4) = 0.5
    assert np.isclose(rmse(y_true, y_pred), 0.5)
    # y_true 的總變異是 5，殘差平方和是 1 → R² = 1 - 1/5 = 0.8
    assert np.isclose(r2(y_true, y_pred), 0.8)

    # 三個藥的相關係數分別是 1、-1、0.5 → 中位數 0.5
    drugs = ["a"] * 3 + ["b"] * 3 + ["c"] * 3
    true = [1, 2, 3] * 3
    pred = [2, 4, 6] + [3, 2, 1] + [1, 3, 2]
    assert np.isclose(per_drug_pearson(true, pred, drugs, min_samples=3), 0.5)

    # 同一個藥永遠預測同一個值 → 算不出相關係數
    constant = [5] * 3 + [6] * 3 + [7] * 3
    assert np.isnan(per_drug_pearson(true, constant, drugs, min_samples=3))

    print("指標檢查通過")


if __name__ == "__main__":
    self_test()

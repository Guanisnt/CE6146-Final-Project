"""A：資料分析圖。

執行（要先跑過 prepare_data.py）：
    python src/eda.py

產生（圖上的文字用英文，開發機沒有中文字型）：
    outputs/figures/ln_ic50_distribution.png   LN_IC50 分布
    outputs/figures/ln_ic50_by_drug.png        各藥物的 LN_IC50 boxplot

也會印出簡報要用的數字：LN_IC50 的統計量、藥物能解釋多少變異。
"""

import matplotlib

matplotlib.use("Agg")  # 不開視窗，直接存檔

import matplotlib.pyplot as plt
import pandas as pd

from prepare_data import OUT_DIR, ROOT, TARGET_COL

FIG_DIR = ROOT / "outputs" / "figures"

# 顏色（與 compare.py 一致）
BLUE = "#257de0"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def style_axes(ax):
    """淡化格線和座標軸，讓資料本身最顯眼。"""
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=TEXT_2, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)


def explained_by_drug(data):
    """只用「是哪個藥」來預測，能解釋多少變異（R²）。"""
    y = data[TARGET_COL]
    drug_mean = data.groupby("DRUG_ID")[TARGET_COL].transform("mean")
    return 1 - ((y - drug_mean) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def plot_distribution(data):
    y = data[TARGET_COL]
    mean, median = y.mean(), y.median()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(y, bins=100, color=BLUE, edgecolor="white", linewidth=0.3)
    ax.axvline(mean, color=TEXT, linewidth=1.5, linestyle="--")
    ax.axvline(median, color=TEXT_2, linewidth=1.5, linestyle=":")

    # 把兩條線的說明直接寫在線旁邊，不另外放圖例。
    # 數值小的那條線標在左邊、大的標在右邊，文字才不會壓到另一條線。
    top = ax.get_ylim()[1]
    left_ha, right_ha = ("right", "left") if mean < median else ("left", "right")
    ax.text(mean, top * 0.97, f" mean {mean:.2f} ", color=TEXT, va="top", ha=left_ha)
    ax.text(median, top * 0.97, f" median {median:.2f} ", color=TEXT_2, va="top", ha=right_ha)

    ax.set_title(
        f"Distribution of LN_IC50 ({len(y):,} cell line-drug pairs)",
        color=TEXT, loc="left",
    )
    ax.set_xlabel("LN_IC50 (lower = more sensitive)")
    ax.set_ylabel("Count")
    style_axes(ax)
    fig.tight_layout()

    path = FIG_DIR / "ln_ic50_distribution.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_by_drug(data, r2_drug):
    # 依中位數排序，最敏感的藥在左邊
    order = data.groupby("DRUG_ID")[TARGET_COL].median().sort_values().index
    groups = data.groupby("DRUG_ID")[TARGET_COL]
    values = [groups.get_group(drug).to_numpy() for drug in order]

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.boxplot(
        values,
        widths=0.7,
        showfliers=False,  # 295 個藥的離群點畫出來會蓋住整張圖
        patch_artist=True,
        boxprops={"facecolor": BLUE, "edgecolor": BLUE, "linewidth": 0.5},
        medianprops={"color": "white", "linewidth": 0.8},
        whiskerprops={"color": BLUE, "linewidth": 0.5, "alpha": 0.6},
        capprops={"visible": False},
    )

    # 295 個藥名放不下，只在 x 軸兩端標出最敏感和最不敏感的藥
    names = data.drop_duplicates("DRUG_ID").set_index("DRUG_ID")["DRUG_NAME"]
    ax.set_xticks(
        [1, len(order)],
        [f"{names[order[0]]} (most sensitive)", f"{names[order[-1]]} (least sensitive)"],
    )
    tick_left, tick_right = ax.get_xticklabels()
    tick_left.set_ha("left")
    tick_right.set_ha("right")

    ax.set_xlim(-2, len(order) + 3)
    ax.set_title(
        f"LN_IC50 by drug ({len(order)} drugs, sorted by median): "
        f"drug identity alone explains {r2_drug:.0%} of the variance",
        color=TEXT, loc="left",
    )
    ax.set_xlabel("Drugs (sorted by median LN_IC50; outliers not shown)")
    ax.set_ylabel("LN_IC50")
    style_axes(ax)
    fig.tight_layout()

    path = FIG_DIR / "ln_ic50_by_drug.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(OUT_DIR / "merged.csv")

    y = data[TARGET_COL]
    print(
        f"LN_IC50：{len(y):,} 筆，平均 {y.mean():.3f}，標準差 {y.std():.3f}，"
        f"中位數 {y.median():.3f}，範圍 {y.min():.3f} ~ {y.max():.3f}"
    )

    r2_drug = explained_by_drug(data)
    print(f"只用「是哪個藥」就能解釋 {r2_drug:.1%} 的變異（全部資料）")

    per_drug = data.groupby("DRUG_ID")[TARGET_COL].median().sort_values()
    names = data.drop_duplicates("DRUG_ID").set_index("DRUG_ID")["DRUG_NAME"]
    print("中位數最低（最敏感）的 5 個藥：" + "、".join(names[per_drug.index[:5]]))
    print("中位數最高（最不敏感）的 5 個藥：" + "、".join(names[per_drug.index[-5:]]))

    for path in [plot_distribution(data), plot_by_drug(data, r2_drug)]:
        print(f"已存：{path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

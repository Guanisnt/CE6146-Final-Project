# GDSC2 癌細胞株藥物敏感度預測

CE6146 Introduction to Deep Learning — Final Project

> **目前狀態：** A 的部分已完成（`prepare_data.py`、`metrics.py`、`eda.py`、`compare.py`）；模型（`baselines.py`、`mlp.py`、`two_tower.py`）尚未實作。

## 1. 題目

給定一個「癌細胞株 × 藥物」組合，預測藥物反應 **LN_IC50**（越低代表細胞株對該藥越敏感）。這是一個迴歸問題。

我們要回答：**深度學習模型有沒有比簡單方法好？**

分兩種情境測試：

| 情境 | 代號 | 意思 |
|---|---|---|
| 隨機切分 | `random` | 細胞株和藥物都看過，預測沒做過的組合 |
| 沒看過的細胞株 | `unseen_cell` | 對一個全新的細胞株預測各藥物的反應 |

## 2. 資料

只使用 `data/archive/` 裡的檔案，不使用外部資料。

| 檔案 | 用途 |
|---|---|
| `GDSC2-dataset.csv` | 藥物反應紀錄，242,036 筆（969 個細胞株、295 個藥物） |
| `Cell_Lines_Details.xlsx` | 細胞株屬性（只用 `Cell line details` 工作表） |

另外兩個檔案（`Compounds-annotation.csv`、`GDSC_DATASET.csv`）用不到。`GDSC_DATASET.csv` 雖然已經合併好，但有 9,366 筆缺少細胞株屬性，所以我們自己合併。

### 開工前要知道的三件事

1. **光知道是哪個藥，就能解釋約 72% 的變異。** 所以 R² = 0.72 等於什麼都沒學到，所有模型都要和「藥物平均」比。
2. **`AUC`、`Z_SCORE`、`RMSE` 不能當輸入。** 它們和 LN_IC50 來自同一次實驗，用了等於偷看答案。
3. **沒有基因資料。** `CNA`、`Gene Expression`、`Methylation` 欄位只有 Y/N，代表「有沒有做過」，不含數值。

## 3. 資料處理

### 合併

- 讀 CSV 用 `encoding="utf-8-sig"`。
- Excel 的欄名含換行，要先清掉；最後一列 `TOTAL:` 要刪除。
- 用 `COSMIC_ID`（Excel 裡叫 `COSMIC identifier`）做 left join。不要用細胞株名稱比對。
- 合併後檢查：仍是 242,036 列；`GDSC Tissue descriptor 1` 沒有缺值。
- 存成 `data/processed/merged.csv`。

### 輸入欄位

所有模型（藥物平均除外）使用同一組欄位，全部當類別處理：

| 來源 | 欄位 |
|---|---|
| 細胞株 | `COSMIC_ID`、`GDSC Tissue descriptor 1`、`GDSC Tissue descriptor 2`、`TCGA_DESC`、`Cancer Type (matching TCGA label)`、`Microsatellite instability Status (MSI)`、`Screen Medium`、`Growth Properties` |
| 藥物 | `DRUG_ID`、`PUTATIVE_TARGET`、`PATHWAY_NAME` |

- 缺值填 `MISSING`。
- 類別對照表只用訓練集建立；val / test 裡沒看過的值一律當 `UNK`。

#### 沒看過的值（`UNK`）要特別注意

在 `unseen_cell` 情境，val（23,748 筆）和 test（49,426 筆）的 `COSMIC_ID` **全部**沒在訓練集出現過，另外有 255 筆 test 的 `GDSC Tissue descriptor 2` 也沒看過。`random` 情境沒有這個問題。

- **MLP、Two-Tower**：編碼由 C 在 `train_utils.py` 統一提供，D 沿用。對照表**不可以用全部資料建立**。用全部資料建的話程式照樣能跑，但新細胞株會拿到從沒訓練過的隨機 embedding，ID dropout 學到的 `UNK` 也用不到，`unseen_cell` 的結果會變差，而且看不出原因。
- **LightGBM**：使用內建的類別處理，不用自己轉 `UNK`，但 `COSMIC_ID`、`DRUG_ID` 是整數，要記得指定成類別，否則會被當成數字比大小。

### 切分

兩種情境各切一次，比例 train / val / test = 70 / 10 / 20，seed = 42。

- `random`：逐筆隨機切。
- `unseen_cell`：按 `COSMIC_ID` 切，同一個細胞株只會出現在其中一組。

## 4. 模型

| 模型 | 類型 | 說明 |
|---|---|---|
| 藥物平均 | 基線 | 用訓練集中該藥的 LN_IC50 平均當預測值 |
| LightGBM | 基線 | 傳統機器學習，使用內建的類別特徵處理 |
| MLP | 深度學習 | 每個欄位做 embedding，全部串接後接 256 → 128 → 1 |
| Two-Tower | 深度學習 | 細胞株和藥物分開編碼，再學兩者的交互作用 |

Two-Tower 架構：

```text
細胞株欄位 ─► embedding ─► MLP ─► c ─┐
                                     ├─► MLP([c, d, c×d]) + bias(c) + bias(d) ─► ŷ
藥物欄位   ─► embedding ─► MLP ─► d ─┘
```

### 訓練設定（MLP 和 Two-Tower 共用）

| 項目 | 設定 |
|---|---|
| Loss | MSE（LN_IC50 先用訓練集的平均和標準差標準化，算指標前還原） |
| Optimizer | AdamW，learning rate 1e-3 |
| Batch size | 1024 |
| Early stopping | validation RMSE 連續 10 個 epoch 沒進步就停，最多 100 個 epoch |
| Seed | 11 |
| ID dropout | 訓練時隨機把 10% 的 `COSMIC_ID` 換成 `UNK`，模型才學得會處理新細胞株 |

超參數只試這幾組，用 validation 選：

- MLP、Two-Tower：embedding 維度 {32, 64} × dropout {0.1, 0.3}
- LightGBM：num_leaves {31, 127}

## 5. 評估

每個人評估自己的模型，只看 test 的結果。指標一律呼叫 `src/metrics.py`，不要各寫各的。

| 指標 | 看什麼 |
|---|---|
| RMSE | 預測誤差，越低越好 |
| R² | 解釋了多少變異 |
| Per-drug Pearson（中位數） | 每個藥各算一次相關係數再取中位數：同一個藥之下，模型分不分得出哪些細胞株比較敏感 |

藥物平均對同一個藥永遠給同一個值，所以它的 per-drug Pearson 填「—」。

要放進簡報的圖（圖表文字用英文，開發機沒有中文字型）：

| 圖 | 內容 | 誰畫 |
|---|---|---|
| LN_IC50 分布 | 要預測的值長什麼樣子 | A |
| 各藥物的差異 | 不同藥物的 LN_IC50 boxplot | A |
| 訓練曲線 | train / validation loss 隨 epoch 的變化 | C、D 各畫自己的 |
| 預測值 vs 實際值 | 散佈圖，點越靠近對角線越準 | B、C、D 各畫自己的 |
| 模型比較 | 四個模型 × 兩種情境的 RMSE 長條圖 | A |

### 參考數字

規劃時用另一種切分（80 / 20）試算的 test R²，可以用來檢查結果合不合理：

| 方法 | `random` | `unseen_cell` |
|---|---|---|
| 藥物平均 | 0.717 | 0.714 |
| 簡單統計方法中最好的 | 0.820 | 0.774 |

如果 MLP 或 Two-Tower 在 `unseen_cell` 的 R² 明顯低於藥物平均，先檢查 `UNK` 的處理（見第 3 節）。

## 6. 分工

| 成員 | 負責 | 工作 | 程式 | 簡報 |
|---|---|---|---|---|
| A | 資料前處理 | 合併、切分、資料分析圖；寫共用指標函式；最後彙整模型比較圖 | `prepare_data.py`、`eda.py`、`metrics.py`、`compare.py` | 題目、資料、模型比較 |
| B | 機器學習基線 | 藥物平均、LightGBM，並評估自己的模型 | `baselines.py` | 基線的方法與結果 |
| C | 深度學習：MLP | MLP 和共用訓練迴圈（含類別編碼、ID dropout），並評估自己的模型 | `train_utils.py`、`mlp.py` | MLP 的方法與結果 |
| D | 深度學習：Two-Tower | Two-Tower，並評估自己的模型 | `two_tower.py` | Two-Tower 的方法與結果、限制與結論 |

A 要最先交出切分檔和 `metrics.py`。在那之前，其他人可以先用臨時切分寫程式。D 沿用 C 的訓練迴圈。

### 共用格式

| 檔案 | 欄位 |
|---|---|
| `data/processed/split_<情境>.csv` | `COSMIC_ID, DRUG_ID, split`（split 是 `train` / `val` / `test`） |
| `outputs/predictions/<模型>_<情境>.csv`（只存 test） | `model, scenario, COSMIC_ID, DRUG_ID, y_true, y_pred` |

`compare.py` 讀取所有預測檔，產生模型比較表和比較圖。

### B、C、D 怎麼開始

先照第 8 節建好環境、跑一次 `prepare_data.py`，然後在自己的程式裡：

```python
from prepare_data import FEATURE_COLS, TARGET_COL, load_data
from metrics import evaluate

for scenario in ["random", "unseen_cell"]:
    train, val, test = load_data(scenario)

    # 用 train 訓練、用 val 選超參數
    y_pred = ...  # 對 test 的預測值，原本的 LN_IC50 尺度

    evaluate("lightgbm", scenario, test, y_pred)  # 印出指標並存預測檔
```

模型名稱統一用 `drug_mean`、`lightgbm`、`mlp`、`two_tower`。

## 7. 專案架構

```text
.
├── README.md
├── requirements.txt
├── .gitignore              # data/、outputs/predictions/、__pycache__/
├── data/
│   ├── archive/            # 原始檔
│   └── processed/          # 合併後資料、切分檔
├── src/
│   ├── prepare_data.py     # A
│   ├── eda.py              # A
│   ├── metrics.py          # A（大家共用）
│   ├── compare.py          # A
│   ├── baselines.py        # B
│   ├── train_utils.py      # C（C、D 共用）
│   ├── mlp.py              # C
│   └── two_tower.py        # D
└── outputs/
    ├── figures/
    └── predictions/
```

## 8. 環境與執行

`requirements.txt`：

```text
numpy==2.4.6
pandas==3.1.0
scikit-learn==1.9.1
lightgbm==4.7.0
openpyxl==3.1.5
matplotlib==3.11.2
```

建立環境（有 NVIDIA GPU 的版本；沒有 GPU 就改裝 CPU 版 PyTorch）：

```bash
conda create -n gdsc python=3.11 -y
conda activate gdsc
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

從 Kaggle 下載資料集 `genomics-of-drug-sensitivity-in-cancer-gdsc`，把檔案放到 `data/archive/`。

執行順序（目前完成 `prepare_data.py`、`eda.py`；`compare.py` 已寫好，等預測檔產生後執行）：

```bash
python src/prepare_data.py
python src/eda.py
python src/baselines.py
python src/mlp.py
python src/two_tower.py
python src/compare.py
```

## 9. 限制

- 沒有基因資料和藥物化學結構，對新細胞株的預測能力有限。
- 約 72% 的 IC50 超出實驗測試的濃度範圍，是推估值。
- 只切分一次、只用一個 seed，模型之間的小差距不一定有意義。
- 結果來自體外細胞實驗，不能直接推論到病人身上。

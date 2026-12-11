"""C：MLP 模型。（尚未實作）

架構：每個欄位做 embedding，全部串接後接 256 → 128 → 1。
超參數：embedding 維度 {32, 64} × dropout {0.1, 0.3}。

兩種情境（random、unseen_cell）都要跑。
要畫自己模型的訓練曲線和「預測值 vs 實際值」散佈圖。
細節見 README 第 3 到 6 節。
"""

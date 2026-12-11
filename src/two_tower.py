"""D：Two-Tower 模型。（尚未實作）

架構：細胞株欄位和藥物欄位分開編碼成向量 c、d，
輸出 = MLP([c, d, c×d]) + bias(c) + bias(d)。
超參數：embedding 維度 {32, 64} × dropout {0.1, 0.3}。
訓練迴圈沿用 train_utils.py。

兩種情境（random、unseen_cell）都要跑。
要畫自己模型的訓練曲線和「預測值 vs 實際值」散佈圖。
細節見 README 第 3 到 6 節。
"""

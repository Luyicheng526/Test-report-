# 糖尿病預測練習報告

用公開的 Pima 資料（768 人）練習一次完整的機器學習流程：資料處理、補值、描述性統計、模型訓練、最後結果。

**看報告：** 下載後用瀏覽器打開 `index.html`。開啟 GitHub Pages 後也能直接用網址看：<https://luyicheng526.github.io/Test-report-/>

## 自己跑一次

需要 Python 3.11 以上。在這個資料夾打開終端機，輸入：

```
pip install -r requirements.txt
python run_all.py
```

## 建議的閱讀順序

每個程式都有中文教學註解，說明在做什麼、為什麼這樣做。

| 順序 | 檔案 | 做什麼 |
|---|---|---|
| 1 | `prepare_data.py` | 把代表「沒量到」的 0 改成空白 |
| 2 | `model.py` | 定義模型，改良時**只改這個檔案** |
| 3 | `evaluate.py` | 評分，改良時**不可修改**；加 `--test` 才會打開測試集 |
| 4 | `experiments.py` | 一輪一輪試改法，有進步才保留 |
| 5 | `training_curves.py` | 計算訓練曲線與特徵重要性 |
| 6 | `make_figures.py` | 畫圖 |
| 7 | `make_report.py` | 把數字填進 `report_template.html`，產生 `index.html` |

`results/` 是執行結果的數字，`figures/` 是圖檔。

## 注意

這是課堂練習，不能用於診斷。資料是公開的原始版，和課堂的 `pima_diabetes_clean_v3.csv` 可能不同。

資料來源：<https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv>

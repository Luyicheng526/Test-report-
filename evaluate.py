"""
第 3 步：評分（evaluate.py）—— 這是「考卷」，改良模型時不可以修改
================================================================
【這個檔案在做什麼】
替 model.py 裡的模型打分數。

【資料怎麼分】
  全部 768 人
   ├─ 80% 開發集（614 人）：平常練習和小考用，可以反覆使用
   └─ 20% 測試集（154 人）：期末考用，封存起來，最後才打開一次

【分數是什麼】
AUC：隨機抽一位有糖尿病、一位沒有的人，模型把有病的那位排在前面的機率。
  0.5 = 跟丟銅板一樣；1.0 = 完美。

【怎麼執行】
  python evaluate.py          平常用：只用開發集做交叉驗證
  python evaluate.py --test   最後才用：打開測試集，得到最終成績
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    cross_val_score,
    train_test_split,
)

HERE = Path(__file__).resolve().parent
CLEAN_FILE = HERE / "data" / "pima_clean.csv"
SEED = 42

# 判斷門檻：機率達到 0.5 就判定「有糖尿病」。事先固定，不看測試結果再調整。
THRESHOLD = 0.5

# 交叉驗證：把開發集切成 5 份，輪流拿 1 份當小考、其餘 4 份拿來學習。
# 「重複 5 次」是換 5 種切法，共得到 25 個分數，平均後比較不受運氣影響。
CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)


def load_split():
    """讀取乾淨資料，切成開發集和測試集。"""
    table = pd.read_csv(CLEAN_FILE)
    X = table.drop(columns="Outcome")  # X：題目（8 個特徵）
    y = table["Outcome"]               # y：答案（有沒有糖尿病）
    # stratify=y（分層抽樣）：讓兩邊的患病比例一樣，避免病人都集中在某一邊。
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def cv_scores(model):
    """在開發集做交叉驗證，回傳 25 個 AUC。測試集完全不會被用到。"""
    X_dev, _, y_dev, _ = load_split()  # 底線 _ 代表「這個我不用」
    # n_jobs=-1：用電腦所有核心一起算，比較快
    return cross_val_score(model, X_dev, y_dev, cv=CV, scoring="roc_auc", n_jobs=-1)


def bootstrap_auc(y_true, prob, rounds=2000):
    """
    估計分數的「誤差範圍」（95% 信賴區間）。
    做法：從測試集的人裡面「抽了再放回去」，重組出 2000 份假想考卷，
    看分數會在哪個範圍跳動。範圍越寬，代表越不確定。
    """
    rng = np.random.default_rng(SEED)
    y_true, prob = np.asarray(y_true), np.asarray(prob)
    scores = []
    while len(scores) < rounds:
        pick = rng.integers(0, len(y_true), len(y_true))
        if y_true[pick].min() == y_true[pick].max():
            continue  # 抽到的全是同一類就無法算 AUC，重抽
        scores.append(roc_auc_score(y_true[pick], prob[pick]))
    return np.percentile(scores, [2.5, 97.5])


def test_result(model):
    """用全部開發集訓練一次，再到測試集考試。"""
    X_dev, X_test, y_dev, y_test = load_split()
    fitted = clone(model).fit(X_dev, y_dev)       # fit = 學習
    prob = fitted.predict_proba(X_test)[:, 1]     # 每個人「有糖尿病」的機率
    low, high = bootstrap_auc(y_test, prob)
    # 把每個人的答案和預測機率存起來，畫圖時直接讀檔，不必再碰一次測試集
    pd.DataFrame({"answer": y_test.to_numpy(), "probability": prob}).to_csv(
        HERE / "results" / "test_predictions.csv", index=False)
    # 混淆矩陣的四格：tn 正確說沒病、fp 虛驚一場、fn 漏掉病人、tp 正確抓到
    tn, fp, fn, tp = confusion_matrix(y_test, prob >= THRESHOLD).ravel()
    return {
        "n": len(y_test), "auc": roc_auc_score(y_test, prob),
        "low": low, "high": high,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "accuracy": (tp + tn) / len(y_test),
        "sensitivity": tp / (tp + fn),   # 敏感度：真的有病的人，抓到幾成
        "specificity": tn / (tn + fp),   # 特異度：真的沒病的人，正確放行幾成
        "ppv": tp / (tp + fp),           # 陽性預測值：說有病的人，真的有病幾成
    }


if __name__ == "__main__":
    from model import build_best_model

    model = build_best_model()
    scores = cv_scores(model)
    print(f"交叉驗證 AUC：{scores.mean():.4f}（25 次的標準差 {scores.std(ddof=1):.4f}）")

    if "--test" in sys.argv:  # 只有輸入 --test 才會打開測試集
        (HERE / "results").mkdir(exist_ok=True)
        result = {k: float(v) for k, v in test_result(model).items()}
        (HERE / "results" / "test_result.json").write_text(json.dumps(result, indent=2))
        print(f"測試集 AUC：{result['auc']:.4f}"
              f"（95% 信賴區間 {result['low']:.4f} ~ {result['high']:.4f}）")
        print(json.dumps(result, indent=2))

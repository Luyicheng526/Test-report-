"""
第 4 步：模型改良（experiments.py）—— autoresearch 的「修改 → 驗證 → 保留或捨棄 → 重複」
====================================================================================
【這個檔案在做什麼】
一輪一輪試不同的改法。每輪「只改一件事」，才知道分數變化是誰造成的。

【保留的規則（開始之前就定好）】
交叉驗證 AUC 要比目前最好的高出至少 0.002 才保留。
進步太小可能只是運氣；沒有明顯好處時，選比較簡單的模型。

【怎麼執行】  python experiments.py
【會產生】    results/experiment_log.csv
"""

from pathlib import Path

import pandas as pd

from evaluate import cv_scores
from model import BEST_SETTINGS, build_model

HERE = Path(__file__).resolve().parent
MIN_GAIN = 0.002

# 起點：故意不處理缺值，之後才看得出補值有沒有幫助。
START = {"algorithm": "logistic", "imputer": "none"}

# 每一輪要改的東西：（白話說明, 要改的設定）
ROUNDS = [
    ("空白改用中位數補值", {"imputer": "median"}),
    ("多加「是否沒量到」的記號欄", {"missing_flags": True}),
    ("改用 KNN（找相似的人）補值", {"imputer": "knn"}),
    ("拿掉胰島素和皮膚厚度", {"drop_sparse": True}),
    ("加入組合欄位（如血糖×BMI）", {"combine": True}),
    ("演算法換成隨機森林", {"algorithm": "forest"}),
    ("演算法換成梯度提升", {"algorithm": "boosting"}),
    ("演算法換成支持向量機", {"algorithm": "svm"}),
    ("三種模型一起投票", {"algorithm": "vote"}),
    ("讓羅吉斯回歸更保守（alpha=10）", {"caution": 10}),
]


def run():
    best = dict(START)
    best_score = cv_scores(build_model(**best))
    log = [{"round": 0, "change": "起點：羅吉斯回歸，缺值當成 0",
            "auc": best_score.mean(), "sd": best_score.std(ddof=1),
            "gain": 0.0, "decision": "起點", "best_so_far": best_score.mean()}]

    for number, (change, new_settings) in enumerate(ROUNDS, start=1):
        trial = {**best, **new_settings}           # 1. 修改：在目前最好的設定上改一項
        score = cv_scores(build_model(**trial))    # 2. 驗證：重新打分數
        gain = score.mean() - best_score.mean()
        keep = gain >= MIN_GAIN                    # 3. 保留或捨棄
        if keep:
            best, best_score = trial, score
        log.append({"round": number, "change": change,
                    "auc": score.mean(), "sd": score.std(ddof=1), "gain": gain,
                    "decision": "保留" if keep else "捨棄",
                    "best_so_far": best_score.mean()})
        print(f"第 {number:2d} 輪 {score.mean():.4f} ({gain:+.4f}) "
              f"{'保留' if keep else '捨棄'}  {change}")
    return best, pd.DataFrame(log)


if __name__ == "__main__":
    best, log = run()
    (HERE / "results").mkdir(exist_ok=True)
    log.to_csv(HERE / "results" / "experiment_log.csv", index=False, encoding="utf-8-sig")
    print("最好的設定：", best)
    if best == BEST_SETTINGS:
        print("model.py 裡的 BEST_SETTINGS 已經是這組設定。")
    else:
        print("★ 請把上面這組設定貼到 model.py 的 BEST_SETTINGS。")

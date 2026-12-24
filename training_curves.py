"""
第 5 步：訓練曲線（training_curves.py）
========================================
【這個檔案在做什麼】
記錄模型「學習過程」中的誤差變化，並找出模型最依賴哪些欄位。
全部只用開發集，不會碰到測試集。

【誤差怎麼算】
用「對數損失」(log loss)：模型越有把握卻答錯，扣分越重。越低越好。
完全不懂、只會照患病比例亂猜時，大約是 0.647。

【怎麼執行】  python training_curves.py
【會產生】    results/ 裡的 curve_iterations.csv、curve_boosting.csv、
              curve_size.csv、importance.csv、thresholds.csv、leak_demo.json
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.metrics import log_loss
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    learning_curve,
)

from evaluate import CV, SEED, load_split
from model import BEST_SETTINGS, build_best_model, build_model
from prepare_data import ZERO_MEANS_MISSING

RESULTS = Path(__file__).resolve().parent / "results"

# 我們會故意讓模型「只學幾步就停」，電腦會警告「還沒學完」，這是預期中的，先關掉。
warnings.filterwarnings("ignore", category=ConvergenceWarning)

FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def iteration_curve(X, y, max_steps=20):
    """最終模型：學 1 步、2 步……20 步時，誤差各是多少。"""
    rows = []
    for steps in range(1, max_steps + 1):
        for train, valid in FOLDS.split(X, y):  # 5 份輪流當小考
            model = build_best_model()
            model[-1].set_params(max_iter=steps)  # 限制最多學幾步；[-1] 是生產線最後一站
            model.fit(X.iloc[train], y.iloc[train])
            rows.append({
                "step": steps,
                "train": log_loss(y.iloc[train], model.predict_proba(X.iloc[train])),
                "valid": log_loss(y.iloc[valid], model.predict_proba(X.iloc[valid])),
            })
    return pd.DataFrame(rows).groupby("step").mean().reset_index()


def boosting_curve(X, y, max_trees=300):
    """對照組：梯度提升一直加樹會怎樣？用來示範「學過頭」。"""
    rows = []
    for train, valid in FOLDS.split(X, y):
        model = build_model(**{**BEST_SETTINGS, "algorithm": "boosting"})
        model[-1].set_params(max_iter=max_trees)
        model.fit(X.iloc[train], y.iloc[train])
        # model[:-1] 是「演算法之前的所有站」，先把資料處理好，
        # staged_predict_proba 會依序給出「只用前 1、2、3…棵樹」的預測
        stages = zip(
            model[-1].staged_predict_proba(model[:-1].transform(X.iloc[train])),
            model[-1].staged_predict_proba(model[:-1].transform(X.iloc[valid])),
        )
        for trees, (p_train, p_valid) in enumerate(stages, start=1):
            rows.append({"trees": trees,
                         "train": log_loss(y.iloc[train], p_train),
                         "valid": log_loss(y.iloc[valid], p_valid)})
    return pd.DataFrame(rows).groupby("trees").mean().reset_index()


def size_curve(X, y):
    """如果只給模型一部分的人來學，分數會差多少？用來判斷「再多收資料有沒有用」。"""
    sizes, train, valid = learning_curve(
        build_best_model(), X, y, cv=CV, scoring="roc_auc", n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10), shuffle=True, random_state=SEED,
    )
    return pd.DataFrame({"size": sizes, "train": train.mean(axis=1),
                         "valid": valid.mean(axis=1), "valid_sd": valid.std(axis=1, ddof=1)})


def importance(X, y):
    """
    哪個欄位最重要？做法：把某一欄的數值在不同人之間打亂，看分數掉多少。
    掉越多，代表模型越依賴它。
    """
    drops = []
    for train, valid in FOLDS.split(X, y):
        model = build_best_model().fit(X.iloc[train], y.iloc[train])
        result = permutation_importance(
            model, X.iloc[valid], y.iloc[valid], scoring="roc_auc",
            n_repeats=30, random_state=SEED,
        )
        drops.append(result.importances_mean)
    return pd.DataFrame({"feature": X.columns, "drop": np.mean(drops, axis=0)}
                        ).sort_values("drop", ascending=False)


def threshold_table(X, y):
    """
    判斷門檻訂在不同位置時，會抓到幾成病人、誤報幾成健康的人。
    用的是「小考時的預測」：每個人都由沒看過他的模型來預測，所以不算作弊。
    """
    prob = cross_val_predict(build_best_model(), X, y, cv=FOLDS, method="predict_proba")[:, 1]
    return pd.DataFrame([
        {"threshold": cut,
         "sensitivity": (prob[y == 1] >= cut).mean(),
         "specificity": (prob[y == 0] < cut).mean()}
        for cut in (0.5, 0.4, 0.3, 0.2)
    ])


def leak_demo(X, y):
    """
    反面教材：先看答案再補值，分數會虛高多少？
    有些網路範例會「有病的人用有病組的中位數補、沒病的用沒病組的補」。
    這等於把答案藏進題目，真實世界的新病人根本不知道該用哪一組。
    """
    cheated = X.copy()
    for column in ZERO_MEANS_MISSING:
        cheated[column] = X[column].fillna(X.groupby(y)[column].transform("median"))
    # 兩邊用同一個演算法、保留全部欄位，唯一差別是補值方式
    model = build_model(algorithm="boosting", imputer="median")
    return {
        "honest": cross_val_score(model, X, y, cv=CV, scoring="roc_auc", n_jobs=-1).mean(),
        "cheated": cross_val_score(model, cheated, y, cv=CV, scoring="roc_auc", n_jobs=-1).mean(),
    }


if __name__ == "__main__":
    X, _, y, _ = load_split()
    RESULTS.mkdir(exist_ok=True)
    for name, table in {
        "curve_iterations": iteration_curve(X, y),
        "curve_boosting": boosting_curve(X, y),
        "curve_size": size_curve(X, y),
        "importance": importance(X, y),
        "thresholds": threshold_table(X, y),
    }.items():
        table.to_csv(RESULTS / f"{name}.csv", index=False)
        print(f"\n{name}\n{table.iloc[:: max(1, len(table) // 12)].round(4).to_string(index=False)}")
    demo = {k: float(v) for k, v in leak_demo(X, y).items()}
    (RESULTS / "leak_demo.json").write_text(json.dumps(demo, indent=2))
    print("\n偷看答案補值示範：", demo)

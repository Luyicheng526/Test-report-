"""
第 2 步：模型（model.py）
==========================
【這個檔案在做什麼】
定義「預測糖尿病的機器」長什麼樣子。別的程式會呼叫 build_model() 拿到這台機器。

【為什麼要獨立成一個檔案】
這是 autoresearch 的規則：改良模型時「只能改這個檔案」，
負責打分數的 evaluate.py 不能動。就像考生可以改變讀書方法，但不能改考卷，
這樣每次的分數才能公平比較。

【這台機器的生產線】
  原始數字 →（可選）加新欄位 → 補值 →（可選）標準化 → 演算法 → 糖尿病機率
"""

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

# 固定亂數種子：電腦的「隨機」由這個號碼決定，號碼一樣，每次結果就一樣，
# 別人才能重現你的結果。42 沒有特別意義，只是大家的習慣。
SEED = 42

# ★ 目前最好的設定。experiments.py 每試一輪，有進步才會更新這裡。
BEST_SETTINGS = {
    "algorithm": "logistic",   # 演算法：羅吉斯回歸
    "imputer": "median",       # 補值：中位數
    "drop_sparse": True,       # 拿掉缺太多的胰島素和皮膚厚度
    "combine": True,           # 加入組合欄位
}


def zeros_for_missing(table):
    """把空白填回 0，也就是「完全不處理缺值」。只用來當反面對照。"""
    return table.fillna(0)


def drop_sparse_columns(table):
    """拿掉缺最多的兩欄（胰島素、皮膚厚度），測試它們到底有沒有幫助。"""
    return table.drop(columns=["Insulin", "SkinThickness"])


def add_combined_features(table):
    """用現有欄位組合出新欄位，讓模型比較容易看出「兩個條件加在一起」的效果。"""
    table = table.copy()
    table["Glucose_x_BMI"] = table["Glucose"] * table["BMI"]  # 血糖高「而且」體重重
    table["Glucose_x_Age"] = table["Glucose"] * table["Age"]  # 血糖高「而且」年紀大
    # 年齡取對數：20 歲到 30 歲的風險變化，通常比 60 歲到 70 歲明顯，
    # 取對數可以讓模型表達這種「前面變化快、後面變化慢」的關係。
    table["Log_Age"] = np.log1p(table["Age"])
    return table


def make_imputer(imputer, missing_flags):
    """決定空白格要怎麼填（補值）。"""
    if imputer == "median":
        # 中位數：把所有人由小排到大，正中間那位的數值。
        # 不用平均值，是因為胰島素有少數人特別高，會把平均值拉歪。
        # add_indicator=True 會多加一欄，記錄「這格原本是不是空的」。
        return SimpleImputer(strategy="median", add_indicator=missing_flags)
    if imputer == "knn":
        # KNN：找出 15 位其他條件最像的人，用他們的平均值來填。
        # 要先標準化，否則數字大的欄位（胰島素）會主宰「像不像」的判斷。
        return make_pipeline(
            StandardScaler(), KNNImputer(n_neighbors=15, add_indicator=missing_flags)
        )
    raise ValueError(f"沒有這種補值方法：{imputer}")


def make_algorithm(algorithm, caution):
    """決定用哪一種演算法。caution 是羅吉斯回歸的「保守程度」，越大越保守。"""
    if algorithm == "logistic":
        # 羅吉斯回歸：替每個欄位打一個「加權分數」，加總後換算成 0~1 的機率。
        # 優點是簡單、看得懂每個欄位的影響，小資料時很穩。
        return LogisticRegression(alpha=caution, max_iter=1000)
    if algorithm == "forest":
        # 隨機森林：種 400 棵決策樹各自投票。min_samples_leaf=8 代表
        # 每個結論至少要有 8 個人支持，避免把個案當成通則。
        return RandomForestClassifier(
            n_estimators=400, min_samples_leaf=8, max_features="sqrt",
            random_state=SEED, n_jobs=1,
        )
    if algorithm == "boosting":
        # 梯度提升：一棵樹接一棵樹，後面的樹專門修正前面的錯誤。
        # learning_rate 是每次修正的步伐，走小步比較不會學過頭。
        return HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=100, max_leaf_nodes=6,
            min_samples_leaf=20, l2_regularization=1.0, random_state=SEED,
            early_stopping=False,
        )
    if algorithm == "svm":
        # 支持向量機：在兩群人之間找一條「間隔最寬」的分界線（可以是彎的）。
        # 它本來只會回答「哪一邊」，外面包一層 CalibratedClassifierCV 才會給機率。
        return CalibratedClassifierCV(SVC(C=1.0, gamma=0.03), ensemble=False)
    if algorithm == "vote":
        # 投票：三種模型各自算出機率再取平均，互相彌補缺點。
        return VotingClassifier(
            [(name, make_algorithm(name, caution))
             for name in ("logistic", "forest", "boosting")],
            voting="soft",
        )
    raise ValueError(f"沒有這種演算法：{algorithm}")


def build_model(algorithm="logistic", imputer="median", missing_flags=False,
                drop_sparse=False, combine=False, caution=1.0):
    """
    依照設定組出一台完整的模型。

    make_pipeline 會把每一站串成生產線。最大的好處是：
    訓練時，補值用的中位數「只從訓練資料計算」，自動避免偷看考卷。
    """
    steps = []
    if drop_sparse:
        steps.append(FunctionTransformer(drop_sparse_columns))
    if combine:
        steps.append(FunctionTransformer(add_combined_features))

    if imputer == "none":
        steps.append(FunctionTransformer(zeros_for_missing))
    else:
        steps.append(make_imputer(imputer, missing_flags))

    # 標準化：把每欄都換算成「比平均高或低幾個標準差」。
    # 血糖動輒上百、家族指數不到 1，不換算的話無法放在同一把尺上比較。
    steps.append(StandardScaler())
    steps.append(make_algorithm(algorithm, caution))
    return make_pipeline(*steps)


def build_best_model():
    """拿到目前最好的模型。** 的意思是把設定一項一項攤開傳進去。"""
    return build_model(**BEST_SETTINGS)

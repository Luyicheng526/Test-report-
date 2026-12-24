"""
第 6 步：畫圖（make_figures.py）
=================================
【這個檔案在做什麼】
把前面存在 results/ 的數字畫成圖，存到 figures/。這裡只負責畫，不做任何計算或訓練。

【怎麼執行】  python make_figures.py

【畫圖的固定三步】
  1. fig, ax = new_figure()   拿一張白紙（fig 是紙，ax 是紙上的座標軸）
  2. ax.plot(...) 等          在座標軸上畫東西
  3. save(fig, "檔名")        存檔
"""

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 只存成圖檔，不跳出視窗
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from evaluate import THRESHOLD, load_split
from prepare_data import CLEAN_FILE

HERE = Path(__file__).resolve().parent
RESULTS, FIGURES = HERE / "results", HERE / "figures"

# 顏色：全部的圖用同一套，藍色 = 沒有糖尿病／訓練，橘色 = 有糖尿病／驗證。
# 這兩個顏色對色盲讀者也分得開。
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#c9ced3"
INK, SOFT, GRID = "#191919", "#5c6166", "#e6e8ea"

plt.rcParams.update({
    # 中文字型：由左到右依序嘗試（Windows、Mac、Linux），避免中文變成方框
    "font.family": ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC",
                    "WenQuanYi Zen Hei", "sans-serif"],
    "axes.unicode_minus": False,   # 避免負號變成方框
    "font.size": 12, "text.color": INK,
    "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
    "lines.linewidth": 2, "legend.frameon": False,
})
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # 找不到某個字型時不要洗版

NAMES = {
    "Pregnancies": "懷孕次數", "Glucose": "血糖", "BloodPressure": "血壓",
    "SkinThickness": "皮膚厚度", "Insulin": "胰島素", "BMI": "BMI",
    "DiabetesPedigreeFunction": "家族指數", "Age": "年齡", "Outcome": "糖尿病",
}


def new_figure(width=5.6, height=3.8, **options):
    return plt.subplots(figsize=(width, height), layout="constrained", **options)


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=200)
    plt.close(fig)  # 用完就收起來，不佔記憶體


def missing_bars(table):
    """各欄位缺了幾成。"""
    percent = (table.drop(columns="Outcome").isna().mean() * 100).sort_values()
    fig, ax = new_figure()
    ax.barh([NAMES[c] for c in percent.index], percent, color=BLUE, height=0.55)
    for row, value in enumerate(percent):
        ax.text(value + 1, row, f"{value:.1f}%", va="center")
    ax.set(xlim=(0, 58), xlabel="沒量到的比例（%）")
    ax.grid(axis="y", visible=False)
    save(fig, "01_missing")


def imputation_effect(X_dev):
    """胰島素補值前後的分布。"""
    before = X_dev["Insulin"].dropna()
    after = X_dev["Insulin"].fillna(before.median())
    bins = np.arange(0, 901, 50)
    fig, axes = new_figure(5.6, 4.8, nrows=2, sharex=True, sharey=True)
    for ax, values, title, color in (
        (axes[0], before, f"補值前：只有 {len(before)} 人有數值", BLUE),
        (axes[1], after, f"補值後：{len(after)} 人都有數值", ORANGE),
    ):
        ax.hist(values, bins=bins, color=color, rwidth=0.92)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_ylabel("人數")
        ax.grid(axis="x", visible=False)
    axes[1].annotate(f"補進去的人全擠在\n中位數 {before.median():.0f}", xy=(160, 300),
                     xytext=(300, 230), arrowprops={"arrowstyle": "-", "color": SOFT})
    axes[1].set_xlabel("胰島素（µU/mL）")
    save(fig, "02_imputation")


def distributions(table):
    """8 個特徵在兩組人的分布。用比例而不是人數，因為兩組人數不同。"""
    fig, axes = new_figure(5.6, 8.4, nrows=4, ncols=2)
    for ax, column in zip(axes.flat, table.columns.drop("Outcome")):
        bins = np.histogram_bin_edges(table[column].dropna(), bins=16)
        for answer, color, label in ((0, BLUE, "沒有糖尿病"), (1, ORANGE, "有糖尿病")):
            values = table.loc[table["Outcome"] == answer, column].dropna()
            # weights 讓每組的長條加起來等於 100%
            ax.hist(values, bins=bins, weights=np.full(len(values), 100 / len(values)),
                    histtype="stepfilled", facecolor=color + "30", edgecolor=color,
                    linewidth=1.8, label=label)
        ax.set_title(NAMES[column], loc="left", fontsize=12)
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_formatter("{x:.0f}%")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper left", ncols=2)
    save(fig, "03_distributions")


def correlation(table):
    """兩兩欄位的相關係數。"""
    values = table.corr().round(2).rename(index=NAMES, columns=NAMES) + 0.0  # 加 0 可避免出現 -0.00
    colors = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue_red", ["#257de0", "#efefef", "#ec4647"])  # 藍 = 反向，灰 = 無關，紅 = 同向
    fig, ax = new_figure(5.8, 5.6)
    ax.imshow(values, cmap=colors, vmin=-1, vmax=1)
    ax.set_xticks(range(len(values)), values.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(values)), values.index)
    for row in range(len(values)):
        for col in range(len(values)):
            number = values.iloc[row, col]
            ax.text(col, row, f"{number:.2f}", ha="center", va="center", fontsize=9.5,
                    color="white" if abs(number) > 0.75 else INK)
    ax.grid(visible=False)
    ax.spines[:].set_visible(False)
    save(fig, "04_correlation")


def experiment_rounds():
    """autoresearch 每一輪的分數。"""
    log = pd.read_csv(RESULTS / "experiment_log.csv")
    fig, ax = new_figure()
    ax.step(log["round"], log["best_so_far"], where="post", color=BLUE, label="目前最好的分數")
    kept = log["decision"] != "捨棄"
    ax.scatter(log["round"][kept], log["auc"][kept], s=70, color=BLUE,
               edgecolor="white", linewidth=1.5, zorder=3, label="保留")
    ax.scatter(log["round"][~kept], log["auc"][~kept], s=60, marker="X", color="#8b9197",
               edgecolor="white", linewidth=1, zorder=3, label="捨棄")
    ax.set(xlabel="第幾輪", ylabel="交叉驗證 AUC", xticks=log["round"], ylim=(0.823, 0.860))
    ax.legend(loc="upper left", ncols=3, fontsize=11, columnspacing=1.2)
    save(fig, "05_experiments")


def two_lines(x, train, valid, xlabel, ylabel, name, ylim, mark=None):
    """畫「訓練」和「驗證」兩條線，三張訓練曲線共用。"""
    fig, ax = new_figure()
    ax.plot(x, train, color=BLUE, label="訓練（學過的題目）")
    ax.plot(x, valid, color=ORANGE, label="驗證（沒看過的題目）")
    for line in (train, valid):  # 只在線的尾端標數字，避免畫面太亂
        ax.text(x.iloc[-1], line.iloc[-1], f" {line.iloc[-1]:.3f}", va="center")
    if mark is not None:
        ax.scatter(x[mark], valid[mark], s=70, color=ORANGE, edgecolor="white",
                   linewidth=1.5, zorder=3)
        ax.annotate(f"最低點：第 {x[mark]} 棵\n誤差 {valid[mark]:.3f}", (x[mark], valid[mark]),
                    xytext=(0, 14), textcoords="offset points", ha="center", va="bottom")
    ax.set(xlabel=xlabel, ylabel=ylabel, ylim=ylim)
    ax.margins(x=0.02)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6, integer=True))
    ax.set_xlim(right=x.iloc[-1] + (x.iloc[-1] - x.iloc[0]) * 0.13)
    ax.legend(loc="upper right" if "誤差" in ylabel else "lower right", fontsize=11)
    save(fig, name)


def training_curves():
    steps = pd.read_csv(RESULTS / "curve_iterations.csv")
    two_lines(steps["step"], steps["train"], steps["valid"],
              "學習步數", "誤差（越低越好）", "06_loss", (0.43, 0.53))
    trees = pd.read_csv(RESULTS / "curve_boosting.csv")
    two_lines(trees["trees"], trees["train"], trees["valid"],
              "樹的數量", "誤差（越低越好）", "07_overfit", (0.2, 0.75),
              mark=trees["valid"].idxmin())
    size = pd.read_csv(RESULTS / "curve_size.csv")
    two_lines(size["size"], size["train"], size["valid"],
              "用多少人來學", "AUC（越高越好）", "08_size", (0.76, 0.90))


def importance_bars():
    data = pd.read_csv(RESULTS / "importance.csv").sort_values("drop")
    data = data[~data["feature"].isin(["Insulin", "SkinThickness"])]  # 這兩欄沒放進模型
    fig, ax = new_figure()
    ax.barh(data["feature"].map(NAMES), data["drop"], color=BLUE, height=0.55)
    for row, value in enumerate(data["drop"]):
        ax.text(value + 0.003, row, f"{value:.3f}", va="center")
    ax.set(xlabel="打亂這一欄後，AUC 掉多少", xlim=(0, 0.23))
    ax.grid(axis="y", visible=False)
    save(fig, "09_importance")


def test_roc(test):
    false_alarm, caught, _ = roc_curve(test["answer"], test["probability"])
    auc = roc_auc_score(test["answer"], test["probability"])
    at = test["probability"] >= THRESHOLD
    point = (at[test["answer"] == 0].mean(), at[test["answer"] == 1].mean())
    fig, ax = new_figure(5.2, 4.9)
    ax.plot([0, 1], [0, 1], color=SOFT, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.text(0.62, 0.55, "亂猜（AUC 0.5）", color=SOFT)
    ax.fill_between(false_alarm, caught, color=BLUE, alpha=0.1, linewidth=0)
    ax.plot(false_alarm, caught, color=BLUE)
    ax.text(0.35, 0.82, f"我們的模型（AUC {auc:.3f}）")
    ax.scatter(*point, s=80, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=3)
    ax.annotate(f"門檻 {THRESHOLD}", point, xytext=(12, -14), textcoords="offset points")
    ax.set(xlabel="健康的人被誤報的比例", ylabel="病人被抓到的比例",
           xlim=(-0.01, 1.01), ylim=(-0.01, 1.03))
    save(fig, "10_roc")


def test_probabilities(test):
    """測試集每個人的預測機率，看錯誤出在哪裡。"""
    bins = np.arange(0, 1.01, 0.1)
    fig, axes = new_figure(5.6, 4.8, nrows=2, sharex=True)
    for ax, answer, color, title in (
        (axes[0], 0, BLUE, "真的沒有糖尿病的 {n} 人：越靠左越好"),
        (axes[1], 1, ORANGE, "真的有糖尿病的 {n} 人：越靠右越好"),
    ):
        values = test.loc[test["answer"] == answer, "probability"]
        ax.hist(values, bins=bins, color=color, rwidth=0.92)
        ax.axvline(THRESHOLD, color=SOFT, linewidth=1.5, linestyle=(0, (6, 4)))
        ax.set_title(title.format(n=len(values)), loc="left", fontsize=12)
        ax.set_ylabel("人數")
        ax.grid(axis="x", visible=False)
    axes[0].text(THRESHOLD + 0.015, axes[0].get_ylim()[1] * 0.85, f"門檻 {THRESHOLD}", color=SOFT)
    axes[1].set(xlabel="模型預測有糖尿病的機率", xticks=np.arange(0, 1.01, 0.2))
    save(fig, "11_probabilities")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    table = pd.read_csv(CLEAN_FILE)
    X_dev = load_split()[0]
    test = pd.read_csv(RESULTS / "test_predictions.csv")
    missing_bars(table)
    imputation_effect(X_dev)
    distributions(table)
    correlation(table)
    experiment_rounds()
    training_curves()
    importance_bars()
    test_roc(test)
    test_probabilities(test)
    print(f"已畫好 {len(list(FIGURES.glob('*.png')))} 張圖，放在 figures/")

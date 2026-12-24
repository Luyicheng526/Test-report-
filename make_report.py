"""
第 7 步：產生報告（make_report.py）
=====================================
【這個檔案在做什麼】
讀取 results/ 裡的數字，填進 report_template.html 的空格，產生 index.html。

【為什麼不直接手寫報告】
手抄數字容易抄錯，而且重新訓練後就對不上。由程式填入，
報告上的每個數字都保證來自實際執行的結果。

【怎麼執行】  python make_report.py
【怎麼看】    用瀏覽器打開 index.html
"""

import json
from pathlib import Path
from string import Template  # 「填空」工具：把 $名稱 換成真正的內容

import pandas as pd

from evaluate import load_split
from make_figures import NAMES
from prepare_data import CLEAN_FILE

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def html_table(headers, rows):
    """把資料變成網頁表格。第一欄是每列的名稱。"""
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join(
        "<tr>" + f'<th scope="row">{row[0]}</th>'
        + "".join(f"<td>{cell}</td>" for cell in row[1:]) + "</tr>"
        for row in rows
    )
    return (f'<div class="scroll"><table><thead><tr>{head}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


def dots(count, kind):
    """畫出 count 個圓點，一點代表一個人。"""
    return f'<i class="{kind}"></i>' * count


def percent(value):
    return f"{value * 100:.0f}%"


def collect():
    """收集報告需要的全部數字，回傳一本「名稱 → 內容」的字典。"""
    table = pd.read_csv(CLEAN_FILE)
    features = table.columns.drop("Outcome")
    sick, healthy = table[table["Outcome"] == 1], table[table["Outcome"] == 0]
    X_dev, _, y_dev, _ = load_split()
    test = json.loads((RESULTS / "test_result.json").read_text())
    leak = json.loads((RESULTS / "leak_demo.json").read_text())
    log = pd.read_csv(RESULTS / "experiment_log.csv")
    trees = pd.read_csv(RESULTS / "curve_boosting.csv")
    steps = pd.read_csv(RESULTS / "curve_iterations.csv")
    size = pd.read_csv(RESULTS / "curve_size.csv")
    cuts = pd.read_csv(RESULTS / "thresholds.csv")
    best = log.loc[log["decision"] != "捨棄"].iloc[-1]
    tn, fp, fn, tp = (int(test[k]) for k in ("tn", "fp", "fn", "tp"))

    return {
        "n": len(table), "n_sick": len(sick), "n_healthy": len(healthy),
        "n_dev": len(X_dev), "dev_sick": int(y_dev.sum()), "n_test": int(test["n"]),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "test_sick": tp + fn, "test_healthy": tn + fp,
        "dots_sick": dots(tp, "hit") + dots(fn, "miss"),
        "dots_healthy": dots(tn, "ok") + dots(fp, "false"),
        "test_auc": f"{test['auc']:.3f}", "low": f"{test['low']:.2f}", "high": f"{test['high']:.2f}",
        "accuracy": percent(test["accuracy"]), "sensitivity": percent(test["sensitivity"]),
        "specificity": percent(test["specificity"]), "ppv": percent(test["ppv"]),
        "always_no": percent((tn + fp) / test["n"]),
        "cv_auc": f"{best['auc']:.3f}", "cv_sd": f"{best['sd']:.3f}",
        "start_auc": f"{log['auc'].iloc[0]:.3f}",
        "median_gain": f"{log['gain'].iloc[1]:.4f}", "combine_gain": f"{log['gain'].iloc[5]:.4f}",
        "honest": f"{leak['honest']:.3f}", "cheated": f"{leak['cheated']:.3f}",
        "best_trees": int(trees.loc[trees["valid"].idxmin(), "trees"]),
        "trees_low": f"{trees['valid'].min():.3f}", "trees_end": f"{trees['valid'].iloc[-1]:.3f}",
        "loss_start": f"{steps['valid'].iloc[0]:.3f}", "loss_end": f"{steps['valid'].iloc[-1]:.3f}",
        "size_small": int(size["size"].iloc[0]), "size_small_auc": f"{size['valid'].iloc[0]:.3f}",
        "size_big": int(size["size"].iloc[-1]), "size_big_auc": f"{size['valid'].iloc[-1]:.3f}",
        "glucose_healthy": f"{healthy['Glucose'].median():.0f}",
        "glucose_sick": f"{sick['Glucose'].median():.0f}",
        "corr_glucose": f"{table.corr().loc['Glucose', 'Outcome']:.2f}",
        "table_stats": html_table(
            ["特徵", "有數值的人數", "平均", "標準差", "最小", "最大", "中位數：無糖尿病", "中位數：有糖尿病"],
            [[NAMES[c], table[c].count(), f"{table[c].mean():.4g}", f"{table[c].std():.3g}",
              f"{table[c].min():g}", f"{table[c].max():g}",
              f"{healthy[c].median():.4g}", f"{sick[c].median():.4g}"] for c in features]),
        "table_rounds": html_table(
            ["輪", "改了什麼", "AUC", "變化", "決定"],
            [[r["round"], r["change"], f"{r['auc']:.4f}",
              "" if r["round"] == 0 else f"{r['gain']:+.4f}",
              f'<b class="keep">{r["decision"]}</b>' if r["decision"] == "保留" else r["decision"]]
             for _, r in log.iterrows()]),
        "table_cuts": html_table(
            ["門檻", "病人被抓到", "健康的人正確放行"],
            [[r["threshold"], percent(r["sensitivity"]), percent(r["specificity"])]
             for _, r in cuts.iterrows()]),
    }


if __name__ == "__main__":
    template = Template((HERE / "report_template.html").read_text(encoding="utf-8"))
    # substitute 遇到沒填到的空格會直接報錯，不會讓有缺漏的報告產生出來
    (HERE / "index.html").write_text(template.substitute(collect()), encoding="utf-8")
    print("報告完成：index.html")

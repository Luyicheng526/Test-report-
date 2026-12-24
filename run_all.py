"""
一次跑完全部步驟（run_all.py）
================================
【怎麼執行】  python run_all.py     大約 1 到 2 分鐘
依序執行每個程式；任何一步出錯就停下來，不會用錯誤的結果繼續往下做。
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

STEPS = [
    ["prepare_data.py"],       # 1. 整理資料
    ["experiments.py"],        # 2. 一輪一輪改良模型
    ["evaluate.py", "--test"], # 3. 用最好的模型做最終測試
    ["training_curves.py"],    # 4. 計算訓練曲線
    ["make_figures.py"],       # 5. 畫圖
    ["make_report.py"],        # 6. 產生報告
]

for step in STEPS:
    print(f"\n===== {' '.join(step)} =====", flush=True)
    # sys.executable 是「現在正在用的 Python」；check=True 代表出錯就停
    subprocess.run([sys.executable, *step], cwd=HERE, check=True)

"""
第 1 步：資料處理（prepare_data.py）
=====================================
【這個檔案在做什麼】
把網路上下載的原始資料，整理成「電腦看得懂、也不會誤會」的乾淨表格。

【為什麼需要這一步】
原始檔有兩個問題：
  1. 沒有欄位名稱，只有一堆數字，看不出哪一欄是血糖、哪一欄是年齡。
  2. 沒量到的數值被填成 0。例如「血壓 = 0」，活著的人不可能血壓是 0，
     這其實代表「沒有量」。如果不處理，模型會以為真的有人血壓是 0，學到錯的規律。

【怎麼執行】  python prepare_data.py
【會產生】    data/pima_clean.csv

小提醒：在 Python 裡，# 後面的文字是「註解」，只給人看，電腦會跳過。
"""

# import 是「把別人寫好的工具箱拿來用」。
from pathlib import Path   # 處理檔案路徑的工具

import pandas as pd        # 處理表格的工具，可以想成 Python 版的 Excel；as pd 是取小名

# __file__ 是「這個程式檔自己的位置」，.parent 是它所在的資料夾。
# 這樣寫，不管你把整個資料夾搬到哪裡，程式都找得到資料。
HERE = Path(__file__).resolve().parent
RAW_FILE = HERE / "data" / "pima_raw.csv"
CLEAN_FILE = HERE / "data" / "pima_clean.csv"

# 原始檔沒有標題列，所以要自己照順序補上 9 個欄位名稱。
COLUMNS = [
    "Pregnancies",               # 懷孕次數
    "Glucose",                   # 血糖（口服葡萄糖耐受試驗 2 小時，mg/dL）
    "BloodPressure",             # 舒張壓（mm Hg）
    "SkinThickness",             # 三頭肌皮膚皺褶厚度（mm）
    "Insulin",                   # 2 小時血清胰島素（µU/mL）
    "BMI",                       # 身體質量指數
    "DiabetesPedigreeFunction",  # 糖尿病家族指數（家族病史越明顯，數字越大）
    "Age",                       # 年齡（歲）
    "Outcome",                   # 答案：1 = 有糖尿病，0 = 沒有
]

# 只有這 5 欄的 0 代表「沒量到」。
# 注意：懷孕次數的 0 是真的 0 次，Outcome 的 0 是「沒有糖尿病」，這兩欄不能動！
ZERO_MEANS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


# def 是「定義一個函式」：把一連串動作包起來取個名字，之後叫名字就能重複使用。
def load_raw():
    """讀取原始檔，並補上欄位名稱。"""
    # header=None 告訴 pandas：「第一列就是資料，不是標題」。
    # 少了這句，第一位受試者會被當成標題而消失。
    return pd.read_csv(RAW_FILE, header=None, names=COLUMNS)


def clean(raw):
    """把代表「沒量到」的 0 改成空白。"""
    table = raw.copy()  # 先複製一份再改，原始資料永遠保持原樣，出錯才能回頭檢查
    # mask(條件)：凡是符合條件的格子，就變成空白（電腦裡叫 NaN）。
    table[ZERO_MEANS_MISSING] = table[ZERO_MEANS_MISSING].mask(
        table[ZERO_MEANS_MISSING] == 0
    )
    return table
    # 重要：這裡「只標記空白，不填數字」。
    # 填數字（補值）放在 model.py，因為要用訓練資料算出的數字來填，
    # 先用全部資料算好再填，等於偷看考卷（專有名詞叫「資料洩漏」）。


# 這一行的意思是：「只有直接執行這個檔案時，才做下面的事」。
# 如果是別的程式來借用上面的函式，就不會執行。
if __name__ == "__main__":
    raw = load_raw()
    table = clean(raw)
    table.to_csv(CLEAN_FILE, index=False)  # index=False：不要多存一欄列號

    # f"..." 可以把變數的值直接放進文字裡，用 { } 包起來。
    print(f"總共 {len(table)} 筆，有糖尿病 {int(table['Outcome'].sum())} 筆")
    print(f"重複的資料列：{int(raw.duplicated().sum())} 筆")
    print("各欄位沒量到的筆數：")
    print(table.isna().sum().to_string())
    print(f"已存到 {CLEAN_FILE.relative_to(HERE)}")

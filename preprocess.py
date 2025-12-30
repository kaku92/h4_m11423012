# -*- coding: utf-8 -*-
"""
資料前處理 (for 關聯規則分析 - Apriori/FP-Growth)
目標資料集: 交易資料集(2).xlsx
"""

import pandas as pd
from typing import List, Tuple

# 定義交易資料的型別：List[List[str]]
TransactionList = List[List[str]]
# 匯入資料集
DEFAULT_FILE_PATH = '交易資料集(2).xlsx' 

def load_and_preprocess_transactions(file_path: str = DEFAULT_FILE_PATH) -> TransactionList:
    """
    對交易資料集進行前處理，以供關聯規則分析 (Apriori/FP-Growth) 使用。
    
    執行步驟:
    1. 載入指定的 XLSX 檔案。
    2. 剔除 QUANTITY <= 0 的紀錄 (退貨/註銷紀錄)。
    3. 將資料轉換為 Apriori/FP-Growth 所需的「交易清單」格式。

    Args:
        file_path (str): 交易資料集 XLSX 檔案的路徑 (預設: 交易資料集(2).xlsx)。

    Returns:
        TransactionList: 經過處理的交易清單 (List of lists)，每個內層清單代表一筆交易中包含的所有品項號碼 (ITEM_NO)。
    """
    print(f"--- 資料前處理開始: 載入 {file_path} ---")
    #--------------------------------------------
    # 1. 載入 XLSX 檔案 
    #--------------------------------------------
    try:
        # 如果您的 Excel 檔案有多個工作表，可能需要指定 sheet_name
        df = pd.read_excel(file_path) 
    except FileNotFoundError:
        print(f"錯誤：找不到檔案 {file_path}。請確認檔案名稱和路徑是否正確。")
        return []
    except Exception as e:
        print(f"讀取檔案時發生錯誤 (可能未安裝 openpyxl?): {e}")
        return []
    
    #--------------------------------------------
    # 2. 資料清理：剔除 QUANTITY <= 0 的交易 (退貨/註銷)
    #--------------------------------------------
    
    df['QUANTITY'] = pd.to_numeric(df['QUANTITY'], errors='coerce')
    df_cleaned = df[df['QUANTITY'] > 0].copy()
    
    print(f"原始紀錄筆數: {len(df)}")
    print(f"剔除退貨/註銷 (QUANTITY <= 0) 後的有效交易紀錄筆數: {len(df_cleaned)}")

    #--------------------------------------------
    # 3. 轉換為交易清單格式
    #--------------------------------------------
    df_cleaned['ITEM_NO'] = df_cleaned['ITEM_NO'].astype(str)
    
    # 將相同 INVOICE_NO (同一筆交易) 的所有 ITEM_NO 收集成一個清單
    transactions = (
        df_cleaned.groupby('INVOICE_NO')['ITEM_NO']
        .apply(list)
        .tolist()
    )
    
    print(f"產生的總交易筆數 (INVOICE_NO 數量): {len(transactions)}")
    print("--------------------前處理完成--------------------")
    
    return transactions

    #--------------------------------------------
    # 4.資料集回傳範例([]表示一筆交易中包含的所有品項號碼 (ITEM_NO))
    #--------------------------------------------
if __name__ == '__main__':
    try:
        transaction_data = load_and_preprocess_transactions()
        if transaction_data:
            print("\n--- 交易資料集範例 (前 3 筆) ---")
            for i, transaction in enumerate(transaction_data[:3]):
                print(f"交易 {i+1}: {transaction}")
        else:
            print("未成功載入資料。")
    except Exception:
        pass
# fp_mine.py
# -*- coding: utf-8 -*-

import time
import pandas as pd
import ast
from dataclasses import dataclass
from typing import List, Optional, Iterable, Tuple
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules

# =========================
# 1. 定義資料結構
# =========================
@dataclass
class FPGrowthResult:
    """ 存放實驗結果與效能數據的封裝類別 """
    min_support: float
    min_confidence: float
    n_transactions: int
    n_items: int
    n_freq_itemsets: int
    n_rules: int
    elapsed_seconds: float
    rules: pd.DataFrame

# =========================
# 2. 格式轉換：One-hot Encoding (效能優化關鍵)
# =========================
def transactions_to_onehot(transactions: List[List[str]]) -> pd.DataFrame:
    """ 將交易紀錄轉換為演算法所需的布林矩陣 """
    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    return pd.DataFrame(te_ary, columns=te.columns_)

# =========================
# 3. 核心探勘邏輯 (核心運算層)
# =========================
def mine_rules_core(df_onehot, n_transactions, s, c, max_len=2, remove_redundant=True):
    """
    用意：這是演算法的最核心部分。
    直接接收已轉換好的 DataFrame，避免在迴圈中重複執行耗時的 One-hot 轉換。
    """
    start_time = time.time()
    
    # 執行探勘
    freq_itemsets = fpgrowth(df_onehot, min_support=s, use_colnames=True, max_len=max_len)
    
    if freq_itemsets.empty:
        rules = pd.DataFrame()
    else:
        rules = association_rules(freq_itemsets, metric="confidence", min_threshold=c)
    
    # 冗餘過濾
    if remove_redundant and not rules.empty:
        rules['antecedents'] = rules['antecedents'].apply(frozenset)
        rules['consequents'] = rules['consequents'].apply(frozenset)
        is_red = pd.Series(False, index=rules.index)
        for i in range(len(rules)):
            r_i = rules.iloc[i]
            for j in range(len(rules)):
                if i == j: continue
                r_j = rules.iloc[j]
                if (r_i['consequents'] == r_j['consequents'] and 
                    r_j['antecedents'].issubset(r_i['antecedents']) and 
                    r_j['antecedents'] != r_i['antecedents']):
                    if r_j['confidence'] > r_i['confidence']:
                        is_red.iloc[i] = True
                        break
        rules = rules[~is_red].reset_index(drop=True)

    return FPGrowthResult(
        min_support=s, min_confidence=c,
        n_transactions=n_transactions, n_items=len(df_onehot.columns),
        n_freq_itemsets=len(freq_itemsets), n_rules=len(rules),
        elapsed_seconds=time.time() - start_time, rules=rules
    )

# =========================
# 4. 規則存取與統計功能
# =========================
def save_rules_csv(rules_df, filename):
    """ 以元組格式 ('item',) 儲存規則至 CSV """
    if rules_df is not None and not rules_df.empty:
        df_save = rules_df.copy()
        df_save['antecedents'] = df_save['antecedents'].apply(lambda x: str(tuple(x)))
        df_save['consequents'] = df_save['consequents'].apply(lambda x: str(tuple(x)))
        df_save.to_csv(filename, index=False, encoding="utf-8-sig")

def load_rules_csv(filename):
    """ 從 CSV 讀取規則並還原格式 """
    df = pd.read_csv(filename)
    df['antecedents'] = df['antecedents'].apply(lambda x: frozenset(ast.literal_eval(x)))
    df['consequents'] = df['consequents'].apply(lambda x: frozenset(ast.literal_eval(x)))
    return df

def recommend_from_rules(input_items: Iterable, rules_df: pd.DataFrame, top_k: int = 5) -> List:
    """ 基於規則庫進行不重複的商品推薦 """
    if rules_df is None or rules_df.empty: return []
    basket = set(input_items)
    matched = rules_df[rules_df["antecedents"].apply(lambda a: a.issubset(basket))].copy()
    if matched.empty: return []
    
    recos = []
    for rhs in matched.sort_values("lift", ascending=False)["consequents"]:
        for item in rhs:
            if item not in basket and item not in recos:
                recos.append(item)
    return recos[:top_k]

def count_unique_rhs_items(rules_df: pd.DataFrame) -> int:
    """ 統計規則結果端涵蓋的不重複商品數 """
    if rules_df is None or rules_df.empty: return 0
    rhs = set()
    for cons in rules_df["consequents"]:
        rhs |= set(cons)
    return len(rhs)
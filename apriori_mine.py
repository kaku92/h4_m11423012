# apriori_mine.py
# -*- coding: utf-8 -*-

import time
import json
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Iterable

import pandas as pd

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules


@dataclass
class AprioriResult:
    min_support: float
    min_confidence: float
    n_transactions: int #總交易筆數
    n_items: int #不同商品的種類數
    n_freq_itemsets: int #找出的頻繁商品組合
    n_rules: int #關聯規則
    elapsed_seconds: float 
    rules: pd.DataFrame


def transactions_to_onehot(transactions: List[List[str]]) -> pd.DataFrame:
    """
    將交易清單轉成 one-hot DataFrame（mlxtend apriori 的標準輸入格式）
    """
    te = TransactionEncoder()
    te_array = te.fit(transactions).transform(transactions)
    onehot_df = pd.DataFrame(te_array, columns=te.columns_)
    return onehot_df


def mine_rules_apriori(
    transactions: List[List[str]],
    min_support: float,
    min_confidence: float,
    min_lift: Optional[float] = None,
    max_len: Optional[int] = None,
    remove_redundant: bool = True,
) -> AprioriResult:
    """
    用 Apriori 探勘 frequent itemsets + association rules，並量測執行時間。
    - transactions: List[List[item]]
    - min_support, min_confidence: 作業要求的參數
    - min_lift: (可選) 額外用 lift 篩規則
    - max_len: (可選) 限制 frequent itemset 最大長度
    - remove_redundant: 是否剔除冗餘規則（先做保守版：相同 antecedent+consequent 去重）
    """
    if not transactions:
        raise ValueError("transactions 為空，請確認前處理輸出是否正常。")

    t0 = time.perf_counter()

    onehot_df = transactions_to_onehot(transactions)

    # 1) frequent itemsets
    freq_itemsets = apriori(
        onehot_df,
        min_support=min_support,
        use_colnames=True,
        max_len=max_len
    )

    # 2) association rules（以 confidence 產生/篩選）
    if freq_itemsets.empty:
        rules = pd.DataFrame(columns=[
            "antecedents", "consequents", "support", "confidence", "lift"
        ])
    else:
        rules = association_rules(
            freq_itemsets,
            metric="confidence",
            min_threshold=min_confidence
        )

        # (可選) 以 lift 再篩一次
        if min_lift is not None and not rules.empty:
            rules = rules[rules["lift"] >= min_lift].copy()

    # 3) 轉成可存檔/可去重/可排序的格式
    if not rules.empty:
        rules = rules.copy()
        rules["antecedents"] = rules["antecedents"].apply(lambda s: tuple(sorted(list(s))))
        rules["consequents"] = rules["consequents"].apply(lambda s: tuple(sorted(list(s))))

        # 4) 冗餘規則剔除（保守版：完全相同 LHS/RHS 去重）
        if remove_redundant:
            rules = rules.drop_duplicates(subset=["antecedents", "consequents"]).copy()

        # 5) 排序（報告好挑規則）
        rules = rules.sort_values(
            by=["confidence", "lift", "support"],
            ascending=[False, False, False]
        ).reset_index(drop=True)

    t1 = time.perf_counter()

    return AprioriResult(
        min_support=min_support,
        min_confidence=min_confidence,
        n_transactions=len(transactions),
        n_items=onehot_df.shape[1],
        n_freq_itemsets=len(freq_itemsets),
        n_rules=len(rules),
        elapsed_seconds=(t1 - t0),
        rules=rules
    )


def save_rules_csv(rules: pd.DataFrame, path: str) -> None:
    """
    存成 CSV（Excel呈現）
    """
    if rules is None or rules.empty:
        pd.DataFrame().to_csv(path, index=False, encoding="utf-8-sig")
        return
    rules.to_csv(path, index=False, encoding="utf-8-sig")


def save_rules_json(rules: pd.DataFrame, path: str) -> None:
    """
    存成 JSON（回讀做推薦）
    """
    records: List[Dict[str, Any]] = []
    if rules is not None and not rules.empty:
        for _, r in rules.iterrows():
            records.append({
                "antecedents": list(r["antecedents"]),
                "consequents": list(r["consequents"]),
                "support": float(r["support"]),
                "confidence": float(r["confidence"]),
                "lift": float(r["lift"]),
            })
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def load_rules_json(path: str) -> pd.DataFrame:
    """
    讀回 JSON 規則檔
    """
    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)

    if not records:
        return pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])

    df = pd.DataFrame(records)
    # 統一成 tuple，方便 set/比較/去重
    df["antecedents"] = df["antecedents"].apply(lambda x: tuple(sorted(x)))
    df["consequents"] = df["consequents"].apply(lambda x: tuple(sorted(x)))
    return df


# =========================
# NEW: 推薦功能 + 推薦數量指標
# =========================

def count_unique_rhs_items(rules_df: pd.DataFrame) -> int:
    """
    統計所有規則 RHS（consequents）出現過的「不重複商品數」
    用來做「參數(s/c) vs 推薦產品數量多寡」分析。
    """
    if rules_df is None or rules_df.empty:
        return 0
    rhs = set()
    for cons in rules_df["consequents"]:
        rhs |= set(cons)
    return len(rhs)


def recommend_from_rules(
    input_items: Iterable,
    rules_df: pd.DataFrame,
    top_k: Optional[int] = None,
    sort_by: str = "lift",   # "lift" / "confidence" / "support"
) -> List:
    """
    輸入多個商品（input_items），用關聯規則推薦 RHS 商品。
    規則匹配方式：antecedents ⊆ input_items
    同一次推薦：相同商品只能出現一次，且不推薦 input_items 已有的商品。
    """
    if rules_df is None or rules_df.empty:
        return []

    basket = set(input_items)

    # 選出 LHS ⊆ basket 的規則
    matched = rules_df[rules_df["antecedents"].apply(lambda a: set(a).issubset(basket))].copy()
    if matched.empty:
        return []

    # 依 sort_by 由大到小排序（越前面的規則越優先提供推薦）
    if sort_by in matched.columns:
        matched = matched.sort_values(sort_by, ascending=False)

    recos: List[Any] = []
    seen = set()

    for cons in matched["consequents"]:
        for item in cons:
            if item in basket:
                continue
            if item in seen:
                continue
            seen.add(item)
            recos.append(item)
            if top_k is not None and len(recos) >= top_k:
                return recos

    return recos

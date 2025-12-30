# run_apriori_experiments.py
# -*- coding: utf-8 -*-

import pandas as pd
import ast

from preprocess import load_and_preprocess_transactions
from apriori_mine import (
    mine_rules_apriori,
    save_rules_csv,
    save_rules_json,
    count_unique_rhs_items,
    recommend_from_rules
)

# ============================================================
# 工具：讀取 rules csv，並把 antecedents / consequents 解析成 list
# ============================================================
def _parse_itemset_cell(x):
    """
    支援常見存法：
    - "['A', 'B']" / "('A','B')" / "{'A','B'}"
    - "frozenset({'A','B'})"
    - 單一字串 "A"
    """
    if pd.isna(x):
        return []
    if isinstance(x, (list, tuple, set, frozenset)):
        return list(x)

    s = str(x).strip()
    if s == "":
        return []

    # frozenset({...}) -> {...}
    if s.startswith("frozenset(") and s.endswith(")"):
        s = s[len("frozenset("):-1].strip()

    try:
        v = ast.literal_eval(s)
        if isinstance(v, (list, tuple, set, frozenset)):
            return list(v)
        else:
            return [str(v)]
    except Exception:
        # 解析失敗就當作單一商品名稱
        return [s]


def load_rules_csv(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    # 確保欄位存在
    for col in ["antecedents", "consequents"]:
        if col in df.columns:
            df[col] = df[col].apply(_parse_itemset_cell)
        else:
            raise ValueError(f"rules csv 缺少必要欄位: {col}")

    return df


def run_grid(transactions, supports, confidences, max_len=None, min_lift=None, remove_redundant=True):
    rows = []
    for s in supports:
        for c in confidences:
            res = mine_rules_apriori(
                transactions=transactions,
                min_support=s,
                min_confidence=c,
                max_len=max_len,
                min_lift=min_lift,
                remove_redundant=remove_redundant
            )

            # NEW: 參數 vs 推薦數量（以 RHS unique 商品數當作推薦範圍大小）
            n_unique_rhs_items = count_unique_rhs_items(res.rules)

            rows.append({
                "min_support": s,
                "min_confidence": c,
                "n_transactions": res.n_transactions,        # 總交易筆數
                "n_items": res.n_items,                      # 不同商品的種類數
                "n_freq_itemsets": res.n_freq_itemsets,      # 頻繁商品組合
                "n_rules": res.n_rules,                      # 關聯規則
                "n_unique_rhs_items": n_unique_rhs_items,    # 不同 RHS 商品
                "elapsed_seconds": res.elapsed_seconds       # 花費秒數
            })

            print(
                f"[Apriori] s={s:.5f}, c={c:.2f} -> "
                f"itemsets={res.n_freq_itemsets}, rules={res.n_rules}, "
                f"rhs_unique={n_unique_rhs_items}, time={res.elapsed_seconds:.3f}s"
            )

    return pd.DataFrame(rows)


if __name__ == "__main__":
    # 取得交易（不修改前處理）
    transactions = load_and_preprocess_transactions()

    single_support = 0.001  # 確認資料結果合理
    single_conf = 0.3
    res = mine_rules_apriori(
        transactions=transactions,
        min_support=single_support,
        min_confidence=single_conf,
        max_len=3,
        min_lift=None,
        remove_redundant=True
    )

    print("\n=== Single Run Summary ===")
    print({
        "n_transactions(總交易筆數)": res.n_transactions,
        "n_items(不同商品的種類數)": res.n_items,
        "n_freq_itemsets(頻繁商品組合)": res.n_freq_itemsets,
        "n_rules(關聯規則)": res.n_rules,
        "n_unique_rhs_items(不同商品)": count_unique_rhs_items(res.rules),  # NEW
        "elapsed_seconds(花費秒數)": res.elapsed_seconds
    })

    save_rules_csv(res.rules, "apriori_rules.csv")
    # save_rules_json(res.rules, "apriori_rules.json")  # 產出推薦檔案程式用

    if transactions:
        example_input = transactions[0]
        recos = recommend_from_rules(
            input_items=example_input,
            rules_df=res.rules,
            top_k=10,
            sort_by="lift"
        )
        print("\n=== Recommendation Demo (from first transaction) ===")
        print("input_items:", example_input)
        print("recommended_items:", recos)

    # 3) 參數掃描：（不同 s/c 記錄規則數、時間、以及推薦範圍大小）
    supports = [0.0005, 0.001, 0.002]  # 資料很稀疏
    confidences = [0.2, 0.3, 0.5]

    summary_df = run_grid(
        transactions,
        supports=supports,
        confidences=confidences,
        max_len=2,        # 限制 2 確認兩兩共現
        min_lift=None,
        remove_redundant=True
    )
    summary_df.to_csv("apriori_summary.csv", index=False, encoding="utf-8-sig")
    print("\nSaved: apriori_summary.csv / apriori_rules.csv ")

# ============================================================
# 丙、輸入商品並推薦（Apriori，輸入 0 結束；逐一推薦＋合併推薦；輸出同 FP-Growth）
# ============================================================
print("\n=== 輸入商品名稱進行推薦（輸入 0 結束） ===")

demo_rules = load_rules_csv("apriori_rules.csv")

if demo_rules is None or demo_rules.empty:
    print("規則庫為空，無法推薦。")
else:
    # ✅ 建議：把 antecedents + consequents 全部納入選單，才不會有商品選不到
    available_items = sorted(
        set(pd.Series(demo_rules["antecedents"].explode()).dropna().tolist())
        | set(pd.Series(demo_rules["consequents"].explode()).dropna().tolist())
    )

    print(f"可供選取的商品範例 (前 15 個):")
    for i, item in enumerate(available_items[:15], start=1):
        print(f"[{i:2d}] {item}")

    print(
        "\n提示：\n"
        "  - 輸入【編號】用逗號 , 分隔（例如：1,10）→ 會對每個編號分別推薦，並額外做一次合併購物籃推薦\n"
        "  - 直接輸入【商品名稱】用分號 ; 分隔（例如：BAT54A,215; PMBS3906,215）→ 視為一個購物籃一起推薦\n"
        "  - 輸入 0 結束程式\n"
    )

    TOP_K_RECO = 5
    RULES_PER_RECO = 2  # 每個推薦商品最多列幾條依據規則（避免爆量）

    def dedup_keep_order(seq):
        seen = set()
        out = []
        for x in seq:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    def format_set(items):
        return "{" + ", ".join(items) + "}"

    def explain_rules_for_recos(basket_items, recos, rules_df):
        """只列出『能導出推薦商品』的規則（依 lift 高到低），每個推薦商品最多 RULES_PER_RECO 條"""
        if not recos:
            return []

        basket_set = set(basket_items)
        matched = rules_df[
            rules_df["antecedents"].apply(lambda a: set(a).issubset(basket_set))
        ].copy()

        rule_strs = []
        for reco in recos:
            df_r = matched[matched["consequents"].apply(lambda c: reco in set(c))] \
                        .sort_values("lift", ascending=False) \
                        .head(RULES_PER_RECO)

            for _, r in df_r.iterrows():
                lhs = ", ".join(r["antecedents"])
                rhs = ", ".join(r["consequents"])
                rule_strs.append(f"{{{lhs}}}→{{{rhs}}}（lift={r['lift']:.2f}）")
        return rule_strs

    def joint_rules_reco(basket_items, rules_df):
        """聯合規則推薦：只用 antecedents == basket 的規則"""
        basket_set = set(basket_items)
        joint = rules_df[
            rules_df["antecedents"].apply(lambda a: set(a) == basket_set)
        ].copy()
        if joint.empty:
            return [], []

        joint = joint.sort_values("lift", ascending=False)

        joint_recos = []
        for _, r in joint.iterrows():
            for item in r["consequents"]:
                if item not in basket_set and item not in joint_recos:
                    joint_recos.append(item)
            if len(joint_recos) >= TOP_K_RECO:
                break
        joint_recos = joint_recos[:TOP_K_RECO]

        # 規則字串（只列出能導出 joint_recos 的）
        joint_rule_strs = []
        for reco in joint_recos:
            df_r = joint[joint["consequents"].apply(lambda c: reco in set(c))].head(RULES_PER_RECO)
            for _, rr in df_r.iterrows():
                lhs = ", ".join(rr["antecedents"])
                rhs = ", ".join(rr["consequents"])
                joint_rule_strs.append(f"{{{lhs}}}→{{{rhs}}}（lift={rr['lift']:.2f}）")

        return joint_recos, joint_rule_strs

    def run_one_recommendation(basket_items, title=None, show_joint=False):
        basket_items = dedup_keep_order(basket_items)

        recos = recommend_from_rules(
            input_items=basket_items,
            rules_df=demo_rules,
            top_k=TOP_K_RECO,
            sort_by="lift"
        )

        rule_strs = explain_rules_for_recos(basket_items, recos, demo_rules)

        print("\n--- 推薦系統執行結果 ---")
        if title:
            print(f"[{title}]")
        print(f"輸入：{format_set(basket_items)}")
        print(f"\n推薦：{format_set(recos) if recos else '{}'}")
        print("\n依據規則：" + ("，".join(rule_strs) if rule_strs else "無匹配規則"))

        # 聯合規則（只有合併購物籃才顯示）
        if show_joint and len(basket_items) >= 2:
            j_recos, j_rules = joint_rules_reco(basket_items, demo_rules)
            print("\n[聯合規則推薦]")
            print(f"推薦：{format_set(j_recos) if j_recos else '{}'}")
            print("依據規則：" + ("，".join(j_rules) if j_rules else "無（資料中沒有 antecedents 恰為該購物籃的規則）"))

    # ============================
    # 互動式查詢迴圈（輸入 0 才結束）
    # ============================
    while True:
        user_input = input("您的選取: ").strip()

        if user_input == "0":
            print("已結束推薦系統 👋")
            break
        if not user_input:
            continue

        # Case A：商品名稱模式（; 分隔）→ 當成同一購物籃
        if ";" in user_input:
            my_cart = [x.strip() for x in user_input.split(";") if x.strip()]
            run_one_recommendation(my_cart)
            continue

        # Case B：編號模式（, 分隔）→ 每個編號各自推薦 + 合併購物籃
        parts = [x.strip() for x in user_input.split(",") if x.strip()]

        selected_items = []
        for part in parts:
            if part.isdigit():
                idx = int(part) - 1
                if 0 <= idx < len(available_items):
                    selected_items.append(available_items[idx])
                else:
                    print(f"⚠️ 編號 {part} 超出範圍，已略過。")
            else:
                print(f"⚠️ 無法辨識的輸入：{part}（編號模式只接受數字；若要輸入商品名稱請用 ; 分隔）")

        selected_items = dedup_keep_order(selected_items)

        if not selected_items:
            print("⚠️ 未選到有效商品，請重新輸入。")
            continue

        # (1) 單品推薦（逐一）
        for item in selected_items:
            run_one_recommendation([item], title=f"單品推薦：{item}")

        # (2) 合併購物籃推薦（含聯合規則）
        if len(selected_items) >= 2:
            run_one_recommendation(selected_items, title="合併購物籃推薦（子集合規則）", show_joint=True)

# run_fp_experiments.py
# -*- coding: utf-8 -*-

import pandas as pd
from preprocess import load_and_preprocess_transactions
from fp_mine import (
    transactions_to_onehot, mine_rules_core, 
    save_rules_csv, load_rules_csv,
    recommend_from_rules, count_unique_rhs_items
)

if __name__ == "__main__":
    transactions = load_and_preprocess_transactions()
    n_trans = len(transactions)
    # 執行 One-hot，後續所有實驗直接共用此矩陣
    df_onehot = transactions_to_onehot(transactions)

# ============================================================
# 甲、執行單次探勘確認基準效能
# ============================================================
    #實驗門檻設定
    single_support = 0.001
    single_conf = 0.3
    
    # 執行探勘
    res = mine_rules_core(df_onehot, n_trans, single_support, single_conf, max_len=3)

    # 完全符合您要求的字典輸出格式
    print("\n=== 單次執行實驗 ===")
    single_run_result = {
        'n_transactions(總交易筆數)': res.n_transactions,
        'n_items(不同商品的種類數)': res.n_items,
        'n_freq_itemsets(頻繁商品組合)': res.n_freq_itemsets,
        'n_rules(關聯規則)': res.n_rules,
        'n_unique_rhs_items(不同商品)': count_unique_rhs_items(res.rules),
        'elapsed_seconds(花費秒數)': res.elapsed_seconds
    }
    print(single_run_result)

    # 儲存基準規則供後續應用示範使用
    save_rules_csv(res.rules, "fp_rules.csv")
    
# ============================================================
# 乙、多組參數組合掃描
# ============================================================
    print("\n=== 執行多組參數系統性掃描 ===")
    s_list = [0.0005, 0.001, 0.002]
    c_list = [0.2, 0.3, 0.5]
    
    summary_rows = []
    for s in s_list:
        for c in c_list:
            # 直接使用已轉換好的矩陣進行運算
            res = mine_rules_core(df_onehot, n_trans, s, c)
            summary_rows.append({
                "min_support": s,
                "min_confidence": c,
                "n_transactions": res.n_transactions,
                "n_items": res.n_items,
                "n_freq_itemsets": res.n_freq_itemsets,
                "n_rules": res.n_rules,
                "n_unique_rhs_items": count_unique_rhs_items(res.rules),
                "elapsed_seconds": res.elapsed_seconds
            })
    
    summary_df = pd.DataFrame(summary_rows)
    print("\n--- 多參數實驗結果彙整 ---")
    print(summary_df.to_string(index=False))
    summary_df.to_csv("fp_summary.csv", index=False, encoding="utf-8")
    print("\n數據報告已存檔：fp_summary.csv")

# ============================================================
# 丙、輸入商品並推薦（輸入 0 結束；多編號逐一推薦＋合併推薦；只列出「推薦商品的依據規則」）
# ============================================================
print("\n=== 輸入商品名稱進行推薦（輸入 0 結束） ===")

demo_rules = load_rules_csv("fp_rules.csv")

if demo_rules is None or demo_rules.empty:
    print("規則庫為空，無法推薦。")
else:
    available_items = sorted(list(demo_rules["antecedents"].explode().unique()))
    print(f"可供選取的商品範例 (前 15 個):")
    for i, item in enumerate(available_items[:15], start=1):
        print(f"[{i:2d}] {item}")

    print(
        "\n提示：\n"
        "  - 輸入【編號】用逗號 , 分隔（例如：1,10）→ 會對每個編號分別推薦，並額外做一次合併購物籃推薦\n"
        "  - 直接輸入【商品名稱】用分號 ; 分隔（例如：BAT54A,215; PMBS3906,215）→ 視為一個購物籃一起推薦\n"
        "  - 輸入 0 結束程式\n"
    )

    TOP_K_RECO = 5          # 推薦商品數量
    RULES_PER_RECO = 2      # 每個被推薦商品最多列幾條依據規則（避免輸出爆量）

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

    def explain_rules_for_recos(basket_items, recos):
        """只列出『能導出推薦商品』的規則（依 lift 高到低），每個推薦商品最多 RULES_PER_RECO 條"""
        if not recos:
            return []

        basket_set = set(basket_items)
        matched = demo_rules[
            demo_rules["antecedents"].apply(lambda a: a.issubset(basket_set))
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

    def run_one_recommendation(basket_items, title=None, show_joint=False):
        """
        跑一次推薦＋依據規則輸出（符合你指定格式）
        show_joint=True 時，額外顯示「聯合規則」(antecedents == basket) 的推薦結果
        """
        basket_items = dedup_keep_order(basket_items)
        basket_set = set(basket_items)

    # --------------------------
    # (A) 子集合規則推薦（標準推薦）
    # antecedents ⊆ basket
    # --------------------------
        recos = recommend_from_rules(basket_items, demo_rules, top_k=TOP_K_RECO)
        rule_strs = explain_rules_for_recos(basket_items, recos)

        print("\n--- 推薦系統執行結果 ---")
        if title:
            print(f"[{title}]")
        print(f"輸入：{format_set(basket_items)}")
        print(f"\n推薦：{format_set(recos) if recos else '{}'}")
        print("\n依據規則：" + ("，".join(rule_strs) if rule_strs else "無匹配規則"))

    # --------------------------
    # (B) 聯合規則推薦（你期待的）
    # antecedents == basket
    # 只有在 show_joint=True 且購物籃>=2 才執行
    # --------------------------
        if show_joint and len(basket_items) >= 2:
            joint_rules = demo_rules[
                demo_rules["antecedents"].apply(lambda a: set(a) == basket_set)
            ].copy()

            print("\n[聯合規則推薦]")

            if joint_rules.empty:
                print("推薦：{}")
                print("依據規則：無（資料中沒有 antecedents 恰為該購物籃的規則）")
                return

            joint_rules = joint_rules.sort_values("lift", ascending=False)

        # 收集推薦商品（依照 lift 高的規則先）
            joint_recos = []
            for _, r in joint_rules.iterrows():
                for item in r["consequents"]:
                    if item not in basket_set and item not in joint_recos:
                        joint_recos.append(item)
                if len(joint_recos) >= TOP_K_RECO:
                    break
            joint_recos = joint_recos[:TOP_K_RECO]

        # 只列出「真的導出推薦商品」的聯合規則（最多每商品 RULES_PER_RECO 條）
            joint_rule_strs = []
            for reco in joint_recos:
                df_r = joint_rules[
                    joint_rules["consequents"].apply(lambda c: reco in set(c))
                ].head(RULES_PER_RECO)

                for _, rr in df_r.iterrows():
                    lhs = ", ".join(rr["antecedents"])
                    rhs = ", ".join(rr["consequents"])
                    joint_rule_strs.append(f"{{{lhs}}}→{{{rhs}}}（lift={rr['lift']:.2f}）")

            print(f"推薦：{format_set(joint_recos) if joint_recos else '{}'}")
            print("依據規則：" + ("，".join(joint_rule_strs) if joint_rule_strs else "無（聯合規則存在但無法導出新商品）"))



    while True:
        user_input = input("您的選取: ").strip()

        if user_input == "0":
            print("已結束推薦系統。")
            break
        if not user_input:
            continue

        # =====================================================
        # Case A：商品名稱模式（用 ; 分隔）→ 當成同一個購物籃一起推薦
        # =====================================================
        if ";" in user_input:
            my_cart = [x.strip() for x in user_input.split(";") if x.strip()]
            run_one_recommendation(my_cart)
            continue

        # =====================================================
        # Case B：編號模式（用 , 分隔）
        # 1) 每個編號各自推薦
        # 2) 再做一次合併購物籃推薦
        # =====================================================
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
            print("未選到有效商品。")
            continue

        # (1) 每個編號各自推薦
        for item in selected_items:
            run_one_recommendation([item], title=f"單品推薦：{item}")

        # (2) 合併購物籃推薦
        if len(selected_items) >= 2:
            run_one_recommendation(selected_items, title="合併購物籃推薦（子集合規則）", show_joint=True)

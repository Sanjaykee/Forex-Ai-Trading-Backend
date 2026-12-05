import glob
import pandas as pd

ex = pd.read_parquet("scratch/u1_more_lab_2r/base_CHFJPY_EURAUD_EURCAD.parquet")
print("=== 1. CHFJPY / EURAUD / EURCAD BY TIER & HOURS (ALL @ 1:2.0 RR) ===")
for sym in ["CHFJPY", "EURAUD", "EURCAD"]:
    for tier in ["U1_STANDARD", "U6_SNIPER"]:
        s = ex[(ex["sym"] == sym) & (ex["tier"] == tier)]
        if len(s) == 0:
            continue
        w = int(s["win_20"].sum())
        p = s[s["hour"].isin([0, 1, 2, 3, 7, 8, 9, 10])] if tier == "U1_STANDARD" else s[s["hour"].isin([0, 1, 2, 3, 7, 8, 9, 10, 12, 13, 14, 15, 16])]
        wp = int(p["win_20"].sum()) if len(p) else 0
        e = s[s["hour"].isin([0, 1, 2, 3, 4, 7, 8, 9, 10, 12])] if tier == "U1_STANDARD" else s
        we = int(e["win_20"].sum()) if len(e) else 0
        print(f"  {sym} {tier:11s}: All={len(s):2d}T({w/len(s)*100:5.1f}%, {s['adj_20'].sum():+6.2f}R) | ProdHrs={len(p):2d}T({wp/len(p)*100 if len(p) else 0:5.1f}%, {p['adj_20'].sum() if len(p) else 0:+6.2f}R) | ExpHrs={len(e):2d}T({we/len(e)*100 if len(e) else 0:5.1f}%, {e['adj_20'].sum() if len(e) else 0:+6.2f}R)")

    u1s = ex[(ex["sym"] == sym) & (ex["tier"] == "U1_STANDARD")]
    if len(u1s):
        print(f"    {sym} U1 by session:", {k: (len(g), int(g["win_20"].sum()), round(g["win_20"].mean()*100, 1), round(g["adj_20"].sum(), 2)) for k, g in u1s.groupby("session")})

print("\n=== 2. ALL CANDIDATE PAIRS SUMMARY FOR U1 (ProdHrs vs ExpHrs) ===")
for sym in ["EURUSD", "GBPUSD", "USDCHF", "EURJPY", "USDCAD", "EURCHF", "EURGBP", "AUDCAD", "AUDCHF"]:
    df = pd.read_parquet(f"scratch/u1_more_lab/{sym}.parquet")
    u1 = df[(df["tier"] == "U1_STANDARD") & (df["d1_adx"] >= 18)]
    p = u1[u1["hour"].isin([0, 1, 2, 3, 7, 8, 9, 10])]
    e = u1[u1["hour"].isin([0, 1, 2, 3, 4, 7, 8, 9, 10, 12])]
    print(f"  {sym}: Prod={len(p):2d}T({p['win_20'].mean()*100 if len(p) else 0:5.1f}%, {p['adj_20'].sum() if len(p) else 0:+6.2f}R) | Exp(0-4,7-10,12)={len(e):2d}T({e['win_20'].mean()*100 if len(e) else 0:5.1f}%, {e['adj_20'].sum() if len(e) else 0:+6.2f}R)")

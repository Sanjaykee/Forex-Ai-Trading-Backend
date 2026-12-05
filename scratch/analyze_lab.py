import glob
import pandas as pd

files = sorted([f for f in glob.glob("scratch/u1_more_lab/*.parquet") if "AUD" not in f and "no200" not in f])
df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def stats(sub, label):
    t = len(sub)
    if t == 0:
        print(f"{label:46s}: 0T")
        return
    w = int(sub["win_20"].sum())
    l = t - w
    wr = w / t * 100
    gross = sub["r_20"].sum()
    adj = sub["adj_20"].sum()
    print(f"{label:46s}: {t:3d}T ({w:3d}W/{l:3d}L, {wr:5.1f}%) Gross={gross:+7.2f}R Adj={adj:+7.2f}R")


u1 = df[df["tier"] == "U1_STANDARD"]
u6 = df[df["tier"] == "U6_SNIPER"]

print("=== U1 SCENARIOS (7 pairs, May-Nov 2026, >= 1:2.0 RR ONLY) ===")
stats(u1[(u1["d1_adx"] >= 18) & (u1["hour"].isin([0, 1, 2, 3, 7, 8, 9, 10]))], "1. Current Prod U1 (0-3, 7-10, ADX>=18)")
stats(u1[(u1["d1_adx"] >= 18) & (u1["hour"].isin([0, 1, 2, 3, 4, 7, 8, 9, 10]))], "2. U1 + Asian4 (0-4, 7-10, ADX>=18)")
stats(u1[(u1["d1_adx"] >= 18) & (u1["hour"].isin([0, 1, 2, 3, 4, 6, 7, 8, 9, 10]))], "3. U1 + Asian4 + Frank6 (0-4,6-10,ADX>=18)")
stats(u1[(u1["d1_adx"] >= 18) & (u1["hour"].isin([0, 1, 2, 3, 4, 7, 8, 9, 10, 12]))], "4. U1 + Asian4 + NY12 (0-4,7-10,12,ADX>=18)")
stats(u1[(u1["d1_adx"] >= 18) & (u1["hour"].isin([0, 1, 2, 3, 4, 8, 9, 10, 12]))], "5. U1 0-4,8-10,12 (drop H7, ADX>=18)")
stats(u1[(u1["d1_adx"] >= 14) & (u1["hour"].isin([0, 1, 2, 3, 7, 8, 9, 10]))], "6. U1 (0-3,7-10, ADX>=14)")
stats(u1[(u1["d1_adx"] >= 14) & (u1["hour"].isin([0, 1, 2, 3, 4, 7, 8, 9, 10, 12]))], "7. U1 (0-4,7-10,12, ADX>=14)")
stats(u1[(u1["hour"].isin([0, 1, 2, 3, 4, 7, 8, 9, 10, 12]))], "8. U1 (0-4,7-10,12, NO ADX filter)")
stats(u1[(u1["d1_adx"] >= 18)], "9. U1 All 0-16 UTC (incl NY, ADX>=18)")

print("\n=== U1 BY PAIR (ADX>=18, 0-3,7-10 vs 0-4,7-10,12) ===")
for sym in sorted(u1["sym"].unique()):
    c = u1[(u1["sym"] == sym) & (u1["d1_adx"] >= 18) & (u1["hour"].isin([0, 1, 2, 3, 7, 8, 9, 10]))]
    e = u1[(u1["sym"] == sym) & (u1["d1_adx"] >= 18) & (u1["hour"].isin([0, 1, 2, 3, 4, 7, 8, 9, 10, 12]))]
    c_wr = c["win_20"].mean() * 100 if len(c) else 0
    e_wr = e["win_20"].mean() * 100 if len(e) else 0
    c_adj = c["adj_20"].sum() if len(c) else 0
    e_adj = e["adj_20"].sum() if len(e) else 0
    print(f"  {sym}: Cur={len(c):2d}T({c_wr:5.1f}%, {c_adj:+6.1f}R) -> Exp={len(e):2d}T({e_wr:5.1f}%, {e_adj:+6.1f}R)")

print("\n=== U1 BY MONTH (Cur vs +H4 vs +H4+H12 @ ADX>=18) ===")
for m in sorted(u1["month"].unique()):
    c = u1[(u1["month"] == m) & (u1["d1_adx"] >= 18) & (u1["hour"].isin([0, 1, 2, 3, 7, 8, 9, 10]))]
    e4 = u1[(u1["month"] == m) & (u1["d1_adx"] >= 18) & (u1["hour"].isin([0, 1, 2, 3, 4, 7, 8, 9, 10]))]
    e12 = u1[(u1["month"] == m) & (u1["d1_adx"] >= 18) & (u1["hour"].isin([0, 1, 2, 3, 4, 7, 8, 9, 10, 12]))]
    c_wr = c["win_20"].mean() * 100 if len(c) else 0
    e4_wr = e4["win_20"].mean() * 100 if len(e4) else 0
    e12_wr = e12["win_20"].mean() * 100 if len(e12) else 0
    print(f"  {m}: Cur={len(c):2d}T({c_wr:5.1f}%, {c['adj_20'].sum():+6.2f}R) | +H4={len(e4):2d}T({e4_wr:5.1f}%, {e4['adj_20'].sum():+6.2f}R) | +H4+H12={len(e12):2d}T({e12_wr:5.1f}%, {e12['adj_20'].sum():+6.2f}R)")

print("\n=== U6 SCENARIOS (Note: u1_more_lab has min_rr=2.0 in r_20, prod U6 uses 2.5R) ===")
stats(u6[u6["hour"].isin([0, 1, 2, 3, 7, 8, 9, 10, 12, 13, 14, 15, 16])], "U6 Prod Hours (0-3,7-10,12-16) @2.0R")
stats(u6[u6["hour"].isin([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16])], "U6 Wider (0-10,12-16, incl H4,5,6) @2.0R")

print("\n=== SCORE DISTRIBUTION CHECK ===")
print("U1 scores:", u1["score"].value_counts().to_dict())
print("U6 scores:", u6["score"].value_counts().to_dict())

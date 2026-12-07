import pandas as pd

df = pd.read_parquet("scratch/u1_more_lab_2r/zero_lookahead_xray.parquet")

print("=== 1. CURRENT PROD RULES ON XRAY DATA (May-Nov 2026, Zero-Lookahead) ===")
prod_u6 = df[(df["tier"] == "U6_SNIPER") & (df["hour"].isin([0, 1, 2, 3, 4, 7, 8, 9, 10, 12, 13, 14, 15, 16])) & (df["d1_adx"] >= 20)]
prod_u1 = df[(df["tier"] == "U1_STANDARD") & (df["hour"].isin([0, 1, 2, 3, 4, 7, 8, 9, 10, 12])) & (
    ((df["sym"].isin(["EURGBP", "EURCHF"])) & (df["d1_adx"] >= 14)) | (df["d1_adx"] >= 18)
)]
# Note: in xray, EURAUD & CHFJPY had all hours & EURUSD had Asian fade -> filter to match prod #8b
prod_u1 = prod_u1[~((prod_u1["sym"].isin(["EURAUD", "CHFJPY"])) & (~prod_u1["hour"].isin([7, 8, 9, 10])))]
prod_u1 = prod_u1[~((prod_u1["sym"] == "EURUSD") & (prod_u1["is_asian_fade"] == True))]

for name, s in [("Prod U6 (1:2.5R)", prod_u6), ("Prod U1 (1:2.0R)", prod_u1), ("Prod Combined", pd.concat([prod_u6, prod_u1]))]:
    w = int(s["win"].sum()); t = len(s)
    print(f"  {name:18s}: {t:3d}T ({w:3d}W/{t-w:3d}L, {w/t*100:5.1f}%) Adj={s['adj_r'].sum():+7.2f}R")

print("\n=== 2. U6 PROD: BUY vs SELL / LOC / LIQ ===")
print("U6 by Loc:")
print(prod_u6.groupby("m15_loc").agg(T=("win", "count"), W=("win", "sum"), WR=("win", lambda x: round(x.mean()*100,1)), Adj=("adj_r", "sum")))
print("\nU6 by Liq:")
print(prod_u6.groupby("liq_type").agg(T=("win", "count"), W=("win", "sum"), WR=("win", lambda x: round(x.mean()*100,1)), Adj=("adj_r", "sum")))

print("\n=== 3. IF WE SIMPLY PRUNE OBVIOUS BLEEDERS IN CURRENT ZERO-LOOKAHEAD ===")
# U6: Keep Asian(0-4) + London(6-10) + NY12? Drop H11, H13-16? Drop Major M5 Swing Low?
for label, s6, s1 in [
    ("Drop NY 13-16 on U6 + Drop H12 on U1",
     df[(df["tier"] == "U6_SNIPER") & (df["hour"].isin([0,1,2,3,4,6,7,8,9,10])) & (df["d1_adx"] >= 20)],
     prod_u1[prod_u1["hour"] != 12]),
    ("U6 (0-4,6-10, no M5-Low, no USDCHF) + U1 (no EURUSD/EURJPY, 0-4,6-10)",
     df[(df["tier"] == "U6_SNIPER") & (df["hour"].isin([0,1,2,3,4,6,7,8,9,10])) & (df["d1_adx"] >= 20) & (df["liq_type"] != "Major M5 Swing Low (SSL)") & (~df["sym"].isin(["USDCHF", "GBPUSD"]))],
     df[(df["tier"] == "U1_STANDARD") & (df["hour"].isin([0,1,2,4,6,8,9,10])) & (~df["sym"].isin(["EURUSD","EURJPY"])) & (((df["sym"].isin(["EURGBP","EURCHF"])) & (df["d1_adx"]>=14)) | (df["d1_adx"]>=18))]),
]:
    tot = pd.concat([s6, s1])
    print(f"\n  [{label}]")
    for n, s in [("U6", s6), ("U1", s1), ("TOT", tot)]:
        w = int(s["win"].sum()); t = len(s)
        g_m = int((s.groupby("month")["adj_r"].sum() > 0).sum())
        print(f"    {n:4s}: {t:3d}T ({w:3d}W/{t-w:3d}L, {w/t*100:5.1f}%) Adj={s['adj_r'].sum():+6.2f}R ({g_m}/7M+)")

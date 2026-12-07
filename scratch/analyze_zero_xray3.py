import pandas as pd

df = pd.read_parquet("scratch/u1_more_lab_2r/zero_lookahead_xray.parquet")
u6 = df[df["tier"] == "U6_SNIPER"]
u1 = df[df["tier"] == "U1_STANDARD"]

print("=== 1. U6 BY PAIR x SESSION (ADX >= 20) ===")
u6_20 = u6[u6["d1_adx"] >= 20]
print(u6_20.groupby(["sym", "session"]).agg(T=("win", "count"), W=("win", "sum"), WR=("win", lambda x: round(x.mean()*100,1)), Adj=("adj_r", "sum")).to_string())

print("\n=== 2. U6 BY HOUR (Prod pairs, ADX>=20) ===")
for hr, g in u6_20.groupby("hour"):
    w = int(g["win"].sum()); t = len(g)
    print(f"  H{hr:02d}: {t:3d}T ({w:3d}W/{t-w:3d}L, {w/t*100:5.1f}%) Adj={g['adj_r'].sum():+6.2f}R")

print("\n=== 3. U6 BY MONTH (All vs No-NY13-16 vs +H06 +H05 +H04) ===")
for name, hrs in [
    ("Prod U6 (0-4,7-10,12-16)", [0,1,2,3,4,7,8,9,10,12,13,14,15,16]),
    ("U6 (0-6,7-10) No-NY", [0,1,2,3,4,5,6,7,8,9,10]),
    ("U6 (0-6,7-10) No M5Low", [0,1,2,3,4,5,6,7,8,9,10]),
]:
    s = u6_20[u6_20["hour"].isin(hrs)]
    if "No M5Low" in name:
        s = s[s["liq_type"] != "Major M5 Swing Low (SSL)"]
    w = int(s["win"].sum()); t = len(s)
    gm = int((s.groupby("month")["adj_r"].sum() > 0).sum())
    print(f"  {name:28s}: {t:3d}T ({w:3d}W/{t-w:3d}L, {w/t*100:5.1f}%) Adj={s['adj_r'].sum():+6.2f}R ({gm}/7M+)")

print("\n=== 4. U1 BY PAIR x SESSION (All hours, ADX>=14/18) ===")
u1_14 = u1[u1["d1_adx"] >= 14]
print(u1_14.groupby(["sym", "session"]).agg(T=("win", "count"), W=("win", "sum"), WR=("win", lambda x: round(x.mean()*100,1)), Adj=("adj_r", "sum")).to_string())

print("\n=== 5. U1 CHECK: WHAT IF U1 HAS HIGHER VOLUME CLEAN COMBINATIONS? ===")
# Check U1 without EURUSD/EURJPY vs all, across hours 0,1,2,4,6,7,8,9,10,12,14,16
for lbl, mask in [
    ("U1 Prod #8b", (u1["hour"].isin([0,1,2,3,4,7,8,9,10,12])) & (((u1["sym"].isin(["EURGBP","EURCHF"])) & (u1["d1_adx"]>=14)) | (u1["d1_adx"]>=18)) & (~((u1["sym"].isin(["EURAUD","CHFJPY"])) & (~u1["hour"].isin([7,8,9,10])))) & (~((u1["sym"]=="EURUSD") & (u1["is_asian_fade"])))),
    ("U1 +H06 +H14 +H16 (on clean pairs)", (u1["hour"].isin([0,1,2,3,4,6,7,8,9,10,12,14,16])) & (((u1["sym"].isin(["EURGBP","EURCHF"])) & (u1["d1_adx"]>=14)) | (u1["d1_adx"]>=18)) & (~((u1["sym"].isin(["EURAUD","CHFJPY"])) & (~u1["hour"].isin([7,8,9,10])))) & (~((u1["sym"]=="EURUSD") & (u1["is_asian_fade"])))),
]:
    s = u1[mask]
    w = int(s["win"].sum()); t = len(s)
    gm = int((s.groupby("month")["adj_r"].sum() > 0).sum())
    print(f"  {lbl:36s}: {t:3d}T ({w:3d}W/{t-w:3d}L, {w/t*100:5.1f}%) Adj={s['adj_r'].sum():+6.2f}R ({gm}/7M+)")

import pandas as pd

a = pd.read_parquet("scratch/u1_more_lab/EURGBP.parquet")
b = pd.read_parquet("scratch/u1_more_lab/EURGBP_no200.parquet")

for label, df in [("EURGBP With H1 EMA200", a), ("EURGBP No H1 EMA200", b)]:
    print(f"=== {label} ===")
    for tier in ["U1_STANDARD", "U6_SNIPER"]:
        s = df[df["tier"] == tier]
        w = int(s["win_20"].sum())
        print(f"  {tier:12s}: {len(s):2d}T ({w:2d}W/{len(s)-w:2d}L, {w/len(s)*100 if len(s) else 0:5.1f}%) Adj={s['adj_20'].sum():+6.2f}R")
    u1_p = df[(df["tier"] == "U1_STANDARD") & (df["d1_adx"] >= 18) & (df["hour"].isin([0, 1, 2, 3, 7, 8, 9, 10]))]
    wp = int(u1_p["win_20"].sum())
    print(f"  U1 ProdHrs  : {len(u1_p):2d}T ({wp:2d}W/{len(u1_p)-wp:2d}L, {wp/len(u1_p)*100 if len(u1_p) else 0:5.1f}%) Adj={u1_p['adj_20'].sum():+6.2f}R")

import pandas as pd

ac = pd.read_parquet("scratch/u1_more_lab/AUDCHF.parquet")
print("=== AUDCHF ALL ROWS BY TIER ===")
print(ac.groupby("tier").agg(T=("win_20", "count"), W=("win_20", "sum"), Adj=("adj_20", "sum"), Gross=("r_20", "sum")))
u1 = ac[(ac["tier"] == "U1_STANDARD") & (ac["d1_adx"] >= 18)]
for name, hrs in [("All 0-16 UTC", None), ("Prod 0-3,7-10", [0, 1, 2, 3, 7, 8, 9, 10]), ("Exp 0-4,7-10,12", [0, 1, 2, 3, 4, 7, 8, 9, 10, 12])]:
    sub = u1 if hrs is None else u1[u1["hour"].isin(hrs)]
    w = int(sub["win_20"].sum())
    wr = (w / len(sub) * 100) if len(sub) else 0
    print(f"  {name:18s}: {len(sub):2d}T ({w:2d}W/{len(sub)-w:2d}L, {wr:5.1f}%) Adj={sub['adj_20'].sum():+6.2f}R")
print("\n=== AUDCHF U1 ADX>=18 BY MONTH ===")
print(u1.groupby("month").agg(T=("win_20", "count"), W=("win_20", "sum"), Adj=("adj_20", "sum")))
print("\n=== AUDCHF U1 ADX>=18 BY HOUR ===")
print(u1.groupby("hour").agg(T=("win_20", "count"), W=("win_20", "sum"), Adj=("adj_20", "sum")))

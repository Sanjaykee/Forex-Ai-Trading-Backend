import glob
import pandas as pd

files = sorted([f for f in glob.glob("scratch/u1_more_lab/*.parquet") if "AUD" not in f and "no200" not in f])
df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
u1 = df[(df["tier"] == "U1_STANDARD") & (df["d1_adx"] >= 18) & (df["hour"].isin([0, 1, 2, 3, 4, 7, 8, 9, 10, 12]))]

print("=== U1 EXPANDED (0-4,7-10,12) BY SESSION & MONTH ===")
for m in sorted(u1["month"].unique()):
    sm = u1[u1["month"] == m]
    parts = []
    for sess in ["Asian", "London", "New York"]:
        ss = sm[sm["session"] == sess]
        if len(ss):
            w = int(ss["win_20"].sum())
            parts.append(f"{sess[:3]}={len(ss)}T({w}W, {ss['adj_20'].sum():+.1f}R)")
    print(f"  {m}: Total={len(sm):2d}T({int(sm['win_20'].sum()):2d}W, {sm['win_20'].mean()*100:4.1f}%, {sm['adj_20'].sum():+6.2f}R) | " + " | ".join(parts))

print("\n=== U1 BY PAIR (CORE 4 vs WEAK 3) ON EXP HOURS (0-4,7-10,12) ===")
core4 = ["EURGBP", "EURCHF", "GBPUSD", "USDCAD"]
weak3 = ["EURUSD", "USDCHF", "EURJPY"]
for name, syms in [("Core 4 (EURGBP,EURCHF,GBPUSD,USDCAD)", core4), ("Weak 3 (EURUSD,USDCHF,EURJPY)", weak3)]:
    s = u1[u1["sym"].isin(syms)]
    w = int(s["win_20"].sum())
    print(f"  {name:38s}: {len(s):3d}T ({w:3d}W/{len(s)-w:3d}L, {w/len(s)*100:5.1f}%) Adj={s['adj_20'].sum():+7.2f}R")
    for m in sorted(u1["month"].unique()):
        sm = s[s["month"] == m]
        wm = int(sm["win_20"].sum()) if len(sm) else 0
        print(f"    {m}: {len(sm):2d}T ({wm:2d}W, {wm/len(sm)*100 if len(sm) else 0:5.1f}%) Adj={sm['adj_20'].sum() if len(sm) else 0:+6.2f}R")

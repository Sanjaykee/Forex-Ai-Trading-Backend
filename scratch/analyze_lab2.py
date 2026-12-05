import glob
import pandas as pd

files = sorted([f for f in glob.glob("scratch/u1_more_lab/*.parquet") if "AUD" not in f and "no200" not in f])
df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

u1 = df[df["tier"] == "U1_STANDARD"]
u1_18 = u1[u1["d1_adx"] >= 18]

print("=== 1. U1 ASIAN FADE vs NORMAL TREND (ADX>=18, >=1:2.0 RR) ===")
for flag, name in [(True, "Asian Range Fade (is_asian_fade=True)"), (False, "Normal MTF SMC (is_asian_fade=False)")]:
    sub = u1_18[u1_18["is_asian_fade"] == flag]
    t = len(sub)
    w = int(sub["win_20"].sum())
    print(f"  {name:42s}: {t:3d}T ({w:3d}W/{t-w:3d}L, {w/t*100 if t else 0:5.1f}%) Adj={sub['adj_20'].sum():+7.2f}R")

print("\n=== 2. U1 HOUR x IS_ASIAN_FADE (ADX>=18) ===")
for hr in sorted(u1_18["hour"].unique()):
    for flag in [False, True]:
        sub = u1_18[(u1_18["hour"] == hr) & (u1_18["is_asian_fade"] == flag)]
        if len(sub) == 0:
            continue
        w = int(sub["win_20"].sum())
        t = len(sub)
        print(f"  H{hr:02d} fade={str(flag):5s}: {t:3d}T ({w:3d}W/{t-w:3d}L, {w/t*100:5.1f}%) Adj={sub['adj_20'].sum():+6.2f}R")

print("\n=== 3. U1 HOUR 04 & HOUR 12 BY PAIR (ADX>=18) ===")
for hr in [4, 7, 12]:
    sub = u1_18[u1_18["hour"] == hr]
    print(f"  --- Hour {hr:02d} UTC (Total {len(sub)}T, {sub['win_20'].mean()*100:.1f}%, Adj={sub['adj_20'].sum():+.2f}R) ---")
    for sym in sorted(sub["sym"].unique()):
        s = sub[sub["sym"] == sym]
        w = int(s["win_20"].sum())
        print(f"    {sym}: {len(s):2d}T ({w:2d}W/{len(s)-w:2d}L, {w/len(s)*100:5.1f}%) Adj={s['adj_20'].sum():+6.2f}R")

print("\n=== 4. U1+U6 COMBINED PORTFOLIO (7 pairs, all @ >=1:2.0 RR; U6 2.0R proxy) ===")
u6 = df[df["tier"] == "U6_SNIPER"]
cur_u1 = u1_18[u1_18["hour"].isin([0, 1, 2, 3, 7, 8, 9, 10])]
cur_u6 = u6[u6["hour"].isin([0, 1, 2, 3, 7, 8, 9, 10, 12, 13, 14, 15, 16])]
exp_u1 = u1_18[u1_18["hour"].isin([0, 1, 2, 3, 4, 7, 8, 9, 10, 12])]
exp_u6 = u6[u6["hour"].isin([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16])]

for name, a, b in [
    ("Current Hours (U1:0-3,7-10 | U6:0-3,7-10,12-16)", cur_u1, cur_u6),
    ("Option A (U1:+H4,+H12 | U6:Prod)", exp_u1, cur_u6),
    ("Option B (U1:+H4,+H12 | U6:+H4,H5,H6)", exp_u1, exp_u6),
]:
    tot = pd.concat([a, b])
    t = len(tot)
    w = int(tot["win_20"].sum())
    print(f"  {name:48s}: {t:3d}T ({w:3d}W/{t-w:3d}L, {w/t*100:5.1f}%) Adj@2R={tot['adj_20'].sum():+7.2f}R")

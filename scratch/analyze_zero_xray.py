import pandas as pd

df = pd.read_parquet("scratch/u1_more_lab_2r/zero_lookahead_xray.parquet")
print(f"TOTAL RAW ROWS (all 10 pairs, 00-16 UTC, No ADX min): {len(df)}")
print(df.groupby("tier").agg(T=("win", "count"), W=("win", "sum"), AdjR=("adj_r", "sum"), GrossR=("r", "sum")))

for tier in ["U6_SNIPER", "U1_STANDARD"]:
    sub = df[df["tier"] == tier]
    print(f"\n==================== {tier} ====================")
    print("--- BY HOUR ---")
    for hr, g in sub.groupby("hour"):
        w = int(g["win"].sum())
        t = len(g)
        print(f"  H{hr:02d}: {t:3d}T ({w:3d}W/{t-w:3d}L, {w/t*100:5.1f}%) Gross={g['r'].sum():+6.2f}R Adj={g['adj_r'].sum():+6.2f}R")

    print("--- BY PAIR ---")
    for sym, g in sub.groupby("sym"):
        w = int(g["win"].sum())
        t = len(g)
        print(f"  {sym:7s}: {t:3d}T ({w:3d}W/{t-w:3d}L, {w/t*100:5.1f}%) Adj={g['adj_r'].sum():+6.2f}R")

    print("--- BY SESSION x FADE ---")
    for (sess, fade), g in sub.groupby(["session", "is_asian_fade"]):
        w = int(g["win"].sum())
        t = len(g)
        print(f"  {sess:9s} fade={str(fade):5s}: {t:3d}T ({w:3d}W/{t-w:3d}L, {w/t*100:5.1f}%) Adj={g['adj_r'].sum():+6.2f}R")

    print("--- BY D1 ADX ---")
    for lbl, m in [
        ("<14", sub["d1_adx"] < 14),
        ("14-16", (sub["d1_adx"] >= 14) & (sub["d1_adx"] < 16)),
        ("16-18", (sub["d1_adx"] >= 16) & (sub["d1_adx"] < 18)),
        ("18-20", (sub["d1_adx"] >= 18) & (sub["d1_adx"] < 20)),
        ("20-25", (sub["d1_adx"] >= 20) & (sub["d1_adx"] < 25)),
        (">=25", sub["d1_adx"] >= 25),
    ]:
        g = sub[m]
        if len(g) == 0:
            continue
        w = int(g["win"].sum())
        t = len(g)
        print(f"  ADX {lbl:5s}: {t:3d}T ({w:3d}W/{t-w:3d}L, {w/t*100:5.1f}%) Adj={g['adj_r'].sum():+6.2f}R")

    print("--- BY M15 LOC ---")
    for loc, g in sub.groupby("m15_loc"):
        w = int(g["win"].sum())
        t = len(g)
        print(f"  {loc:35s}: {t:3d}T ({w:3d}W/{t-w:3d}L, {w/t*100:5.1f}%) Adj={g['adj_r'].sum():+6.2f}R")

    print("--- BY LIQ TYPE ---")
    for liq, g in sub.groupby("liq_type"):
        w = int(g["win"].sum())
        t = len(g)
        print(f"  {liq:35s}: {t:3d}T ({w:3d}W/{t-w:3d}L, {w/t*100:5.1f}%) Adj={g['adj_r'].sum():+6.2f}R")

    print("--- BY SCORE ---")
    for sc, g in sub.groupby("score"):
        w = int(g["win"].sum())
        t = len(g)
        print(f"  Score {sc:2d}: {t:3d}T ({w:3d}W/{t-w:3d}L, {w/t*100:5.1f}%) Adj={g['adj_r'].sum():+6.2f}R")

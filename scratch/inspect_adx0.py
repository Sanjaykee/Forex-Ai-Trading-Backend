import pandas as pd

df = pd.read_parquet("scratch/u1_more_lab_2r/adx0_blocked_months.parquet")
u1 = df[df["tier"] == "U1_STANDARD"]

print("=== ADX0 BLOCKED MONTHS: HOURS = Prod(0-3,7-10) vs Exp(0-4,7-10,12) ===")
for name, hrs in [("ProdHrs (0-3,7-10)", [0, 1, 2, 3, 7, 8, 9, 10]), ("ExpHrs (0-4,7-10,12)", [0, 1, 2, 3, 4, 7, 8, 9, 10, 12])]:
    print(f"\n--- {name} ---")
    uh = u1[u1["hour"].isin(hrs)]
    for lbl, mask in [
        ("ADX < 14", uh["d1_adx"] < 14),
        ("ADX 14-16", (uh["d1_adx"] >= 14) & (uh["d1_adx"] < 16)),
        ("ADX 16-18", (uh["d1_adx"] >= 16) & (uh["d1_adx"] < 18)),
        ("ADX >= 14 (14-18)", (uh["d1_adx"] >= 14) & (uh["d1_adx"] < 18)),
        ("ALL ADX < 18", uh["d1_adx"] < 18),
    ]:
        s = uh[mask]
        w = int(s["win_20"].sum()) if len(s) else 0
        print(f"  {lbl:18s}: {len(s):3d}T ({w:3d}W/{len(s)-w:3d}L, {w/len(s)*100 if len(s) else 0:5.1f}%) Adj={s['adj_20'].sum() if len(s) else 0:+6.2f}R")

print("\n=== BY PAIR & ADX BUCKET (ExpHrs 0-4,7-10,12) ===")
uh = u1[u1["hour"].isin([0, 1, 2, 3, 4, 7, 8, 9, 10, 12])]
for sym in ["EURCHF", "EURGBP", "GBPUSD", "EURJPY"]:
    print(f"  [{sym}]")
    for lbl, mask in [("ADX<14", uh["d1_adx"] < 14), ("ADX 14-18", (uh["d1_adx"] >= 14) & (uh["d1_adx"] < 18))]:
        s = uh[(uh["sym"] == sym) & mask]
        w = int(s["win_20"].sum()) if len(s) else 0
        print(f"    {lbl:10s}: {len(s):2d}T ({w:2d}W/{len(s)-w:2d}L, {w/len(s)*100 if len(s) else 0:5.1f}%) Adj={s['adj_20'].sum() if len(s) else 0:+6.2f}R")

print("\n=== BY FADE vs TREND (ExpHrs, ADX 14-18 vs <14) ===")
for flag in [True, False]:
    for lbl, mask in [("ADX<14", uh["d1_adx"] < 14), ("ADX 14-18", (uh["d1_adx"] >= 14) & (uh["d1_adx"] < 18))]:
        s = uh[(uh["is_asian_fade"] == flag) & mask]
        w = int(s["win_20"].sum()) if len(s) else 0
        print(f"  fade={str(flag):5s} {lbl:10s}: {len(s):2d}T ({w:2d}W, {w/len(s)*100 if len(s) else 0:5.1f}%) Adj={s['adj_20'].sum() if len(s) else 0:+6.2f}R")

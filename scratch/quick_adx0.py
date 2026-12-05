import concurrent.futures
import sys
import time
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scratch.fast_u1_2r_lab import _run_one, OUT_DIR

TARGETS = [
    ("EURCHF", "adx0", "2026-06", "2026-06-01", "2026-06-30"),
    ("EURCHF", "adx0", "2026-07", "2026-07-01", "2026-07-30"),
    ("EURCHF", "adx0", "2026-08", "2026-08-01", "2026-08-30"),
    ("EURCHF", "adx0", "2026-09", "2026-09-01", "2026-09-30"),
    ("EURGBP", "adx0", "2026-06", "2026-06-01", "2026-06-30"),
    ("EURGBP", "adx0", "2026-08", "2026-08-01", "2026-08-30"),
    ("EURGBP", "adx0", "2026-09", "2026-09-01", "2026-09-30"),
    ("GBPUSD", "adx0", "2026-05", "2026-05-01", "2026-05-30"),
    ("GBPUSD", "adx0", "2026-06", "2026-06-01", "2026-06-30"),
    ("GBPUSD", "adx0", "2026-07", "2026-07-01", "2026-07-30"),
    ("EURJPY", "adx0", "2026-06", "2026-06-01", "2026-06-30"),
    ("EURJPY", "adx0", "2026-07", "2026-07-01", "2026-07-30"),
]


def main():
    t0 = time.time()
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=7) as ex:
        for res in ex.map(_run_one, TARGETS):
            rows.extend(res)
    df = pd.DataFrame(rows)
    out = OUT_DIR / "adx0_blocked_months.parquet"
    df.to_parquet(out, index=False)
    print(f"DONE adx0_blocked_months in {time.time()-t0:.1f}s -> {len(df)} rows", flush=True)
    if not df.empty:
        u1 = df[df["tier"] == "U1_STANDARD"]
        for label, mask in [
            ("ALL ADX<18", u1["d1_adx"] < 18),
            ("ADX < 14", u1["d1_adx"] < 14),
            ("ADX 14-16", (u1["d1_adx"] >= 14) & (u1["d1_adx"] < 16)),
            ("ADX 16-18", (u1["d1_adx"] >= 16) & (u1["d1_adx"] < 18)),
            ("ADX >= 18", u1["d1_adx"] >= 18),
        ]:
            s = u1[mask]
            w = int(s["win_20"].sum()) if len(s) else 0
            print(f"  {label:12s}: {len(s):3d}T ({w:3d}W, {w/len(s)*100 if len(s) else 0:5.1f}%) Adj={s['adj_20'].sum() if len(s) else 0:+6.2f}R")


if __name__ == "__main__":
    main()

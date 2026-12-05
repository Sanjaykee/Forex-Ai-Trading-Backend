import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app.analysis.smc.mtf_strategy as s

orig = s.get_m15_bias


def no200(df):
    r = orig(df)
    if r["bias"] == "RANGING" and df is not None and len(df) >= 50:
        c = df["close"].values.astype(float)
        ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().values
        sh, sl = s.find_swings(df["high"].values.astype(float), df["low"].values.astype(float), 2)
        if len(sh) >= 3 and len(sl) >= 3:
            sh3, sl3 = sh[-3:], sl[-3:]
            hh = sum(1 for i in range(1, len(sh3)) if sh3[i][1] > sh3[i - 1][1])
            hl = sum(1 for i in range(1, len(sl3)) if sl3[i][1] > sl3[i - 1][1])
            lh = sum(1 for i in range(1, len(sh3)) if sh3[i][1] < sh3[i - 1][1])
            ll = sum(1 for i in range(1, len(sl3)) if sl3[i][1] < sl3[i - 1][1])
            if ((hh >= 2 and hl >= 1) or c[-1] > sh3[-1][1]) and c[-1] > ema50[-1]:
                return {**r, "bias": "BULLISH", "is_valid": True}
            if ((lh >= 2 and ll >= 1) or c[-1] < sl3[-1][1]) and c[-1] < ema50[-1]:
                return {**r, "bias": "BEARISH", "is_valid": True}
    return r


s.get_m15_bias = no200
sys.argv = ["scratch/u1_more_trades_lab.py", "EURGBP"]
code = open("scratch/u1_more_trades_lab.py", encoding="utf-8").read().replace(
    'OUT_DIR / f"{sym}.parquet"', 'OUT_DIR / f"{sym}_no200.parquet"'
)
exec(code)

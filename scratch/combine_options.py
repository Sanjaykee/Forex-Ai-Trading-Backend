import glob
import pandas as pd

files = sorted([f for f in glob.glob("scratch/u1_more_lab/*.parquet") if "AUD" not in f and "no200" not in f])
base = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
adx0 = pd.read_parquet("scratch/u1_more_lab_2r/adx0_blocked_months.parquet")

blocked_pairs_months = set(zip(adx0["sym"], adx0["month"]))
# Merge safely: replace the 12 (sym, month) pairs from base with adx0 (which has ALL ADX trades + same ADX>=18 trades)
base_rest = base[~base.apply(lambda r: (r["sym"], r["month"]) in blocked_pairs_months, axis=1)]
merged = pd.concat([base_rest, adx0], ignore_index=True)

u1_b = base[(base["tier"] == "U1_STANDARD") & (base["d1_adx"] >= 18)]
u1_m = merged[merged["tier"] == "U1_STANDARD"]
u6_b = base[base["tier"] == "U6_SNIPER"]

ex = pd.read_parquet("scratch/u1_more_lab_2r/base_CHFJPY_EURAUD_EURCAD.parquet")
euraud_lon = ex[(ex["sym"] == "EURAUD") & (ex["tier"] == "U1_STANDARD") & (ex["hour"].isin([7, 8, 9, 10]))]
chfjpy_lon = ex[(ex["sym"] == "CHFJPY") & (ex["tier"] == "U1_STANDARD") & (ex["hour"].isin([7, 8, 9, 10]))]
eurcad_u6 = ex[(ex["sym"] == "EURCAD") & (ex["tier"] == "U6_SNIPER")]


def show(name, df_in):
    t = len(df_in)
    w = int(df_in["win_20"].sum())
    wr = w / t * 100 if t else 0
    adj = df_in["adj_20"].sum()
    gross = df_in["r_20"].sum()
    # Monthly green count
    m_adj = df_in.groupby("month")["adj_20"].sum()
    green = int((m_adj > 0).sum())
    tot_m = len(m_adj)
    print(f"{name:58s} | {t:3d}T ({w:3d}W/{t-w:3d}L, {wr:5.1f}%) | Gross={gross:+7.1f}R | Adj={adj:+7.2f}R | {green}/{tot_m}M+")


print("=== PRO-TRADER PACKAGES FOR U1 (STRICTLY >= 1:2.0 RR, 7 MONTHS MAY-NOV 2026) ===")
s0 = u1_b[u1_b["hour"].isin([0, 1, 2, 3, 7, 8, 9, 10])]
show("0. CURRENT PROD (7 pairs, 0-3,7-10, ADX>=18)", s0)

s1 = u1_b[u1_b["hour"].isin([0, 1, 2, 3, 4, 7, 8, 9, 10])]
show("1. +Late Asian 04 UTC (0-4,7-10, ADX>=18)", s1)

s2 = u1_b[u1_b["hour"].isin([0, 1, 2, 3, 4, 7, 8, 9, 10, 12])]
show("2. +Late Asian 04 + NY Open 12 UTC (0-4,7-10,12, ADX>=18)", s2)

# ADX>=14 on EURCHF & EURGBP (or all Core4) + ExpHrs
s3_mask = (u1_m["hour"].isin([0, 1, 2, 3, 4, 7, 8, 9, 10, 12])) & (
    ((u1_m["sym"].isin(["EURCHF", "EURGBP"])) & (u1_m["d1_adx"] >= 14)) | (u1_m["d1_adx"] >= 18)
)
s3 = u1_m[s3_mask]
show("3. #2 + ADX>=14 on EURGBP & EURCHF", s3)

s4_mask = (u1_m["hour"].isin([0, 1, 2, 3, 4, 7, 8, 9, 10, 12])) & (u1_m["d1_adx"] >= 14)
s4 = u1_m[s4_mask]
show("4. #2 + ADX>=14 on ALL 7 pairs", s4)

s5_mask = (u1_m["hour"].isin([0, 1, 2, 3, 4, 7, 8, 9, 10, 12])) & (
    ((u1_m["sym"] == "EURGBP")) | ((u1_m["sym"] == "EURCHF") & (u1_m["d1_adx"] >= 14)) | (u1_m["d1_adx"] >= 18)
)
s5 = u1_m[s5_mask]
show("5. #2 + EURGBP No-ADX + EURCHF ADX>=14", s5)

# Add EURAUD London Only + CHFJPY London Only
s6 = pd.concat([s3, euraud_lon], ignore_index=True)
show("6. #3 + EURAUD (London 07-10 Only)", s6)

s7 = pd.concat([s3, euraud_lon, chfjpy_lon], ignore_index=True)
show("7. #3 + EURAUD & CHFJPY (London 07-10 Only)", s7)

# What if we ALSO prune the worst bleeding spots? (e.g. drop EURUSD Asian Fade?!)
s8 = s6[~((s6["sym"] == "EURUSD") & (s6["is_asian_fade"] == True))]
show("8. #6 minus EURUSD Asian Fade (only London/NY EURUSD)", s8)

print("\n=== MONTHLY DETAILS FOR TOP PACKAGES (#2, #3, #6, #8) ===")
for m in sorted(u1_b["month"].unique()):
    def ms(df_in):
        sub = df_in[df_in["month"] == m]
        return f"{len(sub):2d}T({int(sub['win_20'].sum()):2d}W,{sub['win_20'].mean()*100 if len(sub) else 0:4.0f}%,{sub['adj_20'].sum():+5.1f}R)"
    print(f"  {m}: Cur={ms(s0)} | #2={ms(s2)} | #3={ms(s3)} | #6={ms(s6)} | #8={ms(s8)}")

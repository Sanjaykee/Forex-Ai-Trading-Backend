import glob
import pandas as pd

files = sorted([f for f in glob.glob("scratch/u1_more_lab/*.parquet") if "AUD" not in f and "no200" not in f])
base = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
adx0 = pd.read_parquet("scratch/u1_more_lab_2r/adx0_blocked_months.parquet")
blocked_pairs_months = set(zip(adx0["sym"], adx0["month"]))
base_rest = base[~base.apply(lambda r: (r["sym"], r["month"]) in blocked_pairs_months, axis=1)]
merged = pd.concat([base_rest, adx0], ignore_index=True)

u1_b = base[(base["tier"] == "U1_STANDARD") & (base["d1_adx"] >= 18)]
u1_m = merged[merged["tier"] == "U1_STANDARD"]
ex = pd.read_parquet("scratch/u1_more_lab_2r/base_CHFJPY_EURAUD_EURCAD.parquet")
euraud_lon = ex[(ex["sym"] == "EURAUD") & (ex["tier"] == "U1_STANDARD") & (ex["hour"].isin([7, 8, 9, 10]))]
chfjpy_lon = ex[(ex["sym"] == "CHFJPY") & (ex["tier"] == "U1_STANDARD") & (ex["hour"].isin([7, 8, 9, 10]))]

s3 = u1_m[(u1_m["hour"].isin([0, 1, 2, 3, 4, 7, 8, 9, 10, 12])) & (
    ((u1_m["sym"].isin(["EURCHF", "EURGBP"])) & (u1_m["d1_adx"] >= 14)) | (u1_m["d1_adx"] >= 18)
)]
s5 = u1_m[(u1_m["hour"].isin([0, 1, 2, 3, 4, 7, 8, 9, 10, 12])) & (
    (u1_m["sym"] == "EURGBP") | ((u1_m["sym"] == "EURCHF") & (u1_m["d1_adx"] >= 14)) | (u1_m["d1_adx"] >= 18)
)]
s7 = pd.concat([s3, euraud_lon, chfjpy_lon], ignore_index=True)
s8_with_chf = pd.concat([s7[~((s7["sym"] == "EURUSD") & (s7["is_asian_fade"] == True))]], ignore_index=True)

print("=== MONTHLY DETAILS FOR #5 AND #7 AND #8b ===")
for m in sorted(u1_b["month"].unique()):
    def ms(df_in):
        sub = df_in[df_in["month"] == m]
        return f"{len(sub):2d}T({int(sub['win_20'].sum()):2d}W,{sub['win_20'].mean()*100 if len(sub) else 0:4.0f}%,{sub['adj_20'].sum():+5.1f}R)"
    print(f"  {m}: #5={ms(s5)} | #7={ms(s7)} | #8b={ms(s8_with_chf)}")

for name, df_in in [("#5", s5), ("#7", s7), ("#8b (#7 - EURUSD AsianFade)", s8_with_chf)]:
    t = len(df_in)
    w = int(df_in["win_20"].sum())
    green = int((df_in.groupby("month")["adj_20"].sum() > 0).sum())
    print(f"TOTAL {name:28s}: {t}T ({w}W/{t-w}L, {w/t*100:.1f}%) Gross={df_in['r_20'].sum():+.1f}R Adj={df_in['adj_20'].sum():+.2f}R {green}/7M+")

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
predict_engine.py — Prediction engine ของแอป Open Innovation Predictor
======================================================================
โหลดสัมประสิทธิ์ NB ที่ export จาก STATA (12_export_for_app.do) แล้ว:
  - predict(inp): ทำนายจำนวนนวัตกรรมเปิด (mu) + ช่วงความเชื่อมั่นของค่าเฉลี่ย (CI, delta method)
                  + ช่วงพยากรณ์ของค่าจริง (PI, การกระจาย NB)
  - reconcile(): ตรวจว่าเครื่องยนต์ Python ให้ค่า mu ตรงกับ STATA (Technical reconciliation / Layer 4)

ต้องมีไฟล์ (จาก 12_export_for_app.do): app/coef.csv, app/vcov.csv, app/model_meta.csv, app/reconcile_sample.csv
ไลบรารี: pandas, numpy  (scipy จำเป็นเฉพาะช่วงพยากรณ์ PI)

การใช้งาน:
  python predict_engine.py --reconcile         # ตรวจ Python vs STATA (ควร max|Δ| ~ 0)
  python predict_engine.py                     # ตัวอย่างการทำนาย 1 เคส
"""
import argparse, os, sys
import numpy as np
import pandas as pd

APPDIR = "app"

# --------------------------------------------------------------------------- #
# โหลดโมเดล
# --------------------------------------------------------------------------- #
def load_model(appdir=APPDIR):
    coef = pd.read_csv(os.path.join(appdir, "coef.csv")).set_index("term")["coef"].astype(float)
    V = pd.read_csv(os.path.join(appdir, "vcov.csv")).set_index("term").astype(float)
    V = V.reindex(index=coef.index, columns=coef.index)      # จัดลำดับให้ตรง coef
    meta = pd.read_csv(os.path.join(appdir, "model_meta.csv")).set_index("key")["value"]
    alpha = float(meta["alpha"]); ymin = int(float(meta["ymin"]))
    return coef, V, alpha, ymin

# --------------------------------------------------------------------------- #
# แปลชื่อเทอมของ STATA -> ค่าในเวกเตอร์ดีไซน์ (รองรับ c. , co. , factor level , #, base/omit)
# --------------------------------------------------------------------------- #
def _token_value(tok, inp):
    tok = tok.strip()
    head, dot, var = tok.partition(".")
    if dot == "":                       # ไม่มีจุด = ตัวแปรต่อเนื่องเปล่า
        return float(inp[tok])
    if head in ("c", "co"):             # continuous (หรือ continuous-omitted ในปฏิสัมพันธ์)
        return float(inp[var])
    lvl = "".join(ch for ch in head if ch.isdigit())   # factor level เช่น 1, 2, 1b, 0o
    if lvl == "":
        return 0.0
    return 1.0 if int(round(float(inp[var]))) == int(lvl) else 0.0

def term_value(term, inp):
    if term == "_cons":
        return 1.0
    if "#" in term:                     # ปฏิสัมพันธ์ = ผลคูณของ token
        v = 1.0
        for tok in term.split("#"):
            v *= _token_value(tok, inp)
        return v
    return _token_value(term, inp)

def design_vector(coef_index, inp):
    return np.array([term_value(t, inp) for t in coef_index], dtype=float)

# --------------------------------------------------------------------------- #
# ทำนาย
# --------------------------------------------------------------------------- #
def predict(inp, coef, V, alpha, ymin=None, year=None):
    inp = dict(inp)
    if "trend" not in inp:
        if year is None or ymin is None:
            raise ValueError("ต้องมี trend หรือระบุ year+ymin")
        inp["trend"] = year - ymin
    x = design_vector(coef.index, inp)
    xb = float(x @ coef.values)
    mu = float(np.exp(xb))
    se = float(np.sqrt(x @ V.values @ x))            # SE ของ xb (delta method)
    ci = (float(np.exp(xb - 1.96*se)), float(np.exp(xb + 1.96*se)))   # CI ของค่าเฉลี่ย
    out = dict(mu=mu, ci_mean=ci, xb=xb, se_xb=se)
    try:                                             # PI ของค่าจริง (NB) — ต้องมี scipy
        from scipy.stats import nbinom
        r = 1.0/alpha; p = r/(r+mu)
        out["pi_actual"] = (float(nbinom.ppf(0.05, r, p)), float(nbinom.ppf(0.95, r, p)))
    except Exception:
        out["pi_actual"] = None
    return out

# --------------------------------------------------------------------------- #
# Reconciliation: Python vs STATA
# --------------------------------------------------------------------------- #
def reconcile(appdir=APPDIR):
    coef, V, alpha, ymin = load_model(appdir)
    s = pd.read_csv(os.path.join(appdir, "reconcile_sample.csv"))
    mu_py = []
    for _, row in s.iterrows():
        inp = row.to_dict()
        mu_py.append(predict(inp, coef, V, alpha)["mu"])
    s = s.assign(mu_python=mu_py)
    d = (s["mu_python"] - s["mu_stata"]).abs()
    rel = d / s["mu_stata"].abs().clip(lower=1e-9)
    print("=== Reconciliation: Python vs STATA (mu) ===")
    print(s[["firm_id","year","industry_id","mu_stata","mu_python"]].round(4).to_string(index=False))
    print(f"\nmax|Δ|      = {d.max():.3e}")
    print(f"max|Δ|/μ    = {rel.max():.3e}")
    print(f"corr(μ)     = {np.corrcoef(s.mu_python, s.mu_stata)[0,1]:.6f}")
    ok = d.max() < 1e-3
    print("ผลตรวจ:", "PASS ✅ (Python ตรงกับ STATA)" if ok else "FAIL ❌ ตรวจชื่อเทอม/สเปก")
    return ok

# --------------------------------------------------------------------------- #
def _demo_case(coef, V, alpha, ymin):
    # ตัวอย่าง: บริษัทหนึ่งในอุตสาหกรรม 4, ปี ymax สมมุติ
    inp = dict(ceo_promotion=1.0, bod_family=0.20, bod_politicalties=1, bod_female=0.30,
               bod_tenure=8.0, ln_assets=15.0, roa=0.06, current_ratio=1.5, board_size=10,
               board_indep_ratio=0.45, ceo_duality=0, ceo_age=55, ceo_tenure=6,
               female_ceo=0, de_ratio=1.0, ebitda_m=0.15, industry_id=4, trend=4)
    r = predict(inp, coef, V, alpha)
    print("=== ตัวอย่างการทำนาย ===")
    print(f"  E[open_innov] (mu) = {r['mu']:.2f}")
    print(f"  95% CI ของค่าเฉลี่ย = [{r['ci_mean'][0]:.2f}, {r['ci_mean'][1]:.2f}]")
    if r["pi_actual"]:
        print(f"  90% PI ของค่าจริง   = [{r['pi_actual'][0]:.0f}, {r['pi_actual'][1]:.0f}]")
    else:
        print("  (ติดตั้ง scipy เพื่อคำนวณ 90% PI ของค่าจริง)")
    print("\n  What-if: ถ้าตัดสายสัมพันธ์การเมือง (ties=1 -> 0)")
    inp2 = dict(inp); inp2["bod_politicalties"] = 0
    print(f"  E[open_innov] ใหม่ = {predict(inp2, coef, V, alpha)['mu']:.2f}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--appdir", default=APPDIR)
    ap.add_argument("--reconcile", action="store_true", help="ตรวจ Python vs STATA")
    a = ap.parse_args()
    if not os.path.exists(os.path.join(a.appdir, "coef.csv")):
        sys.exit(f"ไม่พบ {a.appdir}/coef.csv — รัน 12_export_for_app.do ใน STATA ก่อน")
    coef, V, alpha, ymin = load_model(a.appdir)
    print(f"โหลดโมเดล: {len(coef)} เทอม | alpha={alpha:.4f} | ymin={ymin}\n")
    if a.reconcile:
        reconcile(a.appdir)
    else:
        _demo_case(coef, V, alpha, ymin)
        print("\n(รัน  python predict_engine.py --reconcile  เพื่อตรวจว่าตรงกับ STATA)")

if __name__ == "__main__":
    main()

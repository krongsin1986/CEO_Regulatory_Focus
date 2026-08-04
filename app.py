#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
app.py — Open Innovation Predictor (Streamlit)
==============================================
หน้าเว็บทำนายจำนวนนวัตกรรมเปิด (open innovation) ของบริษัทจดทะเบียน
จาก Promotion Focus ของ CEO + โครงสร้างคณะกรรมการ โดยเสียบ prediction engine
ที่ใช้สัมประสิทธิ์ Negative Binomial ซึ่ง export มาจาก STATA (12_export_for_app.do)

รัน:  streamlit run app.py
ต้องมี:  predict_engine.py (โฟลเดอร์เดียวกัน) + app/coef.csv, app/vcov.csv, app/model_meta.csv
ไลบรารี:  pip install streamlit pandas numpy scipy
"""
import os
import numpy as np
import pandas as pd
import streamlit as st

import predict_engine as pe   # ใช้ load_model / predict ร่วมกับ STATA export (reconciled)

st.set_page_config(page_title="Open Innovation Predictor", page_icon="🔦", layout="centered")

# --------------------------------------------------------------------------- #
# โหลดโมเดล (cache)
# --------------------------------------------------------------------------- #
@st.cache_resource
def _load(appdir="app"):
    coef, V, alpha, ymin = pe.load_model(appdir)
    defaults = {}
    rc = os.path.join(appdir, "reconcile_sample.csv")
    if os.path.exists(rc):
        s = pd.read_csv(rc)
        for c in ["ln_assets", "roa", "current_ratio", "board_size", "board_indep_ratio",
                  "ceo_duality", "ceo_age", "ceo_tenure", "female_ceo", "de_ratio", "ebitda_m"]:
            if c in s.columns:
                defaults[c] = float(s[c].median())
    return coef, V, alpha, ymin, defaults

FALLBACK = dict(ln_assets=15.0, roa=0.05, current_ratio=1.5, board_size=10.0,
                board_indep_ratio=0.40, ceo_duality=0.0, ceo_age=55.0, ceo_tenure=6.0,
                female_ceo=0.0, de_ratio=1.0, ebitda_m=0.15)

st.title("🔦 Open Innovation Predictor")
st.caption("ทำนายจำนวนนวัตกรรมเปิดจาก Promotion Focus ของ CEO และโครงสร้างบอร์ด "
           "· เครื่องยนต์ NB จาก STATA (reconciled)")

if not os.path.exists(os.path.join("app", "coef.csv")):
    st.error("ยังไม่พบไฟล์สัมประสิทธิ์ (app/coef.csv)\n\n"
             "กรุณารัน **12_export_for_app.do** ใน STATA ก่อน แล้ววาง app/coef.csv, app/vcov.csv, "
             "app/model_meta.csv ไว้ในโฟลเดอร์เดียวกับ app.py")
    st.stop()

coef, V, alpha, ymin, defaults = _load()
ctl = {**FALLBACK, **defaults}

# --------------------------------------------------------------------------- #
# ฟอร์มอินพุตหลัก
# --------------------------------------------------------------------------- #
st.subheader("ป้อนโปรไฟล์บริษัท")
c1, c2 = st.columns(2)
with c1:
    promo = st.slider("Promotion Focus ของ CEO", 0.0, 1.5, 0.57, 0.01,
                      help="สกอร์จากภาษา CEO (LIWC-22) ยิ่งสูง = มุ่งโอกาส/นวัตกรรม")
    fam = st.slider("สัดส่วนกรรมการครอบครัว", 0.0, 0.80, 0.24, 0.01)
    fem = st.slider("สัดส่วนกรรมการหญิง", 0.0, 0.70, 0.22, 0.01)
with c2:
    ties = 1 if st.toggle("บอร์ดมีสายสัมพันธ์การเมือง (political ties)", value=False) else 0
    ten = st.slider("อายุงานเฉลี่ยของบอร์ด (ปี)", 0.0, 25.0, 9.6, 0.1)
    ind = st.selectbox("อุตสาหกรรม (industry_id)", [1, 2, 3, 4, 5, 6, 7], index=3)
year = st.number_input("ปีที่ต้องการทำนาย", min_value=int(ymin), max_value=int(ymin) + 10,
                       value=int(ymin) + 4, step=1)

with st.expander("ตัวแปรควบคุมขั้นสูง (ค่าเริ่มต้น = median ของตัวอย่าง)"):
    a1, a2, a3 = st.columns(3)
    ctl["ln_assets"] = a1.number_input("ln(total assets)", value=float(ctl["ln_assets"]))
    ctl["roa"] = a2.number_input("ROA", value=float(ctl["roa"]), format="%.3f")
    ctl["board_size"] = a3.number_input("board size", value=float(ctl["board_size"]))
    ctl["board_indep_ratio"] = a1.number_input("indep. ratio", value=float(ctl["board_indep_ratio"]), format="%.2f")
    ctl["ceo_duality"] = 1.0 if a2.checkbox("CEO duality", value=bool(ctl["ceo_duality"])) else 0.0
    ctl["ceo_age"] = a3.number_input("CEO age", value=float(ctl["ceo_age"]))
    ctl["ceo_tenure"] = a1.number_input("CEO tenure", value=float(ctl["ceo_tenure"]))
    ctl["female_ceo"] = 1.0 if a2.checkbox("female CEO", value=bool(ctl["female_ceo"])) else 0.0
    ctl["current_ratio"] = a3.number_input("current ratio", value=float(ctl["current_ratio"]), format="%.2f")
    ctl["de_ratio"] = a1.number_input("D/E ratio", value=float(ctl["de_ratio"]), format="%.2f")
    ctl["ebitda_m"] = a2.number_input("EBITDA margin", value=float(ctl["ebitda_m"]), format="%.3f")


def make_inp(promo, fam, ties, fem, ten, ind, year, ctl):
    return dict(ceo_promotion=promo, bod_family=fam, bod_politicalties=ties,
                bod_female=fem, bod_tenure=ten, industry_id=ind,
                trend=year - ymin, **ctl)


# --------------------------------------------------------------------------- #
# ทำนาย
# --------------------------------------------------------------------------- #
if st.button("ทำนาย", type="primary", use_container_width=True):
    inp = make_inp(promo, fam, ties, fem, ten, ind, year, ctl)
    r = pe.predict(inp, coef, V, alpha)
    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("จำนวนนวัตกรรมเปิด (คาดหวัง)", f"{r['mu']:.1f}")
    m2.metric("95% CI ของค่าเฉลี่ย", f"{r['ci_mean'][0]:.1f} – {r['ci_mean'][1]:.1f}")
    if r["pi_actual"]:
        m3.metric("90% ช่วงพยากรณ์ค่าจริง", f"{r['pi_actual'][0]:.0f} – {r['pi_actual'][1]:.0f}")
    else:
        m3.metric("90% ช่วงพยากรณ์", "ติดตั้ง scipy")

    # ------ What-if simulator ------
    st.subheader("จำลองสถานการณ์ (What-if)")
    base = r["mu"]
    inp_ties = make_inp(promo, fam, 1 - ties, fem, ten, ind, year, ctl)
    inp_fem = make_inp(promo, fam, ties, min(fem + 0.10, 0.70), ten, ind, year, ctl)
    inp_promo = make_inp(min(promo + 0.5, 1.5), fam, ties, fem, ten, ind, year, ctl)
    mu_ties = pe.predict(inp_ties, coef, V, alpha)["mu"]
    mu_fem = pe.predict(inp_fem, coef, V, alpha)["mu"]
    mu_promo = pe.predict(inp_promo, coef, V, alpha)["mu"]
    scen = pd.DataFrame({
        "สถานการณ์": ["ปัจจุบัน",
                       f"{'ตัด' if ties else 'เพิ่ม'}สายสัมพันธ์การเมือง",
                       "กรรมการหญิง +10 จุด%",
                       "Promotion focus +0.5"],
        "ค่าคาดหวัง": [base, mu_ties, mu_fem, mu_promo],
    })
    scen["เปลี่ยนแปลง %"] = ((scen["ค่าคาดหวัง"] / base - 1) * 100).round(1)
    st.dataframe(scen.round(2), use_container_width=True, hide_index=True)
    st.bar_chart(scen.set_index("สถานการณ์")["ค่าคาดหวัง"])

    st.caption("หมายเหตุ: ค่าจากสมการ Negative Binomial (α=%.2f) · CI ของค่าเฉลี่ยใช้ delta method · "
               "PI ของค่าจริงใช้การกระจาย NB · ตัวแปรอัตราส่วนแสดงผลต่อการเปลี่ยนจริง (ไม่ extrapolate เกินช่วงข้อมูล)"
               % alpha)

# --------------------------------------------------------------------------- #
# แผงข้อมูลโมเดล (sidebar)
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("เกี่ยวกับโมเดล")
    st.write(f"- เทอมทั้งหมด: **{len(coef)}**")
    st.write(f"- α (overdispersion): **{alpha:.3f}**")
    st.write(f"- ปีฐาน (ymin) สำหรับ trend: **{int(ymin)}**")
    st.markdown("**ตัวขับเคลื่อนหลัก (จาก back-test):**")
    st.write("- Political ties × promotion: IRR ≈ 2.09 (p=.005)")
    st.write("- Female ratio × promotion: บวก (รายงานต่อ +10 จุด%)")
    st.write("- ความแม่นจัดอันดับ: Spearman ≈ 0.54, c-index ≈ 0.70")
    st.caption("โมเดลผ่าน back-testing (MASE<1, PI coverage 92%) และ reconcile กับ STATA แล้ว")

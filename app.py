import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os

st.set_page_config(page_title="당뇨 위험도 예측", page_icon="🩺", layout="centered")

# ---------- 모델 로드 ----------
@st.cache_resource
def load_model():
    bundle = joblib.load("model.pkl")
    return bundle["model"], bundle["features"]

@st.cache_data
def load_metrics():
    if os.path.exists("metrics.json"):
        with open("metrics.json", encoding="utf-8") as f:
            return json.load(f)
    return None

model, features = load_model()
metrics = load_metrics()

st.title("🩺 당뇨병 위험도 예측 (교육·연구용 데모)")

if metrics and metrics.get("data_source") == "SYNTHETIC_DEMO":
    st.warning(
        "⚠ 현재 이 모델은 **가상(synthetic) 데이터**로 학습되었습니다. "
        "실제 KNHANES 데이터로 재학습하기 전까지는 참고용 데모일 뿐입니다.",
        icon="⚠️",
    )
elif metrics and metrics.get("data_source") == "REAL_KNHANES":
    st.success(
        f"✅ 질병관리청 국민건강영양조사(KNHANES) 2024년 실제 데이터 "
        f"{metrics['n_train'] + metrics['n_test']:,}명 분으로 학습된 모델입니다 "
        f"(19세 이상 성인, 당뇨 의사진단 여부 기준).",
        icon="✅",
    )

st.caption(
    "이 앱은 학교 동아리 개인보고서를 위한 교육·연구 목적의 프로토타입입니다. "
    "실제 의학적 진단이나 치료 판단에 사용해서는 안 되며, 결과는 참고용입니다. "
    "건강에 대한 우려가 있다면 반드시 의료 전문가와 상담하세요."
)

st.divider()

# ---------- 사용자 입력 ----------
st.subheader("입력 정보")
col1, col2 = st.columns(2)
with col1:
    age = st.slider("나이", 19, 90, 45)
    sex = st.radio("성별", ["남성", "여성"], horizontal=True)
    bmi = st.number_input("BMI (체질량지수)", 15.0, 45.0, 24.0, step=0.1)
    waist = st.number_input("허리둘레 (cm)", 50.0, 150.0, 85.0, step=0.5)
with col2:
    sbp = st.number_input("수축기 혈압 (mmHg)", 80, 220, 120)
    dbp = st.number_input("이완기 혈압 (mmHg)", 40, 140, 80)
    glucose = st.number_input("공복혈당 (mg/dL)", 60, 300, 95)

sex_code = 1 if sex == "남성" else 2

input_df = pd.DataFrame([{
    "age": age, "sex": sex_code, "bmi": bmi, "waist": waist,
    "sbp": sbp, "dbp": dbp, "fasting_glucose": glucose,
}])[features]

# ---------- 예측 ----------
if st.button("위험도 예측하기", type="primary", use_container_width=True):
    proba = model.predict_proba(input_df)[0, 1]
    st.divider()
    st.subheader("예측 결과")

    pct = proba * 100
    if pct < 20:
        level, color = "낮음", "green"
    elif pct < 50:
        level, color = "보통", "orange"
    else:
        level, color = "높음", "red"

    st.metric("예측 위험도", f"{pct:.1f}%", label_visibility="visible")
    st.markdown(f"위험 수준: :{color}[**{level}**]")
    st.progress(min(proba, 1.0))

    # ---------- 설명가능성 (Feature importance 기반 간이 XAI) ----------
    st.subheader("이 예측에 영향을 준 요인")
    importances = model.feature_importances_
    contrib = pd.DataFrame({
        "요인": ["나이", "성별", "BMI", "허리둘레", "수축기혈압", "이완기혈압", "공복혈당"],
        "모델 내 중요도": importances,
    }).sort_values("모델 내 중요도", ascending=False)
    st.bar_chart(contrib.set_index("요인"))
    st.caption(
        "※ 이 그래프는 모델 전체에서 각 요인이 갖는 평균적 중요도입니다 (개인별 SHAP 설명이 아닌 "
        "전역 중요도). 의료 AI의 설명가능성(XAI) 요구를 실습 수준에서 구현한 예시입니다."
    )

    st.info(
        "이 결과는 통계적 패턴 기반 추정치이며 의학적 진단이 아닙니다. "
        "실제 위험 평가는 전문의의 검사와 판단이 필요합니다."
    )

st.divider()
with st.expander("모델 성능 지표 (참고)"):
    if metrics:
        st.json(metrics)
    else:
        st.write("metrics.json이 없습니다. train_model.py를 먼저 실행하세요.")

with st.expander("데이터 출처 및 한계"):
    st.markdown("""
- 학습 데이터: 질병관리청 국민건강영양조사(KNHANES) 2024년 원시자료 (검진조사·건강설문조사·영양조사 통합, `hn24_all`)
- 대상: 만 19세 이상 성인 중 당뇨병 진단 문항에 유효 응답한 5,588명
- 목표변수: 당뇨병 의사진단 여부(DE1_dg), 입력변수: 나이·성별·BMI·허리둘레·혈압·공복혈당
- 한계:
    - 표본조사 데이터 기반 통계 모델로, 개인 임상 데이터(영상, 유전정보, 가족력 등) 미반영
    - 자기보고식 설문(의사진단 여부)에 의존해 실제 미진단 당뇨 환자는 포착하지 못할 수 있음
    - 클래스 불균형 보정을 위해 class_weight를 적용해 recall을 높였으나, 이는 precision(정밀도)과의
      trade-off이며 실제 임상 스크리닝 정책에서 어떤 지표를 우선할지는 정책적 판단이 필요한 지점
    - 표본 가중치(wt_* 변수)를 이번 버전에서는 적용하지 않아, 모집단 대표성을 엄밀히 반영하지 못함
- 목적: 고등학교 동아리 개인보고서 — 의료 AI 제도·규제 논의를 실습으로 보완하기 위한 프로토타입
    """)

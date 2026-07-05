"""
질병 위험도 예측 모델 학습 스크립트
------------------------------------
사용법:
1) 국민건강영양조사(KNHANES) 원시자료를 신청/다운로드 받아 CSV로 저장
   (knhanes.kdca.go.kr 에서 연구목적 신청)
2) 아래 COLUMN_MAP 을 실제 데이터의 변수명에 맞게 수정
3) python train_model.py --data your_knhanes_file.csv 실행
4) 학습된 모델(model.pkl)과 성능 리포트(metrics.json)가 생성됨

지금은 실제 데이터가 없는 상태이므로, --data 없이 실행하면
현실적인 분포를 흉내 낸 synthetic(가상) 데이터로 데모가 가능합니다.
※ synthetic 데이터로 학습한 모델은 절대 실제 서비스/보고서의 "성능 지표"로
   제시하면 안 됩니다. 반드시 실제 KNHANES 데이터로 교체 후 재학습하세요.
"""

import argparse
import json
import numpy as np
import pandas as pd
import pyreadstat
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
import joblib

# KNHANES 2024 (hn24_all) 실제 변수명 매핑 — 코드북으로 확인 완료
COLUMN_MAP = {
    "age": "age",              # 만 나이
    "sex": "sex",              # 성별 (1=남, 2=여)
    "bmi": "HE_BMI",           # 체질량지수
    "waist": "HE_wc",          # 허리둘레
    "sbp": "HE_sbp",           # 최종 수축기 혈압 (2,3차 평균)
    "dbp": "HE_dbp",           # 최종 이완기 혈압 (2,3차 평균)
    "fasting_glucose": "HE_glu",  # 공복혈당
    "target": "DE1_dg",        # 당뇨병 의사진단 여부 (0=아니오,1=예,8=19세미만 비대상,9=모름)
}

FEATURES = ["age", "sex", "bmi", "waist", "sbp", "dbp", "fasting_glucose"]


def make_synthetic_data(n=3000, seed=42):
    """실제 데이터 도착 전 파이프라인 테스트용 가상 데이터"""
    rng = np.random.default_rng(seed)
    age = rng.integers(19, 80, n)
    sex = rng.integers(1, 3, n)
    bmi = rng.normal(24, 3.5, n).clip(15, 40)
    waist = bmi * 3.1 + rng.normal(0, 4, n)
    sbp = 100 + age * 0.4 + (bmi - 22) * 1.5 + rng.normal(0, 8, n)
    dbp = 65 + age * 0.15 + (bmi - 22) * 0.8 + rng.normal(0, 6, n)
    glucose = 85 + (bmi - 22) * 1.8 + age * 0.25 + rng.normal(0, 10, n)

    risk_score = (
        0.04 * age + 0.25 * (bmi - 22) + 0.015 * (waist - 80)
        + 0.05 * (glucose - 90) + rng.normal(0, 3, n)
    )
    prob = 1 / (1 + np.exp(-(risk_score - 6) / 3))
    target = (rng.random(n) < prob).astype(int)

    return pd.DataFrame({
        "age": age, "sex": sex, "bmi": bmi, "waist": waist,
        "sbp": sbp, "dbp": dbp, "fasting_glucose": glucose,
        "target": target,
    })


def load_real_data(path):
    """CSV 또는 SAS7BDAT(KNHANES 원본) 파일을 모두 지원"""
    if path.endswith(".sas7bdat"):
        df, _ = pyreadstat.read_sas7bdat(path)
    else:
        df = pd.read_csv(path)

    rename = {v: k for k, v in COLUMN_MAP.items()}
    df = df.rename(columns=rename)

    # 19세 미만은 당뇨 진단 문항 비대상(8)이므로 성인만 사용
    df = df[df["age"] >= 19]
    # target: 0=아니오, 1=예만 사용 (8=비대상, 9=모름 제외)
    df = df[df["target"].isin([0, 1])]

    df = df[FEATURES + ["target"]].dropna()
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=None,
                         help="KNHANES CSV 파일 경로 (없으면 synthetic 데이터 사용)")
    args = parser.parse_args()

    if args.data:
        df = load_real_data(args.data)
        print(f"실제 데이터 {len(df)}건 로드 완료")
    else:
        df = make_synthetic_data()
        print("⚠ synthetic(가상) 데이터로 학습합니다. 보고서용 결과로 쓰지 마세요.")

    X = df[FEATURES]
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200, max_depth=6, min_samples_leaf=10, random_state=42,
        class_weight="balanced",  # 당뇨 비유병자가 훨씬 많은 불균형 데이터 보정
    )
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    pred = model.predict(X_test)

    metrics = {
        "auc": round(roc_auc_score(y_test, proba), 3),
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "precision": round(precision_score(y_test, pred), 3),
        "recall": round(recall_score(y_test, pred), 3),
        "f1": round(f1_score(y_test, pred), 3),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "data_source": "REAL_KNHANES" if args.data else "SYNTHETIC_DEMO",
    }

    joblib.dump({"model": model, "features": FEATURES}, "model.pkl")
    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("model.pkl, metrics.json 저장 완료")


if __name__ == "__main__":
    main()

# 당뇨 위험도 예측 앱 (교육·연구용 프로토타입)

AI융합 동아리 개인보고서용 프로젝트입니다. 국민건강영양조사(KNHANES) 데이터를 활용해
당뇨병 위험도를 예측하는 간단한 웹앱을 Streamlit으로 구현했습니다.

## 실행 방법

```bash
pip install -r requirements.txt
python train_model.py        # synthetic 데이터로 model.pkl 생성 (실제 데이터 도착 전 테스트용)
streamlit run app.py
```

## 실제 KNHANES 2024 데이터 적용 완료

이미 질병관리청 국민건강영양조사 2024년 통합 원시자료(`hn24_all.sas7bdat`, 검진조사·건강설문조사·
영양조사 통합)로 재학습을 마쳤습니다. `.sas7bdat` 파일을 바로 읽도록 `train_model.py`가
`pyreadstat`을 사용하도록 되어 있습니다.

- 대상: 만 19세 이상 성인, 당뇨 진단 문항 유효 응답자 5,588명
- 성능: AUC 0.909 / Accuracy 0.852 / Recall 0.838 (metrics.json 참고)
- 재현하려면:
  ```bash
  python train_model.py --data hn24_all.sas7bdat
  ```

다른 연도 데이터로 교체하려면 코드북을 확인해 `train_model.py`의 `COLUMN_MAP`
변수명만 수정하면 됩니다 (연도마다 변수명이 소폭 다를 수 있음).

## 배포

이전에 SmartMatch AI 프로젝트에서 하셨던 것처럼 GitHub에 올린 뒤
Streamlit Community Cloud(share.streamlit.io)에 연결하면 무료로 배포할 수 있습니다.

## 보고서 연결 포인트

- **XAI(설명가능한 AI)**: 앱의 "이 예측에 영향을 준 요인" 섹션이
  현재 논의되는 의료 AI 설명가능성 요구를 실습 수준에서 구현한 사례입니다.
- **데이터 접근성 병목**: KNHANES 신청·승인 과정에서 겪은 절차와 소요 시간을
  기록해두면, "데이터는 있지만 활용까지 시간이 걸린다"는 제도적 문제의
  1차 사례(실증 자료)로 쓸 수 있습니다.
- **참고용 고지 원칙**: 앱 전체에 "진단이 아닌 참고용"이라는 문구를 반복
  배치한 것은 실제 정책 논의에서 나온 "AI 생성 건강정보는 참고용임을
  명확히 고지"하는 방향과 같은 설계입니다.
- **한계 명시**: synthetic 데이터로 학습된 상태에서는 성능 지표를
  절대 실제 결과인 것처럼 보고서에 쓰지 마세요. 반드시 실제 데이터로
  재학습한 지표만 사용하세요.

# Henry Hub 천연가스 가격 예측

**Elastic Net 기반 향후 3개월 가격 예측 모델**

![Python](https://img.shields.io/badge/Python-3.x-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ElasticNet-orange) ![R²](https://img.shields.io/badge/R²-0.77-green) ![MAPE](https://img.shields.io/badge/MAPE-15.12%25-yellow)

---

## 프로젝트 개요

경제 지표, 시장 가격, 기후 데이터 등 114개 변수를 활용해 Henry Hub 천연가스 현물 가격의 향후 3개월 추세를 예측한 프로젝트.

단순히 성능을 높이는 것에 집중하기보다, **누수 검증 → 변수 선택 → 모델 비교 → 한계 명시**까지 분석의 엄밀성을 중심으로 진행했다.

---

## 데이터

| 항목 | 내용 |
|---|---|
| 학습 데이터 | 2003-12 ~ 2020-08 (204행) |
| 테스트 데이터 | 2020-09 ~ 2024-08 (48행) |
| 변수 수 | 114개 (경제지표, 시장가격, 기후 등) |
| 목표 변수 | Henry Hub 천연가스 현물 가격 |
| 예측 목표 | 향후 3개월 (pred_1, pred_2, pred_3) |

---

## 분석 흐름

### 1. EDA
- 결측률 100% 변수 제거, 최근 데이터만 존재하는 변수 유지 판단
- 1차 차분 + 0.95 quantile threshold로 급등락 변곡점 탐지
- ACF 분석으로 강한 자기상관 확인 → lag 변수 추가 근거 확보

### 2. 전처리 및 Feature Engineering
- ffill → bfill 순으로 결측 처리 (204행의 적은 데이터에서 행 손실 최소화)
- lag1, month 파생변수 생성
- train/test 동일 함수(make_features)로 처리하여 일관성 유지

### 3. 누수 검증
- BCOMCL(상관 0.88), BCOMNG(상관 0.73) 누수 의심 → 제거 후 재학습
- MAPE 소폭(1%) 변화, 변수 수 7개 → 50개로 증가
- 두 변수가 다른 변수들의 정보를 압축 대표하고 있었음을 확인
- **누수가 아닌 경제적 동행성으로 판단, 최종 모델에 유지**

### 4. 변수 선택 (Elastic Net CV)
- StandardScaler → ElasticNetCV Pipeline
- TimeSeriesSplit (n_splits=5, test_size=3) — 예측 목표 3개월에 맞춤
- l1_ratio [0.1, 0.3, 0.5, 0.7, 0.9] CV 탐색
- **114개 → 7개 핵심 변수 선택**

| 변수 | 계수 | 설명 |
|---|---|---|
| lag1 | 1.46 | 이전 달 가격 (자기상관) |
| BCOMCL_INDX | 0.36 | WTI 원유 지수 |
| BCOMNG_INDX | 0.29 | 천연가스 선물 지수 |
| PPI_Mining_Sector_USA | 0.07 | 광업 생산자 물가 |
| Kilian_Global_Economy_Index | 0.05 | 글로벌 실물 경기 |
| CLI_Comp_Share_Prices_USA | 0.04 | 미국 주가 선행지표 |
| Natural_Gas_Imports_From_Canada | 0.002 | 캐나다 수입량 |

### 5. 모델 비교

| 모델 | MAPE | R² | 비고 |
|---|---|---|---|
| **Baseline V1 (lag1)** | **15.12%** | **0.7734** | ✅ 최종 선택 |
| Baseline V2 (lag1~3) | ~15% | ~0.77 | lag3 제거됨, 성능 유사 |
| 누수 검증 (BCOMCL·BCOMNG 제거) | ~16% | ~0.74 | 변수 수 증가 |
| Feature Eng V1 (VIX 추가) | ~15% | ~0.77 | VIX 제거됨 |
| Feature Eng V2 (ISM PMI 추가) | ~15% | ~0.77 | PMI 제거됨 |
| XGBoost | 17.84% | 0.59 | 선형모델 대비 성능 저하 |

> 학습 데이터 204행의 제약 하에서 복잡한 모델보다 단순한 선형모델이 유리함을 실험으로 확인.

---

## 최종 예측 결과

예측 방식: **Recursive Forecasting** — pred_1 예측 후 순차적으로 lag1에 대입하여 pred_2, pred_3 예측

| | pred_1 (2024-08) | pred_2 (2024-09) | pred_3 (2024-10) |
|---|---|---|---|
| 예측값 | $2.97 | $3.06 | $3.12 |

---

## 모델 한계

- **지정학 충격 과소 예측**: 러-우 전쟁 등 외생 충격은 데이터 기반 모델의 구조적 한계
- **미래 변수 고정**: pred_2·3 예측 시 lag1 외 나머지 변수는 직전 값 고정 사용 → 오차 누적 가능성 (단, 3개월 단기라 실제 발산 없음)
- **향후 개선**: Direct Forecasting 적용 시 오차 누적 문제 개선 가능, 데이터 충분 시 SHAP 기반 트리 모델 적용 고려

---

## 사용 기술

`Python` `pandas` `scikit-learn` `XGBoost` `statsmodels` `matplotlib`

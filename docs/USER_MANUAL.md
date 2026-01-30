# ITS 예측유지보수 POC 시스템 - 사용자 매뉴얼

## 목차
1. [시스템 개요](#1-시스템-개요)
2. [설치 방법](#2-설치-방법)
3. [데이터셋 설명](#3-데이터셋-설명)
4. [실행 방법](#4-실행-방법)
5. [모델 설명](#5-모델-설명)
6. [출력 결과 해석](#6-출력-결과-해석)
7. [교체 우선순위 리스트 활용](#7-교체-우선순위-리스트-활용)
8. [실제 ITS 데이터 적용 가이드](#8-실제-its-데이터-적용-가이드)
9. [문제 해결 가이드](#9-문제-해결-가이드)

---

## 1. 시스템 개요

### 1.1 목적

ITS 예측유지보수 POC 시스템은 서버/보드 등의 ITS 장비 운영 상태를 실시간으로 모니터링하고, 머신러닝 모델을 활용하여 다음을 예측합니다:

- **고장 가능성 예측**: 향후 장비가 고장날 확률
- **잔여 수명(RUL) 예측**: 장비가 사용 가능한 예상 시간/사이클
- **생존 분석**: 특정 시간 경과 후 장비 생존 확률
- **교체 우선순위**: 교체가 필요한 장비 순위 결정

이를 통해 **예방적 유지보수**를 수행하여 장비 다운타임을 최소화하고 운영 비용을 절감할 수 있습니다.

### 1.2 핵심 기능

| 기능 | 설명 | 모델 |
|------|------|------|
| **고장 예측** | 이진 분류: 고장/정상 | Random Forest + XGBoost |
| **RUL 예측** | 잔여 수명 예측 (시간/사이클) | LSTM (시계열) |
| **생존 분석** | 시간대별 생존 확률 | WTTE-RNN, DeepHit |
| **우선순위 결정** | 교체 대상 장비 순위 | 앙상블 방법 |

### 1.3 적용 시나리오

```
장비 상태 수집 → 데이터 전처리 → 모델 예측 → 우선순위 생성 → 유지보수 계획 수립
     ↓                ↓             ↓           ↓              ↓
SMART 속성    정규화/스케일링   고장률/RUL  위험도 점수   교체 대상 선정
온도/시간    특성 공학          예측       우선순위       비용 최적화
```

---

## 2. 설치 방법

### 2.1 사전 요구사항

- **Python 3.10+**
- **pip 또는 conda** (패키지 관리자)
- **2GB 이상의 디스크 공간** (데이터셋 포함)
- **4GB 이상의 RAM** (권장)

### 2.2 설치 단계

#### Step 1: 저장소 클론 또는 다운로드

```bash
# GitHub에서 클론 (예시)
git clone https://github.com/your-org/its_maintenance.git
cd its_maintenance
```

#### Step 2: Python 가상환경 생성 (권장)

```bash
# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate

# Windows
python -m venv .venv
.venv\Scripts\activate
```

#### Step 3: 의존성 설치

```bash
# 프로젝트 디렉토리에서 실행
pip install -r requirements.txt
```

설치할 주요 패키지:
- **scikit-learn**: 머신러닝 기본 알고리즘
- **xgboost**: XGBoost 모델
- **tensorflow**: LSTM 및 신경망 모델
- **lifelines**: 생존 분석 지표
- **pandas/numpy**: 데이터 처리
- **matplotlib/seaborn**: 시각화

#### Step 4: 설치 확인

```bash
# Python 인터프리터에서 확인
python -c "import its_maintenance; print('설치 완료!')"
```

### 2.3 (선택) GPU 가속화 설정

RUL/생존 모델 학습을 CPU보다 빠르게 실행할 수 있습니다:

```bash
# CUDA 지원 TensorFlow 설치
pip install tensorflow[and-cuda]

# NVIDIA GPU 확인
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

---

## 3. 데이터셋 설명

### 3.1 지원하는 공개 데이터셋

시스템은 3가지 공개 데이터셋을 지원합니다. 각각 ITS 장비의 상태 정보로 매핑됩니다.

#### 3.1.1 Backblaze Hard Drive Stats (권장) ★

**특징**: ITS 서버/보드 데이터와 **가장 유사**

```
데이터 특성:
- 샘플 수: ~290K/일 (매일 업데이트)
- 고장률: ~2-3%
- 특징: SMART 속성 (온도, 에러, 타임아웃 등)
- 유형: 실제 서버/NAS 운영 데이터
```

**ITS 장비와의 매핑**:

| Backblaze SMART | ITS 장비 특성 | 의미 |
|---|---|---|
| SMART 194 (Raw) | 함체온도 | 드라이브 온도 → 장비 내부 온도 |
| SMART 9 (Raw) | 운영시간 | 전원 켜진 시간 → 누적 운영시간 |
| SMART 5 (Raw) | 에러 카운트 | 재할당 섹터 → 하드웨어 결함 |
| SMART 187 (Raw) | 통신 상태 | 수정 불가 에러 → 심각 에러 |
| SMART 188 (Raw) | 전원 상태 | 커맨드 타임아웃 → 통신 끊김 |
| SMART 197 (Raw) | 불량 상태 | 보류 섹터 → 잠재 장애 |

**다운로드 방법**:

```bash
# 공식 웹사이트에서 다운로드
# https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data

# 다운로드한 CSV 파일을 여기 배치:
data/raw/data_Q3_2024/  # (또는 최신 분기)
```

#### 3.1.2 NASA CMAPSS Turbofan Dataset

**특징**: 시계열 기반 RUL 예측용

```
데이터 특성:
- 엔진 시뮬레이션 데이터
- 4가지 운영 조건 (FD001~FD004)
- 21개의 센서 측정값
- RUL: 1~356 사이클
```

**ITS 장비와의 매핑**:

| 센서 | ITS 장비 특성 | 설명 |
|------|---|---|
| s2, s3, s4 | 내부/제어기/함체온도 | 압축기 및 터빈 출구 온도 |
| s8, s9 | Fan/Core 속도 | 물리적 및 보정 속도 |
| s11, s12 | 전원 상태/전력소비 | 정압 및 연료 흐름 |

**데이터 위치**:

```
data/raw/6. Turbofan Engine Degradation Simulation Data Set/
  ├── train_FD001.txt
  ├── test_FD001.txt
  ├── RUL_FD001.txt
  └── ... (FD002, FD003, FD004)
```

#### 3.1.3 AI4I 2020 Predictive Maintenance Dataset

**특징**: 실제 기계 가공 시뮬레이션

```
데이터 특성:
- UCI Machine Learning Repository 제공
- 고장 유형: 5가지 (도구마모, 열소산, 전력, 과변형, 랜덤)
- 특징: 온도, RPM, 토크, 도구마모
```

**위치**: `data/raw/ai4i2020.csv`

### 3.2 데이터 특성

모든 데이터셋의 공통 특징 추출:

```python
# 주요 특징 (10개)
- cabinet_temperature      # 함체온도 (°C)
- controller_temperature   # 제어기온도 (°C)
- fan_speed               # Fan 속도 (0-100%)
- power_load              # 전력 부하 (0-100%)
- operating_hours         # 누적 운영시간 (시간)
- fan_status              # Fan 상태 (0=이상, 1=정상)
- power_status            # 전원 상태 (0=이상, 1=정상)
- comm_status             # 통신 상태 (0=이상, 1=정상)
- door_status             # Door 상태 (0=정상, 1=열림)
- error_count             # 에러 카운트 (개수)
```

### 3.3 클래스 불균형 처리

실제 장비 고장은 **드물게 발생**하므로 데이터 불균형이 존재합니다:

```
Backblaze HDD:   고장률 ~2-3%   (정상:고장 = 97:3)
AI4I:            고장률 ~3.4%   (정상:고장 = 97:3)
```

모델은 이를 자동으로 처리합니다:

- **Random Forest**: `class_weight='balanced'`
- **XGBoost**: `scale_pos_weight` 자동 계산
- **LSTM**: 가중치 조정 손실함수

---

## 4. 실행 방법

### 4.1 기본 실행 (추천)

전체 POC 파이프라인을 한 번에 실행합니다:

```bash
# 프로젝트 루트에서 실행
python scripts/run_poc.py
```

**실행 흐름**:

```
[1/8] 데이터셋 로드
[2/8] 고장 예측 모델 학습 (Random Forest + XGBoost)
[3/8] RUL 예측 모델 학습 (LSTM)
[4/8] 모델 성능 평가
[5/8] WTTE-RNN 생존 분석 학습
[6/8] DeepHit 생존 분석 학습
[7/8] 교체 우선순위 생성
[8/8] 시각화 및 결과 저장
```

**소요 시간**: 3-5분 (GPU 있으면 1-2분)

**출력 예시**:

```
============================================================
ITS Predictive Maintenance POC
Using Real Public Datasets
============================================================

[1/8] Loading real datasets...
      Loading Backblaze Hard Drive Stats for failure prediction...
      → 10000 samples, Failure rate: 2.80%
      → Equipment models: 8 types

[2/8] Training failure prediction models (Backblaze data)...
      Training Random Forest... done
      Training XGBoost... done

[4/8] Evaluating models...
      [Failure Model - Backblaze HDD Data]
      Accuracy: 0.975
      Precision: 0.823
      Recall: 0.756
      F1 Score: 0.788
      AUC-ROC: 0.923

[7/8] Generating Replacement Priority List...
      Top 10 equipment needing replacement:
      Rank   Equipment    Risk       Pred RUL (hrs)  Priority
      ---------------------------------------------------------------
      1      HDD-0042     0.892      12.5            0.823
      2      HDD-0156     0.876      18.2            0.812
      ...
```

### 4.2 개별 모듈 실행

필요한 부분만 선택적으로 실행할 수도 있습니다:

#### 4.2.1 데이터 로드만 실행

```python
from its_maintenance.data import load_backblaze_data

# Backblaze 데이터 로드
df = load_backblaze_data(sample_size=5000)
print(df.head())
print(df.describe())
```

#### 4.2.2 고장 예측 모델만 학습

```python
from its_maintenance.data import load_backblaze_data, prepare_failure_data
from its_maintenance.failure_model import train_rf_model, train_xgb_model, ensemble_predict
from its_maintenance.evaluate import evaluate_failure_model

# 데이터 준비
df = load_backblaze_data()
X_train, X_test, y_train, y_test, feature_names = prepare_failure_data(df)

# 모델 학습
rf_model = train_rf_model(X_train, y_train)
xgb_model = train_xgb_model(X_train, y_train)

# 예측
y_pred, y_prob = ensemble_predict(rf_model, xgb_model, X_test)

# 평가
metrics = evaluate_failure_model(y_test, y_pred, y_prob)
print(f"Accuracy: {metrics['accuracy']:.3f}")
print(f"AUC-ROC: {metrics['auc_roc']:.3f}")
```

#### 4.2.3 RUL 예측 모델만 학습

```python
from its_maintenance.data import load_cmapss_data, prepare_rul_data
from its_maintenance.rul_model import build_lstm_model, train_lstm_model, predict_rul
from its_maintenance.evaluate import evaluate_rul_model

# 데이터 준비
train_df, test_df, rul_values = load_cmapss_data(subset='FD001')
X_train, X_test, y_train, y_test, sensor_names = prepare_rul_data(
    train_df, test_df, rul_values, sequence_length=30
)

# 모델 구축 및 학습
lstm_model = build_lstm_model(sequence_length=30, n_features=X_train.shape[2])
history = train_lstm_model(lstm_model, X_train, y_train, epochs=50)

# 예측 및 평가
y_pred_rul = predict_rul(lstm_model, X_test)
metrics = evaluate_rul_model(y_test, y_pred_rul)
print(f"RMSE: {metrics['rmse']:.1f} cycles")
print(f"R² Score: {metrics['r2']:.3f}")
```

#### 4.2.4 생존 분석 모델만 학습

```python
from its_maintenance.survival_model import train_wtte_rnn, predict_median_rul
from its_maintenance.survival_metrics import concordance_index

# WTTE-RNN 학습
wtte_model, history = train_wtte_rnn(
    X_train_survival, y_time_train, y_event_train,
    X_val=X_val, y_time_val=y_time_val, y_event_val=y_event_val,
    epochs=30
)

# 예측
median_rul = predict_median_rul(wtte_model, X_test_survival)

# 성능 평가 (C-index)
risk_scores = 1.0 / (median_rul + 1e-6)
c_index = concordance_index(y_time_test, y_event_test, risk_scores)
print(f"C-index: {c_index:.3f}")  # 0.7 이상이 좋음
```

### 4.3 다른 데이터셋 사용하기

기본적으로 Backblaze + NASA CMAPSS를 사용하지만, 다른 조합도 가능합니다:

```python
# scripts/run_poc.py 수정
from its_maintenance.data import load_ai4i_data

# Backblaze 대신 AI4I 사용
df = load_ai4i_data()  # Backblaze 대신 이것 사용
X_train, X_test, y_train, y_test, feature_names = prepare_failure_data(df)
```

또는 명령어로:

```bash
# 환경변수로 데이터셋 지정 (구현 필요)
DATA_SOURCE=ai4i python scripts/run_poc.py
```

---

## 5. 모델 설명

### 5.1 고장 예측 모델 (Failure Prediction)

**목표**: 향후 30일 내 장비 고장 확률 예측

#### 5.1.1 Random Forest (RF)

**작동 원리**:
- 여러 개의 결정 나무를 앙상블로 조합
- 각 나무는 무작위로 샘플링된 데이터로 학습
- 최종 예측은 모든 나무의 투표 결과

**장점**:
- 선형 관계 없음 (비선형 패턴 학습 가능)
- 특성 중요도 제공
- 과적합에 강함
- 해석이 비교적 쉬움

**단점**:
- 데이터 불균형에 민감 (처리함)
- 학습 시간 증가 가능

**파라미터**:
```python
RandomForestClassifier(
    n_estimators=100,         # 나무 개수
    class_weight='balanced',  # 불균형 데이터 처리
    random_state=42           # 재현성
)
```

#### 5.1.2 XGBoost (eXtreme Gradient Boosting)

**작동 원리**:
- 순차적 나무 앙상블 (각 나무가 이전 오류 보정)
- 경사 부스팅을 통한 최적화
- 규제항으로 과적합 방지

**장점**:
- 매우 높은 정확도
- 특성 중요도 제공
- 불균형 데이터 처리 우수 (`scale_pos_weight`)
- 병렬 처리로 빠른 학습

**단점**:
- 파라미터 조정 복잡
- 모델 해석이 어려움

**파라미터**:
```python
XGBClassifier(
    n_estimators=100,           # 부스팅 라운드
    scale_pos_weight=ratio,     # 클래스 불균형 보정
    random_state=42,
    eval_metric='logloss'       # 평가 지표
)
```

#### 5.1.3 앙상블 예측

**전략**: 두 모델의 예측 확률을 **평균**

```python
# RF와 XGB의 예측 확률을 평균
rf_prob = rf_model.predict_proba(X)[:, 1]
xgb_prob = xgb_model.predict_proba(X)[:, 1]
ensemble_prob = (rf_prob + xgb_prob) / 2

# 0.5 이상이면 고장 위험
prediction = (ensemble_prob >= 0.5).astype(int)
```

### 5.2 RUL 예측 모델 (Remaining Useful Life)

**목표**: 장비의 남은 사용 가능 시간/사이클 예측

#### 5.2.1 LSTM (Long Short-Term Memory)

**작동 원리**:
- 순환 신경망(RNN)의 한 종류
- 장시간 의존성 학습 가능
- 시계열 데이터 예측에 최적화

**구조**:
```
입력 (시퀀스) → LSTM 64 → Dropout → LSTM 32 → Dropout → Dense 1 → 출력 (RUL 값)
              [정보 흐름 유지]     [과적합 방지]                      [회귀]
```

**특징**:
- 기억 셀(Memory Cell)로 정보 유지
- 게이트(Gate)로 정보 흐름 조절
  - **입력 게이트**: 새로운 정보 수용 정도
  - **망각 게이트**: 이전 정보 유지 정도
  - **출력 게이트**: 셀 상태 외부 노출 정도

**시퀀스 예시**:
```
입력: [센서1_t, 센서2_t, ..., 센서14_t]가 30 timestep 연속
      예: 마지막 30일의 센서 데이터

출력: 예상 RUL = 125 사이클
```

**파라미터**:
```python
LSTM(
    units=64,              # 셀 개수 (정보 용량)
    input_shape=(seq_len, n_features),
    return_sequences=True  # 다음 LSTM으로 시퀀스 전달
)
```

#### 5.2.2 학습 설정

```python
# 손실함수: 평균 제곱 오차 (MSE)
# - 큰 오차에 더 많은 페널티 부여
loss = 'mse'

# 최적화: Adam
# - 적응형 학습률로 빠른 수렴

# Early Stopping
# - val_loss가 10 에포크 동안 개선 안 되면 학습 중지
# - 과적합 방지

# 손실 함수: MSE = (예측값 - 실제값)² 평균
```

### 5.3 생존 분석 모델 (Survival Analysis)

생존 분석은 **사건 발생까지의 시간**을 모델링합니다.

#### 5.3.1 WTTE-RNN (Weibull Time To Event with RNN)

**개념**:
- 각 시점에서 Weibull 분포의 파라미터 예측
- Weibull: 신뢰성 공학에서 장비 수명 분포로 자주 사용

**장점**:
- 시계열 정보 활용
- 확률적 예측 (단순 점 추정이 아님)
- 검열된 데이터 처리 가능

**검열(Censoring)**:
```
예시 1: 장비가 1000시간 후 고장 → 관측된 시간 = 1000, 이벤트 = 1
예시 2: 장비가 살아있음 (2000시간 경과) → 관측된 시간 = 2000, 이벤트 = 0
       (실제 고장 시간은 2000시간 이후이므로 알 수 없음)
```

**학습 과정**:
```python
# 입력: (배치, 시퀀스_길이, 특성)
# 예: (32, 10, 13) = 32개 장비, 10일 기록, 13개 센서

# 출력: Weibull 파라미터 (k, λ)
# k > 1: 초기 고장 많음 (배수)
# k = 1: 일정한 고장률 (지수분포)
# k < 1: 마모 고장 증가 (감마)
```

#### 5.3.2 DeepHit (Deep Learning for Competing Risks)

**특징**:
- 심층 신경망 기반 생존 분석
- 시간을 이산화하여 시간대별 위험 예측
- 비모수적(가정이 적음)

**구조**:
```
입력 특성 → Dense 128 → Dense 64 → Dense 32
         ↓
    로짓 계층 (시간 구간별)
         ↓
    누적 위험 함수 → 생존 함수
```

**장점**:
- 더 복잡한 비선형 관계 학습 가능
- 시간 구간별 위험도 추정
- 경쟁하는 사건(Competing Risks) 처리 가능

### 5.4 모델 선택 가이드

| 상황 | 권장 모델 | 이유 |
|------|----------|------|
| 고장 여부만 판단 | RF + XGBoost | 빠르고 정확, 해석 용이 |
| 정확한 RUL 필요 | LSTM | 시계열 의존성 학습 |
| 불확실성 정량화 | WTTE-RNN | 확률 분포 제공 |
| 복잡한 패턴 | DeepHit | 비선형 관계 학습 |
| 모든 정보 활용 | 앙상블 | 여러 관점 결합 |

---

## 6. 출력 결과 해석

### 6.1 출력 디렉토리 구조

```
its_maintenance/
├── outputs/
│   ├── failure_results.png         # 고장 예측 혼동 행렬, ROC 곡선
│   ├── rul_results.png             # RUL 예측 결과 시각화
│   ├── feature_importance.png      # 특성 중요도 그래프
│   └── ...
```

### 6.2 고장 예측 모델 결과 해석

#### 6.2.1 성능 지표

```
Accuracy: 0.975    (정확도)
    ↓
전체 예측 중 맞은 비율
(올바르게 분류된 장비 / 전체 장비)

Precision: 0.823   (정밀도)
    ↓
"고장"으로 예측한 것 중 실제 고장난 비율
("고장 예측 맞음" / "고장으로 예측한 것")
    의미: 거짓 경보(False Alarm)가 적음
    높을수록: 예측이 신뢰할 수 있음

Recall: 0.756      (재현율)
    ↓
실제 고장난 것 중 몇 개를 찾았는가
("고장 예측 맞음" / "실제 고장난 것")
    의미: 놓친 고장(False Negative)이 적음
    높을수록: 예측 누락이 적음

F1 Score: 0.788    (조화평균)
    ↓
Precision과 Recall의 균형
    F1 = 2 * (Precision * Recall) / (Precision + Recall)
    0.8 이상: 우수 / 0.6~0.8: 양호 / 0.5 미만: 미흡

AUC-ROC: 0.923     (곡선 아래 면적)
    ↓
0.5 = 랜덤 예측
0.7 = 양호
0.8 = 우수
0.9 = 매우 우수
1.0 = 완벽
```

#### 6.2.2 혼동 행렬 (Confusion Matrix)

```
실제\예측    정상(0)    고장(1)
정상(0)    TN=8423    FP=114    (Type I 오류: 거짓 경보)
고장(1)    FN=42      TP=171    (Type II 오류: 놓친 고장)

의미 해석:
- TN (True Negative): 정상으로 예측, 실제 정상 ✓
- FP (False Positive): 고장으로 예측, 실제 정상 (거짓 경보)
- FN (False Negative): 정상으로 예측, 실제 고장 (위험!)
- TP (True Positive): 고장으로 예측, 실제 고장 ✓
```

#### 6.2.3 ROC 곡선

```
y축: 재현율 (TPR) = TP / (TP + FN)
x축: 거짓 양성률 (FPR) = FP / (FP + TN)

해석:
- 곡선이 왼쪽 위에 가까울수록: 모델이 우수
- 대각선: 랜덤 모델 (AUC = 0.5)
- 왼쪽 위 모서리: 완벽한 모델 (AUC = 1.0)

임계값 조정 가능:
- 임계값 높임 (> 0.7): 보수적 (거짓 경보 ↓, 놓친 고장 ↑)
- 임계값 낮춤 (< 0.3): 공격적 (거짓 경보 ↑, 놓친 고장 ↓)
```

### 6.3 RUL 예측 결과 해석

#### 6.3.1 성능 지표

```
RMSE: 25.3 cycles    (평균 제곱근 오차)
    ↓
예측 오차의 평균 (오차에 더 큰 가중치)
    예: 실제 100 사이클, 예측 75 사이클 → 오차 25

MAE: 18.5 cycles    (평균 절대 오차)
    ↓
예측 오차의 평균 (선형적)
    예: 평균적으로 18.5 사이클 벗어남

R² Score: 0.876     (결정 계수)
    ↓
모델이 설명하는 분산의 비율
    0.9 이상: 매우 우수
    0.8~0.9: 우수
    0.5~0.8: 양호
    0.5 미만: 미흡
    음수: 모델이 평균보다 못함

MAPE: 14.2%         (평균 절대 백분율 오차)
    ↓
상대적 오차율 (백분율)
    예: 평균적으로 실제값의 14% 정도 벗어남
    10% 이하: 우수 / 10~20%: 양호 / 20% 초과: 개선 필요
```

#### 6.3.2 예측 분포 확인

```python
# 예측값이 실제값과 어떻게 분포하는지 보기
import matplotlib.pyplot as plt

plt.scatter(y_test_seq, y_pred_rul, alpha=0.5)
plt.plot([y_test_seq.min(), y_test_seq.max()],
         [y_test_seq.min(), y_test_seq.max()],
         'r--', label='Perfect prediction')
plt.xlabel('Actual RUL')
plt.ylabel('Predicted RUL')
plt.legend()
plt.show()

# 해석:
# - 빨간 대각선에 가까울수록 정확함
# - 점들이 흩어져 있으면 불안정
# - 작은 RUL 값 과소예측: 마모 고장 패턴
```

### 6.4 생존 분석 결과 해석

#### 6.4.1 C-Index (Concordance Index)

```
범위: 0~1
0.5: 랜덤 (동전 던지기 수준)
0.7 이상: 양호
0.8 이상: 우수
1.0: 완벽

의미:
"무작위로 선택한 장비 쌍에서,
 모델이 어느 것이 먼저 고장날지
 정확히 예측할 확률"

예시:
C = 0.82 → 82% 확률로 정확히 순서 예측
        (18%은 오답, 0.5 기준으로는 32% 향상)
```

#### 6.4.2 생존 곡선

```python
# WTTE-RNN 또는 DeepHit의 생존 함수
import numpy as np
import matplotlib.pyplot as plt

time_points = np.linspace(0, 10000, 100)  # 0~10000시간
survival_probs = predict_survival_curve(model, X_test, time_points)

plt.plot(time_points, survival_probs.mean(axis=0), label='Median survival')
plt.fill_between(time_points,
                 np.percentile(survival_probs, 5, axis=0),
                 np.percentile(survival_probs, 95, axis=0),
                 alpha=0.3, label='90% CI')
plt.xlabel('Operating Hours')
plt.ylabel('Survival Probability')
plt.legend()
plt.show()

# 해석:
# - 3000시간: 95% 장비가 살아있음 (5% 고장)
# - 5000시간: 70% 장비가 살아있음 (30% 고장)
# - 8000시간: 40% 장비가 살아있음 (60% 고장)
```

#### 6.4.3 시간대별 위험도 (Time-Dependent AUC)

```
위험도 시간대: 25%, 50%, 75% 백분위수

예:
  At 1000 hours: 0.81 AUC  (분류 능력 우수)
  At 3000 hours: 0.78 AUC  (분류 능력 양호)
  At 5000 hours: 0.71 AUC  (분류 능력 보통)

해석:
- 초기 단계(1000h)에서 고장 예측이 더 정확
- 시간 경과에 따라 불확실성 증가 (정상 현상)
```

### 6.5 특성 중요도 해석

```
고장 예측 모델의 특성 중요도:

operating_hours: 0.28    (28%)
├─ 가장 중요한 특성
└─ 운영 시간이 길수록 고장률 증가

cabinet_temperature: 0.22 (22%)
├─ 두 번째로 중요
└─ 온도가 높으면 고장 가능성 증가

error_count: 0.19        (19%)
controller_temperature: 0.15
power_status: 0.08
fan_speed: 0.08
...

활용:
1. 모니터링 우선순위 설정
   → operating_hours와 온도 중점 감시

2. 예보 신뢰도 평가
   → 중요 특성이 이상값이면 신뢰도 높음

3. 데이터 수집 최적화
   → 불필요한 센서 제거 가능
```

### 6.6 출력 파일 분석

#### failure_results.png

```
3개 패널:

[좌] 혼동 행렬 히트맵
    TN과 TP 값이 크면 우수 (대각선)

[중] ROC 곡선 및 AUC
    곡선이 왼쪽 위에 가깝고 AUC > 0.9 우수

[우] 정밀도-재현율 곡선
    곡선이 왼쪽 위에 가깝고 F1 > 0.8 우수
```

#### rul_results.png

```
2개 패널:

[좌] 산점도: 실제값 vs 예측값
    점들이 대각선에 가깝고 R² > 0.8 우수

[우] 잔차(Residual) 분포
    정규분포(종 모양)이면 모델이 올바름
    한쪽으로 치우침: 체계적 오차 존재
```

#### feature_importance.png

```
수평 막대 그래프:

상위 10개 특성만 표시
- operating_hours가 가장 길면 가장 중요
- 길이가 작아질수록 중요도 낮음

활용:
- Top 3: 반드시 모니터링
- Top 4-7: 주기적 모니터링
- 나머지: 선택적 모니터링
```

---

## 7. 교체 우선순위 리스트 활용

### 7.1 우선순위 리스트 생성 방식

```python
from its_maintenance.survival_metrics import create_replacement_priority

priority_df = create_replacement_priority(
    equipment_ids,           # 장비 ID 리스트
    risk_scores,            # DeepHit 모델의 위험도 점수
    predicted_rul,          # 예측된 RUL
    weights={
        'risk': 0.7,        # 위험도 비중 70%
        'rul': 0.3          # RUL 비중 30%
    }
)
```

**우선순위 점수 계산**:

```
우선순위 = 0.7 × (위험도) + 0.3 × (1 - RUL정규화)

예시:
장비 A: 위험도=0.9, RUL=10시간
  우선순위 = 0.7×0.9 + 0.3×(1-10/1000)
          = 0.63 + 0.3×0.99
          = 0.63 + 0.297
          = 0.927 ← 높음 (급히 교체)

장비 B: 위험도=0.3, RUL=500시간
  우선순위 = 0.7×0.3 + 0.3×(1-500/1000)
          = 0.21 + 0.3×0.5
          = 0.21 + 0.15
          = 0.36 ← 낮음 (여유 있음)
```

### 7.2 리스트 해석 및 활용

#### 7.2.1 출력 형식

```
Rank   Equipment    Risk     Pred RUL (hrs)  Priority   조치
─────────────────────────────────────────────────────────────
1      HDD-0042     0.892    12.5            0.823      즉시 교체
2      HDD-0156     0.876    18.2            0.812      3일 내
3      HDD-0203     0.834    24.5            0.781      1주 내
4      HDD-0567     0.756    45.3            0.712      2주 내
5      HDD-0891     0.612    120.0           0.532      1개월 내
...
100    HDD-4932     0.082    850.0           0.089      모니터링
```

**각 열 설명**:

| 열 | 설명 | 범위 | 해석 |
|---|---|---|---|
| Rank | 우선순위 순서 | 1 ~ N | 1위가 가장 긴급 |
| Equipment | 장비 ID | - | 교체 대상 명확 식별 |
| Risk | 위험도 점수 | 0.0 ~ 1.0 | 0.8 이상: 높음 |
| Pred RUL | 예상 잔여 시간 | 시간 단위 | RUL 시간 내 교체 권장 |
| Priority | 최종 우선순위 | 0.0 ~ 1.0 | 0.7 이상: 높음 |

#### 7.2.2 조치 기준

```
우선순위 범위    권장 조치            시간대
──────────────────────────────────────────
0.8 ~ 1.0        즉시 교체             당일 or 48시간 내
0.7 ~ 0.8        긴급 교체             3~7일 내
0.5 ~ 0.7        계획 교체             2~4주 내
0.3 ~ 0.5        모니터링              주단위 점검
0.0 ~ 0.3        정상 운영             월단위 점검
```

### 7.3 실제 활용 시나리오

#### 시나리오 1: 교체 일정 계획

```
월요일 아침:
1. 우선순위 리스트 생성
2. 우선순위 > 0.8인 장비 파악 → 3대
3. 재고 확인 → 2대 재고 있음
4. 조달 → 1대 긴급 주문
5. 화요일 교체 일정 예약

수요일 10:00:
- HDD-0042 교체 완료
- HDD-0156 교체 완료
- HDD-0203 주문 대기

금요일:
- HDD-0203 도착 → 토요일 교체
```

#### 시나리오 2: 우선순위 가중치 조정

**기본 설정** (균형):
```python
weights = {'risk': 0.7, 'rul': 0.3}  # 위험도 중심
```

**보수적** (고장 위험만 집중):
```python
weights = {'risk': 0.9, 'rul': 0.1}  # 위험도 9:1
# → 고장 확률이 높은 것 우선
# → RUL이 길어도 위험하면 교체
```

**공격적** (수명 중심):
```python
weights = {'risk': 0.3, 'rul': 0.7}  # 수명 중심
# → RUL이 짧은 것 우선
# → 위험도 낮아도 수명 다하면 교체
# → 예방적 유지보수
```

#### 시나리오 3: 비용 최적화

```python
# 시나리오: 월 50대만 교체 가능, 예산 제약

import pandas as pd

# 상위 50개만 선택
top_50 = priority_df.head(50)

# 교체 그룹화 (날짜별)
groups = pd.cut(top_50['priority_score'], bins=4, labels=['1주', '2주', '3주', '4주'])

# 주별 교체량 계획
for week, group in groups.groupby(groups):
    print(f"\n{week}: {len(group)}개 교체")
    for idx, row in group.iterrows():
        print(f"  {row['equipment_id']}: Risk={row['risk_score']:.2f}, RUL={row['predicted_rul']:.0f}h")

# 결과:
# 1주: 15개 교체
# 2주: 12개 교체
# 3주: 14개 교체
# 4주: 9개 교체
# 총 50개 → 월 예산 맞춤
```

### 7.4 리스트 내보내기 및 공유

#### CSV 저장

```python
priority_df.to_csv('replacement_priority_2024-01.csv', index=False)
```

#### Excel 형식 (포매팅 포함)

```python
from openpyxl.styles import PatternFill, Font
import openpyxl

# 기본 저장
priority_df.to_excel('replacement_priority_2024-01.xlsx', index=False)

# 포매팅 추가
wb = openpyxl.load_workbook('replacement_priority_2024-01.xlsx')
ws = wb.active

# 위험도별 색상
for row in ws.iter_rows(min_row=2, min_col=3, max_col=3):
    cell = row[0]
    if cell.value > 0.8:
        cell.fill = PatternFill(start_color='FF0000', end_color='FF0000', fill_type='solid')
    elif cell.value > 0.7:
        cell.fill = PatternFill(start_color='FF6600', end_color='FF6600', fill_type='solid')

wb.save('replacement_priority_2024-01.xlsx')
```

#### JSON 형식 (API 연동)

```python
import json

priority_json = priority_df.to_json(orient='records', indent=2)
with open('replacement_priority.json', 'w') as f:
    f.write(priority_json)

# 형식:
# [
#   {
#     "priority_rank": 1,
#     "equipment_id": "HDD-0042",
#     "risk_score": 0.892,
#     "predicted_rul": 12.5,
#     "priority_score": 0.823
#   },
#   ...
# ]
```

---

## 8. 실제 ITS 데이터 적용 가이드

### 8.1 데이터 수집 및 전처리

현재 POC는 공개 데이터셋을 사용합니다. 실제 ITS 데이터 적용 시 다음 단계를 따르세요.

#### 8.1.1 필요한 데이터 정의

**1단계: 현재 수집하는 ITS 장비 데이터 확인**

```python
# ITS 시스템에서 수집 가능한 데이터 매핑
its_available_data = {
    '함체온도': 'cabinet_temperature',
    '제어기온도': 'controller_temperature',
    'Fan 속도': 'fan_speed',
    '전원 상태': 'power_status',
    '운영시간': 'operating_hours',
    '에러 카운트': 'error_count',
    '통신 상태': 'comm_status',
    'Door 상태': 'door_status',
    '전력 부하': 'power_load',
    # ... 추가 센서들
}
```

**2단계: 데이터 형식 표준화**

```csv
# its_data_2024.csv 예상 형식
timestamp,equipment_id,cabinet_temperature,controller_temperature,fan_speed,...
2024-01-01T10:00:00,ITS-SERVER-001,35.2,45.1,75.3,...
2024-01-01T10:05:00,ITS-SERVER-001,35.5,45.3,76.0,...
2024-01-01T10:10:00,ITS-SERVER-001,35.1,45.0,74.8,...
...
```

**3단계: 과거 고장 데이터 수집**

```python
# 고장 이력 데이터 (학습용)
failure_history = {
    'equipment_id': ['ITS-SERVER-001', 'ITS-SERVER-002', ...],
    'failure_date': ['2023-12-15', '2023-11-20', ...],
    'failure_type': ['Fan Motor', 'Power Supply', ...],
    'days_before_failure': [45, 30, ...]  # 마지막 정상 상태 이후 일수
}
```

#### 8.1.2 데이터 로더 커스터마이징

```python
# src/its_maintenance/data_its.py (새 파일 생성)

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def load_its_data(csv_path: str) -> pd.DataFrame:
    """실제 ITS 데이터 로드 및 전처리."""

    # CSV 로드
    df = pd.read_csv(csv_path, parse_dates=['timestamp'])

    # 1. 결측값 처리
    # 방법 1: 선형 보간 (센서 데이터)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].interpolate(method='linear')

    # 방법 2: 최후값 전파 (상태 데이터)
    status_cols = ['power_status', 'comm_status', 'door_status']
    for col in status_cols:
        if col in df.columns:
            df[col] = df[col].fillna(method='ffill')

    # 2. 이상값 처리 (IQR 방식)
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        # 이상값을 중앙값으로 대체
        median = df[col].median()
        df[col] = df[col].mask(
            (df[col] < lower_bound) | (df[col] > upper_bound),
            median
        )

    # 3. 타임스탬프 기반 특성 추출
    df['hour_of_day'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek  # 0=Mon, 6=Sun
    df['days_since_start'] = (df['timestamp'] - df['timestamp'].min()).dt.days

    # 4. 집계 (시간별 평균, 최대값)
    df_daily = df.groupby(['equipment_id', df['timestamp'].dt.date]).agg({
        'cabinet_temperature': ['mean', 'max'],
        'controller_temperature': ['mean', 'max'],
        'fan_speed': 'mean',
        'error_count': 'sum',  # 일일 누적
        'comm_status': 'mean',  # 정상 비율
    }).reset_index()

    return df_daily


def merge_with_failure_labels(
    sensor_df: pd.DataFrame,
    failure_history: pd.DataFrame
) -> pd.DataFrame:
    """센서 데이터와 고장 라벨 병합."""

    # 각 장비-날짜별로 30일 내 고장 여부 확인
    result = []

    for _, row in sensor_df.iterrows():
        equipment_id = row['equipment_id']
        current_date = pd.to_datetime(row['timestamp'])

        # 이 장비의 고장 이력 찾기
        failures = failure_history[failure_history['equipment_id'] == equipment_id]

        # 30일 이내 고장이 있는가?
        failure_label = 0
        for _, failure_row in failures.iterrows():
            failure_date = pd.to_datetime(failure_row['failure_date'])
            days_until_failure = (failure_date - current_date).days

            if 0 < days_until_failure <= 30:  # 30일 이내 고장
                failure_label = 1
                break

        row['failure'] = failure_label
        result.append(row)

    return pd.DataFrame(result)
```

#### 8.1.3 데이터 로드 및 검증

```python
# 메인 스크립트에서 사용

from its_maintenance.data_its import load_its_data, merge_with_failure_labels

# 1. ITS 센서 데이터 로드
its_sensor_df = load_its_data('data/its_sensor_data_2024.csv')
print(f"로드된 데이터: {len(its_sensor_df)} 행")
print(f"장비 수: {its_sensor_df['equipment_id'].nunique()}")

# 2. 고장 이력 로드
its_failures = pd.read_csv('data/its_failure_history.csv')
print(f"고장 이력: {len(its_failures)} 건")

# 3. 병합
its_labeled_df = merge_with_failure_labels(its_sensor_df, its_failures)

# 4. 데이터 품질 확인
print(f"\n데이터 품질 체크:")
print(f"결측값: {its_labeled_df.isnull().sum().sum()}")
print(f"고장 샘플: {its_labeled_df['failure'].sum()} ({its_labeled_df['failure'].mean():.2%})")
print(f"데이터 범위: {its_labeled_df['timestamp'].min()} ~ {its_labeled_df['timestamp'].max()}")
```

### 8.2 모델 재학습 (Transfer Learning)

공개 데이터셋으로 학습한 모델을 ITS 데이터에 맞게 조정합니다.

#### 8.2.1 전이 학습 전략

**전략 1: 피처 익스트랙터 재사용 (권장)**

```python
import tensorflow as tf
from tensorflow import keras

# Step 1: 공개 데이터셋으로 학습한 LSTM 로드
pretrained_model = keras.models.load_model('models/pretrained_lstm.h5')

# Step 2: 마지막 레이어만 freeze 해제
for layer in pretrained_model.layers[:-1]:
    layer.trainable = False  # 초기 레이어 고정

# Step 3: ITS 데이터로 미세조정
pretrained_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.0001),  # 낮은 학습률
    loss='mse'
)

history = pretrained_model.fit(
    X_train_its, y_train_its,
    validation_data=(X_val_its, y_val_its),
    epochs=10,  # 적은 에포크 (과적합 방지)
    callbacks=[
        keras.callbacks.EarlyStopping(patience=3)
    ]
)

# Step 4: 저장
pretrained_model.save('models/its_lstm_finetuned.h5')
```

**전략 2: 처음부터 학습 (데이터 많을 때)**

```python
# ITS 데이터가 충분하면 (>1000 샘플) 처음부터 학습
X_train_its, X_test_its, y_train_its, y_test_its, _ = prepare_rul_data(
    its_train_df, its_test_df, its_rul_values, sequence_length=30
)

its_lstm_model = build_lstm_model(sequence_length=30, n_features=X_train_its.shape[2])
history = train_lstm_model(
    its_lstm_model,
    X_train_its, y_train_its,
    X_test_its, y_test_its,
    epochs=100  # 더 많은 에포크 가능
)
```

**전략 3: 앙상블 (최고 성능)**

```python
# 공개 데이터 + ITS 데이터 병합
X_combined = np.vstack([X_train_public, X_train_its])
y_combined = np.concatenate([y_train_public, y_train_its])

# 통합 데이터로 학습
combined_lstm = build_lstm_model(sequence_length=30, n_features=X_combined.shape[2])
history = train_lstm_model(
    combined_lstm,
    X_combined, y_combined,
    epochs=100
)
```

#### 8.2.2 모델 성능 평가

```python
from its_maintenance.evaluate import evaluate_rul_model, plot_rul_results

# ITS 테스트 데이터로 평가
y_pred_its = predict_rul(its_lstm_model, X_test_its)
metrics_its = evaluate_rul_model(y_test_its, y_pred_its)

print("ITS 데이터 성능:")
print(f"  RMSE: {metrics_its['rmse']:.1f} cycles")
print(f"  MAE: {metrics_its['mae']:.1f} cycles")
print(f"  R²: {metrics_its['r2']:.3f}")

# 공개 데이터와 비교
metrics_public = evaluate_rul_model(y_test_public, y_pred_public)
print("\n공개 데이터 성능 (기준):")
print(f"  RMSE: {metrics_public['rmse']:.1f} cycles")
print(f"  R²: {metrics_public['r2']:.3f}")

# 시각화
plot_rul_results(y_test_its, y_pred_its, output_dir='outputs/its_results')
```

### 8.3 프로덕션 배포

#### 8.3.1 모델 저장 및 로드

```python
import joblib
import pickle

# 고장 예측 모델 저장
joblib.dump(rf_model, 'models/rf_failure_model.pkl')
joblib.dump(xgb_model, 'models/xgb_failure_model.pkl')

# RUL 모델 저장
its_lstm_model.save('models/its_lstm_rul.h5')

# 스케일러 저장 (전처리 일관성 유지)
joblib.dump(scaler, 'models/feature_scaler.pkl')

# 로드
rf_model = joblib.load('models/rf_failure_model.pkl')
xgb_model = joblib.load('models/xgb_failure_model.pkl')
lstm_model = keras.models.load_model('models/its_lstm_rul.h5')
scaler = joblib.load('models/feature_scaler.pkl')
```

#### 8.3.2 실시간 예측 API

```python
# src/its_maintenance/api.py (새 파일)

import pandas as pd
import numpy as np
from flask import Flask, request, jsonify
import joblib
import tensorflow as tf

app = Flask(__name__)

# 모델 로드
rf_model = joblib.load('models/rf_failure_model.pkl')
xgb_model = joblib.load('models/xgb_failure_model.pkl')
lstm_model = tf.keras.models.load_model('models/its_lstm_rul.h5')
scaler = joblib.load('models/feature_scaler.pkl')


@app.route('/predict-failure', methods=['POST'])
def predict_failure():
    """실시간 고장 확률 예측."""
    data = request.json

    # 입력 데이터 정규화
    features = np.array([[
        data['cabinet_temperature'],
        data['controller_temperature'],
        data['fan_speed'],
        data['power_load'],
        data['operating_hours'],
        data['fan_status'],
        data['power_status'],
        data['comm_status'],
        data['door_status'],
        data['error_count']
    ]])

    features_scaled = scaler.transform(features)

    # 앙상블 예측
    rf_prob = rf_model.predict_proba(features_scaled)[0, 1]
    xgb_prob = xgb_model.predict_proba(features_scaled)[0, 1]
    ensemble_prob = (rf_prob + xgb_prob) / 2

    return jsonify({
        'equipment_id': data['equipment_id'],
        'failure_probability': float(ensemble_prob),
        'failure_risk': 'HIGH' if ensemble_prob > 0.7 else 'MEDIUM' if ensemble_prob > 0.4 else 'LOW',
        'timestamp': pd.Timestamp.now().isoformat()
    })


@app.route('/predict-rul', methods=['POST'])
def predict_rul():
    """RUL 예측."""
    data = request.json

    # 시퀀스 데이터 (최근 30일 센서 데이터)
    sequence = np.array(data['sensor_sequence'])  # shape: (30, 14)
    sequence = sequence.reshape(1, 30, 14)

    # 예측
    predicted_rul = lstm_model.predict(sequence, verbose=0)[0, 0]

    return jsonify({
        'equipment_id': data['equipment_id'],
        'predicted_rul_hours': float(predicted_rul),
        'recommendation': 'REPLACE NOW' if predicted_rul < 48 else 'SCHEDULE REPLACEMENT' if predicted_rul < 168 else 'CONTINUE MONITORING',
        'timestamp': pd.Timestamp.now().isoformat()
    })


@app.route('/priority-list', methods=['GET'])
def priority_list():
    """현재 교체 우선순위 리스트."""
    # DB에서 모든 장비의 현재 상태 조회
    # 모든 장비에 대해 예측 수행
    # 우선순위 계산
    # 반환

    return jsonify({
        'timestamp': pd.Timestamp.now().isoformat(),
        'total_equipment': 500,
        'critical': 5,  # 우선순위 0.8 이상
        'urgent': 12,   # 우선순위 0.6~0.8
        'warning': 28,  # 우선순위 0.4~0.6
        'top_10': [
            {'rank': 1, 'equipment_id': 'ITS-SERVER-001', 'priority': 0.89},
            {'rank': 2, 'equipment_id': 'ITS-SERVER-015', 'priority': 0.87},
            # ...
        ]
    })


if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)
```

**사용 예시**:

```bash
# 서버 시작
python src/its_maintenance/api.py

# 고장 확률 예측
curl -X POST http://localhost:5000/predict-failure \
  -H "Content-Type: application/json" \
  -d '{
    "equipment_id": "ITS-SERVER-001",
    "cabinet_temperature": 38.5,
    "controller_temperature": 48.2,
    "fan_speed": 75.0,
    "power_load": 45.0,
    "operating_hours": 2500.0,
    "fan_status": 1,
    "power_status": 1,
    "comm_status": 1,
    "door_status": 0,
    "error_count": 2
  }'

# 응답:
# {
#   "equipment_id": "ITS-SERVER-001",
#   "failure_probability": 0.34,
#   "failure_risk": "MEDIUM",
#   "timestamp": "2024-01-15T10:30:45.123456"
# }
```

#### 8.3.3 정기적 모델 재학습

```bash
# crontab으로 매주 재학습 (Linux/macOS)
0 2 * * 0 cd /path/to/its_maintenance && python scripts/retrain_models.py

# Windows Task Scheduler
# 작업 만들기 → 매주 일요일 02:00에 실행
# python C:\path\to\scripts\retrain_models.py
```

**재학습 스크립트**:

```python
# scripts/retrain_models.py

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from its_maintenance.data_its import load_its_data, merge_with_failure_labels
from its_maintenance.failure_model import train_rf_model, train_xgb_model
from its_maintenance.data import prepare_failure_data
import joblib

def retrain_models():
    """매주 최신 데이터로 모델 재학습."""

    print(f"[{datetime.now()}] 모델 재학습 시작")

    # 1. 최신 데이터 로드 (최근 3개월)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=90)

    its_df = load_its_data(f'data/its_sensor_data_{start_date.year}{start_date.month:02d}.csv')
    failures = pd.read_csv('data/its_failure_history.csv')

    # 필터링
    its_df = its_df[
        (its_df['timestamp'] >= start_date) &
        (its_df['timestamp'] <= end_date)
    ]

    # 2. 라벨 병합
    labeled_df = merge_with_failure_labels(its_df, failures)

    print(f"  로드된 샘플: {len(labeled_df)}, 고장: {labeled_df['failure'].sum()}")

    # 3. 데이터 준비
    X_train, X_test, y_train, y_test, feature_names = prepare_failure_data(labeled_df)

    # 4. 모델 재학습
    rf_new = train_rf_model(X_train, y_train)
    xgb_new = train_xgb_model(X_train, y_train)

    # 5. 성능 평가
    from its_maintenance.evaluate import evaluate_failure_model
    from its_maintenance.failure_model import ensemble_predict

    y_pred, y_prob = ensemble_predict(rf_new, xgb_new, X_test)
    metrics = evaluate_failure_model(y_test, y_pred, y_prob)

    print(f"  새 모델 성능: Accuracy={metrics['accuracy']:.3f}, AUC={metrics.get('auc_roc', 'N/A'):.3f}")

    # 6. 기존 모델과 비교
    rf_old = joblib.load('models/rf_failure_model.pkl')
    xgb_old = joblib.load('models/xgb_failure_model.pkl')

    y_pred_old, y_prob_old = ensemble_predict(rf_old, xgb_old, X_test)
    metrics_old = evaluate_failure_model(y_test, y_pred_old, y_prob_old)

    print(f"  기존 모델 성능: Accuracy={metrics_old['accuracy']:.3f}, AUC={metrics_old.get('auc_roc', 'N/A'):.3f}")

    # 7. 성능이 개선되면 모델 저장
    if metrics.get('auc_roc', 0) > metrics_old.get('auc_roc', 0) * 0.95:  # 5% 이상 개선 또는 유지
        joblib.dump(rf_new, 'models/rf_failure_model.pkl')
        joblib.dump(xgb_new, 'models/xgb_failure_model.pkl')
        print(f"  모델 저장 완료!")
    else:
        print(f"  성능 미흡 - 모델 업데이트 안 함")

    print(f"[{datetime.now()}] 재학습 완료")


if __name__ == '__main__':
    retrain_models()
```

---

## 9. 문제 해결 가이드

### 9.1 설치 문제

#### 문제: TensorFlow 설치 실패

```
오류: ERROR: Could not find a version that satisfies the requirement tensorflow...
```

**해결책**:

```bash
# 1. 기존 설치 제거
pip uninstall tensorflow tensorflow-intel tensorflow-macos tensorflow-amd-gpu -y

# 2. Python 버전 확인 (3.10~3.12 권장)
python --version

# 3. 재설치
pip install tensorflow==2.14.0

# 4. 확인
python -c "import tensorflow as tf; print(tf.__version__)"
```

#### 문제: scikit-survival 설치 오류

```
오류: Microsoft Visual C++ 14.0 or greater is required
```

**해결책** (Windows):

```bash
# 1. Visual C++ Build Tools 설치
# https://visualstudio.microsoft.com/visual-cpp-build-tools/에서 다운로드

# 2. 또는 wheel 파일 직접 사용
pip install --only-binary :all: scikit-survival
```

### 9.2 데이터 문제

#### 문제: 데이터 파일을 찾을 수 없음

```
FileNotFoundError: Backblaze data not found...
```

**해결책**:

```bash
# 1. 데이터 디렉토리 구조 확인
ls -R data/raw/

# 2. 필요한 경우 데이터 다운로드
# Backblaze: https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data
# NASA CMAPSS: https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data

# 3. 경로 명시적 지정
python -c "from its_maintenance.data import load_backblaze_data; \
           df = load_backblaze_data('/path/to/backblaze_data.csv')"
```

#### 문제: 메모리 부족 (Out of Memory)

```
MemoryError: Unable to allocate ...
```

**해결책**:

```python
# 1. 샘플 크기 줄이기
df = load_backblaze_data(sample_size=1000)  # 10000에서 1000으로

# 2. 배치 크기 줄이기
history = train_lstm_model(
    lstm_model, X_train, y_train,
    batch_size=16  # 32에서 16으로
)

# 3. 메모리 정리
import gc
gc.collect()

# 4. GPU 메모리 제한
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
```

### 9.3 모델 성능 문제

#### 문제: 정확도가 낮음 (< 0.7)

```
[Failure Model]
Accuracy: 0.52
Precision: 0.35
Recall: 0.42
```

**원인 분석**:

```python
# 1. 데이터 품질 확인
print(df.isnull().sum())  # 결측값 확인
print(df.describe())       # 이상값 확인
print(df['failure'].value_counts())  # 클래스 불균형

# 2. 클래스 불균형 심각한가?
print(f"고장률: {df['failure'].mean():.2%}")
# 만약 < 0.5%라면 매우 심한 불균형

# 3. 특성 분포 확인
df[['cabinet_temperature', 'error_count', 'operating_hours']].hist()
```

**해결책**:

```python
# 1. 데이터 증대 (Oversampling)
from imblearn.over_sampling import RandomOverSampler

ros = RandomOverSampler(random_state=42)
X_train_balanced, y_train_balanced = ros.fit_resample(X_train, y_train)

# 2. 손실함수 가중치 조정
from sklearn.utils.class_weight import compute_class_weight

class_weights = compute_class_weight('balanced',
                                     np.unique(y_train),
                                     y_train)

xgb_model = XGBClassifier(
    scale_pos_weight=class_weights[1] / class_weights[0]
)

# 3. 임계값 조정
from sklearn.metrics import precision_recall_curve

precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
# 원하는 precision/recall 트레이드오프에 맞는 threshold 선택
threshold = 0.3  # 기본값 0.5에서 변경
y_pred_adjusted = (y_prob >= threshold).astype(int)
```

#### 문제: RUL 예측이 항상 평균값만 예측

```
예측값이 모두 ~100 사이클로 동일
실제값: 10, 50, 200, 500 ...
예측값: 98, 99, 101, 97 ...  (전부 비슷함)
```

**원인**: 모델이 학습되지 않음 (과소적합)

**해결책**:

```python
# 1. 모델 복잡도 증가
def build_lstm_model_large(sequence_length, n_features):
    model = keras.Sequential([
        keras.layers.LSTM(128, input_shape=(sequence_length, n_features),
                          return_sequences=True),
        keras.layers.Dropout(0.2),
        keras.layers.LSTM(64, return_sequences=True),
        keras.layers.Dropout(0.2),
        keras.layers.LSTM(32),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

# 2. 학습 에포크 증가
history = train_lstm_model(lstm_model, X_train, y_train, epochs=200)

# 3. 학습률 조정
optimizer = keras.optimizers.Adam(learning_rate=0.001)
lstm_model.compile(optimizer=optimizer, loss='mse')

# 4. 데이터 정규화 확인
print(f"X_train 범위: {X_train.min():.3f} ~ {X_train.max():.3f}")
print(f"y_train 범위: {y_train.min():.1f} ~ {y_train.max():.1f}")
# 범위가 다르면 스케일링 필요
```

### 9.4 시각화 문제

#### 문제: 그래프가 저장되지 않음

```
FileNotFoundError: [Errno 2] No such file or directory: 'outputs/...'
```

**해결책**:

```bash
# 1. 출력 디렉토리 생성
mkdir -p outputs

# 2. Python에서
import os
os.makedirs('outputs', exist_ok=True)

# 3. 권한 확인
ls -la outputs/  # 쓰기 권한 있는지 확인
```

#### 문제: 한글 폰트가 깨짐

```
그래프에 한글이 □□□로 표시됨
```

**해결책**:

```python
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 1. 시스템 폰트 확인
print([f.name for f in fm.fontManager.ttflist if 'Noto' in f.name or 'Nanum' in f.name])

# 2. 한글 폰트 설정
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'Nanum Gothic', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 3. 또는 그래프에 한글 사용 자제하고 영문 + 설명 사용
```

### 9.5 성능 최적화

#### 문제: 학습이 너무 느림

**해결책**:

```python
# 1. GPU 사용 확인
import tensorflow as tf
print("GPU:", tf.config.list_physical_devices('GPU'))
# 출력이 없으면 GPU를 인식하지 못함

# 2. 배치 크기 증가 (메모리 허용 범위 내)
history = train_lstm_model(
    lstm_model, X_train, y_train,
    batch_size=128  # 32에서 128로 증가
)

# 3. 데이터 로딩 최적화
import tensorflow as tf
dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
dataset = dataset.shuffle(buffer_size=1000).batch(64).prefetch(tf.data.AUTOTUNE)

lstm_model.fit(dataset, epochs=50, validation_split=0.2)

# 4. 불필요한 검증 비활성화
history = train_lstm_model(
    lstm_model, X_train, y_train,
    validation_split=None  # 검증 데이터 없음
)
```

---

## 부록

### A. 개발 환경 설정

#### A.1 Jupyter Notebook에서 실행

```bash
# Jupyter 설치
pip install jupyter

# Notebook 시작
jupyter notebook

# 또는 Jupyter Lab
pip install jupyterlab
jupyter lab
```

**Notebook 예시**:

```python
# Cell 1: 라이브러리 import
import sys
sys.path.insert(0, '/path/to/its_maintenance/src')

from its_maintenance.data import load_backblaze_data
import matplotlib.pyplot as plt

# Cell 2: 데이터 로드 및 탐색
df = load_backblaze_data()
print(df.head())
print(df.describe())

# Cell 3: 시각화
df['cabinet_temperature'].hist(bins=50)
plt.show()

# Cell 4: 모델 학습
from its_maintenance.failure_model import train_rf_model
from its_maintenance.data import prepare_failure_data

X_train, X_test, y_train, y_test, _ = prepare_failure_data(df)
rf_model = train_rf_model(X_train, y_train)

# Cell 5: 성능 평가
from its_maintenance.evaluate import evaluate_failure_model
from its_maintenance.failure_model import ensemble_predict

y_pred = rf_model.predict(X_test)
metrics = evaluate_failure_model(y_test, y_pred)
print(metrics)
```

#### A.2 Docker 컨테이너화

```dockerfile
# Dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src ./src
COPY scripts ./scripts
COPY data ./data

CMD ["python", "scripts/run_poc.py"]
```

**빌드 및 실행**:

```bash
docker build -t its-maintenance-poc .
docker run -v $(pwd)/outputs:/app/outputs its-maintenance-poc
```

### B. 참고 자료

- [scikit-learn 문서](https://scikit-learn.org)
- [XGBoost 문서](https://xgboost.readthedocs.io)
- [TensorFlow 문서](https://www.tensorflow.org)
- [lifelines 생존 분석](https://lifelines.readthedocs.io)
- [Backblaze 데이터셋](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data)
- [NASA CMAPSS 데이터셋](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)

### C. 자주 묻는 질문 (FAQ)

**Q: 모델을 프로덕션에 배포하려면?**

A: 섹션 8.3을 참조하세요. Flask API로 래핑하고, Docker로 컨테이너화하여 배포합니다.

**Q: 다른 데이터셋도 지원하나요?**

A: 네, 데이터 로더를 커스터마이징하면 됩니다. (섹션 8.1.2)

**Q: 모델의 신뢰도는?**

A: AUC-ROC 0.92, F1 0.79 수준입니다. 실제 환경에서는 재학습이 필요합니다.

**Q: 최소 샘플 수는?**

A: 고장 100개 이상 권장. 최소 30개 이상 필요합니다.

---

**문서 버전**: 1.0
**최종 수정**: 2024년 1월
**작성자**: ITS 유지보수 POC 팀


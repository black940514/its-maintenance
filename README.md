# ITS Predictive Maintenance

ITS(지능형교통시스템) 장비의 고장 예측 및 잔여 수명(RUL) 예측 시스템

## Overview

교통 인프라 장비(CCTV, VDS, 신호제어기 등)의 센서 데이터를 분석하여 고장을 사전에 예측하고, 잔여 수명을 추정합니다.

## Features

- **고장 예측 (Binary Classification)**: LightGBM, XGBoost, CatBoost 앙상블
- **RUL 예측 (Survival Analysis)**: WTTE-RNN (Weibull Time-To-Event)
- **불균형 처리**: SMOTE, scale_pos_weight
- **해석 가능성**: SHAP, Feature Importance

## Architecture

```
Data → Preprocessing → Feature Engineering → Model Training
                                                    ↓
                                    ┌───────────────┼───────────────┐
                                    ↓               ↓               ↓
                               LightGBM         XGBoost         WTTE-RNN
                            (고장 여부)      (고장 여부)       (잔여 수명)
```

## Tech Stack

- **ML**: TensorFlow/Keras, LightGBM, XGBoost, CatBoost, scikit-learn
- **Survival Analysis**: WTTE-RNN (Weibull Distribution)
- **Data**: Backblaze HDD SMART, AI4I Manufacturing
- **Infra**: uv, pytest

## Structure

```
its_maintenance/
├── src/its_maintenance/
│   ├── models/           # LightGBM, XGBoost 등 분류 모델
│   ├── survival_model.py # WTTE-RNN 생존 분석
│   ├── preprocessing.py  # 전처리 파이프라인
│   └── feature_engineering.py
├── scripts/
│   └── train_pipeline.py # 학습 파이프라인
├── notebooks/            # 실험 노트북
└── reports/              # 분석 리포트
```

## Quick Start

```bash
# 의존성 설치
uv sync

# 학습 실행
uv run python scripts/train_pipeline.py

# 테스트
uv run pytest
```

## Results

- 고장 예측 F1 Score: ~0.85
- RUL 예측 MAE: ~15 days

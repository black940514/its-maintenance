"""Data loading and preprocessing for ITS equipment predictive maintenance.

Supports three public datasets mapped to ITS equipment features:
1. AI4I 2020 Predictive Maintenance Dataset (UCI) - for failure classification
2. NASA CMAPSS Turbofan Dataset - for RUL prediction
3. Backblaze Hard Drive Stats - for server/board-like status data (RECOMMENDED)
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from pathlib import Path


# ITS 장비 Feature 매핑
ITS_FEATURE_MAPPING = {
    # AI4I 2020 → ITS 장비 상태정보 매핑
    'ai4i': {
        'Air temperature [K]': 'cabinet_temperature',      # 함체온도
        'Process temperature [K]': 'controller_temperature',  # 제어기 온도
        'Rotational speed [rpm]': 'fan_speed',             # Fan 동작상태 (RPM)
        'Torque [Nm]': 'power_load',                       # 전원/부하 상태
        'Tool wear [min]': 'operating_hours',              # 운영시간/마모도
    },
    # NASA CMAPSS → ITS 장비 상태정보 매핑
    'cmapss': {
        'setting1': 'operational_mode',     # 운영 모드
        'setting2': 'altitude_condition',   # 환경 조건
        'setting3': 'mach_number',          # 동작 속도
        's2': 'lpc_outlet_temp',            # Low Pressure Compressor 출구 온도 → 내부온도
        's3': 'hpc_outlet_temp',            # High Pressure Compressor 출구 온도 → 제어기온도
        's4': 'lpt_outlet_temp',            # 터빈 출구 온도 → 함체온도
        's7': 'total_temp_at_hpc',          # HPC 총 온도
        's8': 'physical_fan_speed',         # Fan 물리적 속도 → Fan 상태
        's9': 'physical_core_speed',        # Core 물리적 속도
        's11': 'static_pressure_hpc',       # 정압 → 전원 상태
        's12': 'fuel_flow_ratio',           # 연료 흐름 → 전력 소비
        's13': 'corrected_fan_speed',       # 보정 Fan 속도
        's14': 'corrected_core_speed',      # 보정 Core 속도
        's15': 'bypass_ratio',              # 바이패스 비율
        's17': 'bleed_enthalpy',            # 블리드 엔탈피
        's20': 'hpt_coolant_bleed',         # HPT 냉각 블리드
        's21': 'lpt_coolant_bleed',         # LPT 냉각 블리드
    },
    # Backblaze HDD SMART → ITS 장비 상태정보 매핑 (가장 유사!)
    'backblaze': {
        'smart_194_raw': 'cabinet_temperature',    # 드라이브 온도 → 함체온도
        'smart_9_raw': 'operating_hours',          # 전원 켜진 시간 → 운영시간
        'smart_5_raw': 'reallocated_sectors',      # 재할당 섹터 → 에러 카운트 (하드웨어 결함)
        'smart_187_raw': 'uncorrectable_errors',   # 수정 불가 에러 → 에러 상태
        'smart_188_raw': 'command_timeout',        # 커맨드 타임아웃 → 통신 상태
        'smart_197_raw': 'pending_sectors',        # 보류 섹터 → 불량 상태
        'smart_198_raw': 'offline_uncorrectable',  # 오프라인 수정불가 → 심각 에러
        'smart_12_raw': 'power_cycle_count',       # 전원 사이클 → 재부팅 횟수
        'smart_4_raw': 'start_stop_count',         # 시작/정지 횟수 → Door 개폐와 유사
    }
}


def load_ai4i_data(data_path: str = None) -> pd.DataFrame:
    """Load AI4I 2020 Predictive Maintenance Dataset.

    Dataset: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

    Features mapped to ITS equipment:
    - Air temperature → 함체온도
    - Process temperature → 제어기 온도
    - Rotational speed → Fan 동작상태
    - Torque → 전원/부하 상태
    - Tool wear → 운영시간
    - Machine failure → 고장 여부
    - Failure types: TWF(도구마모), HDF(열소산), PWF(전력), OSF(과변형), RNF(랜덤)

    Returns:
        DataFrame with ITS-mapped features
    """
    if data_path is None:
        # 기본 경로
        base_dir = Path(__file__).parent.parent.parent
        data_path = base_dir / "data" / "raw" / "ai4i2020.csv"

    df = pd.read_csv(data_path)

    # ITS 장비 상태정보로 컬럼명 변환
    its_df = pd.DataFrame()

    # 온도 변환 (K → C)
    its_df['cabinet_temperature'] = df['Air temperature [K]'] - 273.15
    its_df['controller_temperature'] = df['Process temperature [K]'] - 273.15

    # Fan 속도 정규화 (0-100%)
    its_df['fan_speed'] = (df['Rotational speed [rpm]'] - df['Rotational speed [rpm]'].min()) / \
                          (df['Rotational speed [rpm]'].max() - df['Rotational speed [rpm]'].min()) * 100

    # 전력/부하 상태
    its_df['power_load'] = df['Torque [Nm]']

    # 운영 시간
    its_df['operating_hours'] = df['Tool wear [min]']

    # Fan/Power 상태 (binary) - 임계값 기반
    its_df['fan_status'] = (its_df['fan_speed'] > 20).astype(int)  # Fan이 20% 이상이면 동작중
    its_df['power_status'] = (df['PWF'] == 0).astype(int)  # Power failure 없으면 정상

    # 통신 상태 (시뮬레이션 - 랜덤 고장과 연관)
    its_df['comm_status'] = (df['RNF'] == 0).astype(int)

    # Door 상태 (시뮬레이션 - 열소산 문제와 연관, door가 열려있으면 열 문제)
    its_df['door_status'] = df['HDF'].astype(int)  # 1=open (문제), 0=closed (정상)

    # 에러 카운트 (고장 유형 합계)
    its_df['error_count'] = df['TWF'] + df['HDF'] + df['PWF'] + df['OSF'] + df['RNF']

    # 제품 타입 → 장비 유형
    equipment_type_map = {'L': 0, 'M': 1, 'H': 2}  # Low, Medium, High quality
    its_df['equipment_type'] = df['Type'].map(equipment_type_map)

    # 타겟 변수
    its_df['failure'] = df['Machine failure']
    its_df['failure_type'] = df[['TWF', 'HDF', 'PWF', 'OSF', 'RNF']].idxmax(axis=1)
    its_df.loc[df['Machine failure'] == 0, 'failure_type'] = 'Normal'

    # RUL 시뮬레이션 (운영시간 기반 역산)
    max_hours = its_df['operating_hours'].max()
    its_df['rul_hours'] = (max_hours - its_df['operating_hours']) * 10  # 시간 단위로 스케일
    its_df.loc[its_df['failure'] == 1, 'rul_hours'] = np.random.randint(1, 50, size=its_df['failure'].sum())

    return its_df


def load_cmapss_data(data_dir: str = None, subset: str = 'FD001') -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Load NASA CMAPSS Turbofan Engine Degradation Dataset.

    Dataset: https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data

    Features mapped to ITS equipment sensor data:
    - 21 sensor measurements → 온도, Fan 속도, 압력, 유량 등
    - RUL (Remaining Useful Life) → 잔여 수명

    Args:
        data_dir: Directory containing CMAPSS data files
        subset: Dataset subset ('FD001', 'FD002', 'FD003', 'FD004')

    Returns:
        train_df, test_df, rul_values
    """
    if data_dir is None:
        base_dir = Path(__file__).parent.parent.parent
        data_dir = base_dir / "data" / "raw" / "6. Turbofan Engine Degradation Simulation Data Set"

    data_dir = Path(data_dir)

    # 컬럼명 정의
    columns = ['unit', 'cycle', 'setting1', 'setting2', 'setting3']
    columns += [f's{i}' for i in range(1, 22)]  # 21 sensors

    # 데이터 로드
    train_df = pd.read_csv(
        data_dir / f'train_{subset}.txt',
        sep=r'\s+',
        header=None,
        names=columns
    )

    test_df = pd.read_csv(
        data_dir / f'test_{subset}.txt',
        sep=r'\s+',
        header=None,
        names=columns
    )

    rul_values = pd.read_csv(
        data_dir / f'RUL_{subset}.txt',
        sep=r'\s+',
        header=None
    ).values.flatten()

    # Train 데이터에 RUL 계산 (각 엔진의 마지막 cycle에서 역산)
    train_df['rul'] = train_df.groupby('unit')['cycle'].transform(lambda x: x.max() - x)

    # ITS 장비 특성에 맞게 컬럼 리네임 (주요 센서만)
    its_columns = {
        's2': 'lpc_outlet_temp',      # 내부온도
        's3': 'hpc_outlet_temp',      # 제어기온도
        's4': 'lpt_outlet_temp',      # 함체온도
        's8': 'fan_speed_physical',   # Fan 물리적 속도
        's9': 'core_speed_physical',  # Core 속도
        's11': 'static_pressure',     # 정압 (전원상태 유사)
        's12': 'fuel_flow_ratio',     # 연료흐름 (전력소비 유사)
        's13': 'fan_speed_corrected', # 보정 Fan 속도
        's14': 'core_speed_corrected',# 보정 Core 속도
        's15': 'bypass_ratio',        # 바이패스 비율
        's17': 'bleed_enthalpy',      # 블리드 엔탈피
        's20': 'hpt_coolant',         # HPT 냉각
        's21': 'lpt_coolant',         # LPT 냉각
    }

    return train_df, test_df, rul_values


def load_backblaze_data(
    data_path: str = None,
    sample_size: int = 10000,
    random_state: int = 42
) -> pd.DataFrame:
    """Load Backblaze Hard Drive Stats Dataset (RECOMMENDED for ITS-like data).

    Dataset: https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data

    This dataset is most similar to ITS equipment status data:
    - SMART attributes = Server/board status metrics
    - Temperature, error counts, timeouts = ITS common features
    - Binary failure flag = Equipment failure

    Features mapped to ITS equipment:
    - smart_194 (Temperature) → 함체온도
    - smart_9 (Power-On Hours) → 운영시간
    - smart_5 (Reallocated Sectors) → 에러 카운트
    - smart_187 (Uncorrectable Errors) → 에러 상태
    - smart_188 (Command Timeout) → 통신 상태
    - smart_197 (Pending Sectors) → 불량 상태

    Args:
        data_path: Path to Backblaze CSV file
        sample_size: Number of samples to load (full file is very large)
        random_state: Random seed for sampling

    Returns:
        DataFrame with ITS-mapped features
    """
    if data_path is None:
        base_dir = Path(__file__).parent.parent.parent
        # Try to find any Backblaze CSV file
        data_dir = base_dir / "data" / "raw" / "data_Q3_2024"
        csv_files = list(data_dir.glob("*.csv")) if data_dir.exists() else []
        if csv_files:
            data_path = csv_files[0]  # Use first available file
        else:
            raise FileNotFoundError(
                "Backblaze data not found. Download from: "
                "https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data"
            )

    # Load with sampling (files are very large, ~290K rows per day)
    df = pd.read_csv(data_path, low_memory=False)

    # Sample if needed
    if len(df) > sample_size:
        # Stratified sampling to keep failure ratio
        failed = df[df['failure'] == 1]
        normal = df[df['failure'] == 0]

        n_failed = min(len(failed), int(sample_size * 0.1))  # Keep ~10% failed
        n_normal = sample_size - n_failed

        sampled_failed = failed.sample(n=n_failed, random_state=random_state) if n_failed > 0 else pd.DataFrame()
        sampled_normal = normal.sample(n=min(n_normal, len(normal)), random_state=random_state)

        df = pd.concat([sampled_failed, sampled_normal]).sample(frac=1, random_state=random_state)

    # Create ITS-mapped DataFrame
    its_df = pd.DataFrame()

    # 온도 (SMART 194) → 함체온도
    if 'smart_194_raw' in df.columns:
        its_df['cabinet_temperature'] = pd.to_numeric(df['smart_194_raw'], errors='coerce').fillna(35)
    else:
        its_df['cabinet_temperature'] = 35  # Default

    # 운영시간 (SMART 9) → Power-On Hours
    if 'smart_9_raw' in df.columns:
        its_df['operating_hours'] = pd.to_numeric(df['smart_9_raw'], errors='coerce').fillna(0)
    else:
        its_df['operating_hours'] = 0

    # 재할당 섹터 (SMART 5) → 에러 카운트
    if 'smart_5_raw' in df.columns:
        its_df['error_count'] = pd.to_numeric(df['smart_5_raw'], errors='coerce').fillna(0)
    else:
        its_df['error_count'] = 0

    # 수정 불가 에러 (SMART 187)
    if 'smart_187_raw' in df.columns:
        uncorrectable = pd.to_numeric(df['smart_187_raw'], errors='coerce').fillna(0)
        its_df['comm_status'] = (uncorrectable == 0).astype(int)  # 0 errors = good status
    else:
        its_df['comm_status'] = 1

    # 커맨드 타임아웃 (SMART 188)
    if 'smart_188_raw' in df.columns:
        timeout = pd.to_numeric(df['smart_188_raw'], errors='coerce').fillna(0)
        its_df['power_status'] = (timeout == 0).astype(int)  # 0 timeouts = good status
    else:
        its_df['power_status'] = 1

    # 보류 섹터 (SMART 197)
    if 'smart_197_raw' in df.columns:
        pending = pd.to_numeric(df['smart_197_raw'], errors='coerce').fillna(0)
        its_df['door_status'] = (pending > 0).astype(int)  # pending sectors = door "open" (problem)
    else:
        its_df['door_status'] = 0

    # 전원 사이클 (SMART 12) → 재부팅 횟수
    if 'smart_12_raw' in df.columns:
        its_df['power_cycle_count'] = pd.to_numeric(df['smart_12_raw'], errors='coerce').fillna(0)
    else:
        its_df['power_cycle_count'] = 0

    # Fan 상태 시뮬레이션 (온도 기반)
    its_df['fan_status'] = (its_df['cabinet_temperature'] < 50).astype(int)  # Too hot = fan problem

    # Controller 온도 (온도 + 약간의 노이즈)
    its_df['controller_temperature'] = its_df['cabinet_temperature'] + np.random.normal(5, 2, len(its_df))

    # Fan 속도 (온도에 반비례)
    its_df['fan_speed'] = 100 - (its_df['cabinet_temperature'] - 20) * 1.5
    its_df['fan_speed'] = its_df['fan_speed'].clip(0, 100)

    # 전력 부하 시뮬레이션
    its_df['power_load'] = np.random.normal(50, 15, len(its_df)).clip(0, 100)

    # 타겟 변수
    its_df['failure'] = df['failure'].values

    # 장비 정보
    its_df['equipment_id'] = df['serial_number'].values if 'serial_number' in df.columns else range(len(df))
    its_df['equipment_model'] = df['model'].values if 'model' in df.columns else 'Unknown'

    # RUL 시뮬레이션 (운영시간 기반)
    max_hours = its_df['operating_hours'].max()
    if max_hours > 0:
        its_df['rul_hours'] = ((max_hours - its_df['operating_hours']) / 100).clip(1, 1000).astype(int)
    else:
        its_df['rul_hours'] = np.random.randint(100, 1000, len(its_df))
    its_df.loc[its_df['failure'] == 1, 'rul_hours'] = np.random.randint(1, 50, size=its_df['failure'].sum())

    return its_df


def prepare_failure_data(
    df: pd.DataFrame = None,
    test_size: float = 0.2,
    random_state: int = 42,
    source: str = 'backblaze'
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Prepare data for failure prediction (binary classification).

    Args:
        df: DataFrame (if None, loads data based on source)
        test_size: Test set ratio
        random_state: Random seed
        source: Data source ('backblaze', 'ai4i', or 'synthetic')

    Returns:
        X_train, X_test, y_train, y_test, feature_names
    """
    if df is None:
        df = load_ai4i_data()

    # ITS 공통 Feature 선택
    feature_cols = [
        'cabinet_temperature',
        'controller_temperature',
        'fan_speed',
        'power_load',
        'operating_hours',
        'fan_status',
        'power_status',
        'comm_status',
        'door_status',
        'error_count'
    ]

    # 존재하는 컬럼만 사용
    available_cols = [col for col in feature_cols if col in df.columns]

    X = df[available_cols].values
    y = df['failure'].values

    # 스케일링
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state, stratify=y
    )

    return X_train, X_test, y_train, y_test, available_cols


def prepare_rul_data(
    train_df: pd.DataFrame = None,
    test_df: pd.DataFrame = None,
    rul_values: np.ndarray = None,
    sequence_length: int = 30,
    subset: str = 'FD001'
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Prepare sequential data for RUL prediction (LSTM format).

    Uses NASA CMAPSS dataset with sliding window approach.

    Args:
        train_df, test_df, rul_values: CMAPSS data (if None, loads automatically)
        sequence_length: Sliding window size
        subset: CMAPSS subset to use

    Returns:
        X_train, X_test, y_train, y_test, feature_names
    """
    if train_df is None:
        train_df, test_df, rul_values = load_cmapss_data(subset=subset)

    # 센서 컬럼 선택 (변동이 있는 센서만)
    sensor_cols = ['s2', 's3', 's4', 's7', 's8', 's9', 's11', 's12',
                   's13', 's14', 's15', 's17', 's20', 's21']

    # 존재하는 컬럼만 사용
    available_cols = [col for col in sensor_cols if col in train_df.columns]

    # 정규화
    scaler = MinMaxScaler()
    train_df[available_cols] = scaler.fit_transform(train_df[available_cols])
    test_df[available_cols] = scaler.transform(test_df[available_cols])

    # RUL 클리핑 (최대 125로 제한 - 더 먼 미래는 예측 어려움)
    max_rul = 125
    train_df['rul'] = train_df['rul'].clip(upper=max_rul)

    # 시퀀스 생성 - Train
    X_train_list = []
    y_train_list = []

    for unit in train_df['unit'].unique():
        unit_data = train_df[train_df['unit'] == unit][available_cols].values
        unit_rul = train_df[train_df['unit'] == unit]['rul'].values

        for i in range(len(unit_data) - sequence_length):
            X_train_list.append(unit_data[i:i + sequence_length])
            y_train_list.append(unit_rul[i + sequence_length])

    X_train = np.array(X_train_list)
    y_train = np.array(y_train_list)

    # 시퀀스 생성 - Test (각 엔진의 마지막 시퀀스만)
    X_test_list = []

    for unit in test_df['unit'].unique():
        unit_data = test_df[test_df['unit'] == unit][available_cols].values

        if len(unit_data) >= sequence_length:
            X_test_list.append(unit_data[-sequence_length:])
        else:
            # 패딩
            padded = np.zeros((sequence_length, len(available_cols)))
            padded[-len(unit_data):] = unit_data
            X_test_list.append(padded)

    X_test = np.array(X_test_list)
    y_test = rul_values.clip(max=max_rul)  # 테스트 RUL도 클리핑

    return X_train, X_test, y_train, y_test, available_cols


def get_feature_names(source: str = 'ai4i') -> list[str]:
    """Return list of ITS feature names based on data source."""
    if source == 'ai4i':
        return [
            'cabinet_temperature',    # 함체온도
            'controller_temperature', # 제어기온도
            'fan_speed',              # Fan 속도
            'power_load',             # 전력 부하
            'operating_hours',        # 운영시간
            'fan_status',             # Fan 상태 (0/1)
            'power_status',           # 전원 상태 (0/1)
            'comm_status',            # 통신 상태 (0/1)
            'door_status',            # Door 상태 (0/1)
            'error_count'             # 에러 카운트
        ]
    elif source == 'cmapss':
        return [
            's2', 's3', 's4', 's7', 's8', 's9',
            's11', 's12', 's13', 's14', 's15', 's17', 's20', 's21'
        ]
    else:
        return []


# ============================================================
# Legacy: Synthetic data generation (for testing without real data)
# ============================================================

def generate_sample_data(n_samples: int = 1000, random_state: int = 42) -> pd.DataFrame:
    """Generate synthetic ITS equipment data (legacy function).

    Use load_ai4i_data() for real data instead.
    """
    np.random.seed(random_state)

    # ITS 공통 Feature 생성
    df = pd.DataFrame({
        'cabinet_temperature': np.random.normal(35, 8, n_samples).clip(15, 60),
        'controller_temperature': np.random.normal(45, 10, n_samples).clip(25, 75),
        'fan_speed': np.random.normal(60, 20, n_samples).clip(0, 100),
        'power_load': np.random.normal(40, 15, n_samples).clip(0, 100),
        'operating_hours': np.random.exponential(100, n_samples).clip(0, 500),
        'fan_status': np.random.binomial(1, 0.95, n_samples),
        'power_status': np.random.binomial(1, 0.98, n_samples),
        'comm_status': np.random.binomial(1, 0.92, n_samples),
        'door_status': np.random.binomial(1, 0.1, n_samples),
        'error_count': np.random.exponential(3, n_samples).clip(0, 50).astype(int),
    })

    # Failure probability based on features
    failure_prob = (
        0.05 +
        0.15 * (df['cabinet_temperature'] > 50).astype(float) +
        0.20 * (df['controller_temperature'] > 65).astype(float) +
        0.10 * (df['error_count'] > 10).astype(float) +
        0.15 * (1 - df['fan_status']) +
        0.10 * df['door_status']
    ).clip(0, 1)

    df['failure'] = (np.random.random(n_samples) < failure_prob).astype(int)

    # RUL calculation
    base_rul = np.random.uniform(200, 500, n_samples)
    df['rul_hours'] = (base_rul * (1 - failure_prob * 0.7)).clip(10, 500).astype(int)
    df.loc[df['failure'] == 1, 'rul_hours'] = np.random.randint(1, 30, size=df['failure'].sum())

    return df


if __name__ == "__main__":
    print("=== ITS Predictive Maintenance Data Loader ===\n")

    # AI4I 데이터 로드 테스트
    print("[1] Loading AI4I 2020 Dataset...")
    try:
        ai4i_df = load_ai4i_data()
        print(f"    Samples: {len(ai4i_df)}")
        print(f"    Features: {list(ai4i_df.columns[:10])}")
        print(f"    Failure rate: {ai4i_df['failure'].mean():.2%}")
        print(f"    Failure types: {ai4i_df['failure_type'].value_counts().to_dict()}")
    except Exception as e:
        print(f"    Error: {e}")

    # CMAPSS 데이터 로드 테스트
    print("\n[2] Loading NASA CMAPSS Dataset...")
    try:
        train_df, test_df, rul = load_cmapss_data()
        print(f"    Train samples: {len(train_df)}")
        print(f"    Test samples: {len(test_df)}")
        print(f"    Engines (train): {train_df['unit'].nunique()}")
        print(f"    Engines (test): {test_df['unit'].nunique()}")
        print(f"    RUL range: {rul.min()} - {rul.max()} cycles")
    except Exception as e:
        print(f"    Error: {e}")

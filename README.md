# 🏥 TEST_Platform (Databricks + MLOps)

> **Azure Databricks 기반 의료 AI 파이프라인 — 로컬 검증 테스트 환경**

응급 환자의 바이탈 사인, 의료 영상(Chest X-ray), 의료기록을 수집하고  
**Medallion Architecture (Bronze → Silver → Gold)** 로 정제한 뒤,  
**BioMedCLIP** 의료 AI 모델로 영상 분석을 수행하고  
**MLflow**로 실험을 추적하는 **End-to-End 파이프라인**입니다.

---

## 🏗️ Architecture

```
TEST_Data/          →   TEST_Databricks/   →   TEST_Result/
(환자 원본 데이터)       (파이프라인 코드)        (처리 결과물)
```

```mermaid
flowchart LR
    A[🗂 TEST_Data<br>환자 데이터] -->|Bronze Ingestion| B[⚙️ TEST_Databricks<br>Pipeline Runner]
    B -->|Silver Refinement| B
    B -->|Gold Aggregation| B
    B -->|BioMedCLIP Inference| C[📊 TEST_Result<br>처리 결과]
    B -->|MLflow Tracking| C
```

## 📁 Folder Structure

```
TEST_Platform(Databricks+MLOps)/
│
├── TEST_Data/                          # 📦 Input: 환자 원본 데이터
│   ├── patient_kimcs/                  #   김철수 환자 데이터 세트
│   │   ├── vital_signs_timeseries.csv  #   48건 시계열 바이탈 (HR, BP, SpO2, Temp, RR)
│   │   ├── medical_history.csv         #   5건 과거 병력 기록
│   │   ├── emergency_data.csv          #   응급 내원 정보
│   │   ├── dicom_metadata.csv          #   DICOM 영상 메타데이터
│   │   └── images/                     #   흉부 X-ray 영상 (JPEG)
│   ├── vital_signs/                    #   Kaggle 참조 데이터셋
│   └── create_patient_kimcs.py         #   합성 환자 데이터 생성 스크립트
│
├── TEST_Databricks/                    # ⚙️ Pipeline: 실행 코드
│   ├── run_databricks_pipeline.py      #   메인 파이프라인 러너
│   ├── run_local_pipeline.py           #   로컬 시뮬레이션 러너
│   └── .venv/                          #   Python 가상환경 (torch, open_clip, mlflow)
│
├── TEST_Result/                        # 📊 Output: 파이프라인 결과물
│   ├── bronze/                         #   Raw 데이터 적재 (Parquet)
│   │   ├── raw_vital_logs/
│   │   ├── raw_medical_records/
│   │   ├── dicom_metadata/
│   │   └── emergency/
│   ├── silver/                         #   정제 데이터 (risk_score, 이상치 제거)
│   │   ├── cleaned_vital_logs/
│   │   ├── parsed_medical_records/
│   │   └── anonymized_dicom/
│   ├── gold/                           #   집계 데이터 (Patient Clinical Summary)
│   │   └── patient_clinical_summary/
│   ├── ai_results/                     #   AI 추론 결과
│   │   ├── biomedclip_matching.json    #   BioMedCLIP 영상-텍스트 유사도 결과
│   │   └── processing_logs.json        #   처리 시간 및 단계별 통계
│   ├── mlflow/                         #   MLflow 실험 데이터
│   │   ├── experiment_report.json      #   실험 요약 리포트
│   │   └── mlruns/                     #   MLflow 트래킹 데이터
│   ├── pipeline_execution.log          #   전체 실행 로그
│   └── NOTIFICATION.md                 #   후속 작업 목록
│
└── README.md                           #   이 파일
```

## 🔬 Pipeline Stages

| Stage | 역할 | Databricks 원본 | 주요 처리 |
|-------|------|-----------------|----------|
| **Bronze** | Raw 적재 | `10_Bronze_Ingestion.ipynb` | CSV/HL7/DICOM → Parquet, 메타데이터 추가 |
| **Silver** | 정제 | `20_Silver_Refinement.ipynb` | Null/이상치 제거, **Risk Score** 계산 (0.0~1.0), 중복 제거, PHI 익명화 |
| **Gold** | 집계 | `30_Gold_Aggregation.ipynb` | 환자별 바이탈 평균/최대, 트렌드 분석, 임상 요약 테이블 |
| **AI Inference** | 영상 분석 | `42_BioMedCLIP_Matching.ipynb` | **BioMedCLIP** 모델로 흉부 X-ray vs 10개 후보 진단 유사도 분석 |
| **MLflow** | 실험 추적 | `50_MLflow_Experiment_Setup.ipynb` | 모델 파라미터, 메트릭, 아티팩트 로깅 (Image Analysis + Risk Prediction) |

## 🧠 AI Models

### BioMedCLIP
- **모델**: `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`
- **역할**: 의료 영상과 텍스트 간 코사인 유사도 계산 (Zero-Shot Classification)
- **토큰화**: PubMedBERT 기반 HuggingFace AutoTokenizer
- **후보 진단**: Pulmonary TB, Pneumonia, Pleural Effusion, Pneumothorax 등 10개
- **출력**: Top-5 진단 + 유사도 점수 + Urgency Level (CRITICAL/WARNING/STABLE)

## 📊 Key Metrics (Sample Result — 환자 김철수)

| Metric | Value |
|--------|-------|
| Avg Heart Rate | 105.6 bpm |
| Avg SpO2 | 91.9% |
| Overall Risk Score | 0.227 |
| Max Risk Score | 0.5 |
| Vital Trend | Rising |
| Top BioMedCLIP Diagnosis | Pleural effusion, bilateral (0.380) |
| Urgency Level | STABLE |
| BioMedCLIP Inference Time | 4.82s (CPU) |

## 🚀 How to Run

```bash
# 1. 가상환경 활성화
cd TEST_Databricks
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# 2. 파이프라인 실행
python run_databricks_pipeline.py

# 3. 결과 확인
ls ../TEST_Result/
cat ../TEST_Result/ai_results/biomedclip_matching.json
```

### 필수 패키지
```
torch (CPU)
open_clip_torch
transformers
mlflow
pandas
numpy
Pillow
```
## 🔗 Related Repositories

| Repository | Description |
|------------|-------------|
| `Databricks/` | 원본 Databricks 노트북 코드 (Spark/Delta Lake 버전) |
| `Document/` | 프로젝트 제안서 및 기술 문서 |
| `ambulance-vital-monitor/` | 구급차 바이탈 모니터 앱 |
| `emergency-room-dashboard/` | 응급실 대시보드 |
| `LLM as Judge Pipeline/` | LLM-as-a-Judge 평가 파이프라인 |

## 🔄 Databricks 레포 vs TEST_Platform 비교

> **이 레포는 `Databricks/` 레포의 노트북 코드가 실제로 동작함을 로컬에서 검증하는 환경입니다.**

### ✅ 동일한 결과를 얻는 부분 (로직 동일)

| 단계 | Databricks 노트북 (Spark) | TEST_Platform 로컬 (Pandas) |
|------|--------------------------|---------------------------|
| **Bronze** | `10_Bronze_Ingestion.ipynb` | `run_databricks_pipeline.py` |
| **Silver** | `20_Silver_Refinement.ipynb` | 동일 로직 (Risk Score 계산식, 이상치 범위) |
| **Gold** | `30_Gold_Aggregation.ipynb` | 동일 로직 (groupBy → agg, 트렌드 분석) |
| **BioMedCLIP** | `42_BioMedCLIP_Matching.ipynb` | 동일 모델 + 동일 후보 진단 10개 |
| **MLflow** | `50_MLflow_Experiment_Setup.ipynb` | 동일 실험 구조 (Image_Analysis + Risk_Prediction) |

### ⚠️ 환경 차이

| 항목 | Databricks 클러스터 | TEST_Platform 로컬 |
|------|-------------------|-------------------|
| 처리 엔진 | **Spark + Photon Engine** | Pandas (단일 CPU) |
| 저장소 | **Delta Lake (ADLS Gen2)** | Parquet (로컬 파일) |
| GPU | 클러스터 GPU 가능 | CPU only (추론 4.8s) |
| 거버넌스 | **Unity Catalog** | 없음 (파일 기반) |
| GMAI-VL | GPU로 실행 가능 | ❌ 미실행 (GPU 필요) |
| OpenAI SOAP | API 키로 실행 | ❌ 미실행 (키 필요) |
| LLM-as-Judge | GPT-4 평가 | ❌ 미실행 (키 필요) |

> 💡 **데이터 처리 로직과 AI 추론 결과는 동일합니다.** 차이는 Spark vs Pandas (처리 엔진)와 Delta Lake vs Parquet (저장 포맷)뿐이며, 같은 데이터에 같은 변환을 적용하므로 결과 값은 동일합니다.

---


## 📋 Deferred Tasks

- [ ] **GMAI-VL** 모델 추론 (GPU 환경 필요)
- [ ] **OpenAI API** 연동 (SOAP Note 자동 생성)
- [ ] **LLM-as-a-Judge** 평가 (GPT-4 기반 AI 결과 보정)
- [ ] **A/B Test** (원본 AI vs Judge 보정 결과 비교)
- [ ] **Databricks 클러스터** 실행 (Unity Catalog + Delta Lake + ADLS Gen2)

## 📝 License

This project is part of the Azure Databricks MLOps Medical Platform initiative.

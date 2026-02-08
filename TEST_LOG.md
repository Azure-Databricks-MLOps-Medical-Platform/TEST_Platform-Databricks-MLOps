# 📋 TEST_LOG — 파이프라인 테스트 실행 기록

> 환경: Windows 11, Python 3.13, CPU (no GPU)  
> 날짜: 2026-02-08  
> 대상: 환자 김철수 (M00001, 58세/M, 폐결핵 급성 발작)

---

## Test #1 — 로컬 시뮬레이션 파이프라인
| 항목 | 내용 |
|------|------|
| **시각** | 2026-02-08 약 13:30 |
| **스크립트** | `run_local_pipeline.py` |
| **목적** | Databricks 없이 Pandas로 Medallion 파이프라인 시뮬레이션 |
| **결과** | ⚠️ 부분 성공 |

### 상세 로그
```
[13:30] PySpark 기반 실행 시도 → 실패 (winutils.exe 미설치)
[13:35] Pandas 기반으로 전체 재작성
[13:40] Bronze/Silver/Gold 시뮬레이션 성공
[13:42] AI 추론 → 시뮬레이션 (SOAP 노트 하드코딩)
[13:45] 결과 → output/ 폴더 저장 완료
```

### 문제점
- PySpark가 Windows에서 Hadoop winutils.exe 필요 → **Pandas로 전환**
- AI 추론이 시뮬레이션이라 실제 모델 미사용
- MLflow 미적용

### 비고
> 이 테스트는 파이프라인 구조 검증용. 실제 Databricks 노트북 코드 미사용.

---

## Test #2 — 실제 Databricks 노트북 코드 + BioMedCLIP (실패)
| 항목 | 내용 |
|------|------|
| **시각** | 2026-02-08 14:18 ~ 14:24 |
| **스크립트** | `run_databricks_pipeline.py` |
| **목적** | 실제 Databricks 노트북 로직 + BioMedCLIP + MLflow 실행 |
| **결과** | ❌ 실패 (Tokenizer 호환성 문제) |

### 상세 로그
```
[14:18:54] Bronze Layer Ingestion 시작
[14:18:54] BRONZE 적재 완료: vital=48, medical=5, dicom=1, emergency=1 (0.093s)
[14:18:54] Silver Layer Refinement 시작
[14:18:54] SILVER 정제 완료: risk분포={Warning:24, Normal:15, Critical:9} (0.034s)
[14:18:54] Gold Layer Aggregation 시작
[14:18:54] GOLD 집계 완료: avg_HR=105.6, SpO2=91.9%, risk=0.227 (0.033s)
[14:18:59] BioMedCLIP AI Inference 시작
[14:18:59] PyTorch + PIL 로드 완료
[14:19:24] BioMedCLIP 모델 다운로드 (784MB, HuggingFace Hub)
[14:19:40] ❌ BioMedCLIP 로드 실패: "pip install transformers" 필요
[14:19:40] MLflow Experiment Tracking 시작 (fallback 모드)
[14:19:41] MLflow 실험 2개 기록 완료
[14:19:41] Pipeline 완료 (fallback — BioMedCLIP 실패)
```

### 시도한 수정 (2회)
1. **`transformers` 설치 후 재실행** → `encode_plus` 속성 에러 (HF Tokenizer 비호환)
2. **`open_clip.tokenize()` 폴백** → `index out of range in self` 에러 (임베딩 범위 초과)

### 원인 분석
- BioMedCLIP은 PubMedBERT 텍스트 인코더 사용
- `open_clip.get_tokenizer()`가 반환하는 HF Wrapper와 `open_clip.tokenize()` 모두 호환 안됨
- **해결**: HuggingFace `AutoTokenizer.from_pretrained()` 직접 사용 필요

---

## Test #3 — 실제 BioMedCLIP + MLflow (성공) ✅
| 항목 | 내용 |
|------|------|
| **시각** | 2026-02-08 14:26:04 ~ 14:26:38 |
| **스크립트** | `run_databricks_pipeline.py` (AutoTokenizer 적용) |
| **목적** | PubMedBERT AutoTokenizer로 BioMedCLIP 토큰화 수정 후 전체 파이프라인 실행 |
| **결과** | ✅ 성공 (Exit Code 0) |

### 상세 로그
```
[14:26:04.548] INIT    - Bronze Layer Ingestion 시작
[14:26:04.641] BRONZE  - 적재 완료: vital=48, medical=5, dicom=1, emergency=1 (0.093s)
[14:26:04.642] INIT    - Silver Layer Refinement 시작
[14:26:04.678] SILVER  - 정제 완료: null=0, outlier=0, dedup=0, risk={W:24,N:15,C:9} (0.034s)
[14:26:04.678] INIT    - Gold Layer Aggregation 시작
[14:26:04.712] GOLD    - 집계 완료: avg_HR=105.6, SpO2=91.9%, risk=0.227, trend=rising (0.033s)
[14:26:04.715] INIT    - BioMedCLIP AI Inference 시작
[14:26:09.581] AI_LOAD - PyTorch + PIL 로드 완료
[14:26:29.906] AI_LOAD - BioMedCLIP 모델 + PubMedBERT Tokenizer 로드 완료 (20.324s)
[14:26:29.967] AI_PRE  - 이미지 전처리 완료: M00001_CXR_20260208.jpeg
[14:26:34.795] AI_INF  - BioMedCLIP 추론 완료 (10 candidates) (4.820s)
[14:26:34.800] AI_DONE - BioMedCLIP 분석 결과 저장 완료 (30.083s)
[14:26:34.800] INIT    - MLflow Experiment Tracking 시작
[14:26:37.524] MLFLOW  - 실험 생성: DMD_Medical_AI/Image_Analysis
[14:26:37.568] MLFLOW  - 실험 생성: DMD_Medical_AI/Risk_Prediction
[14:26:38.015] MLFLOW  - BioMedCLIP 실험 기록 완료
[14:26:38.115] MLFLOW  - Risk Prediction 실험 기록 완료
[14:26:38.289] MLFLOW  - MLflow 실험 트래킹 완료 (2 runs) (3.488s)
```

### BioMedCLIP 추론 결과 (Top 5)
| Rank | Diagnosis | Similarity |
|------|-----------|------------|
| 1 | Pleural effusion, bilateral | **0.3802** |
| 2 | Bacterial pneumonia with consolidation | 0.3680 |
| 3 | Acute ischemic stroke (MCA occlusion) | 0.3500 |
| 4 | Normal chest radiograph | 0.3444 |
| 5 | Pneumothorax with mediastinal shift | 0.3303 |

### 성능 메트릭
| Metric | Value |
|--------|-------|
| 총 실행 시간 | ~34s |
| 모델 로드 (BioMedCLIP) | 20.324s |
| 추론 (10 candidates) | 4.820s |
| Bronze 적재 | 0.093s |
| Silver 정제 | 0.034s |
| Gold 집계 | 0.033s |
| MLflow 트래킹 | 3.488s |

---

## 테스트 환경 요약

### 설치된 패키지
```
torch==2.10.0+cpu
open_clip_torch (latest)
transformers (latest)
mlflow (latest)
pandas, numpy, Pillow
```

### 해결된 이슈
| # | 이슈 | 해결 |
|---|------|------|
| 1 | PySpark winutils.exe 미설치 | Pandas 기반으로 전환 |
| 2 | `transformers` 미설치 | `pip install transformers` |
| 3 | `open_clip.get_tokenizer()` HF Wrapper 비호환 | `AutoTokenizer.from_pretrained()` 직접 사용 |
| 4 | `open_clip.tokenize()` index out of range | PubMedBERT 전용 토큰화 (max_length=256) |

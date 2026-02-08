# 📊 TEST_REPORT — 파이프라인 테스트 결과 보고서

> 테스트 대상: Azure Databricks Medallion Pipeline (Local Adapter)  
> 테스트 일시: 2026-02-08  
> 환경: Windows 11 / Python 3.13 / CPU (PyTorch 2.10.0+cpu)

---

## 1. 전체 테스트 플로우

```mermaid
flowchart TD
    subgraph T1["Test #1 — 로컬 시뮬레이션"]
        T1A[PySpark 실행 시도] -->|❌ winutils.exe 누락| T1B[Pandas 기반 재작성]
        T1B --> T1C[Bronze/Silver/Gold ✅]
        T1C --> T1D[AI 추론 시뮬레이션 ⚠️]
        T1D --> T1E["결과: 구조 검증 통과\n실제 모델 미사용"]
    end

    subgraph T2["Test #2 — 실제 BioMedCLIP (실패)"]
        T2A[Databricks 노트북 코드 적용] --> T2B[Bronze/Silver/Gold ✅]
        T2B --> T2C[BioMedCLIP 784MB 다운로드]
        T2C -->|❌ transformers 미설치| T2D[pip install transformers]
        T2D -->|❌ encode_plus 에러| T2E[open_clip.tokenize 시도]
        T2E -->|❌ index out of range| T2F["결과: Tokenizer 호환성 실패"]
    end

    subgraph T3["Test #3 — AutoTokenizer 적용 (성공) ✅"]
        T3A[AutoTokenizer.from_pretrained 적용] --> T3B[Bronze/Silver/Gold ✅]
        T3B --> T3C[BioMedCLIP 로드 ✅ 20.3s]
        T3C --> T3D[10 후보 추론 ✅ 4.8s]
        T3D --> T3E[MLflow 2 실험 ✅ 3.5s]
        T3E --> T3F["결과: 전체 파이프라인 성공 ✅"]
    end

    T1E -->|"구조 검증 완료\n실제 모델 적용 필요"| T2A
    T2F -->|"원인 분석\nAutoTokenizer로 전환"| T3A

    style T1E fill:#ffa500,color:#000
    style T2F fill:#ff4444,color:#fff
    style T3F fill:#00c853,color:#fff
```

---

## 2. Test #1 — 로컬 시뮬레이션 파이프라인

### 플로우
```mermaid
flowchart LR
    A["📦 patient_kimcs\n(CSV 4종 + Image)"] --> B["🔶 Bronze\nPandas → Parquet"]
    B --> C["🔷 Silver\nNull/Outlier 제거\nRisk Score 계산"]
    C --> D["⭐ Gold\n환자별 집계"]
    D --> E["🤖 AI 시뮬레이션\n(하드코딩)"]
    E --> F["📂 output/"]
```

### 결과 요약
| 구분 | 결과 |
|------|------|
| **실행 스크립트** | `run_local_pipeline.py` |
| **Bronze Ingestion** | ✅ CSV 4종 → Parquet 변환 |
| **Silver Refinement** | ✅ Null/이상치 필터, Risk Score (0.0~1.0) |
| **Gold Aggregation** | ✅ 환자별 평균/최대/트렌드 |
| **AI Inference** | ⚠️ 시뮬레이션 (SOAP 노트 하드코딩) |
| **MLflow** | ❌ 미적용 |
| **Exit Code** | 0 |

### 판정
> ⚠️ **부분 통과** — 파이프라인 구조는 정상이나 실제 AI 모델 미사용

---

## 3. Test #2 — 실제 Databricks 코드 + BioMedCLIP (실패)

### 플로우
```mermaid
flowchart LR
    A["📦 patient_kimcs"] --> B["🔶 Bronze ✅\n0.093s"]
    B --> C["🔷 Silver ✅\n0.034s"]
    C --> D["⭐ Gold ✅\n0.033s"]
    D --> E["🤖 BioMedCLIP\n784MB 다운로드"]
    E -->|"❌ Tokenizer 에러"| F["실패"]
    D --> G["📊 MLflow ✅\n2 experiments"]

    style F fill:#ff4444,color:#fff
```

### 결과 요약
| 구분 | 결과 |
|------|------|
| **실행 스크립트** | `run_databricks_pipeline.py` |
| **Bronze Ingestion** | ✅ vital=48, medical=5, dicom=1, emergency=1 |
| **Silver Refinement** | ✅ Risk분포: Warning=24, Normal=15, Critical=9 |
| **Gold Aggregation** | ✅ avg_HR=105.6, SpO2=91.9%, risk=0.227 |
| **AI Inference** | ❌ BioMedCLIP 모델 로드 성공, Tokenizer 실패 |
| **MLflow** | ✅ 2 experiments (fallback metrics) |
| **Exit Code** | 1 |

### 에러 체인
```
시도 1: transformers 미설치
  → pip install transformers

시도 2: open_clip.get_tokenizer() → HF Wrapper
  → AttributeError: 'HFTokenizer' has no attribute 'encode_plus'

시도 3: open_clip.tokenize() 직접 사용
  → RuntimeError: index out of range in self (PubMedBERT vocab 범위 초과)
```

### 근본 원인
> BioMedCLIP의 텍스트 인코더는 **PubMedBERT** 기반이지만, `open_clip`의 기본 토크나이저는 CLIP 표준 토크나이저를 가정하여 vocab/context_length가 불일치

### 판정
> ❌ **실패** — Bronze/Silver/Gold/MLflow 통과, AI Inference 실패

---

## 4. Test #3 — AutoTokenizer 수정 후 전체 성공 ✅

### 플로우
```mermaid
flowchart LR
    A["📦 patient_kimcs\n(CSV 4종 + JPEG)"] --> B["🔶 Bronze ✅\n0.093s"]
    B --> C["🔷 Silver ✅\n0.034s\nrisk_score 계산"]
    C --> D["⭐ Gold ✅\n0.033s\nPatient Summary"]
    D --> E["🤖 BioMedCLIP ✅\n모델 20.3s + 추론 4.8s"]
    E --> F["📊 MLflow ✅\n2 experiments, 3.5s"]
    F --> G["📂 TEST_Result/\n전체 성공 ✅"]

    style G fill:#00c853,color:#fff
```

### 결과 요약
| 구분 | 결과 | 상세 |
|------|------|------|
| **Bronze** | ✅ | 48 vital + 5 medical + 1 dicom + 1 emergency → Parquet |
| **Silver** | ✅ | Null=0제거, Outlier=0, Dedup=0, Risk: {W:24, N:15, C:9} |
| **Gold** | ✅ | HR=105.6, BP=136.7/87.0, SpO2=91.9%, Risk=0.227, Trend=rising |
| **BioMedCLIP** | ✅ | Top: Pleural effusion bilateral (0.3802), Urgency: STABLE |
| **MLflow** | ✅ | Image_Analysis + Risk_Prediction (2 runs logged) |
| **Exit Code** | **0** | 전체 성공 |

### BioMedCLIP 추론 상세

#### Top-5 Differential Diagnosis
```
 #1  ████████████████  0.3802  Pleural effusion, bilateral
 #2  ███████████████   0.3680  Bacterial pneumonia with consolidation
 #3  ██████████████    0.3500  Acute ischemic stroke (MCA occlusion)
 #4  ██████████████    0.3444  Normal chest radiograph
 #5  █████████████     0.3303  Pneumothorax with mediastinal shift
```

#### Urgency Assessment
| Threshold | Range | Level |
|-----------|-------|-------|
| > 0.8 | - | 🔴 CRITICAL |
| > 0.5 | - | 🟡 WARNING |
| ≤ 0.5 | ← **0.3802** | 🟢 STABLE |

### MLflow 실험 추적

| Experiment | Run Name | Key Metrics |
|------------|----------|-------------|
| `DMD_Medical_AI/Image_Analysis` | `biomedclip_chest_xray_kimcs` | top_similarity=0.3802, load=20.3s, infer=4.8s |
| `DMD_Medical_AI/Risk_Prediction` | `risk_score_vitals_kimcs` | risk=0.227, max_risk=0.5, HR=105.6, SpO2=91.9 |

### 수정 사항 (Test #2 → Test #3)
```diff
- tokenizer = open_clip.get_tokenizer(...)   # HF Wrapper 비호환
- tokens = open_clip.tokenize(texts)         # index out of range
+ from transformers import AutoTokenizer
+ hf_tokenizer = AutoTokenizer.from_pretrained(
+     'microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
+ )
+ text_tokens = hf_tokenizer(texts, padding="max_length",
+     truncation=True, max_length=256, return_tensors="pt")
+ text_features = model.encode_text(text_tokens["input_ids"])
```

### 판정
> ✅ **전체 통과** — Medallion Pipeline + BioMedCLIP + MLflow 모두 정상 작동

---

## 5. 종합 테스트 결과

### 테스트 진행 요약
```mermaid
gantt
    title 파이프라인 테스트 타임라인
    dateFormat  HH:mm
    axisFormat %H:%M

    section Test #1
    로컬 시뮬레이션 파이프라인       :done, t1, 13:30, 15min

    section Test #2
    실제 코드 + 패키지 설치          :crit, t2a, 14:00, 18min
    BioMedCLIP 다운로드 + 실패       :crit, t2b, 14:18, 6min

    section Test #3
    AutoTokenizer 수정 + 성공        :active, t3, 14:26, 12min
```

### 단계별 검증 매트릭스

| 단계 | Test #1 | Test #2 | Test #3 |
|------|---------|---------|---------|
| Bronze Ingestion | ✅ | ✅ | ✅ |
| Silver Refinement | ✅ | ✅ | ✅ |
| Gold Aggregation | ✅ | ✅ | ✅ |
| BioMedCLIP Load | ❌ (없음) | ✅ | ✅ |
| BioMedCLIP Inference | ❌ (시뮬) | ❌ | ✅ |
| MLflow Tracking | ❌ | ✅ | ✅ |
| **최종 판정** | **⚠️** | **❌** | **✅** |

### 최종 출력물 (Test #3 기준)
```
TEST_Result/
├── bronze/         4 Parquet (raw data)
├── silver/         3 Parquet (refine + risk_score)
├── gold/           1 Parquet (patient summary)
├── ai_results/     2 JSON (BioMedCLIP + processing logs)
├── mlflow/         실험 데이터 + report.json
├── pipeline_execution.log
└── NOTIFICATION.md
```

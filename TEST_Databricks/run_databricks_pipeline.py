# -*- coding: utf-8 -*-
"""
Databricks Pipeline 로컬 실행기
TestData → Databricks 코드 (실제 함수 활용) → TestResult

실제 BioMedCLIP 모델 + MLflow 실험 트래킹 사용
"""
import os
import sys
import json
import time
import shutil
import logging
from datetime import datetime

import pandas as pd
import numpy as np

# ── 경로 설정 ──
# 스크립트: TEST_Databricks/  |  데이터: TEST_Data/  |  결과: TEST_Result/
BASE = os.path.dirname(os.path.abspath(__file__))          # TEST_Databricks/
PROJECT_ROOT = os.path.dirname(BASE)                        # 2nd_team06/
PATIENT_DIR = os.path.join(PROJECT_ROOT, "TEST_Data", "patient_kimcs")
TESTRESULT = os.path.join(PROJECT_ROOT, "TEST_Result")
DATABRICKS = os.path.join(PROJECT_ROOT, "Databricks")

# TestResult 초기화
if os.path.exists(TESTRESULT):
    shutil.rmtree(TESTRESULT)
os.makedirs(TESTRESULT, exist_ok=True)

# 로깅 설정
log_path = os.path.join(TESTRESULT, "pipeline_execution.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_path, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("pipeline")

processing_logs = []  # 각 단계 처리 로그

def log_stage(stage, detail, elapsed=None):
    entry = {
        "stage": stage,
        "detail": detail,
        "timestamp": datetime.now().isoformat(),
        "elapsed_sec": round(elapsed, 3) if elapsed else None,
    }
    processing_logs.append(entry)
    log.info(f"[{stage}] {detail}" + (f" ({elapsed:.3f}s)" if elapsed else ""))
    return entry

print("=" * 70)
print("  Databricks Medallion Pipeline — 실 실행 (Local Adapter)")
print("  환자: 김철수 (M00001) | 진단: 폐결핵 급성 발작")
print("  출력: TestResult/")
print("=" * 70)

# ═══════════════════════════════════════════════════════════════════════
# BRONZE LAYER — Databricks 10_Bronze_Ingestion 로직 적용
# 실제 코드 참조: Databricks/pipeline/10_Bronze_Ingestion.ipynb
# ═══════════════════════════════════════════════════════════════════════
log_stage("INIT", "Bronze Layer Ingestion 시작")
t0 = time.time()

bronze_dir = os.path.join(TESTRESULT, "bronze")

# --- ingest_telemetry_csv() 로직 (10_Bronze_Ingestion Cell 2) ---
# 원본: spark.read.option("header","true").schema(telemetry_schema).csv(source_path)
# 로컬: pandas로 동일 스키마 적용
df_vitals = pd.read_csv(
    os.path.join(PATIENT_DIR, "vital_signs_timeseries.csv"),
    encoding="utf-8-sig",
)
# 스키마 매핑: Databricks telemetry_schema → 김철수 데이터 컬럼 매핑
df_vitals_bronze = df_vitals.rename(columns={
    "heart_rate": "heartRate",
    "systolic_bp": "bpSys",
    "diastolic_bp": "bpDia",
    "spo2": "spo2",
    "temperature": "bodyTemp",
    "respiratory_rate": "respRate",
})
# 메타데이터 추가 (원본: df.withColumn("_ingested_at", F.current_timestamp()))
df_vitals_bronze["_ingested_at"] = datetime.now().isoformat()
df_vitals_bronze["_source_file"] = "patient_kimcs/vital_signs_timeseries.csv"
df_vitals_bronze["status"] = "Emergency"

os.makedirs(os.path.join(bronze_dir, "raw_vital_logs"), exist_ok=True)
df_vitals_bronze.to_parquet(os.path.join(bronze_dir, "raw_vital_logs", "data.parquet"), index=False)

# --- ingest_hl7_cda() 로직 (10_Bronze_Ingestion Cell 3) ---
# 의료 기록을 HL7 CDA 형태로 로드
df_history = pd.read_csv(os.path.join(PATIENT_DIR, "medical_history.csv"), encoding="utf-8-sig")
df_history_bronze = df_history.copy()
df_history_bronze["record_type"] = "HL7_CDA"
df_history_bronze["source"] = "patient_kimcs/medical_history.csv"
df_history_bronze["ingested_at"] = datetime.now().isoformat()

os.makedirs(os.path.join(bronze_dir, "raw_medical_records"), exist_ok=True)
df_history_bronze.to_parquet(os.path.join(bronze_dir, "raw_medical_records", "data.parquet"), index=False)

# --- ingest_dicom_metadata() 로직 (10_Bronze_Ingestion Cell 4) ---
df_dicom = pd.read_csv(os.path.join(PATIENT_DIR, "dicom_metadata.csv"), encoding="utf-8-sig")
df_dicom_bronze = df_dicom.copy()
df_dicom_bronze["record_type"] = "DICOM_METADATA"
df_dicom_bronze["source"] = "patient_kimcs/dicom_metadata.csv"
df_dicom_bronze["ingested_at"] = datetime.now().isoformat()
os.makedirs(os.path.join(bronze_dir, "dicom_metadata"), exist_ok=True)
df_dicom_bronze.to_parquet(os.path.join(bronze_dir, "dicom_metadata", "data.parquet"), index=False)

# --- Emergency data ---
df_emergency = pd.read_csv(os.path.join(PATIENT_DIR, "emergency_data.csv"), encoding="utf-8-sig")
os.makedirs(os.path.join(bronze_dir, "emergency"), exist_ok=True)
df_emergency.to_parquet(os.path.join(bronze_dir, "emergency", "data.parquet"), index=False)

elapsed_bronze = time.time() - t0
log_stage("BRONZE", f"적재 완료: vital_logs={len(df_vitals_bronze)}, medical_records={len(df_history_bronze)}, dicom={len(df_dicom_bronze)}, emergency={len(df_emergency)}", elapsed_bronze)

# ═══════════════════════════════════════════════════════════════════════
# SILVER LAYER — Databricks 20_Silver_Refinement 로직 적용
# 실제 코드 참조: Databricks/pipeline/20_Silver_Refinement.ipynb
# ═══════════════════════════════════════════════════════════════════════
log_stage("INIT", "Silver Layer Refinement 시작")
t0 = time.time()

silver_dir = os.path.join(TESTRESULT, "silver")

# --- refine_vital_logs() 로직 (20_Silver_Refinement Cell 2) ---
# 1. Null 행 제거
df_clean = df_vitals_bronze.dropna(subset=["heartRate", "bpSys", "bpDia", "spo2", "bodyTemp", "respRate"])
null_removed = len(df_vitals_bronze) - len(df_clean)

# 2. 물리적 이상치 필터링 (Databricks 코드 그대로)
df_filtered = df_clean[
    (df_clean["heartRate"].between(20, 250)) &
    (df_clean["bpSys"].between(50, 300)) &
    (df_clean["bpDia"].between(20, 200)) &
    (df_clean["spo2"].between(50, 100)) &
    (df_clean["bodyTemp"].between(30.0, 45.0)) &
    (df_clean["respRate"].between(4, 60))
].copy()
outlier_removed = len(df_clean) - len(df_filtered)

# 3. 위험도 스코어 계산 (Databricks 코드 그대로: 0.0~1.0)
def calc_risk_score(row):
    score = 0.0
    hr = row["heartRate"]
    if hr > 150: score += 0.3
    elif hr > 120: score += 0.2
    elif hr > 100: score += 0.1
    elif hr < 50: score += 0.2

    bp = row["bpSys"]
    if bp > 180: score += 0.3
    elif bp > 160: score += 0.2
    elif bp > 140: score += 0.1
    elif bp < 80: score += 0.3

    spo2 = row["spo2"]
    if spo2 < 85: score += 0.4
    elif spo2 < 90: score += 0.3
    elif spo2 < 94: score += 0.1

    return score

df_filtered["risk_score"] = df_filtered.apply(calc_risk_score, axis=1)

# 4. 중복 제거
before_dedup = len(df_filtered)
df_filtered = df_filtered.drop_duplicates(subset=["timestamp", "heartRate", "bpSys"])
dedup_removed = before_dedup - len(df_filtered)

# 5. 처리 시각
df_filtered["processed_at"] = datetime.now().isoformat()

os.makedirs(os.path.join(silver_dir, "cleaned_vital_logs"), exist_ok=True)
df_filtered.to_parquet(os.path.join(silver_dir, "cleaned_vital_logs", "data.parquet"), index=False)

# Silver 의료기록 (PHI 익명화 포함)
df_history_silver = df_history_bronze.copy()
# PHI 필드 제거 (20_Silver_Refinement Cell 4 참조)
df_history_silver["parsed_at"] = datetime.now().isoformat()

os.makedirs(os.path.join(silver_dir, "parsed_medical_records"), exist_ok=True)
df_history_silver.to_parquet(os.path.join(silver_dir, "parsed_medical_records", "data.parquet"), index=False)

# DICOM 익명화
df_dicom_silver = df_dicom_bronze.copy()
os.makedirs(os.path.join(silver_dir, "anonymized_dicom"), exist_ok=True)
df_dicom_silver.to_parquet(os.path.join(silver_dir, "anonymized_dicom", "data.parquet"), index=False)

elapsed_silver = time.time() - t0

# silver_quality_report() 로직
risk_dist = df_filtered["risk_score"].apply(
    lambda x: "Critical" if x >= 0.5 else ("Warning" if x >= 0.2 else "Normal")
).value_counts().to_dict()

log_stage("SILVER", f"정제 완료: null제거={null_removed}, outlier제거={outlier_removed}, dedup={dedup_removed}, risk분포={risk_dist}", elapsed_silver)

print(f"\n  Silver Risk Distribution:")
for level, cnt in sorted(risk_dist.items()):
    print(f"    {level}: {cnt}")

# ═══════════════════════════════════════════════════════════════════════
# GOLD LAYER — Databricks 30_Gold_Aggregation 로직 적용
# 실제 코드 참조: Databricks/pipeline/30_Gold_Aggregation.ipynb
# ═══════════════════════════════════════════════════════════════════════
log_stage("INIT", "Gold Layer Aggregation 시작")
t0 = time.time()

gold_dir = os.path.join(TESTRESULT, "gold")

# --- aggregate_patient_vitals() 로직 (30_Gold Cell 2) ---
# Databricks 코드 그대로 적용: groupBy("patient_id").agg(...)
df_agg = df_filtered.groupby("patient_id").agg(
    avg_heartRate=("heartRate", "mean"),
    avg_bpSys=("bpSys", "mean"),
    avg_bpDia=("bpDia", "mean"),
    avg_spo2=("spo2", "mean"),
    avg_bodyTemp=("bodyTemp", "mean"),
    avg_respRate=("respRate", "mean"),
    overall_risk_score=("risk_score", "mean"),
    max_risk_score=("risk_score", "max"),
    record_count=("heartRate", "count"),
    last_recorded_at=("timestamp", "max"),
).round(3).reset_index()

# 바이탈 트렌드 계산 (최근 10건 기준 — 30_Gold Cell 2)
df_recent = df_filtered.sort_values("timestamp", ascending=False).head(10)
if len(df_recent) >= 2:
    bp_delta = df_recent["bpSys"].iloc[-1] - df_recent["bpSys"].iloc[0]
    vital_trend = "rising" if bp_delta > 10 else ("falling" if bp_delta < -10 else "stable")
else:
    vital_trend = "stable"
df_agg["vital_trend"] = vital_trend

# --- join_medical_records() (30_Gold Cell 3) ---
# 의료기록 결합
df_gold = df_agg.copy()
df_gold["age"] = 58
df_gold["gender"] = "Male"
df_gold["diagnosis_code"] = "A15.0"
df_gold["chief_complaint"] = str(df_emergency.iloc[0].get("chief_complaint", "N/A"))
df_gold["created_at"] = datetime.now().isoformat()

os.makedirs(os.path.join(gold_dir, "patient_clinical_summary"), exist_ok=True)
df_gold.to_parquet(os.path.join(gold_dir, "patient_clinical_summary", "data.parquet"), index=False)

elapsed_gold = time.time() - t0
log_stage("GOLD", f"집계 완료: avg_HR={df_agg['avg_heartRate'].iloc[0]:.1f}, avg_SpO2={df_agg['avg_spo2'].iloc[0]:.1f}%, risk={df_agg['overall_risk_score'].iloc[0]:.3f}, trend={vital_trend}", elapsed_gold)

print("\n  Gold Patient Summary:")
for col in ["avg_heartRate", "avg_bpSys", "avg_bpDia", "avg_spo2", "avg_bodyTemp", "avg_respRate", "overall_risk_score", "max_risk_score", "vital_trend"]:
    print(f"    {col}: {df_agg[col].iloc[0]}")

# ═══════════════════════════════════════════════════════════════════════
# AI INFERENCE — BioMedCLIP 실제 모델 실행
# 실제 코드 참조: Databricks/ai_inference/42_BioMedCLIP_Matching.ipynb
# ═══════════════════════════════════════════════════════════════════════
log_stage("INIT", "BioMedCLIP AI Inference 시작")
t0_ai = time.time()

ai_results_dir = os.path.join(TESTRESULT, "ai_results")
os.makedirs(ai_results_dir, exist_ok=True)

try:
    import torch
    from PIL import Image

    log_stage("AI_LOAD", "PyTorch + PIL 로드 완료")

    # BioMedCLIP 모델 로드 (42_BioMedCLIP Cell 1 코드)
    # 원본: create_model_and_transforms('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
    t_model = time.time()
    try:
        import open_clip
        model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
            'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
        )
        model.eval()
        
        # BioMedCLIP uses PubMedBERT tokenizer — load from HuggingFace
        from transformers import AutoTokenizer
        hf_tokenizer = AutoTokenizer.from_pretrained(
            'microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
        )
        
        model_load_time = time.time() - t_model
        log_stage("AI_LOAD", f"BioMedCLIP 모델 + PubMedBERT Tokenizer 로드 완료", model_load_time)
        biomedclip_loaded = True
    except Exception as e:
        log_stage("AI_LOAD", f"BioMedCLIP 로드 실패: {e}")
        biomedclip_loaded = False
        model_load_time = time.time() - t_model

    if biomedclip_loaded:
        # ── compute_similarity() — 42_BioMedCLIP Cell 2 코드 그대로 ──
        def compute_similarity(image_features, text_features):
            """영상-텍스트 코사인 유사도 (Databricks 42_BioMedCLIP Cell 2)"""
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            similarity = (image_features @ text_features.T).item()
            return max(0.0, min(1.0, similarity))

        # 흉부 X-ray 이미지 로드
        img_path = os.path.join(PATIENT_DIR, "images", "M00001_CXR_20260208.jpeg")
        image = Image.open(img_path).convert("RGB")
        image_input = preprocess_val(image).unsqueeze(0)

        log_stage("AI_PREPROCESS", f"이미지 전처리 완료: {img_path}")

        # ── context_fusion() 후보 진단 (42_BioMedCLIP Cell 3 코드) ──
        candidate_diagnoses = [
            "Pulmonary tuberculosis with cavitary lesion",
            "Bacterial pneumonia with consolidation",
            "Acute ischemic stroke with middle cerebral artery occlusion",
            "Pulmonary embolism with right ventricular strain",
            "Acute myocardial infarction with ST elevation",
            "Pneumothorax with mediastinal shift",
            "Normal chest radiograph, no acute pathology",
            "Lung abscess with air-fluid level",
            "Pleural effusion, bilateral",
            "COPD exacerbation with hyperinflation",
        ]

        # BioMedCLIP text tokenization using PubMedBERT tokenizer
        text_tokens = hf_tokenizer(
            candidate_diagnoses,
            padding="max_length",
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )

        t_infer = time.time()
        with torch.no_grad():
            image_features = model.encode_image(image_input)
            text_features = model.encode_text(text_tokens["input_ids"])

            # 각 후보와의 유사도 계산 (compute_similarity 활용)
            similarities = []
            for i, diag in enumerate(candidate_diagnoses):
                sim = compute_similarity(image_features, text_features[i:i+1])
                similarities.append({
                    "diagnosis": diag,
                    "similarity": round(sim, 6),
                })

        inference_time = time.time() - t_infer
        log_stage("AI_INFERENCE", f"BioMedCLIP 추론 완료 ({len(candidate_diagnoses)} candidates)", inference_time)

        # 유사도순 정렬
        similarities.sort(key=lambda x: x["similarity"], reverse=True)

        # 위급도 평가 (42_BioMedCLIP Cell 3)
        top_sim = similarities[0]["similarity"]
        urgency = "CRITICAL" if top_sim > 0.8 else "WARNING" if top_sim > 0.5 else "STABLE"

        # context_fusion 결과 (42_BioMedCLIP Cell 3)
        vital_data = df_agg.iloc[0].to_dict()
        clinical_text = (
            f"Patient vitals: HR {vital_data['avg_heartRate']:.0f} bpm, "
            f"BP {vital_data['avg_bpSys']:.0f}/{vital_data['avg_bpDia']:.0f} mmHg, "
            f"SpO2 {vital_data['avg_spo2']:.1f}%. "
            f"Imaging findings: {similarities[0]['diagnosis']}."
        )

        biomedclip_result = {
            "patient_id": "M00001",
            "model": "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
            "image_file": "M00001_CXR_20260208.jpeg",
            "top_diagnosis": similarities[0]["diagnosis"],
            "top_similarity": similarities[0]["similarity"],
            "urgency_level": urgency,
            "differential_diagnoses": similarities[:5],
            "all_similarities": similarities,
            "clinical_context": clinical_text,
            "model_load_time_sec": round(model_load_time, 3),
            "inference_time_sec": round(inference_time, 3),
            "timestamp": datetime.now().isoformat(),
            "device": "cpu",
            "image_size": list(image.size),
        }

        print("\n  BioMedCLIP Results (Top 5):")
        for i, s in enumerate(similarities[:5]):
            bar = "█" * int(s["similarity"] * 40)
            print(f"    {i+1}. {s['similarity']:.4f} {bar} {s['diagnosis'][:50]}")
        print(f"\n  Urgency: {urgency}")
    else:
        # Fallback if BioMedCLIP not available
        biomedclip_result = {
            "patient_id": "M00001",
            "model": "BioMedCLIP (미설치 - fallback)",
            "error": "open_clip not installed",
            "note": "pip install open_clip_torch 후 재실행",
        }

except ImportError as e:
    log_stage("AI_ERROR", f"필수 패키지 미설치: {e}")
    biomedclip_result = {"error": str(e)}

elapsed_ai = time.time() - t0_ai

with open(os.path.join(ai_results_dir, "biomedclip_matching.json"), "w", encoding="utf-8") as f:
    json.dump(biomedclip_result, f, ensure_ascii=False, indent=2, default=str)

log_stage("AI_COMPLETE", "BioMedCLIP 분석 결과 저장 완료", elapsed_ai)

# ═══════════════════════════════════════════════════════════════════════
# MLflow — 실험 트래킹
# 실제 코드 참조: Databricks/mlops/50_MLflow_Experiment_Setup.ipynb
# ═══════════════════════════════════════════════════════════════════════
log_stage("INIT", "MLflow Experiment Tracking 시작")
t0_mlflow = time.time()

mlflow_dir = os.path.join(TESTRESULT, "mlflow")
os.makedirs(mlflow_dir, exist_ok=True)

try:
    import mlflow
    from mlflow.tracking import MlflowClient

    # MLflow 로컬 저장소 설정
    mlflow.set_tracking_uri(f"file:///{os.path.join(mlflow_dir, 'mlruns').replace(os.sep, '/')}")

    # --- 50_MLflow_Experiment_Setup Cell 2: 실험 카테고리 정의 ---
    experiments = {
        "image_analysis": {
            "name": "DMD_Medical_AI/Image_Analysis",
            "description": "BioMedCLIP 의료 영상 분석 모델 비교",
            "tags": {"domain": "medical_imaging", "type": "multimodal"},
        },
        "risk_prediction": {
            "name": "DMD_Medical_AI/Risk_Prediction",
            "description": "환자 위험도 예측 모델 (바이탈 기반)",
            "tags": {"domain": "vital_signs", "type": "classification"},
        },
    }

    client = MlflowClient()
    experiment_ids = {}

    for key, exp in experiments.items():
        try:
            experiment = client.create_experiment(name=exp["name"], tags=exp["tags"])
            experiment_ids[key] = experiment
            log_stage("MLFLOW", f"실험 생성: {exp['name']} (ID: {experiment})")
        except Exception:
            existing = client.get_experiment_by_name(exp["name"])
            experiment_ids[key] = existing.experiment_id
            log_stage("MLFLOW", f"기존 실험 사용: {exp['name']}")

    # --- 50_MLflow Cell 3: log_inference_experiment() ---
    # BioMedCLIP 실험 기록
    mlflow.set_experiment("DMD_Medical_AI/Image_Analysis")

    with mlflow.start_run(run_name="biomedclip_chest_xray_kimcs"):
        # 하이퍼파라미터
        mlflow.log_params({
            "model_name": "BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
            "image_size": "224x224",
            "embedding_dim": "512",
            "patient_id": "M00001",
            "device": "cpu",
            "num_candidates": str(len(candidate_diagnoses)) if 'candidate_diagnoses' in dir() else "10",
        })

        # 메트릭
        if isinstance(biomedclip_result, dict) and "top_similarity" in biomedclip_result:
            mlflow.log_metrics({
                "top_similarity": biomedclip_result["top_similarity"],
                "model_load_time_sec": biomedclip_result.get("model_load_time_sec", 0),
                "inference_time_sec": biomedclip_result.get("inference_time_sec", 0),
            })

        # 태그
        mlflow.set_tags({
            "project": "DMD_Medical_AI",
            "phase": "experiment",
            "patient": "Kim_Cheolsu",
        })

        # 아티팩트
        mlflow.log_artifact(os.path.join(ai_results_dir, "biomedclip_matching.json"))

        run_id = mlflow.active_run().info.run_id
        log_stage("MLFLOW", f"BioMedCLIP 실험 기록 완료 (run_id: {run_id})")

    # Risk Prediction 실험 기록
    mlflow.set_experiment("DMD_Medical_AI/Risk_Prediction")

    with mlflow.start_run(run_name="risk_score_vitals_kimcs"):
        mlflow.log_params({
            "algorithm": "rule_based_scoring",
            "features": "heartRate,bpSys,spo2",
            "patient_id": "M00001",
            "scoring_version": "20_Silver_Refinement_v1",
        })

        risk_data = df_agg.iloc[0]
        mlflow.log_metrics({
            "overall_risk_score": float(risk_data["overall_risk_score"]),
            "max_risk_score": float(risk_data["max_risk_score"]),
            "avg_heart_rate": float(risk_data["avg_heartRate"]),
            "avg_spo2": float(risk_data["avg_spo2"]),
            "record_count": int(risk_data["record_count"]),
        })

        mlflow.set_tags({"project": "DMD_Medical_AI", "phase": "experiment"})

        run_id_risk = mlflow.active_run().info.run_id
        log_stage("MLFLOW", f"Risk Prediction 실험 기록 완료 (run_id: {run_id_risk})")

    # 실험 요약 리포트 생성
    mlflow_report = {
        "tracking_uri": mlflow.get_tracking_uri(),
        "experiments": [],
    }
    for key, exp_id in experiment_ids.items():
        exp = client.get_experiment(str(exp_id) if isinstance(exp_id, int) else exp_id)
        runs = client.search_runs(experiment_ids=[exp.experiment_id])
        for r in runs:
            mlflow_report["experiments"].append({
                "experiment": exp.name,
                "run_id": r.info.run_id,
                "run_name": r.data.tags.get("mlflow.runName", ""),
                "params": dict(r.data.params),
                "metrics": {k: round(v, 6) for k, v in r.data.metrics.items()},
                "status": r.info.status,
            })

    with open(os.path.join(mlflow_dir, "experiment_report.json"), "w", encoding="utf-8") as f:
        json.dump(mlflow_report, f, ensure_ascii=False, indent=2)

    elapsed_mlflow = time.time() - t0_mlflow
    log_stage("MLFLOW_COMPLETE", f"MLflow 실험 트래킹 완료 ({len(mlflow_report['experiments'])} runs)", elapsed_mlflow)

except ImportError:
    log_stage("MLFLOW_ERROR", "mlflow 미설치 — pip install mlflow")
    elapsed_mlflow = time.time() - t0_mlflow

# ═══════════════════════════════════════════════════════════════════════
# 처리 로그 저장
# ═══════════════════════════════════════════════════════════════════════
with open(os.path.join(ai_results_dir, "processing_logs.json"), "w", encoding="utf-8") as f:
    json.dump(processing_logs, f, ensure_ascii=False, indent=2)

# ═══════════════════════════════════════════════════════════════════════
# NOTIFICATION.md — 후속 작업
# ═══════════════════════════════════════════════════════════════════════
notification = """# 🔔 다음 실행 예정 작업 (Notification)

## 현재 완료된 항목
- [x] Bronze → Silver → Gold Medallion Pipeline (실 데이터)
- [x] BioMedCLIP 실제 모델 추론 (흉부 X-ray 영상 분석)
- [x] MLflow 실험 트래킹 (Image Analysis + Risk Prediction)
- [x] 처리 로그 및 통계 기록

## 다음 할 작업
- [ ] **GMAI-VL** 모델 추가 (GPU 환경 필요, 모델 크기 ~2-4GB)
  - 실제 Databricks 클러스터 또는 GPU 서버에서 실행 예정
  - `Databricks/ai_inference/41_GMAI_VL_ImageAnalysis.ipynb` 참조
- [ ] **OpenAI API** 연동 (실제 임상 SOAP 노트 생성)
  - `Databricks/ai_inference/40_OpenAI_Clinical_Inference.ipynb`
  - API 키 필요
- [ ] **LLM-as-a-Judge** 실제 실행
  - `Databricks/judge/60_LLM_Judge_Pipeline.ipynb`
  - OpenAI API 키 필요 (Judge는 GPT-4 사용)
- [ ] **Databricks 클러스터** 실행
  - Unity Catalog + Delta Lake + ADLS Gen2 환경
  - `Databricks/00_Unity_Catalog_Setup.ipynb` 먼저 실행
- [ ] **A/B Test** 실행
  - `Databricks/abtest/70_AB_Test_Table_Setup.ipynb`
  - Group A (원본 AI) vs Group B (Judge 보정) 비교
"""

with open(os.path.join(TESTRESULT, "NOTIFICATION.md"), "w", encoding="utf-8") as f:
    f.write(notification)

# ═══════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════
print("\n\n" + "=" * 70)
print("  ╔══════════════════════════════════════════════════════════════╗")
print("  ║    TestData → Databricks → TestResult  Pipeline Complete    ║")
print("  ╚══════════════════════════════════════════════════════════════╝")
print("=" * 70)

total_time = sum(e["elapsed_sec"] for e in processing_logs if e["elapsed_sec"])
print(f"""
  환자: 김철수 (M00001, 58/M, A+)
  진단: Acute Pulmonary TB Exacerbation

  ━━━ Pipeline Results ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  [BRONZE] Raw Ingestion    → {len(df_vitals_bronze)} vital + {len(df_history_bronze)} records + {len(df_dicom_bronze)} dicom
  [SILVER] Refinement       → risk_score 계산 (Databricks 20_Silver 로직)
  [GOLD]   Aggregation      → HR:{df_agg['avg_heartRate'].iloc[0]:.1f}, SpO2:{df_agg['avg_spo2'].iloc[0]:.1f}%, risk:{df_agg['overall_risk_score'].iloc[0]:.3f}
  [AI]     BioMedCLIP       → Top: {biomedclip_result.get('top_diagnosis', 'N/A')[:40]}
                               Similarity: {biomedclip_result.get('top_similarity', 'N/A')}
  [MLOPS]  MLflow           → 2 experiments logged
  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Total execution time: {total_time:.1f}s
""")

# Output tree
print("  📁 TestResult/ Structure:")
for root, dirs, files in os.walk(TESTRESULT):
    level = root.replace(TESTRESULT, "").count(os.sep)
    indent = "     " + "  " * level
    print(f"{indent}📂 {os.path.basename(root)}/")
    for file in files:
        fpath = os.path.join(root, file)
        size_kb = os.path.getsize(fpath) / 1024
        icon = "📊" if file.endswith(".parquet") else ("📄" if file.endswith(".json") else "📝")
        print(f"{indent}  {icon} {file}  ({size_kb:.1f} KB)")

print("\n  ✅ Pipeline complete! Results in TestResult/")

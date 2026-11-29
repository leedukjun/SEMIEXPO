#!/usr/bin/env python3
"""Modal GPU runner for the 100%-real-data semifab sustainability AI verification suite."""

from __future__ import annotations

import gc
import json
import logging
import sys
import time
from pathlib import Path

import modal

LOCAL_DIR = Path(__file__).resolve().parent
APP_NAME = "semifab-safe-ai-agent-gpu-demo"

app = modal.App(APP_NAME)
hf_cache_vol = modal.Volume.from_name("hf-cache-semifab", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "numpy==1.26.4",
        "scipy==1.14.1",
        "scikit-learn==1.5.2",
        "matplotlib==3.9.2",
        "requests==2.32.3",
        "transformers==4.46.3",
        "accelerate==1.1.1",
        "sentence-transformers==3.3.1",
    )
    .add_local_dir(str(LOCAL_DIR / "semifab"), remote_path="/root/semifab")
)


def _format_report(
    gpu_name: str,
    vram_total_gb: float,
    vram_llm_gb: float,
    elapsed_s: float,
    vib_res,
    secom_res,
    zema_res,
    steel_res,
    water_res,
    rag_answers: list,
    n_pdf_chunks: int,
    llm_id: str,
) -> str:
    tn, fp, fn, tp = vib_res.cm
    lines = [
        f"SEMIFAB AI VERIFICATION SUMMARY — 100% REAL PUBLIC DATASETS ({gpu_name} | {elapsed_s:.1f}s)",
        f"On-Premise GPU Footprint (7B BF16): {vram_llm_gb:.2f} GB / {vram_total_gb:.1f} GB VRAM",
        "-" * 78,
        "1A. CWRU 12 kHz Bearing Vibration [Real Dataset, DOI: 10.1016/j.ymssp.2015.04.021]",
        f"    Model:         1D-CNN Autoencoder ({vib_res.params:,} params)",
        f"    Metrics:       AUC={vib_res.roc_auc:.4f} | F1={vib_res.f1:.4f} | Prec={vib_res.precision:.4f} | Rec={vib_res.recall:.4f} | FPR={vib_res.fpr*100:.2f}%",
        f"    Confusion:     TN={tn}, FP={fp}, FN={fn}, TP={tp}",
        "",
        "1B. UCI SECOM Semiconductor Fab [Real Dataset, DOI: 10.24432/C54305, 70/30 Chronological]",
        f"    Split:         n_test={secom_res.n_test}, fails={secom_res.n_fails} ({secom_res.base_fail_rate*100:.2f}%), active_sensors={secom_res.kept_sensors}/{secom_res.raw_sensors}",
        f"    Metrics:       DAE AUC={secom_res.dae_auc:.4f} | MLP AUC={secom_res.mlp_auc:.4f} | Balanced RF AUC={secom_res.rf_auc:.4f}",
        f"    Triage:        Recall@Top20% ({secom_res.best_model_name}) = {secom_res.top20_recall*100:.1f}%",
        "",
        "2.  UCI ZeMA Hydraulic Pump & Cooling System [Real Dataset, DOI: 10.24432/C5CW21]",
        f"    1D-CNN Diag:   Cooler Acc={zema_res.cooler_acc*100:.2f}% (Macro F1={zema_res.cooler_f1*100:.2f}%) | Pump Leakage Acc={zema_res.pump_leak_acc*100:.2f}% ({zema_res.cnn_params:,} params)",
        f"    Thermal Model: Empirical OLS on real TS1/EPS1/CP -> Held-out R2={zema_res.thermal_r2:.4f}, MAE={zema_res.thermal_mae_c:.2f} C",
        f"    CBF Safety:    Unconstrained RL={zema_res.violations_naive} violations (<{zema_res.temp_guard_c:.1f} C) | Offline CQL+CBF={zema_res.violations_cbf} violations",
        f"    Power Cut:     Mean motor load reduction on held-out ZeMA cycles = {zema_res.avg_power_cut_pct:.1f}%",
        "",
        "3A. UCI Steel Industry Smart Factory [Real 1-Year Log, DOI: 10.24432/C52G8C]",
        f"    Model:         LSTM 1h-Ahead Load Envelope ({steel_res.params:,} params, n_train={steel_res.n_train}, n_test={steel_res.n_test} real steps)",
        f"    Underpredict:  MSE={steel_res.overpredict_mse_pct:.1f}% vs Pinball(q=0.90)={steel_res.overpredict_q10_pct:.1f}%",
        f"    Surge Miss:    MSE={steel_res.delay_risk_mse_pct:.1f}% vs Pinball(q=0.90)={steel_res.delay_risk_q10_pct:.1f}% (>15 kWh under)",
        "",
        "3B. UCI Water Treatment Plant [Real Plant Sensors, DOI: 10.24432/C5G88B]",
        f"    Model:         WaterPhaseNet 1D-CNN ({water_res.params:,} params, Weighted CE 4:1:1, n_test={water_res.n_test} real days)",
        f"    Metrics:       3-Tier Purity Acc={water_res.phase_accuracy*100:.2f}% | Severe High-Load Leak={water_res.dirty_leak_pct:.2f}%",
        f"    Glitch Test:   Fixed threshold false-clean={water_res.fixed_thr_leaks}/{water_res.total_injected_glitches} | AI+Despiker={water_res.ai_despiker_leaks}/{water_res.total_injected_glitches}",
        "",
        f"4.  Hybrid RAG ({n_pdf_chunks} real chunks, TSMC 2025 Sustainability Report PDF) + {llm_id}",
        "-" * 78,
    ]
    for idx, ans in enumerate(rag_answers, 1):
        cit_str = ", ".join(f"{tag} ({sc:.3f})" for tag, sc in ans.citations)
        lines.extend([
            f"Query {idx}: {ans.query}",
            f"Retrieved: {cit_str}",
            "",
            ans.response,
            "-" * 78,
        ])
    return "\n".join(lines) + "\n"


@app.function(
    gpu="A10G",
    image=image,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
    timeout=900,
)
def run_verification_suite(tsmc_chunks_json: str) -> dict:
    sys.path.insert(0, "/root")
    import torch

    from semifab.config import (
        RagConfig,
        SecomConfig,
        SteelIdleConfig,
        VibrationConfig,
        WaterPlantConfig,
        ZemaPumpConfig,
    )
    from semifab.data import (
        load_cwru_spectra,
        load_secom_chronological,
        load_steel_idle_sequences,
        load_water_treatment,
        load_zema_hydraulic,
    )
    from semifab.plotting import (
        plot_cwru_vibration,
        plot_secom_benchmark,
        plot_steel_and_water,
        plot_zema_pump_cbf,
    )
    from semifab.rag import LocalRagEngine
    from semifab.training import (
        evaluate_secom_benchmark,
        train_and_eval_steel_idle_lstm,
        train_and_eval_water_plant_cnn,
        train_and_eval_zema_pump_cbf,
        train_vibration_autoencoder,
    )

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    t0 = time.time()
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if torch.cuda.is_available() else 0.0

    vib_cfg, secom_cfg = VibrationConfig(), SecomConfig()
    zema_cfg, steel_cfg, water_cfg, rag_cfg = ZemaPumpConfig(), SteelIdleConfig(), WaterPlantConfig(), RagConfig()

    cwru_split = load_cwru_spectra(vib_cfg)
    vib_res = train_vibration_autoencoder(cwru_split, vib_cfg, device)
    chart_cwru = plot_cwru_vibration(cwru_split, vib_res)

    secom_split = load_secom_chronological(secom_cfg)
    secom_res = evaluate_secom_benchmark(secom_split, secom_cfg, device)
    chart_secom = plot_secom_benchmark(secom_res)

    zema_split = load_zema_hydraulic(zema_cfg)
    zema_res = train_and_eval_zema_pump_cbf(zema_split, zema_cfg, device)
    chart_zema = plot_zema_pump_cbf(zema_res)

    steel_split = load_steel_idle_sequences(steel_cfg)
    steel_res = train_and_eval_steel_idle_lstm(steel_split, steel_cfg, device)

    water_split = load_water_treatment(water_cfg)
    water_res = train_and_eval_water_plant_cnn(water_split, water_cfg, device)
    chart_steel_water = plot_steel_and_water(steel_res, water_res)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    chunks = json.loads(tsmc_chunks_json)
    rag_engine = LocalRagEngine(chunks, rag_cfg, device)
    queries = [
        "What specific energy-saving technologies, chiller/HVAC or fab equipment measures, "
        "and electricity savings metrics are reported in TSMC's 2025 Sustainability Report?",
        "What water reclamation rates, reclaimed water plant progress, and water conservation "
        "measures are reported in TSMC's 2025 Sustainability Report?",
    ]
    rag_answers = [rag_engine.query(q) for q in queries]
    hf_cache_vol.commit()

    elapsed_s = time.time() - t0
    report = _format_report(
        gpu_name, vram_total_gb, rag_engine.vram_allocated_gb, elapsed_s,
        vib_res, secom_res, zema_res, steel_res, water_res, rag_answers, len(chunks), rag_cfg.llm_id,
    )
    metrics = {
        "data_policy": "100% real public datasets (0% synthetic simulation)",
        "gpu_name": gpu_name,
        "vram_7b_bf16_gb": round(rag_engine.vram_allocated_gb, 2),
        "elapsed_s": round(elapsed_s, 1),
        "cwru_auc": round(vib_res.roc_auc, 4),
        "cwru_f1": round(vib_res.f1, 4),
        "cwru_fpr_pct": round(vib_res.fpr * 100.0, 2),
        "secom_dae_auc": round(secom_res.dae_auc, 4),
        "secom_mlp_auc": round(secom_res.mlp_auc, 4),
        "secom_rf_auc": round(secom_res.rf_auc, 4),
        "secom_best_top20_recall": round(secom_res.top20_recall, 4),
        "zema_cooler_acc_pct": round(zema_res.cooler_acc * 100.0, 2),
        "zema_cooler_f1_pct": round(zema_res.cooler_f1 * 100.0, 2),
        "zema_pump_leak_acc_pct": round(zema_res.pump_leak_acc * 100.0, 2),
        "zema_thermal_r2": round(zema_res.thermal_r2, 4),
        "zema_thermal_mae_c": round(zema_res.thermal_mae_c, 2),
        "zema_naive_violations": zema_res.violations_naive,
        "zema_cbf_violations": zema_res.violations_cbf,
        "zema_avg_power_cut_pct": round(zema_res.avg_power_cut_pct, 1),
        "steel_lstm_over_mse_pct": round(steel_res.overpredict_mse_pct, 1),
        "steel_lstm_over_q10_pct": round(steel_res.overpredict_q10_pct, 1),
        "steel_lstm_delay_mse_pct": round(steel_res.delay_risk_mse_pct, 1),
        "steel_lstm_delay_q10_pct": round(steel_res.delay_risk_q10_pct, 1),
        "water_acc_pct": round(water_res.phase_accuracy * 100.0, 2),
        "water_severe_dirty_leak_pct": round(water_res.dirty_leak_pct, 2),
        "water_fixed_thr_leaks": water_res.fixed_thr_leaks,
        "water_ai_despiker_leaks": water_res.ai_despiker_leaks,
        "water_total_glitches": water_res.total_injected_glitches,
    }
    return {
        "report_txt": report,
        "metrics": metrics,
        "chart_cwru": chart_cwru,
        "chart_secom": chart_secom,
        "chart_zema": chart_zema,
        "chart_steel_water": chart_steel_water,
    }


def _resolve_chunks_path() -> Path:
    for candidate in (LOCAL_DIR / "tsmc_2025_pdf_chunks.json", LOCAL_DIR.parent / "data" / "tsmc_2025_pdf_chunks.json"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError("tsmc_2025_pdf_chunks.json not found in local or ../data directory.")


def _resolve_output_dirs() -> tuple[Path, Path]:
    repo_figures, repo_data = LOCAL_DIR.parent / "figures", LOCAL_DIR.parent / "data"
    if repo_figures.is_dir() and repo_data.is_dir():
        return repo_figures, repo_data
    return LOCAL_DIR, LOCAL_DIR


@app.local_entrypoint()
def main() -> None:
    chunks_path = _resolve_chunks_path()
    fig_dir, data_dir = _resolve_output_dirs()
    tsmc_json = chunks_path.read_text(encoding="utf-8")

    result = run_verification_suite.remote(tsmc_json)

    outputs = {
        fig_dir / "gpu_chart1_cwru_pytorch_1dcnn.png": result["chart_cwru"],
        fig_dir / "gpu_chart_secom_real_fab.png": result["chart_secom"],
        fig_dir / "gpu_chart2_pytorch_cql_cbf.png": result["chart_zema"],
        fig_dir / "gpu_chart3_lstm_and_wetbench_upw.png": result["chart_steel_water"],
    }
    for out_path, payload in outputs.items():
        out_path.write_bytes(payload)

    (data_dir / "gpu_real_data_report.txt").write_text(result["report_txt"], encoding="utf-8")
    (data_dir / "gpu_metrics_summary.json").write_text(
        json.dumps(result["metrics"], indent=2), encoding="utf-8"
    )
    print(result["report_txt"])

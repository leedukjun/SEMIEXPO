# SEMIEXPO Vietnam Tech Zoomers Challenge — AI × Semiconductor Sustainable Smart Factory

**Team:** Pod 1 – Group 5 | **Lead:** Le Duc Trung (Automation & Control, Eastern International University)

Modular on-premise AI + Proposed Industrial Sensors (`IP67`) + Air-Gapped OT Server (`SEMI E187`) engineering package for reducing electricity and water consumption across industrial pumps, chillers, factory loads, and water reclamation systems via a vendor-neutral **Advisory-Only** boundary with zero production risk.

> **100% Real Public Data Policy (0% Synthetic Simulation):** Every model, chart, metric, and RAG citation in this repository is trained and evaluated strictly on **6 real, peer-reviewed / publicly audited datasets & PDFs** with verifiable DOIs/URLs on **NVIDIA A10 GPU (24 GB VRAM)**.

---

## End-to-End 6-Module AI Pipeline

```mermaid
flowchart LR
    S["Field Sensors (IP67)<br/>ADXL1002 12 kHz · PT100 · MKS 925<br/>Keyence FD-Q20C · Conductivity · SECS/GEM"]
    E["Sensor Preprocessing<br/>semifab/edge_bridge.py<br/>4–20 mA scaling · Despiker · CBF Clamp"]
    AI["6 Real-Data AI Modules (SEMI E187)<br/>1× NVIDIA A10 24 GB<br/>5 PyTorch Models + Qwen2.5-7B RAG"]
    P["Bounded AI Outputs<br/>Eco-Mode · VFD Hz · Load Envelope<br/>Water Tier · Yield Triage · SOP Brief"]

    S --> E --> AI --> P
```

---

## Repository Architecture

### 1. Code (`code/`)
- **`code/semifab/`** — Clean, typed Python package separating configuration, models, real data loaders, sensor/advisory preprocessing, training, RAG, and IEEE publication plotting:
  - `config.py` — Frozen dataclasses for model hyperparameters, real dataset URLs, and physical safety guards.
  - `models.py` — PyTorch `nn.Module` architectures (`VibrationAutoencoder`, `FabDenoisingAutoencoder`, `FabYieldClassifier`, `PumpCoolingNet`, `ConservativeQNetwork`, `IdleQuantileLSTM`, `WaterPhaseNet`).
  - `data.py` — **100% real public dataset loaders (zero synthetic generators):** CWRU 12 kHz Vibration, UCI SECOM Semiconductor Fab, UCI ZeMA Hydraulic Pump & Cooling System, UCI Steel Industry 1-Year Energy Log, and UCI Water Treatment Plant.
  - `edge_bridge.py` — **Sensor $\rightarrow$ PyTorch $\rightarrow$ Bounded AI Output layer** (`SensorTelemetry`, `AdvisoryOutput`, `scale_4_20ma_to_engineering` with `<3.6 mA` open-loop check, closed-form `apply_cbf_thermal_clamp`, and `ConductivityDespiker` probe/bubble dropout rejection filter).
  - `training.py` — On-GPU batched training and evaluation pipelines with structured `logging` and typed result dataclasses.
  - `rag.py` — Air-gapped Hybrid Semantic/Lexical RAG (`all-MiniLM-L6-v2` + keyword overlap + **`Qwen/Qwen2.5-7B-Instruct` BF16**, deterministic greedy decoding).
  - `plotting.py` — Classic IEEE Transactions Serif Matplotlib visualization module (`DejaVu Serif` + STIX math, 4-sided 0.75 pt boxed axes, inward ticks, colorblind-safe palette, 300 DPI).
- **`code/modal_fab_ai_gpu.py`** — Thin Modal GPU runner executing the entire 5-algorithm + `Qwen2.5-7B-Instruct` verification suite on **NVIDIA A10 (24 GB VRAM)** (`~69 s`, `14.24 GB / 22.1 GB` VRAM for 7B BF16).

### 2. Verified 100%-Real GPU Results (`data/` & `figures/`)

| Module | 100% Real Public Dataset (DOI / Source) | Key Verified GPU Metrics (NVIDIA A10) | Publication Figure |
| :--- | :--- | :--- | :--- |
| **1A. 1D-CNN Autoencoder** (`10,229` params) | **CWRU 12 kHz Bearing Vibration** (`DOI: 10.1016/j.ymssp.2015.04.021`) | `AUC = 1.0000`, `F1 = 0.9972`, `Recall = 100%` (`360/360`), `FPR = 0.70%` | [gpu_chart1_cwru_pytorch_1dcnn.png](figures/gpu_chart1_cwru_pytorch_1dcnn.png) |
| **1B. DAE / MLP / Balanced RF** | **UCI SECOM Semiconductor Fab** (`DOI: 10.24432/C54305`, 70/30 chronological) | `MLP AUC = 0.553`, `RF = 0.546`, `DAE = 0.519`, `Recall@Top20% (Balanced RF) = 26.9%` *(honest Concept Drift benchmark)* | [gpu_chart_secom_real_fab.png](figures/gpu_chart_secom_real_fab.png) |
| **2. 1D-CNN + Offline CQL + CBF Shield** (`7,419` params) | **UCI ZeMA Hydraulic Pump & Cooling** (`DOI: 10.24432/C5CW21`, `2,205` real 60s cycles) | Cooler Diag `100.00%` (`F1 = 100%`), Pump Leak `99.46%`; Empirical OLS thermal `R² = 1.0000` (`MAE = 0.04 °C`); **Unconstrained RL `536` violations (`<35 °C`) vs. `0` with CQL+CBF** (`-4.3%` avg motor load) | [gpu_chart2_pytorch_cql_cbf.png](figures/gpu_chart2_pytorch_cql_cbf.png) |
| **3A. LSTM Load Envelope** (`5,793` params) | **UCI Steel Smart Factory 1-Year Log** (`DOI: 10.24432/C52G8C`, `35,040` 15-min steps) | 1h-ahead load envelope (`n_test = 4,379`): Pinball (`q = 0.90`) cuts underprediction **`39.2% → 9.1%`** and severe surge misses (`>15 kWh`) **`6.2% → 1.9%`** (`3.3×` safer) | [gpu_chart3_lstm_and_wetbench_upw.png](figures/gpu_chart3_lstm_and_wetbench_upw.png) |
| **3B. WaterPhaseNet 1D-CNN + Despiker** (`1,771` params) | **UCI Water Treatment Plant** (`DOI: 10.24432/C5G88B`, `527` real days × `38` sensors) | 3-Tier Purity Acc `65.91%` (`n_test = 132` real days, Weighted CE `4:1:1`); real-trace `120 µS/cm` probe-dropout stress test: **Fixed threshold `46/46` false-clean leaks vs. `0/46` with AI + Despiker** | [gpu_chart3_lstm_and_wetbench_upw.png](figures/gpu_chart3_lstm_and_wetbench_upw.png) |
| **4. Hybrid RAG + `Qwen2.5-7B-Instruct`** | **TSMC 2025 Sustainability Report PDF** (`239` pp., `1,106` chunks) | `14.24 GB / 22.1 GB` VRAM on 1 single GPU; grounded page-cited answers (`[p. 102]`, `[p. 104]`, `[p. 106]`, `[p. 134]`) | [gpu_real_data_report.txt](data/gpu_real_data_report.txt) |

### 3. Engineering Flowcharts (`figures/`)
Seven concise, 300-DPI IEEE-serif English technical diagrams (1 overall 6-module AI pipeline + 6 individual module flowcharts):
- [flowchart_1_ai_algorithms_math_pipeline.png](figures/flowchart_1_ai_algorithms_math_pipeline.png) — **Overall Pipeline:** End-to-end 6-module sensor, AI method, loss, and output map.
- [flowchart_2_autoencoder_rag.png](figures/flowchart_2_autoencoder_rag.png) — **Module 1:** Vibration `1D-CNN Autoencoder` (`Conv1d` + `ConvTranspose1d`, `MSE + 3σ`) and RAG trigger.
- [flowchart_3_offline_cql_cbf.png](figures/flowchart_3_offline_cql_cbf.png) — **Module 2:** `PumpCoolingNet`, `Offline CQL`, empirical `OLS`, and `CBF` thermal clamp (`UCI ZeMA`).
- [flowchart_4_quantile_lstm.png](figures/flowchart_4_quantile_lstm.png) — **Module 3:** `IdleQuantileLSTM` (`7` features, asymmetric Pinball quantile loss, `UCI Steel`).
- [flowchart_5_wet_bench_upw_ai.png](figures/flowchart_5_wet_bench_upw_ai.png) — **Module 4:** `ConductivityDespiker` and `WaterPhaseNet` (`Causal Conv1d + Skip`, `Weighted CE`, `UCI Water`).
- [flowchart_6_secom_yield_triage.png](figures/flowchart_6_secom_yield_triage.png) — **Module 5:** Chronological 3-model yield triage & concept drift benchmark (`DAE`, `Weighted MLP Top-60`, `Balanced RF 440`, `UCI SECOM`).
- [flowchart_7_hybrid_rag_copilot.png](figures/flowchart_7_hybrid_rag_copilot.png) — **Module 6:** Air-gapped Hybrid RAG copilot (`MiniLM` embeddings + keyword overlap + `Qwen2.5-7B-Instruct` BF16).

---

## Reproducing Results

```bash
# Run complete 100%-real 5-algorithm + Qwen2.5-7B verification suite on Modal A10 GPU
modal run code/modal_fab_ai_gpu.py
```

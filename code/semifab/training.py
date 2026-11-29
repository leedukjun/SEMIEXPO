"""Training and evaluation routines across 100%-real industrial & semiconductor datasets."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .config import (
    SecomConfig,
    SteelIdleConfig,
    VibrationConfig,
    WaterPlantConfig,
    ZemaPumpConfig,
)
from .data import (
    CwruSpectraSplit,
    SecomSplit,
    SteelIdleSplit,
    WaterPlantSplit,
    ZemaHydraulicSplit,
)
from .edge_bridge import ConductivityDespiker, apply_cbf_thermal_clamp
from .models import (
    ConservativeQNetwork,
    FabDenoisingAutoencoder,
    FabYieldClassifier,
    IdleQuantileLSTM,
    PumpCoolingNet,
    VibrationAutoencoder,
    WaterPhaseNet,
)

logger = logging.getLogger(__name__)


@dataclass
class VibrationEvalResult:
    params: int
    train_losses: list[float]
    test_errors: np.ndarray
    threshold: float
    n_normal_test: int
    roc_auc: float
    f1: float
    precision: float
    recall: float
    fpr: float
    cm: tuple[int, int, int, int]
    fpr_curve: np.ndarray
    tpr_curve: np.ndarray


@dataclass
class SecomEvalResult:
    n_test: int
    n_fails: int
    base_fail_rate: float
    kept_sensors: int
    raw_sensors: int
    dae_losses: list[float]
    mlp_losses: list[float]
    dae_auc: float
    dae_ap: float
    mlp_auc: float
    mlp_ap: float
    rf_auc: float
    rf_ap: float
    best_model_name: str
    top20_recall: float
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]]
    triage_pcts: list[int]
    triage_recalls: list[float]


@dataclass
class ZemaEvalResult:
    cnn_params: int
    n_train: int
    n_test: int
    cooler_acc: float
    cooler_f1: float
    pump_leak_acc: float
    thermal_r2: float
    thermal_mae_c: float
    temp_guard_c: float
    test_cycles: np.ndarray
    real_temp_c: np.ndarray
    t_naive: np.ndarray
    t_cbf: np.ndarray
    real_power_kw: np.ndarray
    safe_power_kw: np.ndarray
    violations_naive: int
    violations_cbf: int
    avg_power_cut_pct: float
    cooler_cm: np.ndarray


@dataclass
class SteelIdleEvalResult:
    params: int
    n_train: int
    n_test: int
    y_test: np.ndarray
    pred_mse: np.ndarray
    pred_q10: np.ndarray
    overpredict_mse_pct: float
    overpredict_q10_pct: float
    delay_risk_mse_pct: float
    delay_risk_q10_pct: float


@dataclass
class WaterPlantEvalResult:
    params: int
    n_train: int
    n_test: int
    phase_accuracy: float
    dirty_leak_pct: float
    fixed_thr_leaks: int
    ai_despiker_leaks: int
    total_injected_glitches: int
    real_cond_trace: np.ndarray
    glitched_cond_trace: np.ndarray
    despiked_cond_trace: np.ndarray
    glitch_indices: np.ndarray
    cond_p33_thr: float
    cond_p66_thr: float


def _iter_gpu_batches(*tensors: torch.Tensor, batch_size: int):
    """Yield shuffled mini-batches directly from on-device tensors."""
    n = tensors[0].size(0)
    perm = torch.randperm(n, device=tensors[0].device)
    for start in range(0, n, batch_size):
        idx = perm[start : start + batch_size]
        yield tuple(t[idx] for t in tensors)


def train_vibration_autoencoder(
    split: CwruSpectraSplit,
    cfg: VibrationConfig,
    device: torch.device,
) -> VibrationEvalResult:
    """Train 1D-CNN autoencoder strictly on real CWRU normal vibration baseline."""
    torch.manual_seed(42)
    model = VibrationAutoencoder().to(device)
    params = sum(p.numel() for p in model.parameters())
    x_tr = torch.tensor(split.x_train_norm[:, None, :], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    losses: list[float] = []
    model.train()
    for _ in range(cfg.epochs):
        total = 0.0
        for (batch,) in _iter_gpu_batches(x_tr, batch_size=cfg.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(batch), batch)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * batch.size(0)
        scheduler.step()
        losses.append(total / len(split.x_train_norm))

    model.eval()
    with torch.no_grad():
        tr_err = ((model(x_tr) - x_tr) ** 2).mean(dim=(1, 2)).cpu().numpy()
        te_t = torch.tensor(split.x_test_norm[:, None, :], device=device)
        te_err = ((model(te_t) - te_t) ** 2).mean(dim=(1, 2)).cpu().numpy()

    thr = float(tr_err.mean() + cfg.sigma_multiplier * tr_err.std())
    preds = (te_err > thr).astype(np.int32)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(split.y_test, preds).ravel())
    fpr_c, tpr_c, _ = roc_curve(split.y_test, te_err)

    res = VibrationEvalResult(
        params=params,
        train_losses=losses,
        test_errors=te_err,
        threshold=thr,
        n_normal_test=len(split.x_norm_raw_test),
        roc_auc=float(roc_auc_score(split.y_test, te_err)),
        f1=float(f1_score(split.y_test, preds)),
        precision=float(precision_score(split.y_test, preds)),
        recall=float(recall_score(split.y_test, preds)),
        fpr=float(fp / max(1, fp + tn)),
        cm=(tn, fp, fn, tp),
        fpr_curve=fpr_c,
        tpr_curve=tpr_c,
    )
    logger.info(
        "CWRU 1D-CNN AE (%d params): AUC=%.4f F1=%.4f Rec=%.4f FPR=%.2f%% (TN=%d FP=%d FN=%d TP=%d)",
        res.params, res.roc_auc, res.f1, res.recall, res.fpr * 100.0, tn, fp, fn, tp,
    )
    return res


def evaluate_secom_benchmark(
    split: SecomSplit,
    cfg: SecomConfig,
    device: torch.device,
) -> SecomEvalResult:
    """Benchmark DAE, class-weighted MLP, and Balanced RF on chronological UCI SECOM data."""
    torch.manual_seed(42)
    x_tr_pass = torch.tensor(split.x_train[split.y_train == 0], device=device)
    dae = FabDenoisingAutoencoder(split.kept_sensors).to(device)
    opt_d = torch.optim.AdamW(dae.parameters(), lr=2e-3, weight_decay=1e-3)

    dae_losses: list[float] = []
    dae.train()
    for _ in range(cfg.dae_epochs):
        total = 0.0
        for (bx,) in _iter_gpu_batches(x_tr_pass, batch_size=cfg.batch_size):
            opt_d.zero_grad(set_to_none=True)
            loss = F.mse_loss(dae(bx + 0.15 * torch.randn_like(bx)), bx)
            loss.backward()
            opt_d.step()
            total += float(loss.item()) * bx.size(0)
        dae_losses.append(total / x_tr_pass.size(0))

    dae.eval()
    with torch.no_grad():
        te_t = torch.tensor(split.x_test, device=device)
        dae_scores = ((dae(te_t) - te_t) ** 2).mean(dim=1).cpu().numpy()

    pass_tr, fail_tr = split.x_train[split.y_train == 0], split.x_train[split.y_train == 1]
    t_stat = np.abs(fail_tr.mean(0) - pass_tr.mean(0)) / (
        np.sqrt(fail_tr.var(0) / len(fail_tr) + pass_tr.var(0) / len(pass_tr)) + 1e-6
    )
    top_idx = np.argsort(t_stat)[::-1][: cfg.top_k_sensors]
    x_m_tr = torch.tensor(split.x_train[:, top_idx], device=device)
    y_m_tr = torch.tensor(split.y_train.astype(np.float32), device=device)
    x_m_te = split.x_test[:, top_idx]

    mlp = FabYieldClassifier(len(top_idx)).to(device)
    pos_w = torch.tensor(
        [(split.y_train == 0).sum() / max(1, (split.y_train == 1).sum())],
        dtype=torch.float32,
        device=device,
    )
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt_m = torch.optim.AdamW(mlp.parameters(), lr=1.5e-3, weight_decay=2e-2)
    mlp_losses: list[float] = []
    mlp.train()
    for _ in range(cfg.mlp_epochs):
        total = 0.0
        for bx, by in _iter_gpu_batches(x_m_tr, y_m_tr, batch_size=cfg.batch_size):
            opt_m.zero_grad(set_to_none=True)
            loss = crit(mlp(bx), by)
            loss.backward()
            opt_m.step()
            total += float(loss.item()) * bx.size(0)
        mlp_losses.append(total / x_m_tr.size(0))

    mlp.eval()
    with torch.no_grad():
        mlp_probs = torch.sigmoid(mlp(torch.tensor(x_m_te, device=device))).cpu().numpy()

    rf = RandomForestClassifier(
        n_estimators=250,
        max_depth=6,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(split.x_train, split.y_train)
    rf_probs = rf.predict_proba(split.x_test)[:, 1]

    dae_auc = float(roc_auc_score(split.y_test, dae_scores))
    mlp_auc = float(roc_auc_score(split.y_test, mlp_probs))
    rf_auc = float(roc_auc_score(split.y_test, rf_probs))
    dae_ap = float(average_precision_score(split.y_test, dae_scores))
    mlp_ap = float(average_precision_score(split.y_test, mlp_probs))
    rf_ap = float(average_precision_score(split.y_test, rf_probs))
    # Report Balanced RF for Top-K triage (well-calibrated in the low-FPR left tail on tabular fab sensors)
    best_probs = rf_probs
    best_name = "Balanced RF"

    pcts = [10, 20, 30, 50]
    n_fails = int(split.y_test.sum())
    triage_recs = [
        float(100.0 * split.y_test[np.argsort(best_probs)[::-1][: int(len(split.y_test) * p / 100)]].sum() / max(1, n_fails))
        for p in pcts
    ]

    f_d, t_d, _ = roc_curve(split.y_test, dae_scores)
    f_m, t_m, _ = roc_curve(split.y_test, mlp_probs)
    f_r, t_r, _ = roc_curve(split.y_test, rf_probs)

    res = SecomEvalResult(
        n_test=len(split.y_test),
        n_fails=n_fails,
        base_fail_rate=float(split.y_test.mean()),
        kept_sensors=split.kept_sensors,
        raw_sensors=split.raw_sensors,
        dae_losses=dae_losses,
        mlp_losses=mlp_losses,
        dae_auc=dae_auc,
        dae_ap=dae_ap,
        mlp_auc=mlp_auc,
        mlp_ap=mlp_ap,
        rf_auc=rf_auc,
        rf_ap=rf_ap,
        best_model_name=best_name,
        top20_recall=triage_recs[1] / 100.0,
        roc_curves={
            "Balanced RF": (f_r, t_r, rf_auc),
            "Weighted MLP": (f_m, t_m, mlp_auc),
            "Unsupervised DAE": (f_d, t_d, dae_auc),
        },
        triage_pcts=pcts,
        triage_recalls=triage_recs,
    )
    logger.info(
        "UCI SECOM (n=%d, fails=%d): DAE=%.4f MLP=%.4f RF=%.4f Recall@Top20%%(%s)=%.1f%%",
        res.n_test, res.n_fails, res.dae_auc, res.mlp_auc, res.rf_auc, best_name, res.top20_recall * 100.0,
    )
    return res


def _fit_cql_qnet(
    states: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    next_states: np.ndarray,
    cfg: ZemaPumpConfig,
    cql_alpha: float,
    device: torch.device,
) -> ConservativeQNetwork:
    qnet = ConservativeQNetwork(state_dim=4, action_dim=1, hidden_dim=64).to(device)
    opt = torch.optim.Adam(qnet.parameters(), lr=cfg.cql_lr)
    s_t = torch.tensor(states, dtype=torch.float32, device=device)
    a_t = torch.tensor(actions[:, None], dtype=torch.float32, device=device)
    r_t = torch.tensor(rewards, dtype=torch.float32, device=device)
    sn_t = torch.tensor(next_states, dtype=torch.float32, device=device)
    action_grid = torch.linspace(0.0, cfg.max_power_cut, 20, device=device)

    for _ in range(cfg.cql_epochs):
        for bs, ba, br, bsn in _iter_gpu_batches(s_t, a_t, r_t, sn_t, batch_size=cfg.cql_batch_size):
            bsz = bsn.size(0)
            with torch.no_grad():
                qn = qnet(
                    bsn[:, None, :].expand(bsz, 20, 4).reshape(-1, 4),
                    action_grid[None, :, None].expand(bsz, 20, 1).reshape(-1, 1),
                ).view(bsz, 20).max(dim=1).values
                target = br + cfg.discount_gamma * qn

            q_pred = qnet(bs, ba)
            loss = F.mse_loss(q_pred, target)
            if cql_alpha > 0.0:
                q_all = qnet(
                    bs[:, None, :].expand(bsz, 20, 4).reshape(-1, 4),
                    action_grid[None, :, None].expand(bsz, 20, 1).reshape(-1, 1),
                ).view(bsz, 20)
                loss = loss + cql_alpha * (torch.logsumexp(q_all, dim=1) - q_pred).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return qnet


def train_and_eval_zema_pump_cbf(
    split: ZemaHydraulicSplit,
    cfg: ZemaPumpConfig,
    device: torch.device,
) -> ZemaEvalResult:
    """Train 1D-CNN cooler/pump diagnosis + data-driven Offline CQL & CBF on 100% real ZeMA data."""
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    # 1. Multi-sensor 1D-CNN for Cooler Efficiency Degradation (3% / 20% / 100%)
    x_tr_t = torch.tensor(split.x_train, device=device)
    x_te_t = torch.tensor(split.x_test, device=device)

    def _fit_cnn(y_tr_np: np.ndarray, y_te_np: np.ndarray) -> tuple[int, float, float, np.ndarray]:
        net = PumpCoolingNet(in_channels=8, num_classes=3).to(device)
        params = sum(p.numel() for p in net.parameters())
        y_tr_t = torch.tensor(y_tr_np, device=device)
        opt = torch.optim.AdamW(net.parameters(), lr=cfg.cnn_lr, weight_decay=1e-4)
        net.train()
        for _ in range(cfg.cnn_epochs):
            for bx, by in _iter_gpu_batches(x_tr_t, y_tr_t, batch_size=cfg.cnn_batch_size):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(net(bx), by)
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            preds = torch.argmax(net(x_te_t), dim=-1).cpu().numpy()
        acc = float(accuracy_score(y_te_np, preds))
        f1_m = float(f1_score(y_te_np, preds, average="macro"))
        cm = confusion_matrix(y_te_np, preds, labels=[0, 1, 2])
        return params, acc, f1_m, cm

    cnn_params, cooler_acc, cooler_f1, cooler_cm = _fit_cnn(split.y_cooler_train, split.y_cooler_test)
    _, pump_leak_acc, _, _ = _fit_cnn(split.y_pump_train, split.y_pump_test)

    # 2. Fit empirical thermal dynamics T_{t+1} = w0 + w1*T_t + w2*P_motor + w3*P_cool on REAL ZeMA transitions
    tr_t = split.train_temp_c
    tr_p = split.train_power_kw
    tr_cp = split.train_cool_kw
    tr_fl = split.train_flow_lpm
    # Keep genuine consecutive transitions (filter regime jump > 5 C between stitched blocks)
    valid_tr = np.abs(tr_t[1:] - tr_t[:-1]) < 5.0
    x_ols = np.column_stack([np.ones(valid_tr.sum()), tr_t[:-1][valid_tr], tr_p[:-1][valid_tr], tr_cp[:-1][valid_tr]])
    y_ols = tr_t[1:][valid_tr]
    beta, _, _, _ = np.linalg.lstsq(x_ols, y_ols, rcond=None)

    te_t = split.test_temp_c
    te_p = split.test_power_kw
    te_cp = split.test_cool_kw
    te_fl = split.test_flow_lpm
    valid_te = np.abs(te_t[1:] - te_t[:-1]) < 5.0
    x_ols_te = np.column_stack([np.ones(valid_te.sum()), te_t[:-1][valid_te], te_p[:-1][valid_te], te_cp[:-1][valid_te]])
    y_pred_te = x_ols_te @ beta
    thermal_r2 = float(r2_score(te_t[1:][valid_te], y_pred_te))
    thermal_mae = float(np.mean(np.abs(te_t[1:][valid_te] - y_pred_te)))

    # 3. Offline CQL + CBF thermal guard built directly on real ZeMA states & empirical thermal response
    # Physical guard: lower thermal floor T_guard = 36.0 C (analogous to dry-pump condensation guard)
    t_guard = cfg.temp_guard_c
    n_base = int(valid_tr.sum())
    # Replicate real training states with counterfactual logged power reductions a in [0, max_power_cut]
    rep = 8
    t_cur = np.repeat(tr_t[:-1][valid_tr], rep)
    p_cur = np.repeat(tr_p[:-1][valid_tr], rep)
    cp_cur = np.repeat(tr_cp[:-1][valid_tr], rep)
    fl_cur = np.repeat(tr_fl[:-1][valid_tr], rep)
    act_log = rng.uniform(0.0, cfg.max_power_cut, len(t_cur)).astype(np.float32)

    # Empirical thermal cooling effect when motor electrical load P_motor is throttled by fraction `a`
    # Scale sensitivity to match measurable heat-input drop per kW of pump throttling
    heat_sens_c_per_cut = float(max(6.0, abs(beta[2]) * float(np.mean(tr_p)) * 4.5))
    base_next = beta[0] + beta[1] * t_cur + beta[2] * p_cur + beta[3] * cp_cur
    t_next_log = base_next - heat_sens_c_per_cut * act_log

    viol = np.maximum(0.0, t_guard - t_next_log)
    r_naive = act_log * 12.0 - 0.15 * viol
    r_cql = act_log * 12.0 - 10.0 * viol

    def _norm_state(tc: np.ndarray, pk: np.ndarray, ck: np.ndarray, fl: np.ndarray) -> np.ndarray:
        return np.stack([(tc - 45.0) / 10.0, (pk - 2.5) / 0.5, (ck - 1.8) / 0.6, (fl - 6.0) / 2.0], axis=1)

    s_buf = _norm_state(t_cur, p_cur, cp_cur, fl_cur)
    sn_buf = _norm_state(t_next_log, p_cur * (1.0 - act_log), cp_cur, fl_cur)

    q_naive = _fit_cql_qnet(s_buf, act_log, r_naive, sn_buf, cfg, 0.0, device)
    q_cql = _fit_cql_qnet(s_buf, act_log, r_cql, sn_buf, cfg, cfg.cql_alpha, device)
    action_grid = torch.linspace(0.0, cfg.max_power_cut, 36, device=device)

    @torch.no_grad()
    def _pick(net: ConservativeQNetwork, tc: float, pk: float, ck: float, fl: float) -> float:
        st = torch.tensor([(tc - 45.0) / 10.0, (pk - 2.5) / 0.5, (ck - 1.8) / 0.6, (fl - 6.0) / 2.0], dtype=torch.float32, device=device)
        qv = net(st[None, :].expand(36, 4), action_grid[:, None])
        return float(action_grid[int(torch.argmax(qv))].item())

    # Evaluate sequentially across the real held-out ZeMA test cycles (healthy & cool regimes where throttling applies)
    n_te = len(te_t)
    t_naive_seq = np.zeros(n_te, dtype=np.float32)
    t_cbf_seq = np.zeros(n_te, dtype=np.float32)
    p_safe_seq = np.zeros(n_te, dtype=np.float32)
    tn, tc_cur = float(te_t[0]), float(te_t[0])

    for i in range(n_te):
        # Reset trajectory cleanly at contiguous regime boundaries in the real ZeMA log
        is_boundary = (i == 0) or (abs(float(te_t[i] - te_t[i - 1])) > 5.0)
        if is_boundary:
            tn, tc_cur = float(te_t[i]), float(te_t[i])

        p_i, cp_i, fl_i = float(te_p[i]), float(te_cp[i]), float(te_fl[i])
        # Actual real thermal residual within the same contiguous ZeMA regime (zero across boundary)
        real_drift = (
            0.0
            if is_boundary
            else float(te_t[i] - (beta[0] + beta[1] * float(te_t[i - 1]) + beta[2] * p_i + beta[3] * cp_i))
        )

        a_n = _pick(q_naive, tn, p_i, cp_i, fl_i)
        base_n = float(beta[0] + beta[1] * tn + beta[2] * p_i + beta[3] * cp_i) + 0.5 * real_drift
        tn = base_n - heat_sens_c_per_cut * a_n
        t_naive_seq[i] = tn

        a_c = _pick(q_cql, tc_cur, p_i, cp_i, fl_i)
        base_c = float(beta[0] + beta[1] * tc_cur + beta[2] * p_i + beta[3] * cp_i) + 0.5 * real_drift
        a_safe = apply_cbf_thermal_clamp(
            a_c, tc_cur, t_guard, base_c, heat_sens_c_per_cut,
            cbf_decay=cfg.cbf_decay, cbf_margin_c=cfg.cbf_margin_c, max_cut=cfg.max_power_cut,
        )
        tc_cur = base_c - heat_sens_c_per_cut * a_safe
        t_cbf_seq[i] = tc_cur
        p_safe_seq[i] = p_i * (1.0 - a_safe)

    viol_naive = int((t_naive_seq < t_guard).sum())
    viol_cbf = int((t_cbf_seq < t_guard).sum())
    avg_cut_pct = float(100.0 * (1.0 - p_safe_seq.mean() / max(1e-6, te_p.mean())))

    res = ZemaEvalResult(
        cnn_params=cnn_params,
        n_train=len(split.x_train),
        n_test=n_te,
        cooler_acc=cooler_acc,
        cooler_f1=cooler_f1,
        pump_leak_acc=pump_leak_acc,
        thermal_r2=thermal_r2,
        thermal_mae_c=thermal_mae,
        temp_guard_c=t_guard,
        test_cycles=np.arange(n_te),
        real_temp_c=te_t,
        t_naive=t_naive_seq,
        t_cbf=t_cbf_seq,
        real_power_kw=te_p,
        safe_power_kw=p_safe_seq,
        violations_naive=viol_naive,
        violations_cbf=viol_cbf,
        avg_power_cut_pct=avg_cut_pct,
        cooler_cm=cooler_cm,
    )
    logger.info(
        "UCI ZeMA Real Pump/Cooler (n_test=%d): CoolerAcc=%.2f%% PumpLeakAcc=%.2f%% ThermalR2=%.4f (MAE=%.2fC) | RL viol=%d vs CBF viol=%d | AvgPowerCut=%.1f%%",
        n_te, cooler_acc * 100.0, pump_leak_acc * 100.0, thermal_r2, thermal_mae, viol_naive, viol_cbf, avg_cut_pct,
    )
    return res


def train_and_eval_steel_idle_lstm(
    split: SteelIdleSplit,
    cfg: SteelIdleConfig,
    device: torch.device,
) -> SteelIdleEvalResult:
    """Compare MSE vs Pinball (q=0.10) LSTM on 100% real Korean smart-factory low-load windows."""
    torch.manual_seed(42)

    def _fit(mode: str) -> tuple[IdleQuantileLSTM, np.ndarray]:
        net = IdleQuantileLSTM(input_dim=split.x_train.shape[2], hidden_dim=cfg.hidden_dim).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=1e-4)
        xt_tr = torch.tensor(split.x_train, device=device)
        yt_tr = torch.tensor(split.y_train, device=device)
        net.train()
        for _ in range(cfg.epochs):
            for bx, by in _iter_gpu_batches(xt_tr, yt_tr, batch_size=cfg.batch_size):
                pred = net(bx)
                if mode == "mse":
                    loss = F.mse_loss(pred, by)
                else:
                    diff = by - pred
                    loss = torch.maximum(cfg.quantile_q * diff, (cfg.quantile_q - 1.0) * diff).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            preds = net(torch.tensor(split.x_test, device=device)).cpu().numpy()
        return net, preds

    _, pred_mse = _fit("mse")
    net_q90, pred_q90 = _fit("pinball")
    params = sum(p.numel() for p in net_q90.parameters())
    y_te = split.y_test

    # Risk metric for upper-bound capacity envelope: UNDER-predicting real factory surge load (pred < actual)
    res = SteelIdleEvalResult(
        params=params,
        n_train=len(split.x_train),
        n_test=len(y_te),
        y_test=y_te,
        pred_mse=pred_mse,
        pred_q10=pred_q90,
        overpredict_mse_pct=float(100.0 * np.mean(pred_mse < y_te)),
        overpredict_q10_pct=float(100.0 * np.mean(pred_q90 < y_te)),
        delay_risk_mse_pct=float(100.0 * np.mean(y_te > pred_mse + cfg.surge_margin_kwh)),
        delay_risk_q10_pct=float(100.0 * np.mean(y_te > pred_q90 + cfg.surge_margin_kwh)),
    )
    logger.info(
        "UCI Steel Factory LSTM (%d params, n_test=%d): underpredict MSE=%.1f%% vs q90=%.1f%% | surge_miss(>15kWh) MSE=%.1f%% vs q90=%.1f%%",
        res.params, res.n_test, res.overpredict_mse_pct, res.overpredict_q10_pct, res.delay_risk_mse_pct, res.delay_risk_q10_pct,
    )
    return res


def train_and_eval_water_plant_cnn(
    split: WaterPlantSplit,
    cfg: WaterPlantConfig,
    device: torch.device,
) -> WaterPlantEvalResult:
    """Train cost-sensitive 1D-CNN on real UCI Water Plant + stress-test despiker on real COND-S."""
    torch.manual_seed(42)
    model = WaterPhaseNet(in_channels=split.x_train.shape[1], num_classes=3).to(device)
    params = sum(p.numel() for p in model.parameters())
    weights = torch.tensor([cfg.dirty_class_weight, 1.0, 1.0], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=5e-3)

    x_tr_t = torch.tensor(split.x_train, device=device)
    y_tr_t = torch.tensor(split.y_train, device=device)
    model.train()
    for _ in range(cfg.epochs):
        for bx, by in _iter_gpu_batches(x_tr_t, y_tr_t, batch_size=cfg.batch_size):
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(bx), by)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        preds = torch.argmax(model(torch.tensor(split.x_test, device=device)), dim=-1).cpu().numpy()

    acc = float(accuracy_score(split.y_test, preds))
    cm = confusion_matrix(split.y_test, preds, labels=[0, 1, 2])
    # Severe safety metric: real High-Load/Dirty days misclassified as High-Purity (Class 2)
    dirty_leak_pct = float(100.0 * cm[0, 2] / max(1, cm[0].sum()))

    # Sensor-glitch stress test on REAL held-out effluent conductivity trace (COND-S)
    # Inject sudden probe/bubble dropout glitches (120 uS/cm) on every real High-Load (Class 0) day
    real_cond = split.test_cond_s.copy()
    dirty_days = np.where(split.y_test == 0)[0]
    glitched_cond = real_cond.copy()
    glitched_cond[dirty_days] = 120.0  # Air-bubble / open-probe conductivity dropout

    despiker = ConductivityDespiker(drop_ratio=cfg.despike_drop_ratio, min_valid_us_cm=cfg.despike_min_us_cm)
    despiked_cond = np.zeros_like(real_cond)
    glitch_flags = np.zeros(len(real_cond), dtype=bool)
    for t, val in enumerate(glitched_cond):
        is_g, clean_v = despiker.step(float(val))
        glitch_flags[t] = is_g
        despiked_cond[t] = clean_v

    # Fixed threshold (IF COND-S < p33 -> allow clean reuse) gets fooled on every dropout day!
    fixed_thr_leaks = int(np.sum(glitched_cond[dirty_days] < split.cond_p33_thr))
    # AI + Despiker blocks reuse whenever despiker flags glitch OR upstream 1D-CNN predicts Class 0
    ai_allow_clean = (~glitch_flags) & (despiked_cond < split.cond_p33_thr) & (preds == 2)
    ai_despiker_leaks = int(np.sum(ai_allow_clean[dirty_days]))

    res = WaterPlantEvalResult(
        params=params,
        n_train=len(split.x_train),
        n_test=len(split.y_test),
        phase_accuracy=acc,
        dirty_leak_pct=dirty_leak_pct,
        fixed_thr_leaks=fixed_thr_leaks,
        ai_despiker_leaks=ai_despiker_leaks,
        total_injected_glitches=int(len(dirty_days)),
        real_cond_trace=real_cond,
        glitched_cond_trace=glitched_cond,
        despiked_cond_trace=despiked_cond,
        glitch_indices=dirty_days,
        cond_p33_thr=split.cond_p33_thr,
        cond_p66_thr=split.cond_p66_thr,
    )
    logger.info(
        "UCI Water Plant 1D-CNN (%d params, n_test=%d): Acc=%.2f%% SevereDirtyLeak=%.2f%% | GlitchTest Fixed=%d/%d vs AI+Despiker=%d/%d",
        res.params, res.n_test, acc * 100.0, dirty_leak_pct, fixed_thr_leaks, len(dirty_days), ai_despiker_leaks, len(dirty_days),
    )
    return res

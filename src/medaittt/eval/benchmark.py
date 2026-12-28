"""Оркестратор бенчмарка 7 конфигураций §5.7, ранг-скан с FLR и Auricle linear probe."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.stats import pearsonr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from medaittt.config import MonitorRegimePreset
from medaittt.eval.baselines import (
    News2Baseline,
    NightSignalBaseline,
    SchefferClassicalCSDBaseline,
    SupervisedOutOfDomainBaseline,
)
from medaittt.eval.metrics import (
    CohortBenchmarkMetrics,
    SubjectEvalTrace,
    evaluate_cohort_traces,
)
from medaittt.model.backbone import MedAITTTModel
from medaittt.model.ettt import LoRAFastState
from medaittt.monitor.engram import compute_forgetting_to_learning_ratio
from medaittt.monitor.online import MonitorStepOutput, OnlineAttractorMonitor
from medaittt.shards.io import TokenShardReader
from medaittt.shards.schema import ClinicalEventRecord, TokenBatch, read_events_parquet
from medaittt.train.stages import Stage3Artifacts

_HEMO_REQUIRED_COLUMNS: tuple[str, ...] = ("subject_id", "t_sec", "SV", "CO", "SVR", "hf_label")
_HEMO_REG_TARGETS: tuple[str, ...] = ("SV", "CO", "SVR")
_DEFAULT_RANK_SCAN: tuple[int, ...] = (1, 2, 4, 8, 16)
_TOKEN_BATCH_FIELDS: tuple[str, ...] = (
    "t_sec",
    "dt_sec",
    "x_num",
    "m_num",
    "delta_num",
    "sqi",
    "u_exo",
    "m_exo",
    "x_wave",
    "m_wave",
    "valid_mask",
)


def _load_shard_subjects(shard_dir: Path) -> tuple[str, list[tuple[str, TokenBatch]]]:
    """Загружает идентификатор датасета и траектории всех субъектов из шарда."""
    items: list[tuple[str, TokenBatch]] = []
    dataset_id = "cinc2019"
    with TokenShardReader(shard_dir) as reader:
        entries = reader.list_subjects()
        if entries:
            dataset_id = entries[0].dataset_id
        for entry in entries:
            batch = reader.read_window(entry.subject_idx, 0, entry.n_tokens)
            items.append((entry.subject_id, batch))
    return dataset_id, items


def _encode_frozen_subject_states(
    model: MedAITTTModel,
    shard_dir: Path,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Извлекает замороженные FP32-представления ``(t_sec, h_top)`` по каждому субъекту."""
    device = next(model.parameters()).device
    encoded: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    was_training = model.training
    model.eval()
    try:
        with TokenShardReader(shard_dir) as reader:
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
                fast_states = model.init_fast_states()
                for entry in reader.list_subjects():
                    batch = reader.read_window(entry.subject_idx, 0, entry.n_tokens)
                    batch_dev = TokenBatch(
                        **{name: getattr(batch, name).unsqueeze(0).to(device=device) for name in _TOKEN_BATCH_FIELDS}
                    )
                    out = model.forward_sequence(batch_dev, fast_states=fast_states, modality_dropout_p=0.0)
                    valid = batch.valid_mask.numpy().astype(bool)
                    ts = batch.t_sec.numpy().astype(np.float64)[valid]
                    h_top = out.h_top[0].detach().float().cpu().numpy().astype(np.float64)[valid]
                    if ts.shape[0] > 0:
                        encoded[entry.subject_id] = (ts, h_top)
    finally:
        model.train(was_training)
    return encoded


def _zero_auricle_metrics() -> dict[str, float]:
    """Возвращает полный словарь нулевых метрик ``Auricle`` при вырожденных данных."""
    return {
        "SV_r2": 0.0,
        "SV_r": 0.0,
        "CO_r2": 0.0,
        "CO_r": 0.0,
        "SVR_r2": 0.0,
        "SVR_r": 0.0,
        "hf_auroc": 0.0,
    }


def _eval_ridge_group_kfold(
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
) -> tuple[float, float]:
    """Вычисляет out-of-fold ``(R^2, Pearson r)`` через ``Ridge`` и ``GroupKFold``."""
    unique_groups = np.unique(groups)
    eff_splits = min(n_splits, int(unique_groups.shape[0]))
    if y_vec.shape[0] < 2 or eff_splits < 2 or float(np.std(y_vec)) <= 1e-12:
        return 0.0, 0.0

    oof = np.zeros(y_vec.shape[0], dtype=np.float64)
    gkf = GroupKFold(n_splits=eff_splits)
    for tr_idx, va_idx in gkf.split(x_mat, y_vec, groups):
        reg = Ridge(alpha=1.0)
        reg.fit(x_mat[tr_idx], y_vec[tr_idx])
        oof[va_idx] = reg.predict(x_mat[va_idx])

    r2_val = float(r2_score(y_vec, oof))
    r2_safe = r2_val if math.isfinite(r2_val) else 0.0
    if float(np.std(oof)) <= 1e-12:
        return r2_safe, 0.0
    r_val = float(pearsonr(y_vec, oof).statistic)
    r_safe = r_val if math.isfinite(r_val) else 0.0
    return r2_safe, r_safe


def _eval_hf_logreg_group_kfold(
    x_subj: np.ndarray,
    y_subj: np.ndarray,
    groups_subj: np.ndarray,
    n_splits: int,
) -> float:
    """Вычисляет out-of-fold ``AUROC`` на уровне субъектов через ``LogisticRegression``."""
    unique_classes = np.unique(y_subj)
    unique_groups = np.unique(groups_subj)
    eff_splits = min(n_splits, int(unique_groups.shape[0]))
    if y_subj.shape[0] < 2 or unique_classes.shape[0] < 2 or eff_splits < 2:
        return 0.0

    oof_prob = np.zeros(y_subj.shape[0], dtype=np.float64)
    gkf = GroupKFold(n_splits=eff_splits)
    for tr_idx, va_idx in gkf.split(x_subj, y_subj, groups_subj):
        tr_classes = np.unique(y_subj[tr_idx])
        if tr_classes.shape[0] < 2:
            # При вырожденном train-фолде подставляем константную вероятность присутствующего класса.
            oof_prob[va_idx] = float(tr_classes[0])
            continue
        clf = LogisticRegression(max_iter=1000)
        clf.fit(x_subj[tr_idx], y_subj[tr_idx])
        oof_prob[va_idx] = clf.predict_proba(x_subj[va_idx])[:, 1]

    auc = float(roc_auc_score(y_subj, oof_prob))
    return auc if math.isfinite(auc) else 0.0


def run_auricle_linear_probe(
    model: MedAITTTModel,
    shard_dir: Path,
    n_splits: int = 5,
) -> dict[str, float]:
    """Выполняет кросс-субъектный ``GroupKFold`` linear probe на гемодинамику ``Auricle``.

    Строит признаки из замороженных FP32 скрытых состояний ``MedAITTTModel.forward_sequence``
    (ближайший токен для пошаговых ``SV, CO, SVR`` и среднее состояние субъекта для ``hf_label``).

    Args:
        model: Модель ``MedAITTTModel``.
        shard_dir: Директория шарда ``Auricle``, содержащая ``hemodynamics.parquet``.
        n_splits: Число фолдов ``GroupKFold`` (по умолчанию ``5``).

    Returns:
        Словарь с конечными метриками ``SV_r2``, ``SV_r``, ``CO_r2``, ``CO_r``,
        ``SVR_r2``, ``SVR_r``, ``hf_auroc``.
    """
    if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError(f"Параметр n_splits должен быть int >= 2, получено: {n_splits!r}")

    shard_path = Path(shard_dir)
    hemo_path = shard_path / "hemodynamics.parquet"
    table = pq.read_table(hemo_path)
    missing = [col for col in _HEMO_REQUIRED_COLUMNS if col not in table.column_names]
    if missing:
        raise ValueError(f"В файле hemodynamics.parquet отсутствуют обязательные колонки: {missing}")

    encoded = _encode_frozen_subject_states(model, shard_path)
    if not encoded:
        return _zero_auricle_metrics()

    sub_ids = table.column("subject_id").to_pylist()
    t_vals = table.column("t_sec").to_pylist()
    reg_cols = {name: table.column(name).to_pylist() for name in _HEMO_REG_TARGETS}
    hf_col = table.column("hf_label").to_pylist()

    reg_x: dict[str, list[np.ndarray]] = {name: [] for name in _HEMO_REG_TARGETS}
    reg_y: dict[str, list[float]] = {name: [] for name in _HEMO_REG_TARGETS}
    reg_g: dict[str, list[str]] = {name: [] for name in _HEMO_REG_TARGETS}
    hf_by_subject: dict[str, int] = {}

    for row_idx, (raw_sid, raw_t, raw_hf) in enumerate(zip(sub_ids, t_vals, hf_col)):
        if raw_sid is None or raw_t is None:
            continue
        sid = str(raw_sid)
        enc = encoded.get(sid)
        if enc is None:
            continue
        ts_subj, h_subj = enc
        pos = int(np.searchsorted(ts_subj, float(raw_t)))
        if pos >= ts_subj.shape[0]:
            pos = ts_subj.shape[0] - 1
        elif pos > 0 and abs(ts_subj[pos - 1] - float(raw_t)) <= abs(ts_subj[pos] - float(raw_t)):
            pos -= 1
        feat = h_subj[pos]
        for name in _HEMO_REG_TARGETS:
            raw_val = reg_cols[name][row_idx]
            if raw_val is not None and math.isfinite(float(raw_val)):
                reg_x[name].append(feat)
                reg_y[name].append(float(raw_val))
                reg_g[name].append(sid)
        if raw_hf is not None and sid not in hf_by_subject:
            hf_by_subject[sid] = int(round(float(raw_hf)))

    results = _zero_auricle_metrics()
    for name in _HEMO_REG_TARGETS:
        if len(reg_y[name]) >= 2:
            r2_val, r_val = _eval_ridge_group_kfold(
                np.stack(reg_x[name], axis=0),
                np.asarray(reg_y[name], dtype=np.float64),
                np.asarray(reg_g[name]),
                n_splits,
            )
            results[f"{name}_r2"] = r2_val
            results[f"{name}_r"] = r_val

    if len(hf_by_subject) >= 2:
        hf_sids = sorted(hf_by_subject.keys())
        # Для субъект-уровневой метки ХСН усредняем скрытое состояние по всем токенам пациента.
        x_hf = np.stack([np.mean(encoded[sid][1], axis=0) for sid in hf_sids], axis=0)
        y_hf = np.asarray([hf_by_subject[sid] for sid in hf_sids], dtype=np.int64)
        g_hf = np.asarray(hf_sids)
        results["hf_auroc"] = _eval_hf_logreg_group_kfold(x_hf, y_hf, g_hf, n_splits)

    return results


def _monitor_outputs_to_trace(
    subject_id: str,
    outputs: list[MonitorStepOutput],
    cal_end_sec: float,
) -> SubjectEvalTrace:
    """Конвертирует список ``MonitorStepOutput`` в ``SubjectEvalTrace``."""
    ts = np.array([float(out.t_sec) for out in outputs], dtype=np.float64)
    scores = np.array([float(out.tilde_s) for out in outputs], dtype=np.float64)
    p_vals = np.array([float(out.p_smooth) for out in outputs], dtype=np.float64)
    # MonitorStepOutput публикует только композитный csd_t без разделения на FTLE и AR(1).
    csd_vals = np.array([float(out.csd_t) for out in outputs], dtype=np.float64)
    return SubjectEvalTrace(
        subject_id=subject_id,
        timestamps=ts,
        scores_tilde_s=scores,
        p_values=p_vals,
        csd_ftle=csd_vals,
        csd_autocorr=csd_vals.copy(),
        cal_end_sec=cal_end_sec,
    )


def _slice_holdout_batch(tokens: TokenBatch, cal_end_sec: float, min_horizon: int) -> TokenBatch:
    """Выделяет отложенный мониторинговый срез субъекта (``t > cal_end_sec``) для расчёта FLR."""
    keep_mask = tokens.valid_mask & (tokens.t_sec > cal_end_sec)
    if int(keep_mask.sum().item()) <= min_horizon:
        return tokens
    return TokenBatch(**{name: getattr(tokens, name)[keep_mask] for name in _TOKEN_BATCH_FIELDS})


def _run_monitor_config(
    model: MedAITTTModel,
    stage3: Stage3Artifacts,
    preset: MonitorRegimePreset,
    subjects: Sequence[tuple[str, TokenBatch]],
    events: list[ClinicalEventRecord],
    *,
    mode: Literal["full", "frozen", "ungated"],
    fixed_rank_override: int | None,
    target_fars: Sequence[float],
    per_operation_mode: bool,
    n_cal_steps: int = 3,
    compute_flr: bool = False,
) -> tuple[CohortBenchmarkMetrics, dict[str, float] | None]:
    """Прогоняет одну конфигурацию ``OnlineAttractorMonitor`` по всем субъектам шарда."""
    monitor = OnlineAttractorMonitor(
        model=model,
        stage3=stage3,
        preset=preset,
        mode=mode,
        fixed_rank_override=fixed_rank_override,
        n_cal_steps=n_cal_steps,
    )
    traces: list[SubjectEvalTrace] = []
    flr_samples: list[dict[str, float]] = []
    min_horizon = model.cfg.jepa_horizons[0]

    for sid, tokens in subjects:
        outputs = monitor.run_subject(tokens)
        cal_end = (
            (float(tokens.t_sec[0].item()) if tokens.t_sec.numel() > 0 else 0.0)
            + preset.skip_initial_sec
            + preset.t_cal_sec
        )
        traces.append(_monitor_outputs_to_trace(sid, outputs, cal_end))

        if compute_flr and monitor.work_fast_states is not None:
            adapted: tuple[LoRAFastState, LoRAFastState] = monitor.work_fast_states
            holdout = _slice_holdout_batch(tokens, cal_end, min_horizon)
            sample = compute_forgetting_to_learning_ratio(
                model=model,
                adapted_states=adapted,
                holdout_patient_batch=holdout,
                anchor_tier0_batch=stage3.anchor_segments,
            )
            flr_samples.append(sample)

    metrics = evaluate_cohort_traces(
        traces,
        events,
        k_persist=preset.k_persist,
        target_fars_per_day=target_fars,
        per_operation_mode=per_operation_mode,
    )
    if not compute_flr or not flr_samples:
        return metrics, None
    flr_summary = {
        "bits_learned_per_step": float(np.mean([s["bits_learned_per_step"] for s in flr_samples])),
        "bits_forgotten_per_step": float(np.mean([s["bits_forgotten_per_step"] for s in flr_samples])),
        "flr": float(np.mean([s["flr"] for s in flr_samples])),
    }
    return metrics, flr_summary


def _sanitize_json_obj(obj: object) -> object:
    """Преобразует неконечные float в ``None`` и ключи словарей в строки для чистого JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(item) for item in obj]
    return obj


def _metrics_to_entry(metrics: CohortBenchmarkMetrics) -> dict[str, object]:
    """Сериализует ``CohortBenchmarkMetrics`` в JSON-совместимый словарь со статусом ``ok``."""
    return {
        "status": "ok",
        "metrics": _sanitize_json_obj(asdict(metrics)),
    }


def _render_markdown_report(report: dict[str, object]) -> str:
    """Форматирует сводный отчёт бенчмарка в Markdown-таблицы на русском языке."""
    lines: list[str] = [
        "# Отчёт бенчмарка MedAITTT",
        "",
        f"- Пресет режима: `{report['preset_name']}`",
        f"- Число субъектов: `{report['n_subjects']}`",
        f"- Число записей событий: `{report['n_events']}`",
        "",
        "## Сравнение 7 конфигураций (§5.7)",
        "",
        "| Конфигурация | Статус | Zero-Sens | Zero-FAR | Lead Median (с) | Cold-Start Excl. | CinC Utility | Wilcoxon p |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    configs = report["configurations"]
    assert isinstance(configs, dict)
    for name, entry in configs.items():
        assert isinstance(entry, dict)
        status = str(entry.get("status", "unknown"))
        m = entry.get("metrics")
        if not isinstance(m, dict):
            lines.append(f"| `{name}` | `{status}` | - | - | - | - | - | - |")
            continue
        lines.append(
            f"| `{name}` | `{status}` | {m['zero_threshold_sensitivity']:.4f} | "
            f"{m['zero_threshold_far_per_day']:.4f} | {m['lead_time_median_sec']:.1f} | "
            f"{m['cold_start_excluded_ratio']:.4f} | {m['cinc2019_utility']} | {m['wilcoxon_csd_pvalue']} |"
        )

    lines.extend(
        [
            "",
            "## Скан эффективного ранга LoRA и FLR",
            "",
            "| Ранг | Статус | FLR | Bits Learned | Bits Forgotten | Zero-Sens |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    rank_scan = report["rank_scan"]
    assert isinstance(rank_scan, dict)
    for r_key, entry in rank_scan.items():
        assert isinstance(entry, dict)
        status = str(entry.get("status", "unknown"))
        if status != "ok":
            lines.append(f"| `{r_key}` | `{status}` | - | - | - | - |")
            continue
        m = entry["metrics"]
        assert isinstance(m, dict)
        lines.append(
            f"| `{r_key}` | `{status}` | {entry['flr']:.6f} | {entry['bits_learned_per_step']:.6f} | "
            f"{entry['bits_forgotten_per_step']:.6f} | {m['zero_threshold_sensitivity']:.4f} |"
        )
    return "\n".join(lines) + "\n"


class BenchmarkSuiteRunner:
    """Оркестрирует прогон 7 конфигураций §5.7, ранг-скана с FLR и запись JSON/Markdown."""

    def __init__(
        self,
        model: MedAITTTModel,
        stage3: Stage3Artifacts,
        preset: MonitorRegimePreset,
        *,
        jepa_only_model: MedAITTTModel | None = None,
        jepa_only_stage3: Stage3Artifacts | None = None,
        train_shard_dir: Path | None = None,
        train_events_path: Path | None = None,
        clinical_rule: Literal["news2", "nightsignal"] = "news2",
        target_fars_per_day: Sequence[float] = (0.05, 0.10),
        per_operation_mode: bool = False,
        rank_scan: Sequence[int] = _DEFAULT_RANK_SCAN,
        monitor_n_cal_steps: int = 3,
    ) -> None:
        """Конфигурирует раннер сравнительного бенчмарка."""
        self.model = model
        self.stage3 = stage3
        self.preset = preset
        self.jepa_only_model = jepa_only_model
        self.jepa_only_stage3 = jepa_only_stage3
        self.train_shard_dir = None if train_shard_dir is None else Path(train_shard_dir)
        self.train_events_path = None if train_events_path is None else Path(train_events_path)
        self.clinical_rule = clinical_rule
        self.target_fars_per_day = tuple(float(val) for val in target_fars_per_day)
        self.per_operation_mode = bool(per_operation_mode)
        self.rank_scan = tuple(int(r) for r in rank_scan)
        self.monitor_n_cal_steps = int(monitor_n_cal_steps)

    def _run_clinical_rule(
        self,
        dataset_id: str,
        subjects: Sequence[tuple[str, TokenBatch]],
        events: list[ClinicalEventRecord],
    ) -> tuple[str, dict[str, object]]:
        """Запускает клиническое правило NEWS2 или NightSignal."""
        if self.clinical_rule == "nightsignal":
            key = "clinical_rule_nightsignal"
            baseline: News2Baseline | NightSignalBaseline = NightSignalBaseline()
        else:
            key = "clinical_rule_news2"
            baseline = News2Baseline(dataset_id=dataset_id)
        traces = [baseline.predict_subject(tok, sid, self.preset) for sid, tok in subjects]
        metrics = evaluate_cohort_traces(
            traces,
            events,
            k_persist=self.preset.k_persist,
            target_fars_per_day=self.target_fars_per_day,
            per_operation_mode=self.per_operation_mode,
        )
        return key, _metrics_to_entry(metrics)

    def _run_supervised_ood(
        self,
        subjects: Sequence[tuple[str, TokenBatch]],
        events: list[ClinicalEventRecord],
    ) -> dict[str, object]:
        """Обучает ``LightGBM`` на клинике A и оценивает траектории риска на клинике B."""
        if self.train_shard_dir is None or self.train_events_path is None:
            return {"status": "skipped_missing_train_shard", "metrics": None}
        _train_ds, train_items = _load_shard_subjects(self.train_shard_dir)
        train_events = read_events_parquet(self.train_events_path)
        clf = SupervisedOutOfDomainBaseline()
        clf.fit(dict(train_items), train_events, self.preset)
        traces = [clf.predict_subject(tok, sid, self.preset) for sid, tok in subjects]
        metrics = evaluate_cohort_traces(
            traces,
            events,
            k_persist=self.preset.k_persist,
            target_fars_per_day=self.target_fars_per_day,
            per_operation_mode=self.per_operation_mode,
        )
        return _metrics_to_entry(metrics)

    def _run_rank_scan(
        self,
        subjects: Sequence[tuple[str, TokenBatch]],
        events: list[ClinicalEventRecord],
    ) -> dict[str, object]:
        """Выполняет скан фиксированных рангов LoRA с оценкой забывания ``FLR``."""
        rank_results: dict[str, object] = {}
        for rank in self.rank_scan:
            if rank > self.model.cfg.lora_max_rank:
                rank_results[str(rank)] = {"status": "skipped_exceeds_max_rank", "metrics": None}
                continue
            m_rank, flr_info = _run_monitor_config(
                self.model,
                self.stage3,
                self.preset,
                subjects,
                events,
                mode="full",
                fixed_rank_override=rank,
                target_fars=self.target_fars_per_day,
                per_operation_mode=self.per_operation_mode,
                n_cal_steps=self.monitor_n_cal_steps,
                compute_flr=True,
            )
            flr_vals = flr_info or {
                "bits_learned_per_step": 0.0,
                "bits_forgotten_per_step": 0.0,
                "flr": 0.0,
            }
            rank_results[str(rank)] = {
                "status": "ok",
                "metrics": _sanitize_json_obj(asdict(m_rank)),
                "flr": float(flr_vals["flr"]),
                "bits_learned_per_step": float(flr_vals["bits_learned_per_step"]),
                "bits_forgotten_per_step": float(flr_vals["bits_forgotten_per_step"]),
            }
        return rank_results

    def run(
        self,
        shard_dir: Path,
        events_path: Path,
        output_dir: Path | None = None,
    ) -> dict[str, object]:
        """Прогоняет все 7 конфигураций и ранг-скан; опционально сохраняет JSON и Markdown."""
        dataset_id, subjects = _load_shard_subjects(Path(shard_dir))
        events = read_events_parquet(Path(events_path))

        configurations: dict[str, object] = {}
        rule_key, rule_entry = self._run_clinical_rule(dataset_id, subjects, events)
        configurations[rule_key] = rule_entry

        scheffer = SchefferClassicalCSDBaseline()
        sch_traces = [scheffer.predict_subject(tok, sid, self.preset) for sid, tok in subjects]
        configurations["classical_csd_scheffer"] = _metrics_to_entry(
            evaluate_cohort_traces(
                sch_traces,
                events,
                k_persist=self.preset.k_persist,
                target_fars_per_day=self.target_fars_per_day,
                per_operation_mode=self.per_operation_mode,
            )
        )

        m_frozen, _ = _run_monitor_config(
            self.model,
            self.stage3,
            self.preset,
            subjects,
            events,
            mode="frozen",
            fixed_rank_override=None,
            target_fars=self.target_fars_per_day,
            per_operation_mode=self.per_operation_mode,
            n_cal_steps=self.monitor_n_cal_steps,
        )
        configurations["frozen_bio_ssm"] = _metrics_to_entry(m_frozen)

        if self.jepa_only_model is not None and self.jepa_only_stage3 is not None:
            m_jepa, _ = _run_monitor_config(
                self.jepa_only_model,
                self.jepa_only_stage3,
                self.preset,
                subjects,
                events,
                mode="full",
                fixed_rank_override=None,
                target_fars=self.target_fars_per_day,
                per_operation_mode=self.per_operation_mode,
                n_cal_steps=self.monitor_n_cal_steps,
            )
            configurations["jepa_only_ettt"] = _metrics_to_entry(m_jepa)
        else:
            configurations["jepa_only_ettt"] = {"status": "skipped_missing_checkpoint", "metrics": None}

        m_ungated, _ = _run_monitor_config(
            self.model,
            self.stage3,
            self.preset,
            subjects,
            events,
            mode="ungated",
            fixed_rank_override=None,
            target_fars=self.target_fars_per_day,
            per_operation_mode=self.per_operation_mode,
            n_cal_steps=self.monitor_n_cal_steps,
        )
        configurations["ungated_ettt"] = _metrics_to_entry(m_ungated)
        configurations["supervised_ood_lightgbm"] = self._run_supervised_ood(subjects, events)

        m_full, _ = _run_monitor_config(
            self.model,
            self.stage3,
            self.preset,
            subjects,
            events,
            mode="full",
            fixed_rank_override=None,
            target_fars=self.target_fars_per_day,
            per_operation_mode=self.per_operation_mode,
            n_cal_steps=self.monitor_n_cal_steps,
        )
        configurations["full_medaittt"] = _metrics_to_entry(m_full)

        report: dict[str, object] = {
            "preset_name": self.preset.name,
            "n_subjects": len(subjects),
            "n_events": len(events),
            "configurations": configurations,
            "rank_scan": self._run_rank_scan(subjects, events),
        }

        if output_dir is not None:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            # Строго UTF-8 без BOM для совместимости с парсерами на Windows и Kaggle.
            (out_path / "benchmark_report.json").write_text(
                json.dumps(_sanitize_json_obj(report), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            (out_path / "benchmark_report.md").write_text(
                _render_markdown_report(report),
                encoding="utf-8",
            )
        return report

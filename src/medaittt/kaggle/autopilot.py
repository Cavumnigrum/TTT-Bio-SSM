"""Конечный автомат AutopilotOrchestrator для циклов Kaggle 2×T4 Ping-Pong."""

from __future__ import annotations

import json
import math
import re
import statistics
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from medaittt.kaggle.generator import update_kernel_max_hours, write_json_utf8_no_bom

FILE_PATTERN_LIGHTWEIGHT: str = r"(session\.json|metrics\.jsonl)$"
_SLOT_A: str = "medaittt-train-a"
_SLOT_B: str = "medaittt-train-b"
_STATUS_QUOTED_RE: re.Pattern[str] = re.compile(r'status\s+"([^"]+)"', re.IGNORECASE)


def _opposite_slot(slot: str) -> str:
    """Возвращает зеркальный слот Ping-Pong (``a ↔ b``)."""
    return _SLOT_B if slot == _SLOT_A else _SLOT_A


def _utc_now_iso() -> str:
    """Возвращает текущую метку времени UTC в формате ISO-8601."""
    return datetime.now(timezone.utc).isoformat()


def _default_cli_runner(cmd: list[str]) -> str:
    """Выполняет команду Kaggle CLI через subprocess, сохраняя stdout/stderr в тексте ошибки."""
    try:
        proc = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.CalledProcessError as exc:
        out = (exc.stdout or "").strip()
        err = (exc.stderr or "").strip()
        details = "\n".join(part for part in (out, err) if part)
        raise RuntimeError(
            f"Команда Kaggle CLI завершилась с кодом {exc.returncode}: {' '.join(cmd)}"
            + (f"\n{details}" if details else "")
        ) from exc
    return proc.stdout


@dataclass(frozen=True)
class QuotaPolicy:
    """Политика распределения недельной GPU-квоты Kaggle (по умолчанию 30 ч)."""

    weekly_gpu_hours: float = 30.0
    target_session_hours: float = 10.75
    safety_margin_hours: float = 1.25
    min_fill_in_hours: float = 2.5

    def __post_init__(self) -> None:
        """Проверяет положительность и конечность параметров политики квоты."""
        for name in ("weekly_gpu_hours", "target_session_hours", "safety_margin_hours", "min_fill_in_hours"):
            val = getattr(self, name)
            if isinstance(val, bool) or not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"Параметр {name} должен быть конечным и > 0, получено: {val!r}")

    @property
    def full_session_threshold_hours(self) -> float:
        """Порог остатка квоты для запуска полной сессии (по умолчанию ``12.0 ч``)."""
        return self.target_session_hours + self.safety_margin_hours

    @property
    def fill_in_threshold_hours(self) -> float:
        """Минимальный остаток квоты для запуска укороченной ``fill-in`` сессии (``3.75 ч``)."""
        return self.min_fill_in_hours + self.safety_margin_hours

    def plan_session_hours(self, remaining_gpu_hours: float) -> float | None:
        """Выбирает длительность следующей сессии или ``None`` при ожидании сброса квоты."""
        if not math.isfinite(remaining_gpu_hours):
            raise ValueError(f"Некорректный остаток GPU-часов: {remaining_gpu_hours!r}")
        if remaining_gpu_hours >= self.full_session_threshold_hours:
            return round(self.target_session_hours, 4)
        usable = remaining_gpu_hours - self.safety_margin_hours
        if usable >= self.min_fill_in_hours:
            return round(usable, 4)
        return None


@dataclass
class AutopilotState:
    """Сериализуемое состояние конечного автомата ``state.json``."""

    status: str = "IDLE"
    active_slot: str = _SLOT_A
    next_slot: str = _SLOT_A
    remaining_gpu_hours: float = 30.0
    stage: int = 1
    global_step: int = 0
    total_steps: int = 0
    last_loss: float | None = None
    expected_fingerprint: str | None = None
    retry_count: int = 0
    last_session_hours: float = 0.0
    issue_payload: dict[str, Any] | None = None
    issue_opened_for_ts: str | None = None
    last_decision: str = ""
    history: list[dict[str, Any]] = field(default_factory=list)
    updated_at_utc: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Преобразует состояние в JSON-совместимый словарь."""
        return {
            "status": self.status,
            "active_slot": self.active_slot,
            "next_slot": self.next_slot,
            "remaining_gpu_hours": float(self.remaining_gpu_hours),
            "stage": int(self.stage),
            "global_step": int(self.global_step),
            "total_steps": int(self.total_steps),
            "last_loss": self.last_loss,
            "expected_fingerprint": self.expected_fingerprint,
            "retry_count": int(self.retry_count),
            "last_session_hours": float(self.last_session_hours),
            "issue_payload": self.issue_payload,
            "issue_opened_for_ts": self.issue_opened_for_ts,
            "last_decision": self.last_decision,
            "history": list(self.history),
            "updated_at_utc": self.updated_at_utc,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> AutopilotState:
        """Восстанавливает ``AutopilotState`` из словаря ``state.json``."""
        raw_loss = raw.get("last_loss")
        parsed_loss = None if raw_loss is None else float(raw_loss)
        raw_fp = raw.get("expected_fingerprint")
        raw_issue = raw.get("issue_payload")
        raw_issue_ts = raw.get("issue_opened_for_ts")
        raw_history = raw.get("history")
        return cls(
            status=str(raw.get("status", "IDLE")),
            active_slot=str(raw.get("active_slot", _SLOT_A)),
            next_slot=str(raw.get("next_slot", _SLOT_A)),
            remaining_gpu_hours=float(raw.get("remaining_gpu_hours", 30.0)),
            stage=int(raw.get("stage", 1)),
            global_step=int(raw.get("global_step", 0)),
            total_steps=int(raw.get("total_steps", 0)),
            last_loss=parsed_loss,
            expected_fingerprint=None if raw_fp is None else str(raw_fp),
            retry_count=int(raw.get("retry_count", 0)),
            last_session_hours=float(raw.get("last_session_hours", 0.0)),
            issue_payload=dict(raw_issue) if isinstance(raw_issue, Mapping) else None,
            issue_opened_for_ts=None if raw_issue_ts is None else str(raw_issue_ts),
            last_decision=str(raw.get("last_decision", "")),
            history=[dict(item) for item in raw_history] if isinstance(raw_history, list) else [],
            updated_at_utc=str(raw.get("updated_at_utc", "")),
        )


@dataclass(frozen=True)
class AutopilotStepResult:
    """Результат одного вызова ``AutopilotOrchestrator.step``."""

    action: str
    state: AutopilotState
    planned_hours: float | None
    planned_commands: list[list[str]]
    message: str
    should_open_issue: bool = False


def _parse_kernel_status(raw_output: str) -> str:
    """Извлекает нормализованный статус ядра из текстового или JSON-вывода Kaggle CLI."""
    stripped = raw_output.strip()
    status: str | None = None
    if stripped.startswith("{"):
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, Mapping) and "status" in data:
            status = str(data["status"])
    if status is None:
        match = _STATUS_QUOTED_RE.search(stripped)
        status = match.group(1) if match is not None else stripped
    # Новые версии Kaggle CLI печатают enum с префиксом KernelWorkerStatus.
    return status.strip().lower().removeprefix("kernelworkerstatus.")


def _load_metrics_losses(metrics_path: Path) -> tuple[list[float], bool]:
    """Читает потери из ``metrics.jsonl`` и определяет наличие нечисловых значений."""
    if not metrics_path.is_file():
        return [], False
    losses: list[float] = []
    has_nonfinite = False
    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            rec = json.loads(text)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, Mapping) or "loss" not in rec or rec["loss"] is None:
            continue
        try:
            val = float(rec["loss"])
        except (TypeError, ValueError):
            has_nonfinite = True
            continue
        if not math.isfinite(val):
            has_nonfinite = True
        else:
            losses.append(val)
    return losses, has_nonfinite


def _detect_anomaly(
    session: Mapping[str, Any],
    metrics_losses: list[float],
    metrics_nonfinite: bool,
    state: AutopilotState,
    loss_spike_factor: float,
    loss_spike_abs_min: float,
) -> tuple[str, str] | None:
    """Проверяет ``NaN``, несовпадение отпечатка и всплеск лосса после сессии."""
    if session.get("has_nan") is True or metrics_nonfinite:
        return ("nan_detected", "Обнаружено значение NaN/Inf в session.json или metrics.jsonl.")

    raw_loss = session.get("last_loss")
    new_loss: float | None = None
    if raw_loss is not None:
        try:
            new_loss = float(raw_loss)
        except (TypeError, ValueError):
            return ("nan_detected", f"Некорректное значение last_loss: {raw_loss!r}")
        if not math.isfinite(new_loss):
            return ("nan_detected", f"Неконечное значение last_loss: {new_loss!r}")

    if session.get("fingerprint_mismatch") is True:
        return ("fingerprint_mismatch", "В session.json зафиксирован флаг fingerprint_mismatch.")
    session_fp = session.get("config_fingerprint")
    if state.expected_fingerprint and session_fp is not None and str(session_fp) != state.expected_fingerprint:
        return (
            "fingerprint_mismatch",
            f"Несовпадение config_fingerprint: {session_fp} != {state.expected_fingerprint}.",
        )

    if state.last_loss is not None and state.last_loss > 0.0 and new_loss is not None:
        threshold = max(state.last_loss * loss_spike_factor, loss_spike_abs_min)
        if new_loss > threshold:
            return (
                "loss_spike",
                f"Всплеск лосса между сессиями: {new_loss:.4f} > {threshold:.4f} (пред.: {state.last_loss:.4f}).",
            )

    if len(metrics_losses) >= 4:
        half = max(1, len(metrics_losses) // 2)
        baseline = statistics.median(metrics_losses[:half])
        if baseline > 0.0:
            threshold = max(baseline * loss_spike_factor, loss_spike_abs_min)
            # Проверяем весь хвост второй половины, чтобы не пропустить сгладившийся всплеск.
            tail_max = max(metrics_losses[half:])
            if tail_max > threshold:
                return (
                    "loss_spike",
                    f"Всплеск лосса внутри сессии: {tail_max:.4f} > {threshold:.4f}.",
                )
    return None


def _build_issue_payload(
    slot: str,
    reason: str,
    detail: str,
    session: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Формирует payload для создания GitHub Issue при переходе в ``PAUSED_NEEDS_HUMAN``."""
    step_val = session.get("global_step") if session is not None else None
    body_lines = [
        f"Автопилот MedAITTT остановлен на слоте `{slot}`.",
        "",
        f"- Причина: `{reason}`",
        f"- Подробности: {detail}",
        f"- Последний global_step: `{step_val}`",
        "",
        "Для продолжения после разбора запустите `workflow_dispatch` с `action=continue`.",
    ]
    return {
        "title": f"[Autopilot] PAUSED_NEEDS_HUMAN ({reason}) on {slot}",
        "body": "\n".join(body_lines),
        "labels": ["autopilot", "needs-human"],
        "reason": reason,
        "slot": slot,
        "ts_utc": _utc_now_iso(),
    }


def _should_open_issue(state: AutopilotState) -> bool:
    """Определяет, нужно ли открыть новый GitHub Issue для текущей паузы."""
    if state.status != "PAUSED_NEEDS_HUMAN" or state.issue_payload is None:
        return False
    issue_ts = state.issue_payload.get("ts_utc")
    if issue_ts is None:
        return state.issue_opened_for_ts is None
    return state.issue_opened_for_ts != str(issue_ts)


class AutopilotOrchestrator:
    """Управляет жизненным циклом сессий Kaggle Ping-Pong и соблюдением квоты."""

    def __init__(
        self,
        state_path: Path,
        kernels_dir: Path,
        kaggle_username: str,
        *,
        quota_policy: QuotaPolicy | None = None,
        cli_runner: Callable[[list[str]], str] | None = None,
        dry_run: bool = True,
        loss_spike_factor: float = 10.0,
        loss_spike_abs_min: float = 5.0,
        work_download_dir: Path | None = None,
    ) -> None:
        """Инициализирует оркестратор автопилота.

        По умолчанию ``dry_run=True``: никакие ``kaggle kernels push`` не выполняются,
        пока пользователь явно не активирует рабочий режим.

        Args:
            state_path: Путь к файлу состояния ``state.json``.
            kernels_dir: Директория со сгенерированными папками ядер Ping-Pong.
            kaggle_username: Имя пользователя Kaggle.
            quota_policy: Политика недельной GPU-квоты.
            cli_runner: Внешний раннер Kaggle CLI (подменяется в тестах).
            dry_run: Если ``True``, команды ``push`` только планируются без исполнения.
            loss_spike_factor: Множитель допустимого роста лосса до паузы.
            loss_spike_abs_min: Абсолютный порог лосса, ниже которого всплеск не срабатывает.
            work_download_dir: Локальный каталог для лёгких файлов ``session.json``/``metrics.jsonl``.
        """
        self.state_path = Path(state_path)
        self.kernels_dir = Path(kernels_dir)
        self.kaggle_username = kaggle_username.strip()
        self.quota_policy = QuotaPolicy() if quota_policy is None else quota_policy
        self.cli_runner: Callable[[list[str]], str] = _default_cli_runner if cli_runner is None else cli_runner
        self.dry_run = bool(dry_run)
        self.loss_spike_factor = float(loss_spike_factor)
        self.loss_spike_abs_min = float(loss_spike_abs_min)
        self.work_download_dir = (
            self.state_path.parent / "kaggle_outputs"
            if work_download_dir is None
            else Path(work_download_dir)
        )

    def load_state(self) -> AutopilotState:
        """Читает ``state.json`` либо возвращает стартовое состояние ``IDLE``."""
        if not self.state_path.is_file():
            return AutopilotState(remaining_gpu_hours=self.quota_policy.weekly_gpu_hours)
        raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        return AutopilotState.from_dict(raw)

    def save_state(self, state: AutopilotState) -> None:
        """Сохраняет ``state.json`` атомарно в UTF-8 без BOM."""
        state.updated_at_utc = _utc_now_iso()
        write_json_utf8_no_bom(self.state_path, state.to_dict())

    def _record_event(self, state: AutopilotState, event: str, detail: str) -> None:
        """Добавляет запись в компактную историю переходов (не более 100 событий)."""
        state.history.append({"ts_utc": _utc_now_iso(), "event": event, "detail": detail})
        if len(state.history) > 100:
            state.history = state.history[-100:]

    def _push_slot(
        self,
        slot: str,
        hours: float,
        planned_commands: list[list[str]],
        *,
        is_cold_start: bool = False,
    ) -> None:
        """Обновляет ``DEFAULT_MAX_HOURS`` в ``.ipynb`` и пушит; на холодном старте снимает missing source."""
        slot_dir = self.kernels_dir / slot
        push_cmd = ["kaggle", "kernels", "push", "-p", str(slot_dir)]
        planned_commands.append(push_cmd)
        # Сохраняем session_plan.json рядом с state.json для аудита в обоих режимах.
        write_json_utf8_no_bom(
            self.state_path.parent / "session_plan.json",
            {
                "slot": slot,
                "max_hours": float(hours),
                "dry_run": self.dry_run,
                "updated_at_utc": _utc_now_iso(),
            },
        )
        if not self.dry_run:
            meta_path = slot_dir / "kernel-metadata.json"
            if not meta_path.is_file():
                raise FileNotFoundError(
                    f"Не найден kernel-metadata.json для слота {slot}: {slot_dir}"
                )
            update_kernel_max_hours(slot_dir, hours)
            try:
                self.cli_runner(push_cmd)
            except (subprocess.CalledProcessError, RuntimeError):
                if not is_cold_start:
                    raise
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if not meta.get("kernel_sources"):
                    raise
                # На самой первой сессии зеркальный слот ещё не создан на Kaggle.
                meta["kernel_sources"] = []
                write_json_utf8_no_bom(meta_path, meta)
                self.cli_runner(push_cmd)

    def _transition_to_stage(self, state: AutopilotState, target_stage: int) -> None:
        """Переключает состояние автопилота на новый этап обучения со сбросом отпечатка."""
        prev_stage = state.stage
        # При завершённом предыдущем этапе чекпоинт лежит в выходе active_slot,
        # поэтому запускаем противоположный слот, который видит его через kernel_sources.
        if state.status == "COMPLETED":
            state.next_slot = _opposite_slot(state.active_slot)
        else:
            state.next_slot = state.next_slot or _SLOT_A
        state.stage = int(target_stage)
        state.status = "IDLE"
        state.global_step = 0
        state.total_steps = 0
        state.last_loss = None
        state.expected_fingerprint = None
        state.retry_count = 0
        state.issue_payload = None
        state.issue_opened_for_ts = None
        state.last_decision = f"stage_transition:{prev_stage}->{target_stage}:{state.next_slot}"
        self._record_event(
            state,
            "stage_transition",
            f"Переход этапа {prev_stage} -> {target_stage}, следующий слот {state.next_slot}.",
        )
        self.save_state(state)

    def _pause_with_issue(
        self,
        state: AutopilotState,
        reason: str,
        detail: str,
        session: Mapping[str, Any] | None,
        planned_commands: list[list[str]],
    ) -> AutopilotStepResult:
        """Переводит состояние в ``PAUSED_NEEDS_HUMAN`` и формирует разовый payload для Issue."""
        state.status = "PAUSED_NEEDS_HUMAN"
        state.issue_payload = _build_issue_payload(state.active_slot, reason, detail, session)
        state.last_decision = f"pause:{reason}"
        open_flag = _should_open_issue(state)
        if open_flag:
            state.issue_opened_for_ts = str(state.issue_payload["ts_utc"])
        self._record_event(state, reason, detail)
        self.save_state(state)
        return AutopilotStepResult(
            action="pause",
            state=state,
            planned_hours=None,
            planned_commands=planned_commands,
            message=detail,
            should_open_issue=open_flag,
        )

    def _handle_failure(
        self,
        state: AutopilotState,
        detail: str,
        planned_commands: list[list[str]],
    ) -> AutopilotStepResult:
        """Делает однократный ретрай транзиентного сбоя, затем ставит цикл на паузу."""
        if state.retry_count < 1:
            hours = state.last_session_hours or self.quota_policy.target_session_hours
            is_cold = state.global_step == 0 and state.last_loss is None
            self._push_slot(state.active_slot, hours, planned_commands, is_cold_start=is_cold)
            if self.dry_run:
                state.last_decision = f"dry_run_retry:{state.active_slot}:{hours:.4f}"
                self._record_event(state, "dry_run_retry", detail)
                self.save_state(state)
                return AutopilotStepResult(
                    action="dry_run_retry",
                    state=state,
                    planned_hours=hours,
                    planned_commands=planned_commands,
                    message=f"План однократного ретрая {state.active_slot} (dry_run): {detail}",
                )
            state.retry_count += 1
            state.status = "RUNNING"
            state.last_decision = f"retry:{state.active_slot}:{hours:.4f}"
            self._record_event(state, "transient_retry", detail)
            self.save_state(state)
            return AutopilotStepResult(
                action="retry",
                state=state,
                planned_hours=hours,
                planned_commands=planned_commands,
                message=f"Однократный ретрай слота {state.active_slot}: {detail}",
            )

        return self._pause_with_issue(
            state,
            "transient_error_exhausted",
            f"Лимит ретраев исчерпан на {state.active_slot}: {detail}",
            None,
            planned_commands,
        )

    def _launch_next_slot(
        self,
        state: AutopilotState,
        slot: str,
        planned_commands: list[list[str]],
    ) -> AutopilotStepResult:
        """Проверяет квоту и запускает следующий слот либо планирует его в ``dry_run``."""
        hours = self.quota_policy.plan_session_hours(state.remaining_gpu_hours)
        if hours is None:
            state.status = "WAITING_QUOTA"
            state.last_decision = f"waiting_quota:{state.remaining_gpu_hours:.2f}"
            self._record_event(
                state,
                "waiting_quota",
                f"Остаток {state.remaining_gpu_hours:.2f} ч ниже порога fill-in.",
            )
            self.save_state(state)
            return AutopilotStepResult(
                action="wait_quota",
                state=state,
                planned_hours=None,
                planned_commands=planned_commands,
                message=f"Ожидание сброса недельной GPU-квоты (остаток {state.remaining_gpu_hours:.2f} ч).",
            )

        is_cold = state.global_step == 0 and state.last_loss is None
        self._push_slot(slot, hours, planned_commands, is_cold_start=is_cold)
        if self.dry_run:
            # В dry_run не переключаем active_slot/next_slot и не переводим цикл в RUNNING.
            state.last_decision = f"dry_run_push:{slot}:{hours:.4f}"
            self._record_event(state, "dry_run_push", f"slot={slot}, hours={hours:.2f}")
            self.save_state(state)
            return AutopilotStepResult(
                action="dry_run_push",
                state=state,
                planned_hours=hours,
                planned_commands=planned_commands,
                message=f"Запланирован слот {slot} на {hours:.2f} ч (dry_run=True).",
            )

        state.status = "RUNNING"
        state.active_slot = slot
        state.next_slot = _opposite_slot(slot)
        state.last_session_hours = hours
        state.last_decision = f"push:{slot}:{hours:.4f}"
        self._record_event(state, "push_slot", f"slot={slot}, hours={hours:.2f}")
        self.save_state(state)
        return AutopilotStepResult(
            action="push",
            state=state,
            planned_hours=hours,
            planned_commands=planned_commands,
            message=f"Запущен слот {slot} на {hours:.2f} ч.",
        )

    def _process_completed_slot(
        self,
        state: AutopilotState,
        planned_commands: list[list[str]],
        *,
        explicit_remaining_hours: bool,
        target_stage: int | None = None,
    ) -> AutopilotStepResult:
        """Очищает кэш, скачивает лёгкие логи, списывает квоту и проверяет аномалии."""
        dl_dir = self.work_download_dir / state.active_slot
        dl_dir.mkdir(parents=True, exist_ok=True)
        # Удаляем старые артефакты перед скачиванием, чтобы сбой не подсунул прошлый успех.
        (dl_dir / "session.json").unlink(missing_ok=True)
        (dl_dir / "metrics.jsonl").unlink(missing_ok=True)

        out_cmd = [
            "kaggle",
            "kernels",
            "output",
            f"{self.kaggle_username}/{state.active_slot}",
            "-p",
            str(dl_dir),
            "--file-pattern",
            FILE_PATTERN_LIGHTWEIGHT,
        ]
        self.cli_runner(out_cmd)

        session_path = dl_dir / "session.json"
        if not session_path.is_file():
            return self._handle_failure(state, "В выходе Kaggle отсутствует session.json", planned_commands)

        session: Mapping[str, Any] = json.loads(session_path.read_text(encoding="utf-8"))
        # В dry_run не списываем GPU-часы, чтобы повторные пробные запуски не портили квоту.
        if not self.dry_run and not explicit_remaining_hours and session.get("elapsed_sec") is not None:
            try:
                elapsed_sec = float(session["elapsed_sec"])
            except (TypeError, ValueError):
                elapsed_sec = 0.0
            if math.isfinite(elapsed_sec) and elapsed_sec > 0.0:
                state.remaining_gpu_hours = max(0.0, state.remaining_gpu_hours - (elapsed_sec / 3600.0))

        metrics_losses, metrics_nonfinite = _load_metrics_losses(dl_dir / "metrics.jsonl")
        anomaly = _detect_anomaly(
            session=session,
            metrics_losses=metrics_losses,
            metrics_nonfinite=metrics_nonfinite,
            state=state,
            loss_spike_factor=self.loss_spike_factor,
            loss_spike_abs_min=self.loss_spike_abs_min,
        )
        if anomaly is not None:
            reason, detail = anomaly
            return self._pause_with_issue(state, reason, detail, session, planned_commands)

        state.retry_count = 0
        state.global_step = int(session.get("global_step", state.global_step))
        state.total_steps = int(session.get("total_steps", state.total_steps))
        state.stage = int(session.get("stage", state.stage))
        if session.get("last_loss") is not None:
            state.last_loss = float(session["last_loss"])
        if session.get("config_fingerprint") is not None and not state.expected_fingerprint:
            state.expected_fingerprint = str(session["config_fingerprint"])

        if str(session.get("status", "")).lower() == "completed":
            state.status = "COMPLETED"
            if target_stage is not None and target_stage != state.stage:
                self._transition_to_stage(state, target_stage)
                return self._launch_next_slot(state, state.next_slot or _SLOT_A, planned_commands)
            state.last_decision = "completed"
            self._record_event(state, "completed", f"global_step={state.global_step}")
            self.save_state(state)
            return AutopilotStepResult(
                action="completed",
                state=state,
                planned_hours=None,
                planned_commands=planned_commands,
                message="Обучение полностью завершено.",
            )

        target_slot = state.next_slot or _opposite_slot(state.active_slot)
        return self._launch_next_slot(state, target_slot, planned_commands)

    def step(
        self,
        action: str = "step",
        remaining_gpu_hours: float | None = None,
        slot_override: str | None = None,
        target_stage: int | None = None,
    ) -> AutopilotStepResult:
        """Выполняет один такт конечного автомата автопилота.

        Args:
            action: Команда ``step``, ``continue``, ``pause`` или ``deploy-code``.
            remaining_gpu_hours: Опциональный актуальный остаток недельной GPU-квоты.
            slot_override: Явный выбор слота при ручном продолжении ``action="continue"``.
            target_stage: Опциональный целевой этап обучения (``1`` или ``2``) для автоперехода.

        Returns:
            Структура ``AutopilotStepResult`` с новым состоянием и запланированными командами.
        """
        if target_stage is not None and (isinstance(target_stage, bool) or target_stage not in (1, 2)):
            raise ValueError(f"Параметр target_stage должен быть 1, 2 или None, получено: {target_stage!r}")
        state = self.load_state()
        explicit_remaining = remaining_gpu_hours is not None
        if explicit_remaining and remaining_gpu_hours is not None:
            state.remaining_gpu_hours = float(remaining_gpu_hours)
        planned: list[list[str]] = []

        if action == "pause":
            return self._pause_with_issue(
                state,
                "manual_pause",
                "Ручная остановка через workflow_dispatch.",
                None,
                planned,
            )

        if action == "deploy-code":
            state.last_decision = "deploy_code_requested"
            self._record_event(state, "deploy_code_requested", "Ожидается обновление wheel-пакета.")
            self.save_state(state)
            return AutopilotStepResult("deploy-code", state, None, planned, "Запрошен деплой wheel-пакета.")

        if action == "continue":
            # При снятии паузы перезапускаем упавший active_slot (или slot_override),
            # чтобы не перепрыгнуть на устаревший чекпоинт соседнего слота.
            resume_slot = slot_override or state.active_slot or _SLOT_A
            state.next_slot = resume_slot
            state.status = "IDLE"
            state.retry_count = 0
            state.issue_payload = None
            state.issue_opened_for_ts = None
            state.last_decision = f"continue:{resume_slot}"
            self._record_event(state, "manual_continue", f"Продолжение со слота {resume_slot}.")
            self.save_state(state)
        elif action != "step":
            raise ValueError(f"Неизвестное действие автопилота: {action!r}")

        if (
            target_stage is not None
            and target_stage != state.stage
            and state.status in ("COMPLETED", "IDLE", "WAITING_QUOTA")
        ):
            self._transition_to_stage(state, target_stage)

        if state.status in ("PAUSED_NEEDS_HUMAN", "COMPLETED"):
            return AutopilotStepResult("noop", state, None, planned, f"Состояние {state.status}: действий нет.")

        if state.status in ("IDLE", "WAITING_QUOTA"):
            return self._launch_next_slot(state, state.next_slot or _SLOT_A, planned)

        status_cmd = ["kaggle", "kernels", "status", f"{self.kaggle_username}/{state.active_slot}"]
        try:
            raw_status = self.cli_runner(status_cmd)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            return self._handle_failure(state, str(exc), planned)

        kernel_status = _parse_kernel_status(raw_status)
        if kernel_status in ("running", "queued"):
            self.save_state(state)
            return AutopilotStepResult("wait", state, None, planned, f"Слот {state.active_slot}: {kernel_status}.")
        if kernel_status in ("error", "cancelled", "cancelacknowledged", "failed"):
            return self._handle_failure(state, f"Статус Kaggle Kernel: {kernel_status}", planned)
        if kernel_status == "complete":
            try:
                return self._process_completed_slot(
                    state,
                    planned,
                    explicit_remaining_hours=explicit_remaining,
                    target_stage=target_stage,
                )
            except (OSError, RuntimeError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
                return self._handle_failure(state, str(exc), planned)

        return self._handle_failure(state, f"Неизвестный статус Kaggle Kernel: {kernel_status!r}", planned)

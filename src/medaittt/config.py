"""Конфигурация архитектуры MedAITTT и пресеты временных шкал мониторинга."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass


def _require_positive_int(name: str, value: int) -> None:
    """Проверяет, что целочисленный параметр строго положителен."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Параметр {name} должен быть положительным целым числом, получено: {value!r}")


def _require_positive_float(name: str, value: float) -> None:
    """Проверяет, что вещественный параметр является конечным и строго положительным."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise ValueError(
            f"Параметр {name} должен быть конечным положительным числом, получено: {value!r}"
        )


def _require_nonneg_float(name: str, value: float) -> None:
    """Проверяет, что вещественный параметр является конечным и неотрицательным."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0.0
    ):
        raise ValueError(
            f"Параметр {name} должен быть конечным неотрицательным числом, получено: {value!r}"
        )


@dataclass(frozen=True)
class ModelConfig:
    """Неизменяемая конфигурация ядра MedAITTT (Bio-SSM + E-TTT + JEPA).

    Attributes:
        d_model: Размерность скрытого представления модели.
        ssm_expand: Множитель внутреннего расширения каналов в Bio-SSM.
        n_modes: Число вещественных 2x2 мод на канал в Bio-SSM.
        d_sel_rank: Ранг селективной проекции параметров затухания и частоты.
        ttt_mlp_hidden: Размерность скрытого слоя быстрых блоков E-TTT MLP.
        swiglu_hidden: Размерность скрытого слоя FFN SwiGLU.
        lora_max_rank: Максимальный ранг LoRA-адаптации в быстрых весах E-TTT.
        jepa_horizons: Кортеж горизонтов предсказания JEPA в макро-токенах.
    """

    d_model: int
    ssm_expand: int
    n_modes: int
    d_sel_rank: int
    ttt_mlp_hidden: int
    swiglu_hidden: int
    lora_max_rank: int
    jepa_horizons: tuple[int, ...]

    def __post_init__(self) -> None:
        """Валидирует положительность всех размерностей и горизонтов JEPA."""
        for field_name in (
            "d_model",
            "ssm_expand",
            "n_modes",
            "d_sel_rank",
            "ttt_mlp_hidden",
            "swiglu_hidden",
            "lora_max_rank",
        ):
            _require_positive_int(field_name, getattr(self, field_name))

        if not self.jepa_horizons:
            raise ValueError("Параметр jepa_horizons не должен быть пустым.")
        for horizon in self.jepa_horizons:
            _require_positive_int("jepa_horizons[]", horizon)

    @classmethod
    def tiny(cls) -> ModelConfig:
        """Создаёт компактный пресет для быстрых CPU unit/integration тестов."""
        return cls(
            d_model=32,
            ssm_expand=2,
            n_modes=4,
            d_sel_rank=8,
            ttt_mlp_hidden=64,
            swiglu_hidden=128,
            lora_max_rank=4,
            jepa_horizons=(1, 4, 12),
        )

    @classmethod
    def base_12m(cls) -> ModelConfig:
        """Создаёт целевой пресет архитектуры MedAITTT (~12.0M параметров)."""
        return cls(
            d_model=384,
            ssm_expand=2,
            n_modes=8,
            d_sel_rank=32,
            ttt_mlp_hidden=768,
            swiglu_hidden=1536,
            lora_max_rank=16,
            jepa_horizons=(1, 4, 12),
        )

    def fingerprint(self) -> str:
        """Возвращает детерминированный 64-символьный SHA-256 хеш конфигурации.

        Returns:
            Шестнадцатеричная строка длиной 64 символа в нижнем регистре.
        """
        canonical = json.dumps(
            asdict(self),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()


@dataclass(frozen=True)
class MonitorRegimePreset:
    """Пресет временной шкалы и параметров онлайн-мониторинга (таблица 5.1).

    Attributes:
        name: Уникальный идентификатор режима мониторинга.
        dt_nominal_sec: Номинальный шаг между макро-токенами в секундах.
        skip_initial_sec: Начальный участок записи, исключаемый из калибровки, в секундах.
        t_cal_sec: Длительность окна персональной калибровки Фазы I в секундах.
        window_sec: Длительность скользящего окна расчёта статистик CSD в секундах.
        stride_sec: Шаг сдвига окна мониторинга в секундах.
        ttt_batch_size: Размер батча онлайн-адаптации E-TTT.
        max_rank_cap: Верхний предел эффективного ранга LoRA для данного режима.
        k_persist: Требуемое число последовательных подтверждений тревоги.
    """

    name: str
    dt_nominal_sec: float
    skip_initial_sec: float
    t_cal_sec: float
    window_sec: float
    stride_sec: float
    ttt_batch_size: int
    max_rank_cap: int
    k_persist: int

    def __post_init__(self) -> None:
        """Валидирует корректность временных и ранговых ограничений пресета."""
        if not self.name.strip():
            raise ValueError("Имя пресета режима не должно быть пустым.")
        _require_positive_float("dt_nominal_sec", self.dt_nominal_sec)
        _require_nonneg_float("skip_initial_sec", self.skip_initial_sec)
        _require_positive_float("t_cal_sec", self.t_cal_sec)
        _require_positive_float("window_sec", self.window_sec)
        _require_positive_float("stride_sec", self.stride_sec)
        _require_positive_int("ttt_batch_size", self.ttt_batch_size)
        _require_positive_int("max_rank_cap", self.max_rank_cap)
        _require_positive_int("k_persist", self.k_persist)


REGIME_PRESETS: dict[str, MonitorRegimePreset] = {
    "intraop_fast": MonitorRegimePreset(
        name="intraop_fast",
        dt_nominal_sec=30.0,
        skip_initial_sec=900.0,
        t_cal_sec=1800.0,
        window_sec=1200.0,
        stride_sec=120.0,
        ttt_batch_size=16,
        max_rank_cap=8,
        k_persist=2,
    ),
    "icu_hourly": MonitorRegimePreset(
        name="icu_hourly",
        dt_nominal_sec=3600.0,
        skip_initial_sec=0.0,
        t_cal_sec=43200.0,
        window_sec=21600.0,
        stride_sec=3600.0,
        ttt_batch_size=8,
        max_rank_cap=2,
        k_persist=2,
    ),
    "wearable_5min": MonitorRegimePreset(
        name="wearable_5min",
        dt_nominal_sec=300.0,
        skip_initial_sec=0.0,
        t_cal_sec=604800.0,
        window_sec=172800.0,
        stride_sec=14400.0,
        ttt_batch_size=32,
        max_rank_cap=16,
        k_persist=3,
    ),
    "wearable_short": MonitorRegimePreset(
        name="wearable_short",
        dt_nominal_sec=300.0,
        skip_initial_sec=0.0,
        t_cal_sec=86400.0,
        window_sec=21600.0,
        stride_sec=1800.0,
        ttt_batch_size=32,
        max_rank_cap=16,
        k_persist=2,
    ),
    "chronic_daily": MonitorRegimePreset(
        name="chronic_daily",
        dt_nominal_sec=86400.0,
        skip_initial_sec=0.0,
        t_cal_sec=1814400.0,
        window_sec=1209600.0,
        stride_sec=86400.0,
        ttt_batch_size=8,
        max_rank_cap=4,
        k_persist=2,
    ),
}

# Актуальная документация проекта `MedAITTT`

## 1. Статус очередей разработки

| Очередь | Содержание | Статус |
| :--- | :--- | :--- |
| **Очередь 1** | `R&D Core` (`medaittt`, PyTorch 12M), конвейер шардинга `ShardFormat v1`, автопилот Kaggle `2 × T4` Ping-Pong + GitHub Actions, 7-конфигурационный бенчмарк Open Access | **Реализовано и проверено на CPU-тестах** |
| **Очередь 2** | Экспорт в ONNX / LiteRT INT8 / CoreML, нативный C++20/NEON модуль аналитического шага LoRA (73.7K параметров) и FD-FTLE | Запланирована после Очереди 1 |
| **Очередь 3** | Продуктовый сервис (B2C «Невидимый присмотр», B2B-SDK, интеграция с ДМС / СберСтрахование, BLE-коннекторы к устройствам) | Запланирована после Очереди 2 |

## 2. Текущая структура репозитория

- [docs/idea.md](../docs/idea.md) — исходная математическая постановка задачи и формулы Bio-SSM / E-TTT / CSD.
- [docs/superpowers/specs/2026-12-28-ttt-bio-ssm-csd-design.md](../docs/superpowers/specs/2026-12-28-ttt-bio-ssm-csd-design.md) — утверждённый дизайн-документ Очереди 1 (решения после `Builder Check` и интеграция Engram).
- [docs/superpowers/plans/2026-12-28-medaittt-rd-core.md](../docs/superpowers/plans/2026-12-28-medaittt-rd-core.md) — пошаговый TDD-план реализации Очереди 1 (Task 1–10).
- `adocs/` — актуальная русскоязычная база знаний проекта (`architecture.md`, `decisions_and_approaches.md`, `project_docs.md`, `risks.md`, `improvements.md`, `simplifications_log.md`).
- `docs/idea.md.bak` — локальная резервная копия (в `.gitignore`).
- `src/medaittt/` — пакет ядра Очереди 1:
  - `config.py` — `ModelConfig` (`tiny`, `base_12m`) и 5 пресетов `REGIME_PRESETS`.
  - `cli.py` — единый CLI (`medaittt` / `python -m medaittt.cli`).
  - `shards/` — бинарный формат `ShardFormat v1` (`schema.py`, `io.py`), адаптеры `adapters/` (`base.py`, `synthetic.py`, `clinical.py`, `wearables.py`) и автозагрузчик `download/` (`transport.py`, `converters.py`, `runner.py`).
  - `model/` — `frontend.py` (`DualPathFrontEnd`), `bio_ssm.py` (2×2 ZOH `BioSSMBlock` с `O(L)` parallel scan), `ettt.py` (`ElasticGatedTTTBlock` с аналитическим LoRA-шагом), `jepa_head.py` (`MultiHorizonJEPAHead`), `backbone.py` (`MedAITTTModel` и `closed_loop_step_phi_ref`).
  - `train/` — `losses.py` (`gaussian_jepa_nll`, `vicreg_loss`), `sampler.py` (`DeterministicShardSampler`), `stages.py` (Этапы 1–3, `TimeBudgetSessionRunner`).
  - `monitor/` — `engram.py` (`EngramRankSizer`, `FLR`), `csd.py` (`OneStepFDFTLE`, остаточные CSD-метрики), `cusum.py` (`ConformalCusumDetector`), `online.py` (`OnlineAttractorMonitor`).
  - `eval/` — `metrics.py` (`evaluate_cohort_traces`, `cinc2019_utility`), `baselines.py` (`News2Baseline`, `NightSignalBaseline`, `SchefferClassicalCSDBaseline`, `SupervisedOutOfDomainBaseline`), `benchmark.py` (`BenchmarkSuiteRunner`, `run_auricle_linear_probe`).
  - `kaggle/` — `generator.py` (`KagglePackageGenerator`, `write_json_utf8_no_bom`, `assert_no_utf8_bom`, `wait_for_dataset_file_size`), `autopilot.py` (`AutopilotOrchestrator`, `QuotaPolicy`, `AutopilotState`).
- `tests/` — 10 тестовых модулей `pytest` на CPU:
  - `test_config_and_shards.py`, `test_adapters.py`, `test_downloader.py`, `test_frontend_and_ssm.py`, `test_ettt_lora.py`, `test_backbone_and_closed_loop.py`, `test_train_stages.py`, `test_engram_and_csd.py`, `test_online_monitor.py`, `test_eval_and_baselines.py`, `test_kaggle_and_autopilot.py`.
- `.github/workflows/autopilot.yml` — почасовой GitHub Actions workflow (`schedule` + `workflow_dispatch`: `step`, `deploy-code`, `continue`, `pause`) на изолированной ветке `autopilot-state` с пересборкой `kernels/` на каждом тике в `${{ runner.temp }}/kaggle-pkg` (заданном на уровне `steps[*].env`, а не `jobs.autopilot.env`), совместимостью с `KGAT_*` (`KAGGLE_API_TOKEN`), авто-бутстрапом `medaittt-code` при первом боевом запуске, поддержкой единого мульти-шардового датасета (`MEDAITTT_SHARD_SLUGS`, автофильтрация `events.parquet` и дедупликация `dataset_id`) и переменными `AUTOPILOT_EXECUTE`, `MEDAITTT_STAGE3_SHARD_SLUG`, `MEDAITTT_EVAL_SHARD_SLUG`, `MEDAITTT_EVAL_REGIME`, `MEDAITTT_TRAIN_STAGE`, `MEDAITTT_TRAIN_STEPS` (включая холодный старт `train-a` со снятием отсутствующего `kernel_sources` и переход Этап 1 → Этап 2 с `--init-from`).

### Команды CLI (`medaittt` / `python -m medaittt.cli`)

| Команда | Назначение |
| :--- | :--- |
| `medaittt shard` | Компиляция локального Open Access адаптера или синтетики (`--synthetic`) в `ShardFormat v1` и `events.parquet` |
| `medaittt download` | Безопасное HTTPS-скачивание (`--list`, `--dataset`, `--bundle local_instant\|tier0_wearables\|tier0_maxi`, `--no-waves`, `--workers`) и конвертация: `WildPPGWaveAdapter` (4 PPG 25→32 Гц + 4 IMU + 4 Temp + высота), параллельный `VitalDBWaveAdapter` (`SNUADC` 500→32 Гц без `ART` + кэш треков), потоковый `StanfordPhase2StreamingAdapter` (ZIP64 без распаковки 30 ГБ), `.edf` (`Sleep-EDF`), `.zip` (`TOLIFE`, `Stanford COVID`, `PerHeart`), `BIDMC` (волны 125→32 Гц), `CinC 2019`, `BIG IDEAs` напрямую в `ShardFormat v1` |
| `medaittt train-session` | Сессия обучения Этапа 1 или 2 с атомарными чекпоинтами `checkpoint.pt`, `session.json`, `metrics.jsonl` |
| `medaittt calibrate-stage3` | Калибровка Gradient-SVD базиса, диагонали Фишера `F0` и таблицы Engram (`stage3_artifacts.pt`) |
| `medaittt eval-benchmark` | Бенчмарк 7 конфигураций §5.7, ранг-скан с `FLR`, выбор правила `--clinical-rule auto\|news2\|nightsignal` |
| `medaittt kaggle-make` | Генерация `code-dataset`, CPU-ноутбуков шардинга и GPU Ping-Pong четвёрки для 0/1/2+ шардов без BOM и секретов (`--stage3-shard-slug`, `--eval-shard-slug`, `--eval-regime`, `--train-stage`, `--train-steps`; `medaittt-train-init` — независимый 30-мин smoke-прогон сохранения/резюма перед циклом `train-a` ↔ `train-b`) |
| `medaittt autopilot-step` | Один такт конечного автомата `AutopilotOrchestrator` (`dry_run` по умолчанию; `--execute` для `push`; `--target-stage` для автоперехода Этап 1 → Этап 2) |

## 3. Протокол датасетов (100% Open Access ядро)

| Уровень | Датасеты | Пресет мониторинга | Целевое событие (`events.parquet`) |
| :--- | :--- | :--- | :--- |
| **Tier 0** | `WildPPG`, `PPG-DaLiA`, `WESAD`, `sleep-accel`, `Sleep-EDF`, `GLOBEM`, стриминг-срез `MIMIC-III Waveform` | $\Delta t \in \{15, 60, 300\}$ с | Без меток (претрейн, мета-TTT, $\mathbf{F}_0$, таблица Engram) |
| **Tier 1** | `VitalDB` (ABP скрыт) | `intraop_fast` ($\Delta t=30$ с, пропуск 15 мин индукции, $T_{\text{cal}}=30$ мин, $W=20$ мин) | IOH (`MAP < 65` мм рт. ст. $\ge 1$ мин), цензурирование после терапевтических вазопрессоров |
| **Tier 2A** | `PhysioNet/CinC 2019` (8 витальных каналов без лаб.) | `icu_hourly` ($\Delta t=3600$ с, $T_{\text{cal}}=12$ ч, $W=6$ ч, $r_{\text{eff}} \le 2$) | `Sepsis-3` + `Cross-Hospital` (клиника A → B) |
| **Tier 3A** | `Stanford COVID-19 Wearables Phase 1 & 2` | `wearable_5min` ($T_{\text{cal}}=7$ сут, $W=48$ ч) | `symptom_onset` (против `NightSignal`) |
| **Tier 3B** | `EU HORIZON TOLIFE COPD v2.0` (`10.5281/zenodo.23263785`) | `chronic_daily` ($\Delta t=86400$ с, $T_{\text{cal}}=21$ сут, $W=14$ сут, $r_{\text{eff}} \le 4$) | Обострения ХОБЛ (`exacerbations register`) |
| **Tier 3C** | `Auricle` (PhysioNet 2026) + `PerHeart Pilot` (`10.5281/zenodo.17143199`) | `Auricle`: $\Delta t=10$ с; `PerHeart`: `wearable_5min` ($W=24$ ч) | `Auricle`: Ridge probe на `SV/CO/SVR` и ХСН; `PerHeart`: вес/SpO2/АД-кризы и FAR |
| **Tier 3D** | `My Seizure Gauge` (`10.5281/zenodo.17380898`) + `Kossakowski/Wichers` | `wearable_5min` ($T_{\text{cal}}=14$ сут) / `chronic_daily` | Приступы (ЭЭГ) / рецидив депрессии (эталон CSD) |
| **Tier 3E** | `BIG IDEAs Lab Glycemic Variability` + `D1NAMO` | `wearable_short` ($\Delta t=300$ с, $T_{\text{cal}}=24$ ч, $W=6$ ч) | Глюкоза `< 70` или `> 200` мг/дл (CGM скрыт) |

## 4. Правила разработки и проверки

- **Виртуальное окружение:** Python 3.12 через `uv` в `.venv` (настраивается на шаге реализации).
- **Тестирование:** строго `pytest` через `.venv` на CPU (пресет `tiny`, полный прогон `< 120 с`).
- **Кодировка:** все JSON-файлы метаданных Kaggle (`dataset-metadata.json`, `kernel-metadata.json`, `session.json`) записываются строго в `UTF-8` без BOM (не использовать PowerShell 5.1 `Out-File`).
- **Бэкапы:** перед правкой существующих файлов обязателен git-коммит или `.bak` копия.

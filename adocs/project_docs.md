# Актуальная документация проекта `MedAITTT`

## 1. Статус очередей разработки

| Очередь | Содержание | Статус |
| :--- | :--- | :--- |
| **Очередь 1** | `R&D Core` (`medaittt`, PyTorch 12M), конвейер шардинга `ShardFormat v1`, автопилот Kaggle `2 × T4` Ping-Pong + GitHub Actions, 7-конфигурационный бенчмарк Open Access | **Дизайн утверждён, TDD-план реализации готов** |
| **Очередь 2** | Экспорт в ONNX / LiteRT INT8 / CoreML, нативный C++20/NEON модуль аналитического шага LoRA (73.7K параметров) и FD-FTLE | Запланирована после Очереди 1 |
| **Очередь 3** | Продуктовый сервис (B2C «Невидимый присмотр», B2B-SDK, интеграция с ДМС / СберСтрахование, BLE-коннекторы к устройствам) | Запланирована после Очереди 2 |

## 2. Текущая структура репозитория

- [docs/idea.md](../docs/idea.md) — исходная математическая постановка задачи и формулы Bio-SSM / E-TTT / CSD.
- [docs/superpowers/specs/2026-12-28-ttt-bio-ssm-csd-design.md](../docs/superpowers/specs/2026-12-28-ttt-bio-ssm-csd-design.md) — утверждённый дизайн-документ Очереди 1 (решения после `Builder Check` и интеграция Engram).
- [docs/superpowers/plans/2026-12-28-medaittt-rd-core.md](../docs/superpowers/plans/2026-12-28-medaittt-rd-core.md) — пошаговый TDD-план реализации Очереди 1 (Task 1–10).
- `adocs/` — актуальная русскоязычная база знаний проекта (`architecture.md`, `decisions_and_approaches.md`, `project_docs.md`, `risks.md`, `improvements.md`, `simplifications_log.md`).
- `docs/idea.md.bak` — локальная резервная копия (в `.gitignore`).
- *Директории `src/medaittt/`, `tests/`, `.github/workflows/` будут созданы после утверждения спецификации и составления TDD-плана.*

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

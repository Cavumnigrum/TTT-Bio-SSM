# Актуальная архитектура и цель `MedAITTT`

- **Статус:** Спецификация Очереди 1 (утверждение дизайн-документа перед планированием реализации)
- **Первоисточники:** [idea.md](../docs/idea.md), [2026-12-28-ttt-bio-ssm-csd-design.md](../docs/superpowers/specs/2026-12-28-ttt-bio-ssm-csd-design.md)

## 1. Цель архитектуры

Построение воспроизводимого R&D-ядра **zero-label предикции физиологической декомпенсации** без меток болезней в обучении и калибровке. Архитектура решает два барьера классического Supervised ML (межиндивидуальная вариативность нормы и дефицит размеченных предклинических переходов) через оценку потери динамической устойчивости индивидуального гомеостатического аттрактора (Critical Slowing Down, CSD) за минуты–часы в стационаре и за 3–10 дней на бытовых носимых устройствах.

## 2. Бюджет ядра модели (`12.0M` параметров, `d_model = 384`)

Стек из 6 блоков: `BioSSM-1 → BioSSM-2 → ETTT-3 → BioSSM-4 → BioSSM-5 → ETTT-6`.

| Модуль | Ключевая структура | Параметры | Точность (обучение на `2 × T4`) |
| :--- | :--- | :--- | :--- |
| `Dual-Path Multi-Rate Front-End` | Depthwise Separable 1D-CNN ($4 \times 320 \to 192$) + `e_no_wave` / проекция нумериков и `u_exo` ($\to 192$) + слияние ($\to 384$) | ~0.65M | FP16 (веса), FP32 (нормализации) |
| `4 × Bio-SSM Block` | $D = 768$, $M = 8$ вещественных $2 \times 2$ ZOH-мод на канал; параллельный ассоциативный скан $O(\log L)$ / шаг $O(1)$ | ~4.80M | FP32 (скан и состояния) |
| `2 × Elastic Gated TTT-MLP` | Замороженная MLP ($384 \to 768 \to 384$) + SwiGLU + проекции $\mathbf{P}_{K,V,Q,O,U,\Delta}$ | ~5.91M slow | FP16 (slow MLP) |
| `Fast Adapters` (`Gradient-SVD LoRA`) | $r_{\max} = 16$, маскируемый $r_{\text{eff}} \in \{1, 2, 4, 8, 16\}$ (`EngramRankSizer`), аналитический backward | до 73.7K fast | Строго FP32 |
| `JEPA Predictive Head` | Многогоризонтный предиктор ($h \in \{1, 4, 12\}$) $(\hat{\mathbf{z}}_{k+h}, \log \hat{\boldsymbol{\sigma}}^2_{k+h}) \in \mathbb{R}^{384}$ | ~0.57M | FP16 |

## 3. Поток данных и изоляция утечек

```text
Open Access источники (Tier 0–3E)
   └─► CPU-шардинг (локально или CPU-ноутбуки Kaggle)
         └─► ShardFormat v1:
               ├─ manifest.json + tokens.bin (+ опц. waves.fp16.bin) ──► TokenShardReader ──► Pretrain / MetaTTT / Monitor
               └─ events.parquet (ФИЗИЧЕСКИ ОТДЕЛЁН) ─────────────────────────────────────► medaittt.eval.benchmark
```

- `PretrainDataset`, `MetaTTTDataset` и `OnlineAttractorMonitor` типобезопасно лишены доступа к `events.parquet`.
- Все временные шаги $\Delta t_k$ передаются явно в секундах; пропуски датчиков модулируются маской $m_{\text{obs}, k}$ без синтетической импутации.

## 4. Замкнутый контур CSD и контроля ложных тревог

1. **Замкнутый 1-шаговый оператор $\Phi_{\text{ref}}$:** при возмущении $\mathbf{h}_{k-1} + \epsilon \mathbf{v}_{k-1}$ ($\epsilon = 10^{-3}$) сначала пересчитывается сквозной readout и прогноз `JEPA Head` ($h=1$) $\hat{\mathbf{z}}_k$ при якоре $\Delta\Theta_{\text{ref}}$, затем выполняется шаг всех слоёв на $\hat{\mathbf{z}}_k$. Это сохраняет зависимость якобиана от `ETTT-3/6`, $\Delta\Theta_{\text{ref}}$ и `JEPA Head`.
2. **5 ортогональных метрик CSD:** $\hat{\lambda}_{\text{FTLE}}(t)$, $\ln \bar{\tau}_{\text{SSM}}(t)$, лог-дисперсия главной компоненты остатков $V_t$ (сжатие Ледуа–Вульфа при $6 \le W_{\text{pts}} < 16$), $\Delta t$-нормированная автокорреляция $A_t$, гетероскедастический сюрприз $E_t$.
3. **CUSUM и два выхода:** непрерывный $\tilde{S}_t$ для точной FROC (`Sensitivity @ Fixed FAR`) и сглаженный $p_t^{\text{smooth}}$ (ранговый конформный при $M \ge 100$, EVT/экспоненциальный хвост при $M < 100$).

## 5. Трёхэтапный пайплайн обучения и контур Kaggle Autopilot

- **Этап 1:** `Masked Multi-Horizon JEPA + VICReg + Aux-TTT` (обучает и проекции $\mathbf{P}_{K,V,U,\Delta}$ для валидной абляции `JEPA-only E-TTT`).
- **Этап 2:** `Bilevel Meta-Learning E-TTT` (3 аналитических шага на $\mathcal{T}_{\text{cal}}$, зазор 12 шагов, внешний JEPA-лосс на $\mathcal{T}_{\text{eval}}$).
- **Этап 3:** `Gradient-SVD Residual Init` + строго положительная диагональ Фишера $\mathbf{F}_0$ + таблица битовой ёмкости Engram $\hat{\kappa}_{\text{bits}}(r_{\text{eff}})$.
- **Инфраструктура:** `medaittt.kaggle_gen` упаковывает код в `.whl` Kaggle Dataset (UTF-8 без BOM), `medaittt-train-a` ↔ `medaittt-train-b` чередуются на `2 × T4` (рабочая сессия `10.75 ч`, маржа квоты `1.25 ч`, детерминированный сэмплер `(run_seed, stage, global_step)`), `medaittt.autopilot` в GitHub Actions (`schedule` + внешний cron `workflow_dispatch`) ведёт `state.json` в ветке `autopilot-state`.

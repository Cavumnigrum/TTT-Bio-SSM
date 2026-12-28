# MedAITTT (Очередь 1: R&D Core, Kaggle Ping-Pong Autopilot & Multi-Tier Benchmark) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Построить и протестировать полный Python/PyTorch пакет `medaittt` (12.0M параметров: `Dual-Path Front-End` + вещественный $2\times 2$ ZOH `Bio-SSM` + `Elastic Gated TTT-MLP` с аналитическим градиентом LoRA и сайзингом ранга по Engram + замкнутый детектор бифуркации `CSD` / `Conformal CUSUM`), конвейер шардинга открытых датасетов Tier 0–3E, генератор Ping-Pong обучения на бесплатных Kaggle `2 × T4` с автопилотом GitHub Actions и стенд валидации против 6 бейзлайнов/абляций.

**Architecture:** Единый модульный пакет `src/medaittt/` со строгой типовой изоляцией входных бинарных шардов (`TokenShardReader`) от клинических событий (`events.parquet`, доступных только модулю `medaittt.eval`). Ядро из 6 слоёв (`SSM-SSM-ETTT-SSM-SSM-ETTT`) поддерживает эквивалентные параллельный ассоциативный $2\times 2$ скан $O(\log L)$ для GPU-обучения и пошаговый $O(1)$ инференс с замкнутым оператором $\Phi_{\text{ref}}$ для конечно-разностного показателя Ляпунова, а обучение оркестрируется детерминированным сэмплером `f(run_seed, stage, global_step)` в чередующихся сессиях Kaggle `train-a` ↔ `train-b`.

**Tech Stack:** Python 3.12 (`uv` `.venv`), PyTorch 2.x (FP16 `GradScaler` + FP32 SSM/LoRA/CSD), NumPy (`memmap`), SciPy (`stats`, `optimize`), PyArrow/Parquet, LightGBM/scikit-learn (для out-of-domain и linear-probe бейзлайнов), `pytest`, Kaggle CLI, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-28-ttt-bio-ssm-csd-design.md` (и математический первоисточник `docs/idea.md`).

## Global Constraints

- **Виртуальное окружение и запуск тестов:** Все команды Python и `pytest` запускаются исключительно через локальное виртуальное окружение `.\.venv\Scripts\python.exe -m pytest ...` (на Windows). Полный набор тестов на CPU обязан проходить за `< 120 с` на пресете `ModelConfig.tiny()`.
- **Стандарты кода (Zero Tolerance):** Никаких `TODO`, `pass`, заглушек или `except: pass`. Полные аннотации типов (`typing`) для всех аргументов и возвращаемых значений. Все публичные классы и функции обязаны иметь русскоязычные Docstrings (Google Style), а сложная математика — русскоязычные inline-комментарии *почему*.
- **Бюджет параметров `ModelConfig.base_12m()`:** Суммарное число параметров модели обязано лежать в диапазоне `11_500_000 .. 12_500_000`, а число быстрых параметров LoRA при $r_{\max}=16$ в двух слоях E-TTT — строго `73_728` (`FP32`).
- **Смешанная точность под NVIDIA T4:** T4 не имеет аппаратного `bfloat16`; медленные веса в обучении используют `FP16` (`torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler`), но параллельный/пошаговый скан `Bio-SSM`, адаптеры `GradientSVDLoRA`, матрица Фишера $\mathbf{F}_0$ и статистики `CSD/CUSUM` вычисляются строго в `torch.float32` / `np.float64`.
- **Анти-утечка меток:** Классы `TokenShardReader`, `PretrainDataset`, `MetaTTTDataset`, `MedAITTTModel` и `OnlineAttractorMonitor` не импортируют и не читают `events.parquet`.
- **Кодировки и бэкапы:** Все JSON-файлы (`manifest.json`, `dataset-metadata.json`, `kernel-metadata.json`, `session.json`, `state.json`) записываются строго в `UTF-8` без BOM (`encoding="utf-8"`). Перед изменением ранее существующих файлов проверяется чистота `git status` (или создаётся `.bak`). Синхронно обновляется русскоязычная документация в `adocs/`.

## Review Focus

1. **Просачивание `NaN` из маскированных каналов и разрывы ношения 48+ часов ($\Delta t_k \ge 172\,800\text{ с}$, `m_obs = 0`):** Если отсутствующий канал в `x_num` содержит `NaN` при `m_num == 0`, наивное умножение `x_num * m_num` в IEEE-754 даёт `NaN`; а огромный $\Delta t_k$ не должен вызывать `NaN/Inf` ни в ZOH-экспоненте `Bio-SSM`, ни в регрессии автокорреляции $\hat{\kappa}_t$ (покрывается тестами в Task 3 и Task 7).
2. **«Залипший» датчик с нулевой дисперсией на калибровочном окне ($\text{MAD} = 0$, $\mathbf{r}_k \equiv \mathbf{0}$):** Нулевой разброс метрик на Фазе I или нулевой вектор возмущения в FTLE не должен вызывать деление на ноль в робастном Z-счёте, степенной итерации FTLE, стандартизации $\tilde{S}_t$ и расчёте `FLR` (покрывается тестами в Task 7 и Task 8).
3. **Клиническое событие или старт вазопрессора внутри калибровочного окна Фазы I ($t_{\text{event}} \le T_{\text{cal}}$ или $t_{\text{censor}} \le T_{\text{cal}}$):** Такие субъекты обязаны классифицироваться в `BenchmarkReport` отдельно как `cold_start_excluded`, не искажая ни чувствительность zero-label детектора, ни FAR (покрывается тестом в Task 9).
4. **Неатомарная запись чекпоинта при таймауте сессии и подмена конфигурации между ping-pong сессиями:** Запись чекпоинта обязана выполняться через временный файл + `os.replace`, а несовпадение SHA-256 `config_fingerprint` при резюме обязано выбрасывать `CheckpointFingerprintMismatchError` до первого шага оптимизатора (покрывается тестом в Task 6).
5. **UTF-8 BOM в метаданных Kaggle на Windows и гонка статуса `"ready"` в Kaggle Datasets API:** Запись/валидация метаданных обязана отвергать BOM `0xEF 0xBB 0xBF`, а загрузчик `.whl` обязан ждать фактического обновления размера файла в выводе списка файлов датасета (покрывается тестом в Task 10).

---

### Task 1: Инициализация `.venv`, конфигурации пресетов и изолированный `ShardFormat v1`

**Files:**
- Create: `pyproject.toml`
- Create: `src/medaittt/__init__.py`
- Create: `src/medaittt/config.py`
- Create: `src/medaittt/shards/__init__.py`
- Create: `src/medaittt/shards/schema.py`
- Create: `src/medaittt/shards/io.py`
- Test: `tests/test_config_and_shards.py`

**Interfaces:**
- Consumes: ничего (корневой фундамент пакета).
- Produces:
  - `ModelConfig` (`d_model: int`, `ssm_expand: int`, `n_modes: int`, `d_sel_rank: int`, `ttt_mlp_hidden: int`, `swiglu_hidden: int`, `lora_max_rank: int`, `jepa_horizons: tuple[int, ...]`, классовые конструкторы `ModelConfig.tiny()` и `ModelConfig.base_12m()`, метод `fingerprint() -> str`).
  - `MonitorRegimePreset` (`name: str`, `dt_nominal_sec: float`, `skip_initial_sec: float`, `t_cal_sec: float`, `window_sec: float`, `stride_sec: float`, `ttt_batch_size: int`, `max_rank_cap: int`, `k_persist: int`; реестр `REGIME_PRESETS` с ключами `"intraop_fast"`, `"icu_hourly"`, `"wearable_5min"`, `"wearable_short"`, `"chronic_daily"`).
  - `TOKEN_DTYPE` (`np.dtype` фиксированной записи макро-токена), `TokenBatch` (dataclass PyTorch-тензоров: `t_sec`, `dt_sec`, `x_num`, `m_num`, `delta_num`, `sqi`, `u_exo`, `m_exo`, `x_wave`, `m_wave`, `valid_mask`).
  - `assign_subject_split(dataset_id: str, subject_id: str, val_ratio: float = 0.15) -> Literal["pretrain_train", "pretrain_val"]`.
  - `TokenShardWriter` (`append_subject(...)`, `finalize() -> Path`) и `TokenShardReader` (`list_subjects(split: str | None) -> list[SubjectEntry]`, `read_window(subject_idx: int, start: int, length: int) -> TokenBatch`).
  - `ClinicalEventRecord` и функции `write_events_parquet(path: Path, events: list[ClinicalEventRecord]) -> None`, `read_events_parquet(path: Path) -> list[ClinicalEventRecord]`.

- [ ] **Step 1: Создать изолированное виртуальное окружение `.venv` и `pyproject.toml`**

Создать `pyproject.toml` (зависимости: `torch>=2.2`, `numpy>=1.26`, `scipy>=1.12`, `pyarrow>=15.0`, `scikit-learn>=1.4`, `lightgbm>=4.3`, `pytest>=8.0`), создать `.venv` через `C:\Users\sasha\.local\bin\uv.exe venv --python 3.12 .venv` и установить зависимости + пакет в editable-режиме (`uv pip install -e ".[dev]"` с пустым `src/medaittt/__init__.py`).
Run: `.\.venv\Scripts\python.exe -m pytest --version`
Expected: вывод версии `pytest 8.x` без ошибок импорта.

- [ ] **Step 2: Написать падающие тесты в `tests/test_config_and_shards.py`**

Проверить:
1. `ModelConfig.base_12m()` имеет `d_model=384, ssm_expand=2, n_modes=8, ttt_mlp_hidden=768, swiglu_hidden=1536, lora_max_rank=16, jepa_horizons=(1, 4, 12)` и детерминированный 64-символьный hex `fingerprint()`, меняющийся при изменении любого поля.
2. Все 5 пресетов `REGIME_PRESETS` (`intraop_fast`, `icu_hourly`, `wearable_5min`, `wearable_short`, `chronic_daily`) соответствуют параметрам Таблицы 5.1 спецификации (`icu_hourly.max_rank_cap == 2`, `chronic_daily.dt_nominal_sec == 86400.0`, `intraop_fast.skip_initial_sec == 900.0`).
3. Запись 3 субъектов (часть с `waves`, часть без `waves`, с паддингом окна при чтении за границей субъекта) через `TokenShardWriter` и чтение через `TokenShardReader`: точное совпадение всех полей `TokenBatch`, отсутствие `waves.fp16.bin` на диске для чисто нумерического шарда, отсутствие любых ссылок на `events.parquet` в `TokenShardReader`, и корректная круговая сериализация `write_events_parquet` / `read_events_parquet`.

- [ ] **Step 3: Запустить тест и убедиться в падении**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_config_and_shards.py -v`
Expected: FAIL с `ModuleNotFoundError: No module named 'medaittt.config'`.

- [ ] **Step 4: Реализовать `config.py`, `shards/schema.py` и `shards/io.py`**

Учесть: `manifest.json` пишется строго в UTF-8 без BOM; `TokenShardReader` открывает `tokens.bin` через `np.memmap(..., mode="r")` за $O(1)$ и при `length` длиннее остатка записи дополняет хвост нулями с `valid_mask = False`.

- [ ] **Step 5: Проверить прохождение тестов и зафиксировать коммит**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_config_and_shards.py -v`
Expected: PASS всех тестов за `< 5 с`.
Commit: `git add pyproject.toml src/medaittt/__init__.py src/medaittt/config.py src/medaittt/shards/ tests/test_config_and_shards.py && git commit -m "feat(shards): add configs, regime presets, and leak-isolated ShardFormat v1"`

---

### Task 2: Конвейер адаптеров датасетов (синтетическая бифуркация ОУ + Open Access адаптеры Tier 0–3E)

**Files:**
- Create: `src/medaittt/shards/adapters/__init__.py`
- Create: `src/medaittt/shards/adapters/base.py`
- Create: `src/medaittt/shards/adapters/synthetic.py`
- Create: `src/medaittt/shards/adapters/clinical.py`
- Create: `src/medaittt/shards/adapters/wearables.py`
- Test: `tests/test_adapters.py`

**Interfaces:**
- Consumes: `TokenShardWriter`, `ClinicalEventRecord`, `TOKEN_DTYPE` из Task 1.
- Produces:
  - `RawSubjectStream` и протокол `DatasetAdapter` (`dataset_id: str`, `tier: str`, `is_eval_only: bool`, `iter_subjects() -> Iterator[tuple[RawSubjectStream, list[ClinicalEventRecord]]]`).
  - `compile_adapter_to_shard(adapter: DatasetAdapter, out_dir: Path, write_events: bool = True) -> Path`.
  - `compute_circadian_fourier(t_sec: np.ndarray) -> np.ndarray` (форма `(N, 8)` для $n=1..4$, период $86400\text{ с}$).
  - `SyntheticBifurcationAdapter`: генерирует многомерный процесс Орнштейна–Уленбека с циркадной волной и экзогенными импульсами нагрузки; у половины субъектов управляющий параметр релаксации $\mu(t)$ линейно приближается к седлоузловой бифуркации $\mu_c \to 0^+$ после калибровочной фазы (для строгих математических тестов CSD), у второй половины — стационарен (негативный контроль).
  - Парсеры-адаптеры файловых структур Open Access датасетов: `VitalDBAdapter` (скрывает `ABP` из `x_num`, формирует событие `MAP < 65` $\ge 60\text{ с}$ и `censor_time_sec` по первому терапевтическому вазопрессору после $900\text{ с}$), `CinC2019Adapter` (читает `.psv`, берёт только неинвазивные витальные столбцы `HR, O2Sat, Temp, SBP, MAP, DBP, Resp`, игнорируя все лабораторные столбцы, извлекает `SepsisLabel`), `StanfordCovidAdapter` (CSV HR + Steps + Sleep + `symptom_onset`), `TolifeCopdAdapter` (суточные индексы + `exacerbations register`), `AuricleAdapter` (добавляет гемодинамические таргеты `SV, CO, SVR, hf_label` в отдельный `hemodynamics.parquet`), `PerHeartAdapter` (носимые IMU/барометр во вход, скрытые домашние АД/SpO2/вес — в `events.parquet` по правилам $\Delta\text{вес} \ge +2.0\text{ кг}/72\text{ ч}$, $\text{SpO}_2 < 90\%$, $\text{SBP} > 180$ или $< 90$), `MySeizureGaugeAdapter`, `WichersCSDAdapter`, `BigIdeasGlycemicAdapter` (скрывает CGM Dexcom G6, формирует события `< 70` и `> 200` мг/дл), `WearablePretrainAdapter` (`WildPPG`, `WESAD`, `PPG-DaLiA`, `sleep-accel`, `GLOBEM`, `Sleep-EDF`, `MIMICWaveformStreamAdapter`).

- [ ] **Step 1: Написать падающие тесты в `tests/test_adapters.py`**

Проверить на локальных мини-фикстурах в `tmp_path` (без сетевых запросов!):
1. `SyntheticBifurcationAdapter`: у декомпенсирующихся субъектов эмпирическая автокорреляция лага 1 перед `event_time_sec` статистически выше калибровочной фазы.
2. `CinC2019Adapter` на синтетическом `.psv` файле с заполненными лабораторными столбцами (`Lactate`, `WBC`, `Creatinine`): ни один лабораторный столбец не попадает в `x_num` / `u_exo`, а старт `SepsisLabel == 1` корректно переводится в `event_time_sec`.
3. `VitalDBAdapter`: канал `ABP` отсутствует во входном шарде; вазопрессор на 5-й минуте (индукция $< 900\text{ с}$) не цензурирует запись, а вазопрессор на 40-й минуте записывает `censor_time_sec = 2400.0`.
4. `PerHeartAdapter` и `BigIdeasGlycemicAdapter`: целевые домашние весы/АД и CGM не попадают в `tokens.bin`, но корректно порождают записи в `events.parquet`.

- [ ] **Step 2: Запустить тест и убедиться в падении**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_adapters.py -v`
Expected: FAIL с `ModuleNotFoundError`.

- [ ] **Step 3: Реализовать `base.py`, `synthetic.py`, `clinical.py` и `wearables.py`**

Реализовать единый ресемплер макро-токенов с расчётом `delta_num` (время с последнего не-`NaN` измерения каждого из 8 каналов) и ресемплингом сырых волн в окна $4 \times 320$ (32 Гц).

- [ ] **Step 4: Запустить тесты и закоммитить**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_adapters.py -v`
Expected: PASS.
Commit: `git add src/medaittt/shards/adapters/ tests/test_adapters.py && git commit -m "feat(adapters): implement synthetic bifurcation and Tier 0-3E Open Access dataset adapters"`

---

### Task 3: `Dual-Path Multi-Rate Front-End` и непрерывный слой `Bio-SSM` ($2\times 2$ ZOH скан и $O(1)$ шаг)

**Files:**
- Create: `src/medaittt/model/__init__.py`
- Create: `src/medaittt/model/frontend.py`
- Create: `src/medaittt/model/bio_ssm.py`
- Test: `tests/test_frontend_and_ssm.py`

**Interfaces:**
- Consumes: `ModelConfig`, `TokenBatch` из Task 1.
- Produces:
  - `DualPathFrontEnd(cfg: ModelConfig)`: `forward(batch: TokenBatch, modality_dropout_p: float = 0.0) -> torch.Tensor` формы `(B, L, d_model)` и `encode_step(step_batch: TokenBatch) -> torch.Tensor` формы `(B, d_model)`. Безопасно очищает `NaN`/`Inf` в замаскированных каналах через `torch.where(mask > 0, torch.nan_to_num(x, 0.0), 0.0)`.
  - `zoh_discretize_2x2(alpha: Tensor, omega: Tensor, dt_sec: Tensor, B_vec: Tensor, G_u: Tensor) -> tuple[Tensor, Tensor, Tensor]` (возвращает пару `(a, b)` матрицы перехода $\bar{\mathbf{A}}_k = \begin{pmatrix} a & -b \\ b & a \end{pmatrix}$ и дискретизованный входной сдвиг в `FP32` с переключением на ряд Тейлора 2-го порядка при $\Delta t \sqrt{\alpha^2 + \omega^2} < 10^{-4}$).
  - `parallel_scan_2x2(a: Tensor, b: Tensor, rhs: Tensor, h0: Tensor | None = None) -> Tensor` (ассоциативный префиксный скан за $\lceil \log_2 L \rceil$ шагов в `FP32` с 4 умножениями на композицию `(a2*a1 - b2*b1, a2*b1 + b2*a1)`).
  - `BioSSMBlock(cfg: ModelConfig)`:
    - канально-модовая факторизация селективных проекций (`in_proj: d_model -> 2*D`, канальный модулятор `d_model -> D`, модовые проекции `d_model -> 6*M`, экзогенный вход `Linear(12, 2*D)` + модовые веса `(M, 2)`, `out_proj: D -> d_model`, ~1.22M параметров на слой в `base_12m`);
    - `forward_sequence(x: Tensor, dt_sec: Tensor, m_obs: Tensor, u_exo: Tensor, h0: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]` (возвращает `y_seq (B, L, d_model)`, `h_all_or_last`, и минимальные $\alpha_{k}$ для $\bar{\tau}_{\text{SSM}}$);
    - `step(x_t: Tensor, dt_t: Tensor, m_obs_t: Tensor, u_exo_t: Tensor, h_prev: Tensor) -> tuple[Tensor, Tensor, Tensor]` ($O(1)$ шаг) и `readout_only(x_t: Tensor, h_curr: Tensor) -> Tensor` (сквозной readout без сдвига состояния, нужный для замыкания петли $\Phi_{\text{ref}}$ в Task 5!).

- [ ] **Step 1: Написать падающие тесты в `tests/test_frontend_and_ssm.py`**

Проверить:
1. **Эквивалентность скана и шага:** на случайной последовательности $L = 129$ с неравномерными $\Delta t_k \in [0.001, 7200.0]$ и пропусками $m_{\text{obs}, k} \in \{0.0, 0.5, 1.0\}$ максимальное расхождение между `BioSSMBlock.forward_sequence` и последовательным циклом `BioSSMBlock.step` составляет `< 1e-5` как по выходу `y`, так и по состоянию `h`.
2. **Непрерывность ряда Тейлора в ZOH:** в окрестности порога $\Delta t \sqrt{\alpha^2 + \omega^2} = 10^{-4}$ (слева $0.99 \times 10^{-4}$ и справа $1.01 \times 10^{-4}$) скачок $\bar{\mathbf{B}}_k$ не превышает `1e-7`, градиенты конечны.
3. **Review Focus #1 (NaN в замаскированных каналах и 48-часовой разрыв):** при подаче `float("nan")` в `x_num[..., 2]` с `m_num[..., 2] = 0` и скачке `dt_sec = 172800.0` с `m_obs = 0.0` выход `DualPathFrontEnd` и `BioSSMBlock` не содержит `NaN`/`Inf`, а норма скрытого состояния строго убывает ($0 < \|\mathbf{h}_k\|_2 < \|\mathbf{h}_{k-1}\|_2$).

- [ ] **Step 2: Запустить тест и убедиться в падении**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_frontend_and_ssm.py -v`
Expected: FAIL с `ModuleNotFoundError`.

- [ ] **Step 3: Реализовать `frontend.py` и `bio_ssm.py`**

Инициализировать смещения $b_{\alpha, m}$ лог-равномерно по шкалам $\tau \in [30\text{ с}, 259\,200\text{ с}]$ через обратный `softplus`, принудительно приводить входные тензоры `zoh_discretize_2x2` и `parallel_scan_2x2` к `torch.float32` даже внутри блока `autocast(float16)`.

- [ ] **Step 4: Запустить тесты и закоммитить**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_frontend_and_ssm.py -v`
Expected: PASS.
Commit: `git add src/medaittt/model/ tests/test_frontend_and_ssm.py && git commit -m "feat(ssm): add DualPathFrontEnd and real 2x2 ZOH BioSSM with associative scan"`

---

### Task 4: `Elastic Gated TTT-MLP` с `Gradient-SVD Residual Init`, аналитическим градиентом LoRA и вентилем $g_{\text{gate}}$

**Files:**
- Create: `src/medaittt/model/ettt.py`
- Test: `tests/test_ettt_lora.py`

**Interfaces:**
- Consumes: `ModelConfig` из Task 1.
- Produces:
  - `LoRAFastState` (dataclass `FP32` тензоров `U1, V1, U2, V2` с полями `U1_init, V1_init, U2_init, V2_init`, методом `delta_norm() -> float`, `active_rank: int` и `clone() -> LoRAFastState`).
  - `analytic_ttt_grad(q_batch: Tensor, target_batch: Tensor, w1_tilde: Tensor, w2_tilde: Tensor, state: LoRAFastState, fisher_diag: LoRAFastState | None, ref_state: LoRAFastState | None, gamma_ewc: float, gamma_ref: float) -> tuple[float, LoRAFastState]` — **чисто аналитический** матричный расчёт `inner_loss` и градиентов по активному префиксу столбцов `[:, :active_rank]` (столбцы `active_rank..r_max` получают строго нулевой градиент) с точной производной `GELU` и `LayerNorm`, без вызова `torch.autograd`!
  - `apply_preconditioned_lora_step(state: LoRAFastState, grads: LoRAFastState, fisher_diag: LoRAFastState | None, lr: float, gate_g: float, beta_fisher: float, max_frob_radius: float) -> LoRAFastState` (предобусловливатель $\mathbf{M}_{\text{ewc}} = (1 + \beta_F \mathbf{F}_0)^{-1}$ и проекция на шар Фробениуса $\|\Delta\Theta\|_F \le R_{\max}$).
  - `compute_plasticity_gate(mean_sqi: float, z_nll: float, prev_csd: float, sqi_thresh: float = 0.5, kappa_e: float = 1.5, z0: float = 1.5, theta_csd: float = 1.5, sigma_csd: float = 1.0) -> float` (уравнение §3.3 `idea.md`).
  - `ElasticGatedTTTBlock(cfg: ModelConfig)` (~2.96M slow параметров + `36_864` fast параметра в `base_12m`):
    - проекции $\mathbf{P}_Q, \mathbf{P}_K, \mathbf{P}_V, \mathbf{P}_O, \mathbf{P}_U, \mathbf{P}_\Delta$, замороженная/базовая двухслойная `GELU`-MLP + канальный `SwiGLU` миксер (`hidden = cfg.swiglu_hidden`);
    - `install_gradient_svd_basis(u1_init, v1_init, u2_init, v2_init)` — устанавливает ненулевой SVD-сортированный базис и компенсирует базу $\widetilde{\mathbf{W}}_{m,0} \leftarrow \mathbf{W}_{m,0} - \mathbf{U}_{m,\text{init}} \mathbf{V}_{m,\text{init}}^\top$;
    - `init_fast_state(active_rank: int | None = None) -> LoRAFastState`;
    - `forward_with_state(h_in: Tensor, fast_state: LoRAFastState) -> Tensor` (дифференцируемый в PyTorch для Этапа 1–2 и быстрый без графа под `torch.no_grad()` для монитора);
    - `compute_key_and_target(h_curr: Tensor, h_next: Tensor, u_exo_next: Tensor, dt_next: Tensor) -> tuple[Tensor, Tensor]`.

- [ ] **Step 1: Написать падающие тесты в `tests/test_ettt_lora.py`**

Проверить:
1. **Точность аналитического градиента:** на случайном батче $B = 16$ с ненулевыми `fisher_diag`, `ref_state`, `gamma_ewc = 0.3`, `gamma_ref = 0.5` и `active_rank = 4` аналитические градиенты `analytic_ttt_grad` совпадают с эталонным `torch.autograd.grad` с максимальной абсолютной ошибкой `< 1e-5` по всем 4 матрицам `U1, V1, U2, V2`, а столбцы `4..16` имеют строго нулевой градиент.
2. **Инвариантность `Gradient-SVD Residual Init` и невырожденность в нуле:** до и после вызова `install_gradient_svd_basis(...)` прямой проход `forward_with_state(x, init_fast_state())` совпадает с точностью `< 1e-5`, при этом в стартовой точке пациента `||grad_U|| > 0` И `||grad_V|| > 0` одновременно (в отличие от нулевой инициализации).
3. **Свойства вентиля `compute_plasticity_gate`:** при `mean_sqi < sqi_thresh` вентиль равен `0.0`; при росте `z_nll` или `prev_csd` вентиль монотонно стремится к `0.0`.

- [ ] **Step 2: Запустить тест и убедиться в падении**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_ettt_lora.py -v`
Expected: FAIL с `ModuleNotFoundError`.

- [ ] **Step 3: Реализовать `src/medaittt/model/ettt.py`**

Аккуратно выписать аналитический Якобиан `LayerNorm` ($\nabla_{\mathbf{u}} \operatorname{LN}(\mathbf{u}) = \frac{\gamma}{\sigma}\bigl(\mathbf{g} - \bar{g} - \hat{\mathbf{u}}\,\overline{(\mathbf{g}\odot \hat{\mathbf{u}})}\bigr)$) и точной `GELU` в `FP32`, чтобы совпадение с `autograd` было `< 1e-5`. Также предоставить дифференцируемую функцию `differentiable_inner_adapt(...)` на тех же формулах для внешнего `grad-of-grad` на Этапе 2.

- [ ] **Step 4: Запустить тесты и закоммитить**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_ettt_lora.py -v`
Expected: PASS.
Commit: `git add src/medaittt/model/ettt.py tests/test_ettt_lora.py && git commit -m "feat(ettt): implement Elastic Gated TTT-MLP with Gradient-SVD init and analytic LoRA backward"`

---

### Task 5: `JEPA Predictive Head`, сборка `MedAITTTModel` (12.0M параметров) и замкнутый оператор $\Phi_{\text{ref}}$

**Files:**
- Create: `src/medaittt/model/jepa_head.py`
- Create: `src/medaittt/model/backbone.py`
- Test: `tests/test_backbone_and_closed_loop.py`

**Interfaces:**
- Consumes: `ModelConfig`, `TokenBatch` (Task 1), `DualPathFrontEnd`, `BioSSMBlock` (Task 3), `ElasticGatedTTTBlock`, `LoRAFastState` (Task 4).
- Produces:
  - `MultiHorizonJEPAHead(cfg: ModelConfig)`: `forward(h_top: Tensor, u_exo_future: Tensor, dt_horizon_sec: Tensor, horizon_idx: int) -> tuple[Tensor, Tensor]` (возвращает `z_mean`, `z_logvar` с мягким клэмпингом `logvar in [-8.0, 6.0]`, ~0.57M параметров в `base_12m`).
  - `RecurrentCarry` (dataclass: список 4 тензоров состояний `ssm_states` в `FP32` и закэшированный `prev_x_enc: Tensor` в $\mathbb{R}^{d_{\text{model}}}$, методы `flatten_states() -> Tensor` и `unflatten_states(vec: Tensor) -> RecurrentCarry` для JVP-возмущения $\mathbf{h}_{k-1} + \epsilon \mathbf{v}_{k-1}$).
  - `MedAITTTModel(cfg: ModelConfig)`:
    - стек `BioSSM-0, BioSSM-1, ETTT-2, BioSSM-3, BioSSM-4, ETTT-5`;
    - `parameter_breakdown() -> dict[str, int]` (подсчёт slow/fast параметров по подсистемам);
    - `init_fast_states(active_rank: int | None = None) -> tuple[LoRAFastState, LoRAFastState]`;
    - `init_carry(batch_size: int, device: torch.device) -> RecurrentCarry`;
    - `forward_sequence(batch: TokenBatch, fast_states: tuple[LoRAFastState, LoRAFastState] | None = None, modality_dropout_p: float = 0.0) -> SequenceForwardOutput` (`x_enc`, `h_top`, `ettt_aux_pairs`, `min_alphas`);
    - `step(step_batch: TokenBatch, carry: RecurrentCarry, fast_states: tuple[LoRAFastState, LoRAFastState]) -> tuple[StepOutput, RecurrentCarry]`;
    - `closed_loop_step_phi_ref(flat_h_prev: Tensor, prev_x_enc: Tensor, u_exo_next: Tensor, dt_next: Tensor, ref_fast_states: tuple[LoRAFastState, LoRAFastState]) -> Tensor` — **замкнутый 1-шаговый оператор $\Phi_{\text{ref}}$**: (1) распаковывает `flat_h_prev`, прогоняет послойный readout (`BioSSM.readout_only` + `ETTT.forward_with_state(ref)`) на закэшированном `prev_x_enc` и получает через `JEPAHead(h=1)` возмущённый прогноз $\hat{\mathbf{z}}_k(\tilde{\mathbf{h}}_{k-1})$; (2) делает шаг перехода всех 6 слоёв от входа $\hat{\mathbf{z}}_k(\tilde{\mathbf{h}}_{k-1})$ с `m_obs = 1.0`, `u_exo_next`, `dt_next` и возвращает новый плоский вектор состояний $\tilde{\mathbf{h}}_k$.

- [ ] **Step 1: Написать падающие тесты в `tests/test_backbone_and_closed_loop.py`**

Проверить:
1. **Бюджет параметров `base_12m`:** `total_slow + total_fast` лежит в `[11_500_000, 12_500_000]`, а `fast_lora_params == 73_728` ровно.
2. **Сквозное совпадение `forward_sequence` и `step`:** на `ModelConfig.tiny()` при фиксированных `fast_states` и `modality_dropout_p=0.0` выходы `h_top` совпадают до `< 1e-5`.
3. **Невырожденность замкнутой петли $\Phi_{\text{ref}}$:** изменить веса `ref_fast_states` в `ETTT-5` (верхний слой!) и проверить, что конечная разность $\Phi_{\text{ref}}(\mathbf{h}_{k-1} + \epsilon \mathbf{v}) - \Phi_{\text{ref}}(\mathbf{h}_{k-1})$ в состояниях **нижнего** слоя `BioSSM-0` строго изменяется (`norm_diff > 1e-6`) — прямое математическое доказательство того, что матрица Якоби $\partial \Phi_{\text{ref}} / \partial \mathbf{h}_{k-1}$ не нижнетреугольна и замыкает обратную связь через `ETTT` и `JEPA Head`!

- [ ] **Step 2: Запустить тест и убедиться в падении**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_backbone_and_closed_loop.py -v`
Expected: FAIL с `ModuleNotFoundError`.

- [ ] **Step 3: Реализовать `jepa_head.py` и `backbone.py`**

Убедиться, что `closed_loop_step_phi_ref` выполняется целиком в `FP32` и не мутирует переданные буферы `carry` / `ref_fast_states`.

- [ ] **Step 4: Запустить тесты и закоммитить**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_backbone_and_closed_loop.py -v`
Expected: PASS.
Commit: `git add src/medaittt/model/jepa_head.py src/medaittt/model/backbone.py tests/test_backbone_and_closed_loop.py && git commit -m "feat(model): assemble 12.0M MedAITTTModel with JEPA head and closed-loop Phi_ref operator"`

---

### Task 6: Детерминированный сэмплер, 3-этапный тренер и атомарный `TimeBudgetSessionRunner`

**Files:**
- Create: `src/medaittt/train/__init__.py`
- Create: `src/medaittt/train/losses.py`
- Create: `src/medaittt/train/sampler.py`
- Create: `src/medaittt/train/stages.py`
- Test: `tests/test_train_stages.py`

**Interfaces:**
- Consumes: `ModelConfig`, `TokenShardReader` (Task 1), `MedAITTTModel`, `LoRAFastState` (Task 4–5).
- Produces:
  - `gaussian_jepa_nll(z_pred_mean: Tensor, z_pred_logvar: Tensor, z_target_sg: Tensor, mask: Tensor) -> Tensor` (в натах на активную координату/токен).
  - `vicreg_loss(z: Tensor, mask: Tensor, sim_Empty: None = None, std_Target: float = 1.0) -> Tensor` (variance hinge $\max(0, 1 - \sqrt{\text{Var}(z_i) + 10^{-4}})$ + внедиагональная ковариация, предотвращающая коллапс представлений).
  - `DeterministicShardSampler(readers: list[TokenShardReader], split: str, seq_len: int)`:
    - `sample_stage1_batch(run_seed: int, global_step: int, batch_size: int, mask_channel_prob: float = 0.3) -> TokenBatch` — чистая функция `(run_seed, global_step)` без внутреннего мутабельного состояния;
    - `sample_stage2_bilevel_batch(run_seed: int, global_step: int, batch_size: int, cal_len: int, eval_len: int, gap_steps: int = 12) -> tuple[TokenBatch, TokenBatch]` (отбирает только субъектов с длиной $\ge \text{cal\_len} + \text{gap\_steps} + \text{eval\_len}$).
  - `Stage3Artifacts` (dataclass: SVD-базисы для 2 слоёв E-TTT, строго положительные диагонали Фишера `fisher_diags: tuple[LoRAFastState, LoRAFastState]`, откалиброванная таблица `engram_kappa_bits: dict[int, float]` для $r \in \{1, 2, 4, 8, 16\}$ и буфер `anchor_segments: TokenBatch` для `FLR`).
  - `run_stage1_step(...)`, `run_stage2_bilevel_step(..., k_inner: int = 3)`, `run_stage3_calibration(model, sampler, n_segments: int) -> Stage3Artifacts`.
  - `CheckpointFingerprintMismatchError(RuntimeError)` и `TimeBudgetSessionRunner`: управляет циклом обучения до `max_hours`, сохраняет чекпоинт атомарно через `.tmp` + `os.replace`, пишет `metrics.jsonl` и `session.json` (UTF-8 без BOM) и при старте жёстко сверяет `config_fingerprint`.

- [ ] **Step 1: Написать падающие тесты в `tests/test_train_stages.py`**

Проверить на `ModelConfig.tiny()` и синтетическом шарде:
1. **Детерминизм резюма:** прогон 6 шагов подряд против прогона 3 шагов → сохранение чекпоинта → загрузка в новый инстанс `TimeBudgetSessionRunner` → ещё 3 шага дают идентичные веса модели и лосс 6-го шага (`max_diff < 1e-6`).
2. **Обучаемость всех проекций на Этапе 1 + Этапе 2:** на Этапе 1 ненулевой градиент получают и `BioSSM`, и `P_K, P_V, P_U, P_Delta` благодаря `Aux-TTT + VICReg`; на Этапе 2 внешний градиент обновляет `eta_cal` и проекции E-TTT через $K_{\text{inner}}=3$ внутренних шага.
3. **Невырожденность Этапа 3:** после `run_stage3_calibration` все элементы `fisher_diags` строго `> 0`, сингулярные направления упорядочены, а таблица `engram_kappa_bits` положительна для всех рангов `{1, 2, 4, 8, 16}`.
4. **Review Focus #4 (атомарность и защита `config_fingerprint`):** попытка резюмировать чекпоинт с изменённым `d_model` или `total_steps` выбрасывает `CheckpointFingerprintMismatchError`.

- [ ] **Step 2: Запустить тест и убедиться в падении**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_train_stages.py -v`
Expected: FAIL с `ModuleNotFoundError`.

- [ ] **Step 3: Реализовать `losses.py`, `sampler.py` и `stages.py`**

Для `Stage 3` реализовать оценку главного градиентного подпространства матриц $\mathbf{W}_{1,0}, \mathbf{W}_{2,0}$ через SVD накопленных градиентов на сегментах `pretrain_val`, установку базиса через `install_gradient_svd_basis`, последующий проход для диагонали квадратов градиентов $\mathbf{F}_0 + 10^{-8}$ и калибровку 95-го перцентиля бит/параметр $\hat{\kappa}_{\text{bits}}(r)$ (с нижней границей аналитической оценки Engram $\frac{1}{2\ln 2}$ при малых валидационных выборках).

- [ ] **Step 4: Запустить тесты и закоммитить**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_train_stages.py -v`
Expected: PASS.
Commit: `git add src/medaittt/train/ tests/test_train_stages.py && git commit -m "feat(train): implement deterministic sampler, 3-stage JEPA/Bilevel/Fisher trainer, and atomic session runner"`

---

### Task 7: Информационный сайзинг `EngramRankSizer`, метрика `FLR` и 5 индикаторов детектора CSD

**Files:**
- Create: `src/medaittt/monitor/__init__.py`
- Create: `src/medaittt/monitor/engram.py`
- Create: `src/medaittt/monitor/csd.py`
- Test: `tests/test_engram_and_csd.py`

**Interfaces:**
- Consumes: `MedAITTTModel`, `LoRAFastState` (Task 4–5), `Stage3Artifacts`, `gaussian_jepa_nll` (Task 6).
- Produces:
  - `EngramRankSizer(kappa_bits_table: dict[int, float], n_params_per_rank: int = 4608)`:
    - `estimate_delta_i_bits(model: MedAITTTModel, cal_window: TokenBatch, fisher_diags, lr_cal: float) -> float` (4-блочная хронологическая оценка `fit` 75% / `holdout` 25% в битах $\Delta \text{NLL} / \ln 2 \ge 0$);
    - `select_rank(delta_i_bits: float, n_cal_tokens: int, max_rank_cap: int = 16) -> int` (выбирает минимальный $r \in \{1, 2, 4, 8, 16\}$ с $C(r) \ge 0.95\,\Delta I_{\text{bits}}$ и ограничителем $r \le \min(\text{max\_rank\_cap},\; \max(1, n_{\text{cal\_tokens}} // 8))$).
  - `compute_forgetting_to_learning_ratio(model: MedAITTTModel, adapted_states, holdout_patient_batch: TokenBatch, anchor_tier0_batch: TokenBatch) -> dict[str, float]` (возвращает `bits_learned_per_step`, `bits_forgotten_per_step`, `flr`).
  - `OneStepFDFTLE(eps: float = 1e-3)`: поддерживает единичный вектор направления $\mathbf{v}_{k-1}$ в `FP32`, вычисляет 1-шаговую оценку $\ln \hat{\sigma}_k$ через `model.closed_loop_step_phi_ref(...)` с защитным ре-инициализатором при $\|\tilde{\mathbf{v}}_k\|_2 < 10^{-12}$, и скользящий $\hat{\lambda}_{\text{FTLE}}(t) = \frac{\sum \ln \hat{\sigma}_k}{\sum \Delta t_k}$.
  - `CSDWindowMetrics` (5 полей: `ftle`, `log_tau_ssm`, `variance_v`, `autocorr_a`, `surprise_e`) и `compute_csd_window_metrics(...)`:
    - сжимает ковариацию инноваций по Ледуа–Вульфу ($\hat{\mathbf{S}}_t + 10^{-3}\operatorname{tr}(\hat{\mathbf{S}}_t)/d \cdot \mathbf{I}$) при $W_{\text{pts}} < 16$;
    - оценивает $\hat{\kappa}_t > 0$ одномерной минимизацией $\sum (u_k - e^{-\kappa \Delta t_k} u_{k-1})^2$ для $A_t = \operatorname{arctanh}(\operatorname{clip}(e^{-\hat{\kappa}_t \Delta t_0}, 0.0, 0.995))$.
  - `compose_robust_csd_index(history: list[CSDWindowMetrics], cal_medians: np.ndarray, cal_mads: np.ndarray, trend_len: int = 8, weights: np.ndarray | None = None) -> float` (робастная Z-нормировка с полом знаменателя `max(1.4826 * mad, 1e-6)` и взвешиванием знаком тренда Кендалла $\tau_K$).

- [ ] **Step 1: Написать падающие тесты в `tests/test_engram_and_csd.py`**

Проверить:
1. **`EngramRankSizer` на малых и информативных окнах:** при `n_cal_tokens = 12` (`CinC 2019`) выбранный ранг гарантированно $\le 2$; на пациенте с нулевым индивидуальным сдвигом ($\Delta I_{\text{bits}} \approx 0$) выбирается $r_{\text{eff}}^* = 1$, а при большом стационарном сдвиге на длинном окне ($n_{\text{cal}} = 512$) выбирается старший ранг.
2. **Снижение `FLR` за счёт матрицы Фишера $\mathbf{F}_0$:** при адаптации с высоким штрафом/предобусловливанием $\mathbf{F}_0$ вдоль направлений, чувствительных к `anchor_tier0_batch`, отношение `flr` строго ниже, чем при адаптации без $\mathbf{F}_0$ (`beta_fisher = 0, gamma_ewc = 0`).
3. **Монотонность индикаторов CSD при приближении к бифуркации:** на синтетическом ряде Орнштейна–Уленбека с замедлением релаксации $\kappa(t) \downarrow 0^+$ растут одновременно `variance_v`, `autocorr_a` и композитный `CSD_t`.
4. **Review Focus #1 и #2 (плоский датчик и разрывы времени в CSD):** при нулевых остатках $\mathbf{r}_k \equiv \mathbf{0}$, константной калибровочной истории (`cal_mads == 0`) и неравномерном скачке `dt = 172800.0` все 5 метрик и `compose_robust_csd_index` возвращают конечные `float` без `NaN`/`Inf`.

- [ ] **Step 2: Запустить тест и убедиться в падении**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_engram_and_csd.py -v`
Expected: FAIL с `ModuleNotFoundError`.

- [ ] **Step 3: Реализовать `engram.py` и `csd.py`**

Для минимизации $\hat{\kappa}_t > 0$ использовать быстрый `scipy.optimize.minimize_scalar(..., bounds=(1e-7, 10.0), method="bounded")` на проекции главной компоненты $u_k$.

- [ ] **Step 4: Запустить тесты и закоммитить**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_engram_and_csd.py -v`
Expected: PASS.
Commit: `git add src/medaittt/monitor/ tests/test_engram_and_csd.py && git commit -m "feat(csd): add EngramRankSizer, FLR bit metrics, closed-loop FD-FTLE, and irregular-dt residual CSD"`

---

### Task 8: `ConformalCusumDetector` и двухфазный `OnlineAttractorMonitor` (защита от «лягушки в кипятке»)

**Files:**
- Create: `src/medaittt/monitor/cusum.py`
- Create: `src/medaittt/monitor/online.py`
- Test: `tests/test_online_monitor.py`

**Interfaces:**
- Consumes: `MonitorRegimePreset`, `TokenBatch` (Task 1), `MedAITTTModel` (Task 5), `Stage3Artifacts` (Task 6), `EngramRankSizer`, `OneStepFDFTLE`, `compute_csd_window_metrics`, `compose_robust_csd_index` (Task 7).
- Produces:
  - `ConformalCusumDetector(k_slack: float = 0.5, alpha_alarm: float = 0.01, k_persist: int = 3)`:
    - `fit_calibration(cal_csd_scores: Sequence[float]) -> None` (считает калибровочную траекторию $\{S_i^{\text{cal}}\}_{i=1}^M$, сохраняет медиану/MAD для непрерывного $\tilde{S}_t$ и при $M < 100$ фитит экспоненциальный/GPD хвост превышений над медианой для сглаженного $p_t^{\text{smooth}}$, избегая дискретного потолка $1/(M+1)$);
    - `update(csd_t: float) -> tuple[float, float, float, bool]` (возвращает `s_t`, `tilde_s_t`, `p_smooth_t`, `alarm_triggered` с проверкой $K_{\text{persist}}$ последовательных окон $p_t^{\text{smooth}} \le \alpha$).
  - `MonitorStepOutput` (dataclass: `t_sec`, `phase`, `is_calibrated`, `active_rank`, `gate_g`, `csd_t`, `cusum_s`, `tilde_s`, `p_smooth`, `alarm`).
  - `OnlineAttractorMonitor(model: MedAITTTModel, stage3: Stage3Artifacts, preset: MonitorRegimePreset, mode: Literal["full", "frozen", "ungated"] = "full", fixed_rank_override: int | None = None)`:
    - пропускает первые `preset.skip_initial_sec` (индукция анестезии в `VitalDB`);
    - на Фазе I (`t <= skip + t_cal_sec`) копит калибровочные макро-токены, по завершении Фазы I вызывает `EngramRankSizer` (если не задан `fixed_rank_override`), обучает персональный эталон $\Delta\Theta_{\text{ref}}$, калибрует медианы/MAD 5 компонентов CSD и `ConformalCusumDetector`;
    - на Фазе II на каждом `stride_sec` пересчитывает инновации **строго относительно $\Delta\Theta_{\text{ref}}$**, обновляет рабочие веса $\Delta\Theta_t$ пакетами размера `preset.ttt_batch_size` через вентиль $g_{\text{gate}}$ (в режиме `"ungated"` $g_{\text{gate}} \equiv 1$ и $\Delta\Theta_{\text{ref}} \leftarrow \Delta\Theta_t$ на каждом шаге — для абляции «лягушки в кипятке»; в режиме `"frozen"` $\Delta\Theta \equiv \mathbf{0}$), а в режиме `"full"` допускает медленное EMA-обновление $\Delta\Theta_{\text{ref}}$ ($\tau_{\text{ref}} = 45\text{ сут}$) только при $p_t^{\text{smooth}} > 0.25$.

- [ ] **Step 1: Написать падающие тесты в `tests/test_online_monitor.py`**

Проверить:
1. **Снятие потолка $1/(M+1)$ при малом $M$ (`CinC 2019` режим `icu_hourly`):** при $M = 7$ калибровочных окон и сильном выбросе `csd_t = 8.0` в двух окнах подряд `p_smooth_t < 0.01` и `alarm == True`, тогда как на спокойном стационарном потоке ложных тревог нет.
2. **Ключевой эксперимент «Лягушка в кипятке» (`full` против `ungated`):** на плавно дрейфующем к бифуркации синтетическом субъекте из `SyntheticBifurcationAdapter` монитор в режиме `"full"` замораживает вентиль (`gate_g < 0.1` перед событием) и поднимает тревогу до события, тогда как в режиме `"ungated"` эталон ползёт за дрейфом и пиковый счёт $\tilde{S}_t$ перед событием существенно ниже, чем у `"full"`.
3. **Review Focus #2 (нулевой калибровочный разброс в CUSUM) и защита от утечки сигнатур:** при константных калибровочных очках (`cal_csd_scores = [0.0] * 12`) `tilde_s_t` и `p_smooth_t` конечны без `NaN`; через `inspect.signature` проверить, что ни один метод `OnlineAttractorMonitor` не принимает `ClinicalEventRecord` или путь к `events.parquet`.

- [ ] **Step 2: Запустить тест и убедиться в падении**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_online_monitor.py -v`
Expected: FAIL с `ModuleNotFoundError`.

- [ ] **Step 3: Реализовать `cusum.py` и `online.py`**

Реализовать кольцевой буфер фиксированной ёмкости под скользящее окно $W$ (`collections.deque`), чтобы потребление памяти оставалось $O(1)$ даже на 337-суточных записях `MySeizureGauge`.

- [ ] **Step 4: Запустить тесты и закоммитить**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_online_monitor.py -v`
Expected: PASS.
Commit: `git add src/medaittt/monitor/cusum.py src/medaittt/monitor/online.py tests/test_online_monitor.py && git commit -m "feat(monitor): implement ConformalCusumDetector and two-phase OnlineAttractorMonitor"`

---

### Task 9: Бенчмарк 7 конфигураций, клинические бейзлайны, анти-утечное цензурирование и `Auricle` linear probe

**Files:**
- Create: `src/medaittt/eval/__init__.py`
- Create: `src/medaittt/eval/metrics.py`
- Create: `src/medaittt/eval/baselines.py`
- Create: `src/medaittt/eval/benchmark.py`
- Test: `tests/test_eval_and_baselines.py`

**Interfaces:**
- Consumes: `TokenShardReader`, `read_events_parquet`, `MonitorRegimePreset` (Task 1), `OnlineAttractorMonitor` (Task 8).
- Produces:
  - `SubjectEvalTrace` (`subject_id`, `timestamps`, `scores_tilde_s`, `p_values`, `csd_ftle`, `csd_autocorr`, `cal_end_sec`) и `CohortBenchmarkMetrics` (`sensitivity_at_target_far: dict[float, float]`, `zero_threshold_far_per_day: float`, `zero_threshold_sensitivity: float`, `lead_time_median_sec: float`, `lead_time_iqr_sec: float`, `cold_start_excluded_ratio: float`, `cinc2019_utility: float | None`, `wilcoxon_csd_pvalue: float | None`).
  - `evaluate_cohort_traces(traces: list[SubjectEvalTrace], events: list[ClinicalEventRecord], k_persist: int, target_fars_per_day: Sequence[float] = (0.05, 0.10), per_operation_mode: bool = False) -> CohortBenchmarkMetrics`:
    - **жёсткое цензурирование:** все точки траектории с `t_sec >= censor_time_sec` отбрасываются до расчёта детекций;
    - **обработка холодного старта (Review Focus #3):** если `min(event_time_sec, censor_time_sec) <= cal_end_sec`, субъект исключается из знаменателя zero-label чувствительности и учитывается в `cold_start_excluded_ratio`;
    - сканирует глобальный порог $\theta$ по `scores_tilde_s` (с персистентностью `k_persist`) для точного нахождения `Event-Level Sensitivity @ Fixed FAR`.
  - `compute_cinc2019_utility_score(...)` (официальная кусочно-линейная функция полезности PhysioNet Challenge 2019: оптимальное окно $[-12\text{ ч}, -6\text{ ч}]$ до $t_{\text{sepsis}}$, штраф $-0.05$ за ложную тревогу).
  - Бейзлайны с единым выходным форматом `SubjectEvalTrace`: `News2Baseline`, `NightSignalBaseline` (отклонение покоящегося RHR над скользящей медианой по Alavi et al. 2022), `SchefferClassicalCSDBaseline` (одномерный AR(1) + дисперсия на ЧСС), `SupervisedOutOfDomainBaseline` (`LightGBM` на скользящих статистиках 8 витальных каналов: обучается на клинике A, выдаёт траектории риска на клинике B).
  - `run_auricle_linear_probe(model: MedAITTTModel, shard_dir: Path, n_splits: int = 5) -> dict[str, float]` (5-fold `GroupKFold` по `subject_id`, Ridge-регрессия из замороженного $\mathbf{h}_k$ на `SV, CO, SVR` $\to R^2, r$, и `LogisticRegression` на класс ХСН $\to \text{AUROC}$).
  - `BenchmarkSuiteRunner`: оркестрирует прогон всех 7 конфигураций из §5.7 спецификации (включая `JEPA-only E-TTT` с чекпоинтом Этапа 1, `Ungated E-TTT` и скан фиксированных рангов $r_{\text{eff}} \in \{1, 2, 4, 8, 16\}$ с расчётом `FLR`) и сохраняет сводный JSON/Markdown отчёт.

- [ ] **Step 1: Написать падающие тесты в `tests/test_eval_and_baselines.py`**

Проверить:
1. **Цензурирование вазопрессоров:** если единственное превышение порога $\tilde{S}_t$ происходит в `t = 3000 с`, событие `IOH` — в `t = 3600 с`, но вазопрессор введён в `t = 2900 с` (`censor_time_sec = 2900`), тревога после `2900 с` цензурируется и **не засчитывается** как валидное опережающее обнаружение.
2. **Review Focus #3 (`cold_start_excluded`):** пациент с `event_time_sec = 1000` при `cal_end_sec = 1800` попадает в `cold_start_excluded_ratio` и не занижает чувствительность на валидных пациентах.
3. **Корректность `CinC 2019 Utility Score`, 4 внешних бейзлайнов и `run_auricle_linear_probe`:** проверка граничных наград utility-функции и `GroupKFold` без пересечения субъектов между фолдами в `Auricle`.

- [ ] **Step 2: Запустить тест и убедиться в падении**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_eval_and_baselines.py -v`
Expected: FAIL с `ModuleNotFoundError`.

- [ ] **Step 3: Реализовать `metrics.py`, `baselines.py` и `benchmark.py`**

Убедиться, что все метрики устойчивы к когортам без событий или без контролей (возвращают явный `0.0` / `None` без `ZeroDivisionError`).

- [ ] **Step 4: Запустить тесты и закоммитить**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_eval_and_baselines.py -v`
Expected: PASS.
Commit: `git add src/medaittt/eval/ tests/test_eval_and_baselines.py && git commit -m "feat(eval): add leak-proof FROC evaluator, clinical baselines, CinC utility, and Auricle probe"`

---

### Task 10: Генератор Kaggle Ping-Pong / Cloud Sharding, оркестратор `Autopilot`, GitHub Actions и CLI

**Files:**
- Create: `src/medaittt/kaggle/__init__.py`
- Create: `src/medaittt/kaggle/generator.py`
- Create: `src/medaittt/kaggle/autopilot.py`
- Create: `src/medaittt/cli.py`
- Create: `.github/workflows/autopilot.yml`
- Modify: `adocs/project_docs.md`
- Modify: `adocs/simplifications_log.md`
- Test: `tests/test_kaggle_and_autopilot.py`

**Interfaces:**
- Consumes: все модули Task 1–9.
- Produces:
  - `write_json_utf8_no_bom(path: Path, payload: Mapping[str, Any]) -> None` и `assert_no_utf8_bom(path: Path) -> None`.
  - `KagglePackageGenerator(kaggle_username: str)`:
    - `generate_code_dataset(wheel_path: Path, out_dir: Path) -> Path`;
    - `wait_for_dataset_file_size(cli_runner: Callable[[list[str]], str], dataset_slug: str, filename: str, expected_bytes: int, max_attempts: int = 20, poll_sec: float = 5.0) -> None` (защита от гонки статуса `"ready"` в Kaggle Datasets);
    - `generate_cloud_sharding_kernels(out_dir: Path, public_datasets: bool = True) -> list[Path]` (CPU-ноутбуки шардинга Open Access датасетов без расхода GPU-квоты);
    - `generate_ping_pong_kernels(out_dir: Path, shard_dataset_slugs: list[str], max_hours: float = 10.75) -> dict[str, Path]` (`medaittt-train-init`, `medaittt-train-a` с `kernel_sources=[.../medaittt-train-b]`, `medaittt-train-b` с `kernel_sources=[.../medaittt-train-a]` и `medaittt-eval`, все с `enable_gpu: true`, `enable_internet: false` для тренировочных GPU-воркеров и нулём `Kaggle Secrets`).
  - `AutopilotOrchestrator` (`QuotaPolicy(weekly_gpu_hours=30.0, target_session_hours=10.75, safety_margin_hours=1.25, min_fill_in_hours=2.5)`):
    - читает/пишет `AutopilotState` (`state.json`), запрашивает статус Kaggle CLI, скачивает **только** `(session\.json|metrics\.jsonl)$`;
    - правила переходов: здоровое завершение `train-a` → запуск `train-b` (или укороченной `fill-in` сессии при остатке недельной квоты `< 12.0 ч` и `>= 2.5 ч`); обнаружение `NaN` / всплеска лосса / `fingerprint_mismatch` → переход в `PAUSED_NEEDS_HUMAN` с формированием payload для GitHub Issue; однократный ретрай при транзиентной ошибке инфраструктуры Kaggle; `dry_run = True` по умолчанию до явной активации пользователем.
  - `medaittt.cli`: единая точка входа (`python -m medaittt.cli` и скрипт `medaittt` в `pyproject.toml`) с подкомандами `shard`, `train-session`, `calibrate-stage3`, `eval-benchmark`, `kaggle-make`, `autopilot-step`.
  - `.github/workflows/autopilot.yml`: почасовой `schedule` + `workflow_dispatch` (для внешнего бесплатного cron-сервиса и ручных команд `step`, `deploy-code`, `continue`, `pause`), работа с изолированной веткой `autopilot-state`, явная фиксация зависимостей CLI (`kaggle`, `six`).

- [ ] **Step 1: Написать падающие тесты в `tests/test_kaggle_and_autopilot.py`**

Проверить (с моком только внешней границы `subprocess` / `Kaggle CLI` по правилу `REALITY CHECK: Mock only boundaries`):
1. **Ping-Pong топология:** `medaittt-train-a/kernel-metadata.json` монтирует `user/medaittt-train-b` в `kernel_sources`, `enable_gpu is True`, `medaittt-train-b` зеркально монтирует `user/medaittt-train-a`, ни один сгенерированный файл не содержит BOM.
2. **Review Focus #5 (BOM-guard и гонка размера `.whl`):** `assert_no_utf8_bom` падает на файле с префиксом `\xef\xbb\xbf`; `wait_for_dataset_file_size` ждёт, пока мок `kaggle datasets files` сменит старый размер `10240` на новый `20480`, и выбрасывает `TimeoutError`, если размер не обновился за `max_attempts`.
3. **Конечный автомат `AutopilotOrchestrator`:** (а) при остатке квоты `22.0 ч` пушит полную сессию `train-b` (`10.75 ч`); (б) при остатке `7.0 ч` пушит `fill-in` сессию `5.75 ч` (`7.0 - 1.25`); (в) при остатке `2.0 ч` ждёт сброса недельной квоты; (г) при `has_nan: true` в `session.json` переводит цикл в `PAUSED_NEEDS_HUMAN`.
4. **Сквозной CLI smoke-test:** `medaittt shard --synthetic` → `medaittt train-session --preset tiny --steps 4` → `medaittt calibrate-stage3` → `medaittt eval-benchmark` завершается с кодом `0` за несколько секунд на CPU.

- [ ] **Step 2: Запустить тест и убедиться в падении**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_kaggle_and_autopilot.py -v`
Expected: FAIL с `ModuleNotFoundError`.

- [ ] **Step 3: Реализовать `generator.py`, `autopilot.py`, `cli.py`, `.github/workflows/autopilot.yml` и обновить `adocs/`**

Добавить `[project.scripts] medaittt = "medaittt.cli:main"` в `pyproject.toml` (`uv pip install -e . --no-deps`), синхронизировать дерево модулей и CLI в `adocs/project_docs.md` и статус отсутствия заглушек в `adocs/simplifications_log.md`.

- [ ] **Step 4: Прогнать ПОЛНЫЙ набор тестов всего репозитория с замером времени и отсутствия заглушек**

Run: `.\.venv\Scripts\python.exe -m pytest -v --durations=10`
Expected: 100% PASS всех 10 тестовых модулей, суммарное время `< 120 с`, ноль `TODO`/`NotImplementedError` в `src/medaittt/`.

- [ ] **Step 5: Финальный коммит**

Commit: `git add pyproject.toml src/medaittt/kaggle/ src/medaittt/cli.py .github/workflows/autopilot.yml adocs/ tests/test_kaggle_and_autopilot.py && git commit -m "feat(kaggle): add ping-pong kernel generator, GitHub Actions autopilot, and unified CLI"`

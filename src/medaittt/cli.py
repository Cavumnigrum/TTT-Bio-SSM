"""Единый CLI MedAITTT с ленивыми импортами тяжёлых библиотек для лёгкого CI."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from medaittt.kaggle.autopilot import AutopilotOrchestrator
from medaittt.kaggle.generator import KagglePackageGenerator, wait_for_dataset_file_size

_REGIME_CHOICES: tuple[str, ...] = (
    "intraop_fast",
    "icu_hourly",
    "wearable_5min",
    "wearable_short",
    "chronic_daily",
)


def _resolve_clinical_rule(
    requested_rule: str,
    shard_dir: Path,
) -> Literal["news2", "nightsignal", "skip"]:
    """Выбирает клиническое правило сравнения; при ``auto`` учитывает ``dataset_id`` шарда."""
    if requested_rule == "news2":
        return "news2"
    if requested_rule == "nightsignal":
        return "nightsignal"
    if requested_rule != "auto":
        raise ValueError(f"Неизвестное правило --clinical-rule={requested_rule!r}")
    manifest = json.loads((shard_dir / "manifest.json").read_text(encoding="utf-8"))
    dataset_id = str(manifest.get("dataset_id", ""))
    # У психологических дневников (Wichers) нет витальных каналов NEWS2/NightSignal.
    if dataset_id == "wichers_csd":
        return "skip"
    # Для синтетики и Stanford COVID нет полного набора витальных каналов NEWS2.
    if dataset_id.startswith("synthetic") or dataset_id in {"stanford_covid", "stanford_covid_phase2"}:
        return "nightsignal"
    return "news2"


def _parse_optional_positive_float(raw: str) -> float | None:
    """Разбирает числовой параметр CLI либо строку ``none`` для отключения ограничения."""
    if raw.strip().lower() == "none":
        return None
    return float(raw)


def _build_model_config(preset: str) -> object:
    """Лениво создаёт ``ModelConfig`` по имени пресета (``tiny`` или ``base_12m``)."""
    from medaittt.config import ModelConfig

    if preset == "tiny":
        return ModelConfig.tiny()
    if preset == "base_12m":
        return ModelConfig.base_12m()
    raise ValueError(f"Неизвестный пресет модели: {preset!r}. Ожидается 'tiny' или 'base_12m'.")


def _cmd_shard(args: argparse.Namespace) -> int:
    """Выполняет подкоманду ``medaittt shard`` (ленивый импорт адаптеров и pyarrow)."""
    from medaittt.shards.adapters import (
        AuricleAdapter,
        BigIdeasGlycemicAdapter,
        CinC2019Adapter,
        DatasetAdapter,
        MIMICWaveformStreamAdapter,
        MySeizureGaugeAdapter,
        PerHeartAdapter,
        StanfordCovidAdapter,
        SyntheticBifurcationAdapter,
        TolifeCopdAdapter,
        VitalDBAdapter,
        WearablePretrainAdapter,
        WichersCSDAdapter,
        compile_adapter_to_shard,
    )

    adapter: DatasetAdapter
    if args.synthetic or args.dataset == "synthetic_bifurcation":
        adapter = SyntheticBifurcationAdapter(
            n_subjects=args.n_subjects,
            n_tokens=args.n_tokens,
            cal_tokens=args.cal_tokens,
            dt_sec=args.dt_sec,
            seed=args.seed,
        )
    else:
        if args.input_dir is None:
            raise ValueError("Для несинтетического адаптера требуется указать --input-dir.")
        root = Path(args.input_dir)
        wearable_dataset_id = "wearable_pretrain" if args.dataset_id is None else args.dataset_id
        # Ленивые фабрики предотвращают инстанцирование невыбранных адаптеров (и TypeError).
        factories: dict[str, Callable[[], DatasetAdapter]] = {
            "cinc2019": lambda: CinC2019Adapter(root),
            "vitaldb": lambda: VitalDBAdapter(root),
            "auricle": lambda: AuricleAdapter(root),
            "stanford_covid": lambda: StanfordCovidAdapter(root),
            "tolife_copd": lambda: TolifeCopdAdapter(root),
            "perheart": lambda: PerHeartAdapter(root),
            "my_seizure_gauge": lambda: MySeizureGaugeAdapter(root),
            "big_ideas_glycemic": lambda: BigIdeasGlycemicAdapter(root),
            "mimic_waveform": lambda: MIMICWaveformStreamAdapter(root),
            "wearable_pretrain": lambda: WearablePretrainAdapter(root, dataset_id=wearable_dataset_id),
            "wichers_csd": lambda: WichersCSDAdapter(root),
        }
        if args.dataset not in factories:
            raise ValueError(f"Неизвестный адаптер --dataset={args.dataset!r}. Доступны: {sorted(factories)}")
        adapter = factories[args.dataset]()

    out_dir = compile_adapter_to_shard(adapter, Path(args.out_dir), write_events=not args.no_events)
    print(f"Шард сохранён: {out_dir}")
    return 0


def _cmd_download(args: argparse.Namespace) -> int:
    """Выполняет подкоманду ``medaittt download`` (ленивый импорт загрузчика)."""
    from medaittt.shards.download import (
        download_and_compile_dataset,
        download_bundle,
        format_dataset_catalog,
    )

    if args.list:
        print(format_dataset_catalog())
        return 0
    if args.out_dir is None:
        raise ValueError("Укажите --out-dir (либо используйте --list для просмотра каталога).")
    if bool(args.dataset) == bool(args.bundle):
        raise ValueError("Укажите ровно один из флагов: --dataset <key> или --bundle <name>.")

    if args.bundle is not None:
        results = download_bundle(
            args.bundle,
            Path(args.out_dir),
            raw_cache_root=Path(args.raw_cache_dir) if args.raw_cache_dir else None,
            keep_raw=bool(args.keep_raw),
            max_subjects=args.max_subjects,
            include_waves=not args.no_waves,
            max_workers=args.workers,
        )
        for name, shard_path in results.items():
            print(f"Бандл {args.bundle}/{name} сохранён: {shard_path}")
        return 0

    shard_dir = download_and_compile_dataset(
        args.dataset,
        Path(args.out_dir),
        raw_cache_dir=Path(args.raw_cache_dir) if args.raw_cache_dir else None,
        keep_raw=bool(args.keep_raw),
        max_subjects=args.max_subjects,
        dt_sec=args.dt_sec,
        write_events=not args.no_events,
        metadata_csv=Path(args.metadata_csv) if args.metadata_csv else None,
        include_waves=not args.no_waves,
        max_workers=args.workers,
    )
    print(f"Датасет {args.dataset} скачан и скомпилирован: {shard_dir}")
    return 0


def _load_model_from_checkpoint(checkpoint_path: Path, preset: str) -> object:
    """Лениво загружает ``MedAITTTModel`` с ``weights_only=True`` и сверкой отпечатка."""
    import torch

    from medaittt.config import ModelConfig
    from medaittt.model.backbone import MedAITTTModel
    from medaittt.train.stages import CheckpointFingerprintMismatchError

    cfg = _build_model_config(preset)
    assert isinstance(cfg, ModelConfig)
    model = MedAITTTModel(cfg)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    ckpt_fp = str(ckpt.get("model_config_fingerprint", ""))
    expected_fp = cfg.fingerprint()
    if ckpt_fp != expected_fp:
        raise CheckpointFingerprintMismatchError(
            f"Несовпадение model_config_fingerprint в {checkpoint_path}: {ckpt_fp} != {expected_fp}"
        )
    model.load_state_dict(ckpt["model_state_dict"])
    return model


def _cmd_train_session(args: argparse.Namespace) -> int:
    """Выполняет подкоманду ``medaittt train-session`` (ленивый импорт torch)."""
    import torch

    from medaittt.config import ModelConfig
    from medaittt.model.backbone import MedAITTTModel
    from medaittt.shards.io import TokenShardReader
    from medaittt.train.ddp import resolve_ddp_world_size, run_ddp_train_session
    from medaittt.train.sampler import DeterministicShardSampler
    from medaittt.train.stages import (
        CheckpointFingerprintMismatchError,
        TimeBudgetSessionRunner,
        TrainSessionConfig,
        load_stage3_artifacts,
    )

    session_cfg = TrainSessionConfig(
        stage=args.stage,
        run_seed=args.seed,
        total_steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        max_hours=args.max_hours,
        checkpoint_every=args.checkpoint_every,
        mask_channel_prob=args.mask_channel_prob,
        modality_dropout_p=args.modality_dropout_p,
        lambda_vic=args.lambda_vic,
        lambda_aux=args.lambda_aux,
        cal_len=args.cal_len,
        eval_len=args.eval_len,
        gap_steps=args.gap_steps,
        k_inner=args.k_inner,
        beta_fisher=args.beta_fisher,
        gamma_ewc=args.gamma_ewc,
        max_frob_radius=args.max_frob_radius,
        init_eta_cal=args.init_eta_cal,
        log_every=args.log_every,
    )
    world_size = resolve_ddp_world_size(args.nproc, args.batch_size, bool(args.cpu))
    if world_size > 1:
        summary = run_ddp_train_session(
            preset=args.preset,
            shard_dirs=[Path(p) for p in args.shard_dir],
            split=args.split,
            session_cfg=session_cfg,
            work_dir=Path(args.work_dir),
            world_size=world_size,
            backend=args.dist_backend,
            use_cpu=bool(args.cpu),
            max_steps=args.max_steps,
            init_from=None if args.init_from is None else Path(args.init_from),
            fisher_from=None if args.fisher_from is None else Path(args.fisher_from),
        )
        print(json.dumps(summary, ensure_ascii=False))
        return 0

    cfg = _build_model_config(args.preset)
    assert isinstance(cfg, ModelConfig)
    model = MedAITTTModel(cfg)
    if args.init_from is not None:
        init_ckpt = torch.load(Path(args.init_from), map_location="cpu", weights_only=True)
        if str(init_ckpt.get("model_config_fingerprint", "")) != cfg.fingerprint():
            raise CheckpointFingerprintMismatchError("Несовпадение отпечатка в --init-from чекпоинте.")
        model.load_state_dict(init_ckpt["model_state_dict"])

    fisher_diags = None
    if args.fisher_from is not None:
        stage3 = load_stage3_artifacts(
            Path(args.fisher_from),
            map_location="cpu",
            expected_fingerprint=cfg.fingerprint(),
        )
        fisher_diags = stage3.fisher_diags
        for block, basis in zip(model.ettt_layers, stage3.svd_bases):
            block.install_gradient_svd_basis(basis.u1_init, basis.v1_init, basis.u2_init, basis.v2_init)
        if args.beta_fisher == 0.0 and args.gamma_ewc == 0.0:
            # Явное предупреждение предотвращает «тихое» отключение EWC после загрузки F0.
            print(
                "Предупреждение: указан --fisher-from, но beta_fisher=0.0 и gamma_ewc=0.0; "
                "диагональ Фишера не будет влиять на шаги адаптации.",
                file=sys.stderr,
            )

    readers = [TokenShardReader(Path(p)) for p in args.shard_dir]
    try:
        sampler = DeterministicShardSampler(readers, split=args.split, seq_len=args.seq_len)
        device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
        model.to(device)
        runner = TimeBudgetSessionRunner(
            model=model,
            sampler=sampler,
            config=session_cfg,
            work_dir=Path(args.work_dir),
            device=device,
            fisher_diags=fisher_diags,
        )
        summary = runner.run(max_steps=args.max_steps)
    finally:
        for reader in readers:
            reader.close()
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def _cmd_calibrate_stage3(args: argparse.Namespace) -> int:
    """Выполняет подкоманду ``medaittt calibrate-stage3`` (ленивый импорт torch)."""
    import torch

    from medaittt.model.backbone import MedAITTTModel
    from medaittt.shards.io import TokenShardReader
    from medaittt.train.sampler import DeterministicShardSampler
    from medaittt.train.stages import run_stage3_calibration, save_stage3_artifacts

    model = _load_model_from_checkpoint(Path(args.checkpoint), args.preset)
    assert isinstance(model, MedAITTTModel)
    readers = [TokenShardReader(Path(p)) for p in args.shard_dir]
    try:
        sampler = DeterministicShardSampler(readers, split=args.split, seq_len=args.seq_len)
        device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
        model.to(device)
        artifacts = run_stage3_calibration(
            model=model,
            sampler=sampler,
            n_segments=args.n_segments,
            seed=args.seed,
            device=device,
        )
    finally:
        for reader in readers:
            reader.close()
    save_stage3_artifacts(artifacts, Path(args.out))
    print(f"Артефакты Этапа 3 сохранены: {args.out}")
    return 0


def _cmd_eval_benchmark(args: argparse.Namespace) -> int:
    """Выполняет подкоманду ``medaittt eval-benchmark`` (ленивый импорт torch/sklearn/lgbm)."""
    from medaittt.config import REGIME_PRESETS
    from medaittt.eval.benchmark import BenchmarkSuiteRunner
    from medaittt.model.backbone import MedAITTTModel
    from medaittt.train.stages import load_stage3_artifacts

    shard_dir = Path(args.shard_dir)
    events_path = Path(args.events) if args.events is not None else shard_dir / "events.parquet"
    model = _load_model_from_checkpoint(Path(args.checkpoint), args.preset)
    assert isinstance(model, MedAITTTModel)
    stage3 = load_stage3_artifacts(
        Path(args.stage3),
        map_location="cpu",
        expected_fingerprint=model.cfg.fingerprint(),
    )
    # load_stage3_artifacts не мутирует модель: восстанавливаем SVD-базис явно до оценки.
    for block, basis in zip(model.ettt_layers, stage3.svd_bases):
        block.install_gradient_svd_basis(basis.u1_init, basis.v1_init, basis.u2_init, basis.v2_init)

    has_jepa_ckpt = args.jepa_only_checkpoint is not None
    has_jepa_s3 = args.jepa_only_stage3 is not None
    if has_jepa_ckpt != has_jepa_s3:
        raise ValueError(
            "Для абляции jepa_only_ettt необходимо указать оба флага: "
            "--jepa-only-checkpoint и --jepa-only-stage3."
        )
    jepa_only_model: MedAITTTModel | None = None
    jepa_only_stage3 = None
    if has_jepa_ckpt and has_jepa_s3:
        jepa_only_model = _load_model_from_checkpoint(Path(args.jepa_only_checkpoint), args.preset)
        assert isinstance(jepa_only_model, MedAITTTModel)
        jepa_only_stage3 = load_stage3_artifacts(
            Path(args.jepa_only_stage3),
            map_location="cpu",
            expected_fingerprint=jepa_only_model.cfg.fingerprint(),
        )
        for block, basis in zip(jepa_only_model.ettt_layers, jepa_only_stage3.svd_bases):
            block.install_gradient_svd_basis(basis.u1_init, basis.v1_init, basis.u2_init, basis.v2_init)

    if args.regime not in REGIME_PRESETS:
        raise ValueError(f"Неизвестный пресет режима: {args.regime!r}")
    preset = REGIME_PRESETS[args.regime]
    clinical_rule = _resolve_clinical_rule(args.clinical_rule, shard_dir)
    rank_scan = tuple(int(tok.strip()) for tok in args.rank_scan.split(",") if tok.strip())
    runner = BenchmarkSuiteRunner(
        model=model,
        stage3=stage3,
        preset=preset,
        jepa_only_model=jepa_only_model,
        jepa_only_stage3=jepa_only_stage3,
        train_shard_dir=Path(args.train_shard_dir) if args.train_shard_dir else None,
        train_events_path=Path(args.train_events) if args.train_events else None,
        clinical_rule=clinical_rule,
        rank_scan=rank_scan,
        monitor_n_cal_steps=args.monitor_n_cal_steps,
    )
    report = runner.run(shard_dir=shard_dir, events_path=events_path, output_dir=Path(args.out_dir))
    print(f"Отчёт бенчмарка сохранён в {args.out_dir} (правило={clinical_rule}, субъектов={report['n_subjects']})")
    return 0


def _cmd_kaggle_make(args: argparse.Namespace) -> int:
    """Выполняет подкоманду ``medaittt kaggle-make`` (строго stdlib)."""
    gen = KagglePackageGenerator(args.username)
    out_root = Path(args.out_dir)
    if args.wheel is not None:
        gen.generate_code_dataset(Path(args.wheel), out_root / "code-dataset")
    gen.generate_cloud_sharding_kernels(out_root / "sharding", public_datasets=not args.private_sharding)
    gen.generate_ping_pong_kernels(
        out_root / "kernels",
        shard_dataset_slugs=list(args.shard_slug),
        max_hours=args.max_hours,
        init_max_hours=args.init_max_hours,
        train_stage=args.train_stage,
        train_steps=args.train_steps,
        eval_regime=args.eval_regime,
        stage3_shard_slug=args.stage3_shard_slug,
        eval_shard_slug=args.eval_shard_slug,
        stage3_n_segments=args.stage3_n_segments,
        stage3_seq_len=args.stage3_seq_len,
        train_shard_slug=args.train_shard_slug,
        train_events_relpath=args.train_events_relpath,
    )
    print(f"Пакет Kaggle сгенерирован в: {out_root}")
    return 0


def _cmd_autopilot_step(args: argparse.Namespace) -> int:
    """Выполняет подкоманду ``medaittt autopilot-step`` (строго stdlib)."""
    orch = AutopilotOrchestrator(
        state_path=Path(args.state),
        kernels_dir=Path(args.kernels_dir),
        kaggle_username=args.username,
        dry_run=not args.execute,
    )
    if args.action == "deploy-code" and args.wheel is not None:
        wheel_path = Path(args.wheel)
        slug = args.dataset_slug or f"{args.username}/medaittt-code"
        if args.execute:
            wait_for_dataset_file_size(
                orch.cli_runner,
                dataset_slug=slug,
                filename=wheel_path.name,
                expected_bytes=wheel_path.stat().st_size,
            )
    result = orch.step(
        action=args.action,
        remaining_gpu_hours=args.remaining_hours,
        slot_override=args.slot,
        target_stage=args.target_stage,
    )
    payload = {
        "action": result.action,
        "status": result.state.status,
        "planned_hours": result.planned_hours,
        "planned_commands": result.planned_commands,
        "should_open_issue": result.should_open_issue,
        "message": result.message,
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Строит парсер аргументов командной строки ``medaittt`` без тяжёлых импортов."""
    parser = argparse.ArgumentParser(prog="medaittt", description="CLI ядра MedAITTT (Очередь 1).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_shard = sub.add_parser("shard", help="Компилирует датасет или синтетику в ShardFormat v1.")
    p_shard.add_argument("--synthetic", action="store_true", help="Использовать SyntheticBifurcationAdapter.")
    p_shard.add_argument("--dataset", default="synthetic_bifurcation", help="Идентификатор адаптера датасета.")
    p_shard.add_argument(
        "--dataset-id",
        default=None,
        help="Явный dataset_id для универсального адаптера wearable_pretrain (по умолчанию 'wearable_pretrain').",
    )
    p_shard.add_argument("--input-dir", default=None, help="Путь к исходному датасету (не нужен для --synthetic).")
    p_shard.add_argument("--out-dir", required=True, help="Целевая директория шарда.")
    p_shard.add_argument("--n-subjects", type=int, default=20)
    p_shard.add_argument("--n-tokens", type=int, default=400)
    p_shard.add_argument("--cal-tokens", type=int, default=120)
    p_shard.add_argument("--dt-sec", type=float, default=60.0)
    p_shard.add_argument("--seed", type=int, default=0)
    p_shard.add_argument("--no-events", action="store_true")
    p_shard.set_defaults(func=_cmd_shard)

    p_dl = sub.add_parser("download", help="Скачивает Open Access датасет и компилирует в ShardFormat v1.")
    p_dl.add_argument("--list", action="store_true", help="Показать список доступных датасетов и бандлов.")
    p_dl.add_argument("--dataset", default=None, help="Ключ датасета (tolife_copd, vitaldb, wildppg, bidmc, ...).")
    p_dl.add_argument(
        "--bundle",
        choices=("local_instant", "tier0_wearables", "tier0_maxi"),
        default=None,
        help="Пакетная загрузка согласованного набора шардов.",
    )
    p_dl.add_argument("--out-dir", default=None, help="Целевая директория шарда (или корень бандла).")
    p_dl.add_argument("--raw-cache-dir", default=None, help="Каталог кэша скачанных сырых файлов.")
    p_dl.add_argument("--keep-raw", action="store_true", help="Не удалять промежуточные распакованные таблицы.")
    p_dl.add_argument("--max-subjects", type=int, default=None, help="Ограничение числа субъектов/операций.")
    p_dl.add_argument("--dt-sec", type=float, default=None, help="Переопределение шага биннинга в секундах.")
    p_dl.add_argument("--no-events", action="store_true", help="Не записывать events.parquet.")
    p_dl.add_argument("--no-waves", action="store_true", help="Не сохранять сырые волны waves.fp16.bin (WildPPG/VitalDB).")
    p_dl.add_argument("--workers", type=int, default=8, help="Число потоков загрузки треков VitalDB.")
    p_dl.add_argument("--metadata-csv", default=None, help="Опциональный CSV с symptom_onset для stanford_covid.")
    p_dl.set_defaults(func=_cmd_download)

    p_train = sub.add_parser("train-session", help="Запускает сессию обучения Этапа 1 или 2.")
    p_train.add_argument("--shard-dir", action="append", required=True, help="Директория шарда (можно повторять).")
    p_train.add_argument("--work-dir", required=True, help="Директория checkpoint.pt, session.json и metrics.jsonl.")
    p_train.add_argument("--preset", choices=("tiny", "base_12m"), default="tiny")
    p_train.add_argument("--stage", type=int, choices=(1, 2), default=1)
    p_train.add_argument("--steps", type=int, default=4)
    p_train.add_argument("--max-steps", type=int, default=None)
    p_train.add_argument("--batch-size", type=int, default=2)
    p_train.add_argument("--seq-len", type=int, default=32)
    p_train.add_argument("--cal-len", type=int, default=16)
    p_train.add_argument("--eval-len", type=int, default=16)
    p_train.add_argument("--gap-steps", type=int, default=4)
    p_train.add_argument("--k-inner", type=int, default=2)
    p_train.add_argument("--lr", type=float, default=3e-4)
    p_train.add_argument("--weight-decay", type=float, default=1e-2)
    p_train.add_argument("--grad-clip-norm", type=float, default=1.0)
    p_train.add_argument("--mask-channel-prob", type=float, default=0.3)
    p_train.add_argument("--modality-dropout-p", type=float, default=0.5)
    p_train.add_argument("--lambda-vic", type=float, default=1.0)
    p_train.add_argument("--lambda-aux", type=float, default=0.5)
    p_train.add_argument("--beta-fisher", type=float, default=0.0)
    p_train.add_argument("--gamma-ewc", type=float, default=0.0)
    p_train.add_argument("--max-frob-radius", type=_parse_optional_positive_float, default=1.0)
    p_train.add_argument("--init-eta-cal", type=float, default=0.05)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--max-hours", type=float, default=10.75)
    p_train.add_argument("--checkpoint-every", type=int, default=2)
    p_train.add_argument("--split", default="pretrain_train")
    p_train.add_argument("--init-from", default=None)
    p_train.add_argument("--fisher-from", default=None)
    p_train.add_argument("--cpu", action="store_true")
    p_train.add_argument(
        "--nproc",
        default="auto",
        help="Число параллельных процессов DDP ('auto' задействует все доступные GPU) или целое число >= 1.",
    )
    p_train.add_argument(
        "--dist-backend",
        choices=("auto", "nccl", "gloo"),
        default="auto",
        help="Бэкенд torch.distributed (auto -> nccl на CUDA, gloo на CPU).",
    )
    p_train.add_argument(
        "--log-every",
        type=int,
        default=10,
        help="Интервал живого вывода метрик в stdout в шагах (0 — отключить).",
    )
    p_train.set_defaults(func=_cmd_train_session)

    p_cal = sub.add_parser("calibrate-stage3", help="Выполняет калибровку SVD, Fisher F0 и Engram.")
    p_cal.add_argument("--shard-dir", action="append", required=True)
    p_cal.add_argument("--checkpoint", required=True)
    p_cal.add_argument("--out", required=True)
    p_cal.add_argument("--preset", choices=("tiny", "base_12m"), default="tiny")
    p_cal.add_argument("--split", default="pretrain_val")
    p_cal.add_argument("--n-segments", type=int, default=4)
    p_cal.add_argument("--seq-len", type=int, default=32)
    p_cal.add_argument("--seed", type=int, default=0)
    p_cal.add_argument("--cpu", action="store_true")
    p_cal.set_defaults(func=_cmd_calibrate_stage3)

    p_eval = sub.add_parser("eval-benchmark", help="Запускает бенчмарк 7 конфигураций и ранг-скан.")
    p_eval.add_argument("--shard-dir", required=True)
    p_eval.add_argument("--events", default=None)
    p_eval.add_argument("--checkpoint", required=True)
    p_eval.add_argument("--stage3", required=True)
    p_eval.add_argument("--jepa-only-checkpoint", default=None)
    p_eval.add_argument("--jepa-only-stage3", default=None)
    p_eval.add_argument("--out-dir", required=True)
    p_eval.add_argument("--preset", choices=("tiny", "base_12m"), default="tiny")
    p_eval.add_argument("--regime", choices=_REGIME_CHOICES, default="intraop_fast")
    p_eval.add_argument("--clinical-rule", choices=("auto", "news2", "nightsignal"), default="auto")
    p_eval.add_argument("--rank-scan", default="1,2,4,8,16")
    p_eval.add_argument("--train-shard-dir", default=None)
    p_eval.add_argument("--train-events", default=None)
    p_eval.add_argument("--monitor-n-cal-steps", type=int, default=3)
    p_eval.set_defaults(func=_cmd_eval_benchmark)

    p_kmake = sub.add_parser("kaggle-make", help="Генерирует пакеты кода, CPU-шардинга и GPU Ping-Pong.")
    p_kmake.add_argument("--username", required=True)
    p_kmake.add_argument("--out-dir", required=True)
    p_kmake.add_argument("--wheel", default=None)
    p_kmake.add_argument("--shard-slug", action="append", default=[])
    p_kmake.add_argument("--max-hours", type=float, default=10.75)
    p_kmake.add_argument("--init-max-hours", type=float, default=0.5)
    p_kmake.add_argument("--train-stage", type=int, choices=(1, 2), default=1)
    p_kmake.add_argument("--train-steps", type=int, default=10000)
    p_kmake.add_argument("--eval-regime", choices=_REGIME_CHOICES, default="intraop_fast")
    p_kmake.add_argument("--stage3-shard-slug", default=None)
    p_kmake.add_argument("--eval-shard-slug", default=None)
    p_kmake.add_argument("--stage3-n-segments", type=int, default=10000)
    p_kmake.add_argument("--stage3-seq-len", type=int, default=1024)
    p_kmake.add_argument("--train-shard-slug", default=None)
    p_kmake.add_argument("--train-events-relpath", default=None)
    p_kmake.add_argument("--private-sharding", action="store_true")
    p_kmake.set_defaults(func=_cmd_kaggle_make)

    p_auto = sub.add_parser("autopilot-step", help="Выполняет один такт AutopilotOrchestrator.")
    p_auto.add_argument("--state", required=True)
    p_auto.add_argument("--kernels-dir", required=True)
    p_auto.add_argument("--username", required=True)
    p_auto.add_argument("--action", choices=("step", "continue", "pause", "deploy-code"), default="step")
    p_auto.add_argument("--remaining-hours", type=float, default=None)
    p_auto.add_argument("--slot", default=None, help="Явный выбор слота при continue.")
    p_auto.add_argument("--target-stage", type=int, choices=(1, 2), default=None, help="Целевой этап для перехода 1 -> 2.")
    p_auto.add_argument("--execute", action="store_true", help="Отключает режим dry_run по умолчанию.")
    p_auto.add_argument("--wheel", default=None)
    p_auto.add_argument("--dataset-slug", default=None)
    p_auto.set_defaults(func=_cmd_autopilot_step)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа консольной утилиты ``medaittt``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

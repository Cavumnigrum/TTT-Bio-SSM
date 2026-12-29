"""Реестр Open Access датасетов и оркестратор автоскачивания в ``ShardFormat v1``."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from medaittt.shards.adapters import (
    BigIdeasGlycemicAdapter,
    CinC2019Adapter,
    PerHeartAdapter,
    StanfordCovidAdapter,
    TolifeCopdAdapter,
    VitalDBAdapter,
    WearablePretrainAdapter,
    compile_adapter_to_shard,
)
from medaittt.shards.download.converters import (
    BidmcWaveAdapter,
    StanfordPhase2StreamingAdapter,
    VitalDBWaveAdapter,
    WildPPGWaveAdapter,
    convert_big_ideas_files,
    convert_perheart_archives,
    convert_sleep_edfx_files,
    convert_stanford_covid_zip,
    convert_tolife_zip,
    download_bidmc_files,
    fetch_and_convert_vitaldb,
    prepare_cinc2019_psv,
)
from medaittt.shards.download.transport import (
    BytesFetchFn,
    UrlDownloadFn,
    download_https_file,
    fetch_https_bytes,
)


@dataclass(frozen=True)
class DownloadDatasetSpec:
    """Описание одного поддерживаемого Open Access источника автозагрузки."""

    key: str
    tier: str
    approx_size: str
    license_name: str
    works_with_shifted_clock: bool
    description: str
    default_max_subjects: int | None = None


DATASET_REGISTRY: dict[str, DownloadDatasetSpec] = {
    "tolife_copd": DownloadDatasetSpec(
        key="tolife_copd",
        tier="tier3b",
        approx_size="1.4 MB",
        license_name="CC-BY-4.0",
        works_with_shifted_clock=True,
        description="EU HORIZON TOLIFE COPD v2.0 (суточные индексы и реестр обострений, Zenodo)",
    ),
    "vitaldb": DownloadDatasetSpec(
        key="vitaldb",
        tier="tier1",
        approx_size="~1-2 MB/case",
        license_name="CC-BY-NC-SA-4.0",
        works_with_shifted_clock=True,
        description="VitalDB (параллельный gzip REST, волны SNUADC 500->32 Гц без ART, скрытый ART_MBP)",
        default_max_subjects=200,
    ),
    "wildppg": DownloadDatasetSpec(
        key="wildppg",
        tier="tier0",
        approx_size="603 MB",
        license_name="CC-BY-NC-SA-4.0",
        works_with_shifted_clock=True,
        description="WildPPG ETH Zürich (4 PPG 25->32 Гц + 4 IMU + 4 Temp + высота, 16 участников, 216 ч)",
    ),
    "stanford_covid": DownloadDatasetSpec(
        key="stanford_covid",
        tier="tier3a",
        approx_size="361 MB",
        license_name="CC-BY-4.0",
        works_with_shifted_clock=True,
        description="Stanford COVID-19 Wearables Phase 1 (Google Cloud Storage)",
    ),
    "stanford_covid_phase2": DownloadDatasetSpec(
        key="stanford_covid_phase2",
        tier="tier0",
        approx_size="5.2 GB",
        license_name="CC-BY-4.0",
        works_with_shifted_clock=True,
        description="Stanford COVID-19 Phase 2 (потоково >1000 участников Fitbit/Apple Watch без распаковки 30 ГБ)",
    ),
    "perheart": DownloadDatasetSpec(
        key="perheart",
        tier="tier3c",
        approx_size="4.3 GB",
        license_name="CC-BY-4.0",
        works_with_shifted_clock=True,
        description="PerHeart Pilot (Zenodo 17459937: medical.zip + wrist.zip)",
    ),
    "cinc2019": DownloadDatasetSpec(
        key="cinc2019",
        tier="tier2a",
        approx_size="45 MB",
        license_name="CC-BY-4.0",
        works_with_shifted_clock=False,
        description="PhysioNet/CinC 2019 Sepsis (.psv, строго 7 витальных каналов без лаб.)",
        default_max_subjects=50,
    ),
    "bidmc": DownloadDatasetSpec(
        key="bidmc",
        tier="tier0",
        approx_size="~4 MB/rec",
        license_name="ODC-By-1.0",
        works_with_shifted_clock=False,
        description="PhysioNet BIDMC PPG & Respiration (нумерики 1 Гц + реальные волны 125->32 Гц)",
        default_max_subjects=20,
    ),
    "sleep_edfx": DownloadDatasetSpec(
        key="sleep_edfx",
        tier="tier0",
        approx_size="~50 MB/rec",
        license_name="ODC-By-1.0",
        works_with_shifted_clock=False,
        description="PhysioNet Sleep-EDF Expanded (полисомнография .edf)",
        default_max_subjects=10,
    ),
    "big_ideas_glycemic": DownloadDatasetSpec(
        key="big_ideas_glycemic",
        tier="tier3e",
        approx_size="~290 MB/subj",
        license_name="CC-BY-4.0",
        works_with_shifted_clock=False,
        description="BIG IDEAs Lab Glycemic Variability (Empatica E4 + скрытый Dexcom CGM)",
        default_max_subjects=4,
    ),
}

BUNDLE_REGISTRY: dict[str, tuple[tuple[str, str, bool, int | None], ...]] = {
    # Формат кортежа: (имя_подпапки, dataset_key, write_events, max_subjects).
    "local_instant": (
        ("tolife_copd", "tolife_copd", True, None),
        ("vitaldb_tier0", "vitaldb", False, 20),
        ("vitaldb_eval", "vitaldb", True, 20),
    ),
    "tier0_wearables": (
        ("wildppg", "wildppg", False, None),
        ("stanford_covid", "stanford_covid", False, None),
    ),
    "tier0_maxi": (
        ("wildppg", "wildppg", False, None),
        ("vitaldb_pretrain", "vitaldb", False, 300),
        ("stanford_covid", "stanford_covid", False, None),
    ),
}

_WILDPPG_MAT_URL: str = "https://huggingface.co/datasets/eth-siplab/WildPPG/resolve/main/WildPPG.mat"
_TOLIFE_ZIP_URL: str = "https://zenodo.org/api/records/23263785/files/index.zip/content"
_STANFORD_PHASE1_URL: str = (
    "https://storage.googleapis.com/gbsc-gcp-project-ipop_public/COVID-19/COVID-19-Wearables.zip"
)
_STANFORD_PHASE2_URL: str = (
    "https://storage.googleapis.com/gbsc-gcp-project-ipop_public/COVID-19-Phase2/COVID-19-Phase2-Wearables.zip"
)
_PERHEART_MEDICAL_URL: str = "https://zenodo.org/api/records/17459937/files/medical.zip/content"
_PERHEART_WRIST_URL: str = "https://zenodo.org/api/records/17459937/files/wrist.zip/content"


def format_dataset_catalog() -> str:
    """Форматирует таблицу доступных датасетов и бандлов для ``medaittt download --list``."""
    lines = [
        "Доступные Open Access датасеты (medaittt download --dataset <key> --out-dir <dir>):",
        f"{'Ключ':<20} {'Tier':<8} {'Размер':<14} {'Часы ПК OK':<11} Описание",
        "-" * 96,
    ]
    for spec in DATASET_REGISTRY.values():
        clock_flag = "да" if spec.works_with_shifted_clock else "нет (SSL)"
        lines.append(f"{spec.key:<20} {spec.tier:<8} {spec.approx_size:<14} {clock_flag:<11} {spec.description}")
    lines.append("")
    lines.append("Бандлы (--bundle <name> --out-dir <root_dir>):")
    for bundle_name, entries in BUNDLE_REGISTRY.items():
        summary = ", ".join(f"{sub}({key}, events={ev})" for sub, key, ev, _ in entries)
        lines.append(f"  {bundle_name:<18} -> {summary}")
    return "\n".join(lines)


def _check_manifest_no_bom(shard_dir: Path) -> None:
    """Гарантирует, что сгенерированный ``manifest.json`` записан строго без UTF-8 BOM."""
    manifest_path = shard_dir / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"После компиляции отсутствует manifest.json в {shard_dir}")
    prefix = manifest_path.read_bytes()[:3]
    if prefix == b"\xef\xbb\xbf":
        raise ValueError(f"Обнаружен недопустимый UTF-8 BOM в {manifest_path}")
    _ = json.loads(manifest_path.read_text(encoding="utf-8"))


def download_and_compile_dataset(
    dataset_key: str,
    out_dir: Path,
    *,
    raw_cache_dir: Path | None = None,
    keep_raw: bool = False,
    max_subjects: int | None = None,
    dt_sec: float | None = None,
    write_events: bool = True,
    metadata_csv: Path | None = None,
    include_waves: bool = True,
    max_workers: int = 8,
    download_fn: UrlDownloadFn | None = None,
    fetch_bytes_fn: BytesFetchFn | None = None,
) -> Path:
    """Скачивает Open Access датасет, конвертирует сырые форматы и компилирует ``ShardFormat v1``.

    Args:
        dataset_key: Ключ из ``DATASET_REGISTRY``.
        out_dir: Целевая директория готового бинарного шарда.
        raw_cache_dir: Каталог для временного хранения скачанных архивов и промежуточных таблиц.
        keep_raw: Если ``False`` (по умолчанию), удаляет промежуточные файлы после компиляции.
        max_subjects: Переопределение числа загружаемых субъектов/операций.
        dt_sec: Необязательный шаг биннинга в секундах.
        write_events: Записывать ли изолированный ``events.parquet``.
        metadata_csv: Опциональный CSV с ``symptom_onset`` для ``stanford_covid``.
        include_waves: Сохранять ли сырые волны ``waves.fp16.bin`` (``WildPPG`` и ``VitalDB``).
        max_workers: Число потоков параллельной подкачки треков ``VitalDB``.
        download_fn: Подмена потокового скачивания файлов для локальных тестов.
        fetch_bytes_fn: Подмена загрузки байтов для локальных тестов.

    Returns:
        Путь к скомпилированной директории шарда ``out_dir``.
    """
    if dataset_key not in DATASET_REGISTRY:
        raise ValueError(
            f"Неизвестный датасет {dataset_key!r}. Доступны: {sorted(DATASET_REGISTRY)}"
        )
    spec = DATASET_REGISTRY[dataset_key]
    eff_max = spec.default_max_subjects if max_subjects is None else max_subjects
    dl: UrlDownloadFn = download_https_file if download_fn is None else download_fn
    fb: BytesFetchFn = fetch_https_bytes if fetch_bytes_fn is None else fetch_bytes_fn

    out_path = Path(out_dir)
    cache_root = out_path.parent / "_raw_cache" / dataset_key if raw_cache_dir is None else Path(raw_cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    tabular_dir = cache_root / "tabular"
    adapter: object

    if dataset_key == "tolife_copd":
        zip_path = dl(_TOLIFE_ZIP_URL, cache_root / "index.zip")
        convert_tolife_zip(zip_path, tabular_dir, max_subjects=eff_max)
        adapter = TolifeCopdAdapter(tabular_dir, dt_target_sec=dt_sec)
    elif dataset_key == "vitaldb":
        n_cases = 200 if eff_max is None else eff_max
        # Очищаем только скомпилированные таблицы, сохраняя кэш скачанных треков api/tracks/.
        if tabular_dir.exists():
            shutil.rmtree(tabular_dir, ignore_errors=True)
        fetch_and_convert_vitaldb(
            cache_root / "api",
            tabular_dir,
            fetch_bytes_fn=fb,
            max_subjects=n_cases,
            include_waves=include_waves,
            max_workers=max_workers,
        )
        adapter = VitalDBWaveAdapter(tabular_dir, dt_target_sec=30.0 if dt_sec is None else dt_sec)
    elif dataset_key == "wildppg":
        mat_path = dl(_WILDPPG_MAT_URL, cache_root / "WildPPG.mat")
        adapter = WildPPGWaveAdapter(
            mat_path,
            max_subjects=eff_max,
            dt_target_sec=dt_sec,
            include_waves=include_waves,
        )
    elif dataset_key == "stanford_covid":
        zip_path = dl(_STANFORD_PHASE1_URL, cache_root / "COVID-19-Wearables.zip")
        convert_stanford_covid_zip(
            zip_path,
            tabular_dir,
            metadata_csv=metadata_csv,
            max_subjects=eff_max,
            bin_dt_sec=300.0 if dt_sec is None else dt_sec,
        )
        # Всегда сохраняем RHR/Steps/Sleep в u_exo; события подавляет флаг write_events.
        adapter = StanfordCovidAdapter(tabular_dir, dt_target_sec=dt_sec)
    elif dataset_key == "stanford_covid_phase2":
        zip_path = dl(_STANFORD_PHASE2_URL, cache_root / "COVID-19-Phase2-Wearables.zip")
        adapter = StanfordPhase2StreamingAdapter(
            zip_path,
            max_subjects=eff_max,
            bin_dt_sec=300.0 if dt_sec is None else dt_sec,
        )
    elif dataset_key == "perheart":
        med_zip = dl(_PERHEART_MEDICAL_URL, cache_root / "medical.zip")
        wrist_zip = dl(_PERHEART_WRIST_URL, cache_root / "wrist.zip")
        convert_perheart_archives(
            med_zip,
            wrist_zip,
            tabular_dir,
            max_subjects=eff_max,
            bin_dt_sec=300.0 if dt_sec is None else dt_sec,
        )
        adapter = PerHeartAdapter(tabular_dir, dt_target_sec=dt_sec)
    elif dataset_key == "cinc2019":
        n_subj = 50 if eff_max is None else eff_max
        prepare_cinc2019_psv(cache_root, tabular_dir, fetch_bytes_fn=fb, max_subjects=n_subj)
        adapter = CinC2019Adapter(tabular_dir, dt_target_sec=dt_sec)
    elif dataset_key == "bidmc":
        n_subj = 20 if eff_max is None else eff_max
        download_bidmc_files(tabular_dir, fetch_bytes_fn=fb, max_subjects=n_subj)
        adapter = BidmcWaveAdapter(tabular_dir, dt_sec=10.0 if dt_sec is None else dt_sec)
    elif dataset_key == "sleep_edfx":
        n_subj = 10 if eff_max is None else eff_max
        convert_sleep_edfx_files(
            cache_root / "edf",
            tabular_dir,
            download_fn=dl,
            fetch_bytes_fn=fb,
            max_subjects=n_subj,
            bin_dt_sec=30.0 if dt_sec is None else dt_sec,
        )
        adapter = WearablePretrainAdapter(tabular_dir, dataset_id="sleep_edfx", dt_target_sec=dt_sec)
    else:
        n_subj = 4 if eff_max is None else eff_max
        convert_big_ideas_files(
            cache_root / "big_ideas_raw",
            tabular_dir,
            download_fn=dl,
            max_subjects=n_subj,
            bin_dt_sec=300.0 if dt_sec is None else dt_sec,
        )
        adapter = BigIdeasGlycemicAdapter(tabular_dir, dt_target_sec=dt_sec)

    shard_dir = compile_adapter_to_shard(adapter, out_path, write_events=write_events)  # type: ignore[arg-type]
    _check_manifest_no_bom(shard_dir)
    if not keep_raw and tabular_dir.exists():
        # Освобождаем промежуточные распакованные таблицы, экономя 20 ГБ квоту /kaggle/working.
        shutil.rmtree(tabular_dir, ignore_errors=True)
    return shard_dir


def download_bundle(
    bundle_name: str,
    out_root_dir: Path,
    *,
    raw_cache_root: Path | None = None,
    keep_raw: bool = False,
    max_subjects: int | None = None,
    include_waves: bool = True,
    max_workers: int = 8,
    download_fn: UrlDownloadFn | None = None,
    fetch_bytes_fn: BytesFetchFn | None = None,
) -> dict[str, Path]:
    """Скачивает и компилирует именованный бандл датасетов без смешивания Tier 0 и eval."""
    if bundle_name not in BUNDLE_REGISTRY:
        raise ValueError(f"Неизвестный бандл {bundle_name!r}. Доступны: {sorted(BUNDLE_REGISTRY)}")
    root = Path(out_root_dir)
    results: dict[str, Path] = {}
    for sub_name, key, write_events, default_max in BUNDLE_REGISTRY[bundle_name]:
        sub_cache = None if raw_cache_root is None else Path(raw_cache_root) / key
        eff_max = default_max if max_subjects is None else max_subjects
        # Если в бандле один и тот же источник идёт и в tier0, и в eval, сохраняем raw-кэш для повторного чтения.
        keep_for_reuse = keep_raw or any(
            other_key == key and other_sub != sub_name
            for other_sub, other_key, _, _ in BUNDLE_REGISTRY[bundle_name]
        )
        results[sub_name] = download_and_compile_dataset(
            key,
            root / sub_name,
            raw_cache_dir=sub_cache,
            keep_raw=keep_for_reuse,
            max_subjects=eff_max,
            write_events=write_events,
            include_waves=include_waves,
            max_workers=max_workers,
            download_fn=download_fn,
            fetch_bytes_fn=fetch_bytes_fn,
        )
    return results

"""Подсистема безопасного HTTPS-скачивания и конвертации Open Access датасетов."""

from medaittt.shards.download.converters import (
    BidmcWaveAdapter,
    convert_big_ideas_files,
    convert_perheart_archives,
    convert_sleep_edfx_files,
    convert_stanford_covid_zip,
    convert_tolife_zip,
    convert_wildppg_mat,
    fetch_and_convert_vitaldb,
    prepare_cinc2019_psv,
    read_edf_signals,
)
from medaittt.shards.download.runner import (
    BUNDLE_REGISTRY,
    DATASET_REGISTRY,
    DownloadDatasetSpec,
    download_and_compile_dataset,
    download_bundle,
    format_dataset_catalog,
)
from medaittt.shards.download.transport import (
    BytesFetchFn,
    UrlDownloadFn,
    download_https_file,
    fetch_https_bytes,
    safe_extract_zip,
    validate_https_url,
)

__all__ = [
    "BUNDLE_REGISTRY",
    "DATASET_REGISTRY",
    "BidmcWaveAdapter",
    "BytesFetchFn",
    "DownloadDatasetSpec",
    "UrlDownloadFn",
    "convert_big_ideas_files",
    "convert_perheart_archives",
    "convert_sleep_edfx_files",
    "convert_stanford_covid_zip",
    "convert_tolife_zip",
    "convert_wildppg_mat",
    "download_and_compile_dataset",
    "download_bundle",
    "download_https_file",
    "fetch_and_convert_vitaldb",
    "fetch_https_bytes",
    "format_dataset_catalog",
    "prepare_cinc2019_psv",
    "read_edf_signals",
    "safe_extract_zip",
    "validate_https_url",
]

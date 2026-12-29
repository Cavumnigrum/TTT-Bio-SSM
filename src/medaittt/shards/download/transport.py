"""Безопасный HTTPS-транспорт с докачкой, SSL-диагностикой и защитой от Zip Slip."""

from __future__ import annotations

import os
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

UrlDownloadFn = Callable[[str, Path], Path]
BytesFetchFn = Callable[[str], bytes]

_RETRYABLE_HTTP_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_USER_AGENT: str = "MedAITTT-Downloader/0.1"
_CLOCK_SAFE_DATASETS: str = "wildppg, vitaldb, tolife_copd, stanford_covid, perheart"


def validate_https_url(url: str) -> None:
    """Проверяет, что URL использует строго схему ``https://`` и непустой хост.

    Args:
        url: Проверяемый адрес ресурса.

    Raises:
        ValueError: Если схема отлична от ``https`` или отсутствует хост.
    """
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise ValueError(f"Разрешено скачивание только по HTTPS с указанным хостом: {url!r}")
    if any(ch.isspace() or ord(ch) < 32 for ch in url):
        raise ValueError(f"URL содержит недопустимые управляющие или пробельные символы: {url!r}")


def _wrap_ssl_error(url: str, exc: BaseException) -> RuntimeError | None:
    """Формирует понятное сообщение при ошибке SSL-сертификата из-за сдвинутых часов ПК."""
    ssl_err: ssl.SSLCertVerificationError | None = None
    if isinstance(exc, ssl.SSLCertVerificationError):
        ssl_err = exc
    elif isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, ssl.SSLCertVerificationError):
        ssl_err = exc.reason

    if ssl_err is None:
        return None
    msg = str(ssl_err).lower()
    if "expired" in msg or "not yet valid" in msg or "certificate verify failed" in msg:
        return RuntimeError(
            f"Ошибка проверки SSL-сертификата для {url}: {ssl_err}. "
            "Проверьте системные часы Windows (Параметры -> Время и язык -> Синхронизировать сейчас): "
            "сдвиг даты ломает проверку 90-дневных сертификатов physionet.org и github.com. "
            "Альтернатива — запустить облачный CPU-ноутбук шардинга на Kaggle. "
            f"Без смены часов доступны: {_CLOCK_SAFE_DATASETS}."
        )
    return RuntimeError(f"Ошибка SSL при обращении к {url}: {ssl_err}")


def _open_https(
    url: str,
    timeout_sec: float,
    headers: dict[str, str] | None = None,
    opener: Callable[..., Any] | None = None,
) -> Any:
    """Открывает HTTPS-соединение со стандартной строгой проверкой SSL-контекста."""
    validate_https_url(url)
    req_headers = {"User-Agent": _USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    if opener is not None:
        return opener(req, timeout=timeout_sec)
    # Никогда не отключаем верификацию сертификатов.
    context = ssl.create_default_context()
    return urllib.request.urlopen(req, timeout=timeout_sec, context=context)


def _stream_response_to_part(
    resp: Any,
    part_path: Path,
    *,
    append: bool,
    chunk_size: int,
) -> None:
    """Потоково записывает тело HTTP-ответа в ``.part`` файл с ``fsync``."""
    mode = "ab" if append else "wb"
    with part_path.open(mode) as handle:
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            handle.write(chunk)
        handle.flush()
        os.fsync(handle.fileno())


def download_https_file(
    url: str,
    dest_path: Path,
    *,
    timeout_sec: float = 30.0,
    max_retries: int = 3,
    chunk_size: int = 1024 * 1024,
    opener: Callable[..., Any] | None = None,
) -> Path:
    """Скачивает файл по HTTPS атомарно с поддержкой идемпотентного кэша и докачки ``Range``.

    Args:
        url: Прямой HTTPS-адрес файла.
        dest_path: Целевой путь на диске.
        timeout_sec: Таймаут сетевой операции в секундах.
        max_retries: Максимальное число попыток при временных сбоях сети/сервера.
        chunk_size: Размер потокового буфера в байтах.
        opener: Необязательная подмена ``urlopen`` исключительно для тестов границы.

    Returns:
        Путь к полностью скачанному файлу ``dest_path``.

    Raises:
        ValueError: Если URL не использует схему ``https://``.
        RuntimeError: При ошибке SSL-сертификата или исчерпании попыток.
    """
    validate_https_url(url)
    target = Path(dest_path)
    if target.is_file() and target.stat().st_size > 0:
        return target
    if max_retries < 1:
        raise ValueError(f"max_retries должен быть >= 1, получено: {max_retries}.")

    target.parent.mkdir(parents=True, exist_ok=True)
    part_path = target.with_name(f"{target.name}.part")
    last_exc: BaseException | None = None

    for attempt in range(max_retries):
        offset = part_path.stat().st_size if part_path.is_file() else 0
        headers = {"Range": f"bytes={offset}-"} if offset > 0 else {}
        try:
            with _open_https(url, timeout_sec, headers=headers, opener=opener) as resp:
                status = getattr(resp, "status", 200)
                append = offset > 0 and status == 206
                _stream_response_to_part(resp, part_path, append=append, chunk_size=chunk_size)
            os.replace(part_path, target)
            return target
        except urllib.error.HTTPError as exc:
            wrapped = _wrap_ssl_error(url, exc)
            if wrapped is not None:
                raise wrapped from exc
            last_exc = exc
            if exc.code not in _RETRYABLE_HTTP_CODES or attempt + 1 >= max_retries:
                raise RuntimeError(f"HTTP {exc.code} при скачивании {url}: {exc.reason}") from exc
        except (ssl.SSLCertVerificationError, urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            wrapped = _wrap_ssl_error(url, exc)
            if wrapped is not None:
                raise wrapped from exc
            last_exc = exc
            if attempt + 1 >= max_retries:
                break
        time.sleep(min(2.0**attempt, 4.0))

    raise RuntimeError(f"Не удалось скачать {url} за {max_retries} попытки: {last_exc}") from last_exc


def fetch_https_bytes(
    url: str,
    *,
    timeout_sec: float = 30.0,
    max_retries: int = 3,
    opener: Callable[..., Any] | None = None,
) -> bytes:
    """Загружает небольшой индексный или API-объект по HTTPS целиком в память.

    Args:
        url: Прямой HTTPS-адрес объекта.
        timeout_sec: Таймаут запроса в секундах.
        max_retries: Число попыток при временных сбоях.
        opener: Необязательная подмена ``urlopen`` для локальных тестов.

    Returns:
        Содержимое ответа в байтах.
    """
    validate_https_url(url)
    if max_retries < 1:
        raise ValueError(f"max_retries должен быть >= 1, получено: {max_retries}.")
    last_exc: BaseException | None = None

    for attempt in range(max_retries):
        try:
            with _open_https(url, timeout_sec, opener=opener) as resp:
                return bytes(resp.read())
        except urllib.error.HTTPError as exc:
            wrapped = _wrap_ssl_error(url, exc)
            if wrapped is not None:
                raise wrapped from exc
            last_exc = exc
            if exc.code not in _RETRYABLE_HTTP_CODES or attempt + 1 >= max_retries:
                raise RuntimeError(f"HTTP {exc.code} при чтении {url}: {exc.reason}") from exc
        except (ssl.SSLCertVerificationError, urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            wrapped = _wrap_ssl_error(url, exc)
            if wrapped is not None:
                raise wrapped from exc
            last_exc = exc
            if attempt + 1 >= max_retries:
                break
        time.sleep(min(2.0**attempt, 4.0))

    raise RuntimeError(f"Не удалось загрузить {url} за {max_retries} попытки: {last_exc}") from last_exc


def _validate_zip_member_path(raw_name: str, dest_resolved: Path) -> Path:
    """Проверяет имя элемента ZIP-архива на Zip Slip и возвращает безопасный путь."""
    if "\x00" in raw_name or ":" in raw_name:
        raise ValueError(f"Небезопасное имя элемента архива: {raw_name!r}")
    normalized = raw_name.replace("\\", "/")
    if normalized.startswith("/"):
        raise ValueError(f"Абсолютный путь внутри архива запрещён: {raw_name!r}")
    posix_path = PurePosixPath(normalized)
    if ".." in posix_path.parts:
        raise ValueError(f"Обнаружен выход за каталог (Zip Slip) в архиве: {raw_name!r}")
    candidate = (dest_resolved / Path(*posix_path.parts)).resolve()
    if not candidate.is_relative_to(dest_resolved):
        raise ValueError(f"Путь элемента архива выходит за {dest_resolved}: {raw_name!r}")
    return candidate


def safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    *,
    allow_extensions: tuple[str, ...] | None = None,
) -> list[Path]:
    """Безопасно и потоково распаковывает ZIP-архив с защитой от Zip Slip и симлинков.

    Args:
        zip_path: Путь к ZIP-архиву.
        dest_dir: Целевая директория распаковки.
        allow_extensions: Необязательный фильтр расширений в нижнем регистре (например, ``(".csv",)``).

    Returns:
        Список путей ко всем извлечённым файлам.

    Raises:
        ValueError: При обнаружении небезопасного пути (Zip Slip) или симлинка.
    """
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()
    ext_filter = None if allow_extensions is None else {ext.lower() for ext in allow_extensions}
    extracted: list[Path] = []

    with zipfile.ZipFile(zip_path, mode="r") as archive:
        for info in archive.infolist():
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f"Символическая ссылка в архиве запрещена: {info.filename!r}")
            target = _validate_zip_member_path(info.filename, dest_resolved)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if ext_filter is not None and target.suffix.lower() not in ext_filter:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info, mode="r") as src, target.open("wb") as dst:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
            extracted.append(target)
    return extracted

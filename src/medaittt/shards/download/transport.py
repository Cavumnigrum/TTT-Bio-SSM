"""Безопасный HTTPS-транспорт с докачкой, SSL-диагностикой и защитой от Zip Slip."""

from __future__ import annotations

import json
import os
import re
import ssl
import sys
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
_CONTENT_RANGE_TOTAL_RE: re.Pattern[str] = re.compile(r"bytes\s+(?:\d+-\d+|\*)/(\d+)", re.IGNORECASE)
_PROGRESS_INTERVAL_SEC: float = 0.5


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
            "Возможные причины: сдвиг системных часов Windows, локальный прокси "
            "либо истёкший сертификат на стороне сервера (physionet.org и т.п.). "
            "Проверьте дату/время (Параметры -> Время и язык -> Синхронизировать сейчас) "
            "либо запустите облачный CPU-ноутбук шардинга на Kaggle. "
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


def _complete_marker_path(target: Path) -> Path:
    """Возвращает путь к маркеру полностью завершённой загрузки рядом с файлом."""
    return target.with_name(f"{target.name}.complete.json")


def _is_complete_cached(target: Path) -> bool:
    """Проверяет, что файл полностью докачан и соответствует размеру из маркера."""
    marker = _complete_marker_path(target)
    if not target.is_file() or not marker.is_file():
        return False
    size_bytes = target.stat().st_size
    if size_bytes <= 0:
        return False
    try:
        meta = json.loads(marker.read_text(encoding="utf-8"))
        return int(meta.get("size_bytes", -1)) == size_bytes
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return False


def _write_complete_marker(target: Path, url: str, size_bytes: int) -> None:
    """Атомарно записывает ``.complete.json`` в UTF-8 без BOM после полной загрузки."""
    marker = _complete_marker_path(target)
    tmp_marker = marker.with_name(f"{marker.name}.tmp")
    payload = json.dumps({"url": url, "size_bytes": int(size_bytes)}, indent=2, ensure_ascii=False) + "\n"
    try:
        with tmp_marker.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_marker, marker)
    except BaseException:
        tmp_marker.unlink(missing_ok=True)
        raise


def _header_get(headers: Any, name: str) -> str | None:
    """Регистронезависимо читает заголовок ответа из mapping/HTTPMessage."""
    if headers is None:
        return None
    val = headers.get(name)
    if val is not None:
        return str(val)
    if hasattr(headers, "items"):
        target_low = name.lower()
        for k, v in headers.items():
            if str(k).lower() == target_low:
                return str(v)
    return None


def _parse_content_range_total(raw_range: str | None) -> int | None:
    """Извлекает полный размер объекта из заголовка ``Content-Range``."""
    if not raw_range:
        return None
    match = _CONTENT_RANGE_TOTAL_RE.search(raw_range)
    return int(match.group(1)) if match is not None else None


def _parse_expected_sizes(
    headers: Any,
    status: int,
    offset: int,
) -> tuple[int | None, int | None]:
    """Возвращает ``(expected_stream_bytes, expected_total_bytes)`` по заголовкам ответа."""
    raw_len = _header_get(headers, "Content-Length")
    stream_bytes: int | None = None
    if raw_len is not None:
        try:
            parsed_len = int(raw_len.strip())
            if parsed_len >= 0:
                stream_bytes = parsed_len
        except ValueError:
            stream_bytes = None

    total_bytes = _parse_content_range_total(_header_get(headers, "Content-Range"))
    if status == 200 and stream_bytes is not None:
        total_bytes = stream_bytes
    elif status == 206:
        if total_bytes is None and stream_bytes is not None:
            total_bytes = offset + stream_bytes
        elif stream_bytes is None and total_bytes is not None:
            stream_bytes = max(0, total_bytes - offset)
    return stream_bytes, total_bytes


def _print_progress(name: str, current_bytes: int, total_bytes: int | None, *, final: bool = False) -> None:
    """Печатает компактный однострочный прогресс скачивания в ``stderr``."""
    cur_mb = current_bytes / (1024.0 * 1024.0)
    if total_bytes is not None and total_bytes > 0:
        tot_mb = total_bytes / (1024.0 * 1024.0)
        pct = min(100.0, 100.0 * current_bytes / total_bytes)
        line = f"\r[download] {name}: {cur_mb:.1f} / {tot_mb:.1f} MB ({pct:.1f}%)"
    else:
        line = f"\r[download] {name}: {cur_mb:.1f} MB"
    sys.stderr.write(line + ("\n" if final else ""))
    sys.stderr.flush()


def _stream_response_to_part(
    resp: Any,
    part_path: Path,
    *,
    append: bool,
    chunk_size: int,
    initial_offset: int,
    total_bytes: int | None,
    show_progress: bool,
) -> int:
    """Потоково записывает тело HTTP-ответа в ``.part`` файл с ``fsync`` и возвращает число байт."""
    mode = "ab" if append else "wb"
    bytes_read = 0
    base_offset = initial_offset if append else 0
    last_report = 0.0
    display_name = part_path.name[:-5] if part_path.name.endswith(".part") else part_path.name
    with part_path.open(mode) as handle:
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            handle.write(chunk)
            bytes_read += len(chunk)
            if show_progress:
                now = time.monotonic()
                if now - last_report >= _PROGRESS_INTERVAL_SEC:
                    _print_progress(display_name, base_offset + bytes_read, total_bytes)
                    last_report = now
        handle.flush()
        os.fsync(handle.fileno())
    if show_progress and bytes_read > 0:
        _print_progress(display_name, base_offset + bytes_read, total_bytes)
    return bytes_read


def _probe_remote_total_bytes(
    url: str,
    timeout_sec: float,
    opener: Callable[..., Any] | None,
) -> int | None:
    """Уточняет полный размер объекта через минимальный зонд ``Range: bytes=0-0``."""
    try:
        with _open_https(url, timeout_sec, headers={"Range": "bytes=0-0"}, opener=opener) as resp:
            status = int(getattr(resp, "status", 200))
            headers = getattr(resp, "headers", None)
            _ = resp.read(1)
            total = _parse_content_range_total(_header_get(headers, "Content-Range"))
            if total is not None:
                return total
            if status == 200:
                raw_len = _header_get(headers, "Content-Length")
                if raw_len is not None:
                    try:
                        parsed = int(raw_len.strip())
                        return parsed if parsed >= 0 else None
                    except ValueError:
                        return None
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
        return None
    return None


def _handle_range_416(
    exc: urllib.error.HTTPError,
    part_path: Path,
    target: Path,
    url: str,
    offset: int,
    timeout_sec: float,
    opener: Callable[..., Any] | None,
) -> str:
    """Обрабатывает HTTP 416 (включая Zenodo без ``Content-Range``): ``done`` или ``restart``."""
    total_bytes = _parse_content_range_total(_header_get(exc.headers, "Content-Range"))
    if total_bytes is None and offset > 0:
        # nginx Zenodo возвращает 416 без Content-Range; зондируем размер через bytes=0-0.
        total_bytes = _probe_remote_total_bytes(url, timeout_sec, opener)
    if offset > 0:
        if total_bytes is not None and total_bytes == offset and part_path.is_file():
            os.replace(part_path, target)
            _write_complete_marker(target, url, total_bytes)
            return "done"
        part_path.unlink(missing_ok=True)
        return "restart"
    raise RuntimeError(f"HTTP 416 при скачивании {url}: {exc.reason}") from exc


def download_https_file(
    url: str,
    dest_path: Path,
    *,
    timeout_sec: float = 60.0,
    max_retries: int = 5,
    max_segments: int = 100,
    chunk_size: int = 1024 * 1024,
    show_progress: bool = True,
    opener: Callable[..., Any] | None = None,
) -> Path:
    """Скачивает файл по HTTPS с проверкой полноты потока, маркером кэша и докачкой ``Range``.

    Args:
        url: Прямой HTTPS-адрес файла.
        dest_path: Целевой путь на диске.
        timeout_sec: Таймаут сетевой операции в секундах.
        max_retries: Лимит последовательных попыток без прироста байт.
        max_segments: Максимальное число ``Range``-сегментов для докачки крупных архивов.
        chunk_size: Размер потокового буфера в байтах.
        show_progress: Выводить ли однострочный прогресс в ``stderr``.
        opener: Необязательная подмена ``urlopen`` исключительно для тестов границы.

    Returns:
        Путь к полностью скачанному файлу ``dest_path``.

    Raises:
        ValueError: Если URL не использует схему ``https://``.
        RuntimeError: При ошибке SSL-сертификата или исчерпании попыток.
    """
    validate_https_url(url)
    target = Path(dest_path)
    if _is_complete_cached(target):
        return target
    if max_retries < 1:
        raise ValueError(f"max_retries должен быть >= 1, получено: {max_retries}.")
    if max_segments < 1:
        raise ValueError(f"max_segments должен быть >= 1, получено: {max_segments}.")

    target.parent.mkdir(parents=True, exist_ok=True)
    part_path = target.with_name(f"{target.name}.part")
    # Мигрируем ранее недокачанный файл без .complete.json в .part, чтобы не терять трафик.
    if target.is_file() and target.stat().st_size > 0 and not part_path.is_file():
        os.replace(target, part_path)

    stall_attempts = 0
    last_exc: BaseException | None = None

    for _segment in range(max_segments):
        offset = part_path.stat().st_size if part_path.is_file() else 0
        headers = {"Range": f"bytes={offset}-"} if offset > 0 else {}
        try:
            with _open_https(url, timeout_sec, headers=headers, opener=opener) as resp:
                status = int(getattr(resp, "status", 200))
                resp_headers = getattr(resp, "headers", None)
                expected_stream, expected_total = _parse_expected_sizes(resp_headers, status, offset)
                append = offset > 0 and status == 206
                bytes_read = _stream_response_to_part(
                    resp,
                    part_path,
                    append=append,
                    chunk_size=chunk_size,
                    initial_offset=offset,
                    total_bytes=expected_total,
                    show_progress=show_progress,
                )
            current_size = part_path.stat().st_size if part_path.is_file() else 0
            truncated_stream = expected_stream is not None and bytes_read < expected_stream
            truncated_total = expected_total is not None and current_size < expected_total
            if truncated_stream or truncated_total:
                last_exc = ConnectionError(
                    f"Преждевременный обрыв потока: получено {current_size} из {expected_total} байт"
                )
                if current_size > offset:
                    stall_attempts = 0
                    time.sleep(0.2)
                    continue
                stall_attempts += 1
                if stall_attempts >= max_retries:
                    break
                time.sleep(min(2.0 ** (stall_attempts - 1), 4.0))
                continue

            if show_progress:
                _print_progress(target.name, current_size, expected_total or current_size, final=True)
            os.replace(part_path, target)
            _write_complete_marker(target, url, current_size)
            return target
        except urllib.error.HTTPError as exc:
            wrapped = _wrap_ssl_error(url, exc)
            if wrapped is not None:
                raise wrapped from exc
            if exc.code == 416:
                action = _handle_range_416(exc, part_path, target, url, offset, timeout_sec, opener)
                if action == "done":
                    return target
                stall_attempts = 0
                continue
            last_exc = exc
            if exc.code not in _RETRYABLE_HTTP_CODES:
                raise RuntimeError(f"HTTP {exc.code} при скачивании {url}: {exc.reason}") from exc
            stall_attempts += 1
        except (ssl.SSLCertVerificationError, urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            wrapped = _wrap_ssl_error(url, exc)
            if wrapped is not None:
                raise wrapped from exc
            last_exc = exc
            new_size = part_path.stat().st_size if part_path.is_file() else 0
            if new_size > offset:
                stall_attempts = 0
                time.sleep(0.2)
                continue
            stall_attempts += 1

        if stall_attempts >= max_retries:
            break
        time.sleep(min(2.0 ** (stall_attempts - 1), 4.0))

    raise RuntimeError(
        f"Не удалось полностью скачать {url} (stalls={stall_attempts}, max_segments={max_segments}): {last_exc}"
    ) from last_exc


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

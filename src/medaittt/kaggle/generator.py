"""Генератор датасетов кода, CPU-шардинга и GPU Ping-Pong ядер Kaggle без BOM и секретов."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

UTF8_BOM: bytes = b"\xef\xbb\xbf"
_TOKEN_RECORD_BYTES: int = 184
_WAVE_WINDOW_BYTES: int = 4 * 320 * 2
_CODE_DATASET_SLUG: str = "medaittt-code"
_TRAIN_INIT_SLUG: str = "medaittt-train-init"
_TRAIN_A_SLUG: str = "medaittt-train-a"
_TRAIN_B_SLUG: str = "medaittt-train-b"
_EVAL_SLUG: str = "medaittt-eval"
_INT_PATTERN: re.Pattern[str] = re.compile(r"^\d+$")
_HUMAN_SIZE_PATTERN: re.Pattern[str] = re.compile(
    r"^\s*(\d+(?:\.\d+)?)\s*(b|bytes?|kb|kib|mb|mib|gb|gib|tb|tib)\s*$",
    re.IGNORECASE,
)
_UNIT_POWERS: dict[str, int] = {
    "b": 0,
    "byte": 0,
    "bytes": 0,
    "kb": 1,
    "kib": 1,
    "mb": 2,
    "mib": 2,
    "gb": 3,
    "gib": 3,
    "tb": 4,
    "tib": 4,
}
_TABLE_BYTES_PATTERN: re.Pattern[str] = re.compile(r"(\d+)")
_MAX_HOURS_LINE_PATTERN: re.Pattern[str] = re.compile(r"DEFAULT_MAX_HOURS\s*=\s*[0-9]+(?:\.[0-9]+)?")
_EVAL_REGIME_CHOICES: tuple[str, ...] = (
    "intraop_fast",
    "icu_hourly",
    "wearable_5min",
    "wearable_short",
    "chronic_daily",
)
_EVAL_REGIME_BY_DATASET_ID: dict[str, str] = {
    "vitaldb": "intraop_fast",
    "cinc2019": "icu_hourly",
    "tolife_copd": "chronic_daily",
    "wichers_csd": "chronic_daily",
    "stanford_covid": "wearable_5min",
    "perheart": "wearable_5min",
    "my_seizure_gauge": "wearable_5min",
    "big_ideas_glycemic": "wearable_short",
}


def _split_kaggle_slug_and_subpath(raw_spec: str) -> tuple[str, str | None]:
    """Разделяет ``owner/dataset[/subpath]`` на валидный 2-сегментный slug и подпуть."""
    cleaned = raw_spec.strip()
    if not cleaned or "\\" in cleaned or ":" in cleaned:
        raise ValueError(f"Некорректный slug датасета Kaggle: {raw_spec!r}")
    rel = PurePosixPath(cleaned)
    if rel.is_absolute() or ".." in rel.parts or len(rel.parts) < 2:
        raise ValueError(f"Ожидался формат owner/dataset[/subpath], получено: {raw_spec!r}")
    if any(not part or any(ch.isspace() for ch in part) for part in rel.parts):
        raise ValueError(f"Пустой или пробельный сегмент в slug датасета: {raw_spec!r}")
    base_slug = f"{rel.parts[0]}/{rel.parts[1]}"
    subpath = "/".join(rel.parts[2:]) if len(rel.parts) > 2 else None
    return base_slug, subpath


def _kaggle_mount_candidates(raw_spec: str) -> list[str]:
    """Возвращает старый и новый пути монтирования Kaggle для ``owner/dataset[/subpath]``."""
    base_slug, subpath = _split_kaggle_slug_and_subpath(raw_spec)
    owner, ds_name = base_slug.split("/", 1)
    suffix = f"/{subpath}" if subpath else ""
    return [f"/kaggle/input/{ds_name}{suffix}", f"/kaggle/input/datasets/{owner}/{ds_name}{suffix}"]


def _read_manifest_dataset_id(shard_dir: Path) -> str:
    """Читает ``dataset_id`` из ``manifest.json``, возвращая имя папки при отсутствии поля."""
    try:
        meta = json.loads((shard_dir / "manifest.json").read_text(encoding="utf-8"))
        val = str(meta.get("dataset_id", "")).strip()
        return val or shard_dir.name
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return shard_dir.name


def check_shard_dir_integrity(shard_dir: Path) -> tuple[bool, str]:
    """Проверяет согласованность размеров ``tokens.bin`` и ``waves.fp16.bin`` с ``manifest.json``.

    Args:
        shard_dir: Директория проверяемого шарда ShardFormat v1.

    Returns:
        Кортеж ``(валиден, причина_ошибки)``. Для валидного шарда причина пуста.
    """
    manifest_path = shard_dir / "manifest.json"
    tokens_path = shard_dir / "tokens.bin"
    if not manifest_path.is_file():
        return False, "отсутствует manifest.json"
    if not tokens_path.is_file():
        return False, "отсутствует tokens.bin"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            return False, "manifest.json не является JSON-объектом"
        schema_ver = manifest.get("schema_version", 1)
        if isinstance(schema_ver, bool) or int(schema_ver) != 1:
            return False, f"неподдерживаемая schema_version={schema_ver!r}"
        actual_tokens = tokens_path.stat().st_size
        if "total_tokens" in manifest or "token_dtype_itemsize" in manifest:
            raw_tokens = manifest.get("total_tokens", 0)
            raw_itemsize = manifest.get("token_dtype_itemsize", _TOKEN_RECORD_BYTES)
            raw_waves = manifest.get("total_waves", 0)
            if isinstance(raw_tokens, bool) or isinstance(raw_itemsize, bool) or isinstance(raw_waves, bool):
                return False, "некорректные булевы счётчики в manifest.json"
            total_tokens = int(raw_tokens)
            itemsize = int(raw_itemsize)
            total_waves = int(raw_waves)
            if total_tokens <= 0 or itemsize != _TOKEN_RECORD_BYTES:
                return False, f"некорректный заголовок токенов (total_tokens={total_tokens}, itemsize={itemsize})"
            expected_tokens = total_tokens * itemsize
            if actual_tokens != expected_tokens:
                return False, f"некорректный размер tokens.bin: {actual_tokens} != {expected_tokens}"
            if total_waves < 0:
                return False, f"некорректное число волн (total_waves={total_waves})"
            if total_waves > 0:
                waves_path = shard_dir / "waves.fp16.bin"
                if not waves_path.is_file():
                    return False, f"отсутствует waves.fp16.bin для total_waves={total_waves}"
                expected_waves = total_waves * _WAVE_WINDOW_BYTES
                actual_waves = waves_path.stat().st_size
                if actual_waves != expected_waves:
                    return False, f"некорректный размер waves.fp16.bin: {actual_waves} != {expected_waves}"
        else:
            # Минимальные манифесты без счётчиков в модульных тестах: требуем непустые бинарные файлы.
            if actual_tokens <= 0:
                return False, "пустой tokens.bin (0 байт)"
            waves_path = shard_dir / "waves.fp16.bin"
            if waves_path.is_file() and waves_path.stat().st_size <= 0:
                return False, "пустой waves.fp16.bin (0 байт)"
    except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
        return False, f"ошибка чтения шарда: {exc}"
    return True, ""


def _filter_valid_shard_dirs(candidates: Sequence[Path]) -> list[Path]:
    """Отсеивает повреждённые шарды до дедупликации, выводя ``WARNING:`` в ``stderr``."""
    valid: list[Path] = []
    for sdir in candidates:
        ok, reason = check_shard_dir_integrity(sdir)
        if ok:
            valid.append(sdir)
        else:
            sys.stderr.write(f"WARNING: Пропуск повреждённого шарда {sdir}: {reason}\n")
    return valid


def _notebook_finite_session_helper_code() -> str:
    """Возвращает stdlib-код отбора чекпоинтов с конечным ``last_loss`` для ноутбуков Kaggle."""
    return """def _select_valid_checkpoint_candidates(input_root: Path):
    items = []
    for session_file in input_root.rglob('session.json'):
        ckpt_file = session_file.parent / 'checkpoint.pt'
        if not ckpt_file.exists():
            continue
        try:
            info = json.loads(session_file.read_text(encoding='utf-8'))
        except Exception as exc:
            sys.stderr.write(f'WARNING: Пропуск повреждённого session.json {session_file}: {exc}\\n')
            continue
        raw_loss = info.get('last_loss')
        try:
            loss_val = float(raw_loss)
        except (TypeError, ValueError):
            loss_val = float('nan')
        if raw_loss is None or isinstance(raw_loss, bool) or not math.isfinite(loss_val):
            sys.stderr.write(
                f'WARNING: Пропуск чекпоинта с неконечным last_loss ({raw_loss!r}): {session_file}\\n'
            )
            continue
        items.append({
            'stage': int(info.get('stage', 1)),
            'global_step': int(info.get('global_step', -1)),
            'session_file': session_file,
            'ckpt_file': ckpt_file,
        })
    items.sort(key=lambda item: (item['stage'], item['global_step']), reverse=True)
    return items"""


def _notebook_shard_validator_code() -> str:
    """Возвращает stdlib-код валидации шардов для встраивания в ячейки ноутбуков Kaggle."""
    return f"""def _check_shard_complete(sdir: Path):
    mf = sdir / 'manifest.json'
    tf = sdir / 'tokens.bin'
    if not mf.is_file():
        return False, 'отсутствует manifest.json'
    if not tf.is_file():
        return False, 'отсутствует tokens.bin'
    try:
        meta = json.loads(mf.read_text(encoding='utf-8'))
        if not isinstance(meta, dict):
            return False, 'manifest.json не является JSON-объектом'
        sv = meta.get('schema_version', 1)
        if isinstance(sv, bool) or int(sv) != 1:
            return False, f'неподдерживаемая schema_version={{sv!r}}'
        tok_sz = tf.stat().st_size
        if 'total_tokens' in meta or 'token_dtype_itemsize' in meta:
            rt, ri, rw = meta.get('total_tokens', 0), meta.get('token_dtype_itemsize', {_TOKEN_RECORD_BYTES}), meta.get('total_waves', 0)
            if isinstance(rt, bool) or isinstance(ri, bool) or isinstance(rw, bool):
                return False, 'некорректные булевы счётчики в manifest.json'
            tt, isz, tw = int(rt), int(ri), int(rw)
            if tt <= 0 or isz != {_TOKEN_RECORD_BYTES}:
                return False, f'некорректный заголовок токенов (total_tokens={{tt}}, itemsize={{isz}})'
            exp_t = tt * isz
            if tok_sz != exp_t:
                return False, f'некорректный размер tokens.bin: {{tok_sz}} != {{exp_t}}'
            if tw < 0:
                return False, f'некорректное число волн (total_waves={{tw}})'
            if tw > 0:
                wf = sdir / 'waves.fp16.bin'
                if not wf.is_file():
                    return False, f'отсутствует waves.fp16.bin для total_waves={{tw}}'
                exp_w = tw * {_WAVE_WINDOW_BYTES}
                act_w = wf.stat().st_size
                if act_w != exp_w:
                    return False, f'некорректный размер waves.fp16.bin: {{act_w}} != {{exp_w}}'
        else:
            if tok_sz <= 0:
                return False, 'пустой tokens.bin (0 байт)'
            wf = sdir / 'waves.fp16.bin'
            if wf.is_file() and wf.stat().st_size <= 0:
                return False, 'пустой waves.fp16.bin (0 байт)'
    except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
        return False, f'ошибка чтения шарда: {{exc}}'
    return True, ''

def _filter_valid_shards(candidates):
    valid = []
    for sdir in candidates:
        ok, reason = _check_shard_complete(sdir)
        if ok:
            valid.append(sdir)
        else:
            sys.stderr.write(f'WARNING: Пропуск повреждённого шарда {{sdir}}: {{reason}}\\n')
    return valid"""


def resolve_pretrain_shard_dirs(root_path: Path) -> list[Path]:
    """Отбирает валидные шарды для обучения/Этапа 3: исключает битые, ``events.parquet`` и дубли.

    Args:
        root_path: Каталог одного шарда или мульти-шардового датасета Kaggle.

    Returns:
        Отсортированный список уникальных по ``dataset_id`` валидных директорий шардов.
    """
    if (root_path / "manifest.json").is_file():
        return _filter_valid_shard_dirs([root_path])
    if not root_path.exists():
        return []
    found = _filter_valid_shard_dirs(sorted(mf.parent for mf in root_path.rglob("manifest.json")))
    if not found:
        return []
    pretrain_only = [d for d in found if not (d / "events.parquet").is_file()]
    pool = pretrain_only if pretrain_only else found
    best_by_id: dict[str, Path] = {}
    for sdir in pool:
        ds_id = _read_manifest_dataset_id(sdir)
        rank = (
            1 if (sdir / "waves.fp16.bin").is_file() else 0,
            (sdir / "tokens.bin").stat().st_size if (sdir / "tokens.bin").is_file() else 0,
            str(sdir),
        )
        prev = best_by_id.get(ds_id)
        if prev is None:
            best_by_id[ds_id] = sdir
            continue
        prev_rank = (
            1 if (prev / "waves.fp16.bin").is_file() else 0,
            (prev / "tokens.bin").stat().st_size if (prev / "tokens.bin").is_file() else 0,
            str(prev),
        )
        if rank > prev_rank:
            best_by_id[ds_id] = sdir
    return sorted(best_by_id.values(), key=lambda p: p.name)


def resolve_eval_shards_with_regimes(
    root_path: Path,
    default_regime: str = "intraop_fast",
) -> list[tuple[Path, str]]:
    """Находит валидные оценочные шарды с ``events.parquet`` и подбирает им пресет режима.

    Args:
        root_path: Каталог одного шарда или мульти-шардового датасета Kaggle.
        default_regime: Пресет по умолчанию для одиночного шарда или неизвестного ``dataset_id``.

    Returns:
        Список пар ``(путь_к_шарду, имя_режима)``.
    """
    if (root_path / "manifest.json").is_file():
        return [(d, default_regime) for d in _filter_valid_shard_dirs([root_path])]
    if not root_path.exists():
        return []
    found = _filter_valid_shard_dirs(sorted(mf.parent for mf in root_path.rglob("manifest.json")))
    if not found:
        return []
    if len(found) == 1:
        return [(found[0], default_regime)]
    with_events = [d for d in found if (d / "events.parquet").is_file()]
    if not with_events:
        return []
    non_synth = [d for d in with_events if not _read_manifest_dataset_id(d).startswith("synthetic")]
    selected = non_synth if non_synth else with_events
    return [
        (d, _EVAL_REGIME_BY_DATASET_ID.get(_read_manifest_dataset_id(d), default_regime))
        for d in sorted(selected, key=lambda p: p.name)
    ]

# Честная таблица лицензий Open Access датасетов для выходных шардов.
SHARDING_JOB_SPECS: tuple[tuple[str, str, str], ...] = (
    ("medaittt-shard-tier0", "wearable_pretrain", "CC-BY-4.0"),
    ("medaittt-shard-clinical", "cinc2019", "CC-BY-4.0"),
    ("medaittt-shard-wearables", "stanford_covid", "CC-BY-4.0"),
)


def assert_no_utf8_bom(path: Path) -> None:
    """Проверяет, что файл не начинается с префикса UTF-8 BOM (``0xEF 0xBB 0xBF``).

    Args:
        path: Путь к проверяемому файлу.

    Raises:
        FileNotFoundError: Если файл не существует.
        ValueError: Если обнаружен префикс UTF-8 BOM.
    """
    target = Path(path)
    with target.open("rb") as file_obj:
        prefix = file_obj.read(len(UTF8_BOM))
    if prefix == UTF8_BOM:
        raise ValueError(f"Обнаружен недопустимый UTF-8 BOM в файле: {target}")


def write_text_utf8_no_bom(path: Path, content: str) -> None:
    """Атомарно записывает текст строго в UTF-8 без BOM с переводами строк LF.

    Args:
        path: Целевой путь файла.
        content: Строковое содержимое файла.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as file_obj:
        file_obj.write(content)
        file_obj.flush()
        os.fsync(file_obj.fileno())
    os.replace(tmp_path, target)
    assert_no_utf8_bom(target)


def write_json_utf8_no_bom(path: Path, payload: Mapping[str, Any]) -> None:
    """Атомарно записывает JSON-объект строго в UTF-8 без BOM.

    Kaggle API отклоняет метаданные с BOM, создаваемые PowerShell 5.1 ``Out-File``.

    Args:
        path: Целевой путь JSON-файла.
        payload: Сериализуемый словарь JSON.
    """
    serialized = json.dumps(dict(payload), indent=2, ensure_ascii=False) + "\n"
    write_text_utf8_no_bom(path, serialized)


def _parse_exact_byte_count(raw_value: Any) -> int | None:
    """Извлекает точное целое число байт без приближённого округления KB/MB."""
    if isinstance(raw_value, bool) or raw_value is None:
        return None
    if isinstance(raw_value, int):
        return raw_value if raw_value >= 0 else None
    text = str(raw_value).strip().replace(",", "").replace("_", "")
    if _INT_PATTERN.match(text):
        return int(text)
    return None


def _matches_filename(candidate: str, expected_filename: str) -> bool:
    """Сравнивает имя файла из ответа Kaggle CLI с ожидаемым базовым именем."""
    cleaned = candidate.strip()
    return cleaned == expected_filename or Path(cleaned).name == expected_filename


def _extract_size_from_json(raw_output: str, filename: str) -> int | None:
    """Извлекает точный размер файла из JSON-ответа ``kaggle datasets files``."""
    stripped = raw_output.strip()
    if not stripped or stripped[0] not in "{[":
        return None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return None

    items: list[Any]
    if isinstance(parsed, list):
        items = parsed
    elif isinstance(parsed, dict):
        nested = parsed.get("files")
        if nested is None:
            nested = parsed.get("datasetFiles")
        if not isinstance(nested, list):
            return None
        items = nested
    else:
        return None

    for item in items:
        if not isinstance(item, Mapping):
            continue
        name_val = str(item.get("name") or item.get("fileName") or item.get("ref") or "")
        if not _matches_filename(name_val, filename):
            continue
        for key in ("totalBytes", "bytes", "fileSize", "size"):
            exact = _parse_exact_byte_count(item.get(key))
            if exact is not None:
                return exact
    return None


def _extract_size_from_csv_or_table(raw_output: str, filename: str) -> int | None:
    """Извлекает точный размер файла из CSV- или табличного вывода Kaggle CLI."""
    lines = [line for line in raw_output.splitlines() if line.strip()]
    if not lines:
        return None

    # Приоритет CSV-формата: точные имена колонок защищают от ложного совпадения с датой.
    if "," in lines[0]:
        reader = csv.DictReader(io.StringIO("\n".join(lines)))
        for row in reader:
            name_val = str(row.get("name") or row.get("fileName") or row.get("ref") or "")
            if not _matches_filename(name_val, filename):
                continue
            for key in ("totalBytes", "bytes", "fileSize", "size"):
                exact = _parse_exact_byte_count(row.get(key))
                if exact is not None:
                    return exact

    # Запасной разбор текстовой таблицы Kaggle CLI (разделители — пробелы).
    for line in lines:
        if filename not in line or line.lstrip().startswith(("name ", "----")):
            continue
        tokens = line.split()
        if not tokens or not _matches_filename(tokens[0], filename):
            continue
        for token in tokens[1:]:
            exact = _parse_exact_byte_count(token)
            if exact is not None:
                return exact
        # На случай пробельного суффикса "bytes" сразу после числа.
        match = _TABLE_BYTES_PATTERN.search(line[len(tokens[0]) :])
        if match is not None and "bytes" in line.lower():
            return int(match.group(1))
    return None


def _extract_dataset_file_size(raw_output: str, filename: str) -> int | None:
    """Универсально извлекает точный размер файла в байтах из JSON, CSV или таблицы."""
    size_json = _extract_size_from_json(raw_output, filename)
    if size_json is not None:
        return size_json
    return _extract_size_from_csv_or_table(raw_output, filename)


def _extract_human_size_token(raw_output: str, filename: str) -> str | None:
    """Извлекает строковый размер с единицей измерения (например, ``145KB``, ``512B``)."""
    lines = [line for line in raw_output.splitlines() if line.strip()]
    if not lines:
        return None
    if "," in lines[0]:
        reader = csv.DictReader(io.StringIO("\n".join(lines)))
        for row in reader:
            name_val = str(row.get("name") or row.get("fileName") or row.get("ref") or "")
            if not _matches_filename(name_val, filename):
                continue
            for key in ("totalBytes", "bytes", "fileSize", "size"):
                raw_val = row.get(key)
                if raw_val is not None and _HUMAN_SIZE_PATTERN.match(str(raw_val)):
                    return str(raw_val).strip()
    for line in lines:
        if filename not in line or line.lstrip().startswith(("name ", "----")):
            continue
        tokens = line.split()
        if not tokens or not _matches_filename(tokens[0], filename):
            continue
        for token in tokens[1:]:
            if _HUMAN_SIZE_PATTERN.match(token):
                return token.strip()
    return None


def _matches_expected_file_size(
    raw_output: str,
    filename: str,
    expected_bytes: int,
) -> tuple[bool, str | int | None]:
    """Сверяет точный размер в байтах либо округлённый формат ``kaggle datasets files --csv``."""
    exact_bytes = _extract_dataset_file_size(raw_output, filename)
    if exact_bytes is not None:
        return exact_bytes == expected_bytes, exact_bytes
    human_token = _extract_human_size_token(raw_output, filename)
    if human_token is None:
        return False, None
    match = _HUMAN_SIZE_PATTERN.match(human_token)
    if match is None:
        return False, human_token
    num_str, unit_raw = match.group(1), match.group(2).lower()
    value = float(num_str)
    power = _UNIT_POWERS[unit_raw]
    if power == 0:
        return int(round(value)) == expected_bytes, human_token
    decimals = len(num_str.split(".", 1)[1]) if "." in num_str else 0
    scales = (1024**power,) if unit_raw.endswith("ib") else (1024**power, 1000**power)
    for scale in scales:
        tol = 0.51 * (10.0 ** (-decimals)) * float(scale)
        if abs(expected_bytes - value * float(scale)) <= tol:
            return True, human_token
    return False, human_token


def wait_for_dataset_file_size(
    cli_runner: Callable[[list[str]], str],
    dataset_slug: str,
    filename: str,
    expected_bytes: int,
    max_attempts: int = 20,
    poll_sec: float = 5.0,
) -> None:
    """Ожидает появления точного (или совпадающего округлённого) размера файла в Kaggle Dataset.

    Защищает от гонки статуса ``"ready"`` и транзиентного ``404`` при первичной индексации.

    Args:
        cli_runner: Функция запуска внешней команды Kaggle CLI, возвращающая stdout.
        dataset_slug: Полный идентификатор датасета вида ``username/slug``.
        filename: Имя проверяемого файла (например, ``medaittt-0.1.0-py3-none-any.whl``).
        expected_bytes: Точный ожидаемый размер файла в байтах.
        max_attempts: Максимальное число попыток опроса.
        poll_sec: Пауза между попытками в секундах.

    Raises:
        ValueError: Если аргументы имеют недопустимые значения.
        TimeoutError: Если размер не совпал за ``max_attempts`` попыток.
    """
    if not dataset_slug.strip() or not filename.strip():
        raise ValueError("Параметры dataset_slug и filename не должны быть пустыми.")
    if isinstance(expected_bytes, bool) or expected_bytes < 0:
        raise ValueError(f"Параметр expected_bytes должен быть >= 0, получено: {expected_bytes!r}")
    if isinstance(max_attempts, bool) or max_attempts < 1:
        raise ValueError(f"Параметр max_attempts должен быть >= 1, получено: {max_attempts!r}")
    if isinstance(poll_sec, bool) or poll_sec < 0.0:
        raise ValueError(f"Параметр poll_sec должен быть >= 0, получено: {poll_sec!r}")

    last_seen: str | int | None = None
    last_error: BaseException | None = None
    cmd = ["kaggle", "datasets", "files", dataset_slug, "--csv"]
    for attempt in range(max_attempts):
        try:
            raw_output = cli_runner(cmd)
        except (RuntimeError, subprocess.CalledProcessError, OSError) as exc:
            last_error = exc
        else:
            matched, seen = _matches_expected_file_size(raw_output, filename, expected_bytes)
            last_seen = seen
            if matched:
                return
        if attempt + 1 < max_attempts and poll_sec > 0.0:
            time.sleep(poll_sec)

    err_suffix = f", последняя ошибка CLI: {last_error}" if last_error is not None else ""
    raise TimeoutError(
        f"Размер файла {filename} в {dataset_slug} не достиг {expected_bytes} байт "
        f"за {max_attempts} попыток (последнее значение: {last_seen}{err_suffix})."
    )


def _build_notebook_dict(code_cells: Sequence[str]) -> dict[str, Any]:
    """Формирует валидный Jupyter Notebook формата nbformat 4.5 без метаданных секретов."""
    cells: list[dict[str, Any]] = []
    for idx, src in enumerate(code_cells):
        lines = [line + "\n" for line in src.rstrip("\n").splitlines()]
        cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "id": f"medaittt-cell-{idx}",
                "metadata": {},
                "outputs": [],
                "source": lines,
            }
        )
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _install_wheel_cell(code_slug: str) -> str:
    """Возвращает код ячейки установки ``medaittt-*.whl`` с поддержкой обоих путей монтирования."""
    return f"""import glob
from pathlib import Path
import subprocess
import sys

wheels = sorted(glob.glob('/kaggle/input/{code_slug}/medaittt-*.whl'))
if not wheels:
    wheels = sorted(str(p) for p in Path('/kaggle/input').rglob('medaittt-*.whl'))
if not wheels:
    raise FileNotFoundError('Не найден wheel-пакет medaittt в /kaggle/input/{code_slug}/ или /kaggle/input/datasets/')
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-deps', wheels[-1]])
print('Installed:', wheels[-1])"""


_AUTO_DOWNLOAD_KEY_MAP: dict[str, str] = {
    "wearable_pretrain": "bidmc",
    "cinc2019": "cinc2019",
    "stanford_covid": "stanford_covid",
}


def _sharding_cell(
    job_name: str,
    output_dataset_slug: str,
    public_datasets: bool,
    dataset_id: str,
    dataset_license: str,
    source_dataset_slug: str | None,
) -> str:
    """Возвращает код ячейки CPU-шардинга с автозагрузкой Open Access датасетов."""
    is_private = "False" if public_datasets else "True"
    if source_dataset_slug is not None:
        raw_mount = f"/kaggle/input/{source_dataset_slug.split('/')[-1]}"
        compile_block = (
            f"raw_input_dir = Path({raw_mount!r})\n"
            f"if not raw_input_dir.exists():\n"
            f"    raise FileNotFoundError(f'Не найден примонтированный источник данных: {{raw_input_dir}}')\n"
            f"subprocess.check_call([\n"
            f"    sys.executable, '-m', 'medaittt.cli', 'shard',\n"
            f"    '--dataset', {dataset_id!r},\n"
            f"    '--input-dir', str(raw_input_dir),\n"
            f"    '--out-dir', str(shard_dir),\n"
            f"])"
        )
    else:
        auto_dl_key = _AUTO_DOWNLOAD_KEY_MAP.get(dataset_id, dataset_id)
        local_raw = f"/kaggle/working/{dataset_id}-raw"
        compile_block = (
            f"local_raw_dir = Path({local_raw!r})\n"
            f"if local_raw_dir.exists():\n"
            f"    subprocess.check_call([\n"
            f"        sys.executable, '-m', 'medaittt.cli', 'shard',\n"
            f"        '--dataset', {dataset_id!r},\n"
            f"        '--input-dir', str(local_raw_dir),\n"
            f"        '--out-dir', str(shard_dir),\n"
            f"    ])\n"
            f"else:\n"
            f"    subprocess.check_call([\n"
            f"        sys.executable, '-m', 'medaittt.cli', 'download',\n"
            f"        '--dataset', {auto_dl_key!r},\n"
            f"        '--out-dir', str(shard_dir),\n"
            f"    ])"
        )
    return f"""import json
from pathlib import Path
import subprocess
import sys

out_root = Path('/kaggle/working/{job_name}')
out_root.mkdir(parents=True, exist_ok=True)
shard_dir = out_root / 'shard'
{compile_block}
meta = {{
    'title': '{output_dataset_slug}',
    'id': '{output_dataset_slug}',
    'licenses': [{{'name': '{dataset_license}'}}],
    'isPrivate': {is_private},
}}
(out_root / 'dataset-metadata.json').write_text(
    json.dumps(meta, indent=2, ensure_ascii=False) + '\\n',
    encoding='utf-8',
)
print('Shard compiled:', shard_dir)"""


def _clean_slug_list(shard_dataset_slugs: Sequence[str]) -> list[str]:
    """Очищает список slug'ов шардов и запрещает пустые или пробельные элементы."""
    cleaned_slugs: list[str] = []
    for raw_slug in shard_dataset_slugs:
        cleaned = raw_slug.strip()
        if not cleaned:
            raise ValueError("Элементы shard_dataset_slugs не должны быть пустыми.")
        cleaned_slugs.append(cleaned)
    return cleaned_slugs


def _validate_train_stage_and_steps(train_stage: int, train_steps: int) -> None:
    """Проверяет допустимость этапа обучения (1 или 2) и положительного числа шагов."""
    if isinstance(train_stage, bool) or train_stage not in (1, 2):
        raise ValueError(f"Параметр train_stage должен быть 1 или 2, получено: {train_stage!r}")
    if isinstance(train_steps, bool) or not isinstance(train_steps, int) or train_steps <= 0:
        raise ValueError(f"Параметр train_steps должен быть int > 0, получено: {train_steps!r}")


def _train_worker_cell(
    slot_slug: str,
    shard_dataset_slugs: Sequence[str],
    max_hours: float,
    is_init: bool,
    *,
    train_stage: int = 1,
    train_steps: int = 10000,
) -> str:
    """Возвращает код ячейки GPU-воркера с ``DEFAULT_MAX_HOURS`` и поддержкой Этапа 1 → 2."""
    _validate_train_stage_and_steps(train_stage, train_steps)
    cleaned_slugs = _clean_slug_list(shard_dataset_slugs)
    mount_groups = [_kaggle_mount_candidates(slug) for slug in cleaned_slugs]
    resume_block = (
        "# Стартовый слот не переносит старый чекпоинт из другого ядра.\n"
        "resume_src = None\n"
        "init_from_args = []"
        if is_init
        else f"""# Ищем самый свежий валидный чекпоинт текущего этапа либо стартуем Этап 2 из лучшего Этапа 1.
target_stage = {train_stage}
valid_ckpts = _select_valid_checkpoint_candidates(Path('/kaggle/input'))
same_stage = [item for item in valid_ckpts if item['stage'] == target_stage]
stage1_candidates = [item for item in valid_ckpts if item['stage'] == 1]
resume_src = same_stage[0]['session_file'].parent if same_stage else None
init_from_args = []
if resume_src is None and target_stage == 2 and stage1_candidates:
    # Не копируем session.json Этапа 1 в work_dir, чтобы не вызвать CheckpointFingerprintMismatchError.
    stage1_src = stage1_candidates[0]['session_file'].parent
    init_from_args = ['--init-from', str(stage1_src / 'checkpoint.pt')]
    print('Starting Stage 2 from Stage 1 checkpoint:', stage1_src / 'checkpoint.pt')"""
    )
    stage2_args_block = (
        "    '--cal-len', '500',\n"
        "    '--eval-len', '500',\n"
        "    '--gap-steps', '12',\n"
        "    '--k-inner', '3',\n"
        if train_stage == 2
        else ""
    )
    return f"""import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault('PYTHONUNBUFFERED', '1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

# Autopilot обновляет DEFAULT_MAX_HOURS прямо в ноутбуке перед push для fill-in сессий.
DEFAULT_MAX_HOURS = {max_hours:.4f}

{_notebook_finite_session_helper_code()}

work_dir = Path('/kaggle/working/train_state')
work_dir.mkdir(parents=True, exist_ok=True)
{resume_block}
if resume_src is not None:
    for fname in ('checkpoint.pt', 'session.json', 'metrics.jsonl'):
        src = resume_src / fname
        if src.exists():
            shutil.copy2(src, work_dir / fname)
    print('Resumed from:', resume_src)

effective_hours = DEFAULT_MAX_HOURS
{_notebook_shard_validator_code()}
def _resolve_pretrain_dirs(mount_candidates):
    for raw_root in mount_candidates:
        root_path = Path(raw_root)
        if not root_path.exists():
            continue
        if (root_path / 'manifest.json').is_file():
            valid_single = _filter_valid_shards([root_path])
            if valid_single:
                return valid_single
            continue
        found = _filter_valid_shards(sorted(mf.parent for mf in root_path.rglob('manifest.json')))
        if not found:
            continue
        # Исключаем оценочные шарды с events.parquet и дубликаты одного dataset_id.
        pretrain_only = [d for d in found if not (d / 'events.parquet').is_file()]
        pool = pretrain_only if pretrain_only else found
        best_by_id = {{}}
        for sdir in pool:
            try:
                ds_id = str(json.loads((sdir / 'manifest.json').read_text(encoding='utf-8')).get('dataset_id', '')).strip() or sdir.name
            except Exception:
                ds_id = sdir.name
            rank = (1 if (sdir / 'waves.fp16.bin').is_file() else 0, (sdir / 'tokens.bin').stat().st_size if (sdir / 'tokens.bin').is_file() else 0, str(sdir))
            prev = best_by_id.get(ds_id)
            if prev is None:
                best_by_id[ds_id] = (rank, sdir)
            elif rank > prev[0]:
                best_by_id[ds_id] = (rank, sdir)
        return [item[1] for item in sorted(best_by_id.values(), key=lambda pair: pair[1].name)]
    return []

shard_args = []
for group in {mount_groups!r}:
    for sdir in _resolve_pretrain_dirs(group):
        shard_args.extend(['--shard-dir', str(sdir)])
if not shard_args:
    raise FileNotFoundError('Не найдены примонтированные шарды ShardFormat v1 в /kaggle/input/')

cmd = [
    sys.executable, '-m', 'medaittt.cli', 'train-session',
    *shard_args,
    '--work-dir', str(work_dir),
    '--preset', 'base_12m',
    '--stage', '{train_stage}',
    '--batch-size', '4',
    '--seq-len', '1024',
{stage2_args_block}    '--checkpoint-every', '100',
    '--max-hours', str(effective_hours),
    '--steps', '{train_steps}',
    '--nproc', 'auto',
    '--log-every', '20',
    *init_from_args,
]
print('Running slot {slot_slug}:', cmd)
subprocess.check_call(cmd)"""


def update_kernel_max_hours(kernel_dir: Path, max_hours: float) -> Path:
    """Атомарно обновляет ``DEFAULT_MAX_HOURS`` внутри ``.ipynb`` запускаемого слота.

    Гарантирует доставку расчётного бюджета ``fill-in`` сессии на Kaggle без зависимости
    от внешнего файла в ``/kaggle/input``.

    Args:
        kernel_dir: Папка ядра с ``kernel-metadata.json`` и ``.ipynb``.
        max_hours: Бюджет сессии в часах (строго положительное число).

    Returns:
        Путь к обновлённому файлу ноутбука.

    Raises:
        ValueError: Если ``max_hours <= 0`` или маркер ``DEFAULT_MAX_HOURS`` не найден.
    """
    if isinstance(max_hours, bool) or not math.isfinite(max_hours) or max_hours <= 0.0:
        raise ValueError(f"Параметр max_hours должен быть конечным и > 0, получено: {max_hours!r}")
    meta_path = Path(kernel_dir) / "kernel-metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    nb_path = Path(kernel_dir) / str(meta["code_file"])
    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))

    replacement = f"DEFAULT_MAX_HOURS = {float(max_hours):.4f}"
    replaced = False
    for cell in nb_data.get("cells", []):
        source_lines = cell.get("source", [])
        if not isinstance(source_lines, list):
            continue
        new_lines: list[str] = []
        for line in source_lines:
            updated, count = _MAX_HOURS_LINE_PATTERN.subn(replacement, str(line))
            if count > 0:
                replaced = True
            new_lines.append(updated)
        cell["source"] = new_lines
    if not replaced:
        raise ValueError(f"В ноутбуке {nb_path} не найден маркер DEFAULT_MAX_HOURS.")

    write_json_utf8_no_bom(nb_path, nb_data)
    return nb_path


def _eval_worker_cell(
    shard_dataset_slugs: Sequence[str],
    *,
    eval_regime: str = "intraop_fast",
    stage3_shard_slug: str | None = None,
    eval_shard_slug: str | None = None,
    stage3_n_segments: int = 10000,
    stage3_seq_len: int = 1024,
    train_shard_slug: str | None = None,
    train_events_relpath: str | None = None,
) -> str:
    """Возвращает код ячейки калибровки Этапа 3 и сравнительного бенчмарка §5.7."""
    if eval_regime not in _EVAL_REGIME_CHOICES:
        raise ValueError(f"Неизвестный режим eval_regime={eval_regime!r}. Допустимы: {_EVAL_REGIME_CHOICES}")
    if isinstance(stage3_n_segments, bool) or not isinstance(stage3_n_segments, int) or stage3_n_segments <= 0:
        raise ValueError(f"Параметр stage3_n_segments должен быть int > 0, получено: {stage3_n_segments!r}")
    if isinstance(stage3_seq_len, bool) or not isinstance(stage3_seq_len, int) or stage3_seq_len <= 0:
        raise ValueError(f"Параметр stage3_seq_len должен быть int > 0, получено: {stage3_seq_len!r}")

    cleaned_slugs = _clean_slug_list(shard_dataset_slugs)

    cleaned_train_slug: str | None = None
    if train_shard_slug is not None:
        cleaned_train_slug = train_shard_slug.strip()
        if not cleaned_train_slug:
            raise ValueError("Параметр train_shard_slug не должен быть пустым.")

    cleaned_events_rel: str | None = None
    if train_events_relpath is not None:
        if cleaned_train_slug is None:
            raise ValueError("Параметр train_events_relpath требует явного указания train_shard_slug.")
        stripped_rel = train_events_relpath.strip()
        rel = PurePosixPath(stripped_rel)
        # Запрещаем Windows-разделители и диски, т.к. Path().is_absolute() на Linux их пропускает.
        if (
            not stripped_rel
            or "\\" in stripped_rel
            or ":" in stripped_rel
            or rel.is_absolute()
            or ".." in rel.parts
        ):
            raise ValueError(f"Некорректный относительный путь train_events_relpath: {train_events_relpath!r}")
        cleaned_events_rel = stripped_rel

    cleaned_eval_slug: str | None = None
    if eval_shard_slug is not None:
        cleaned_eval_slug = eval_shard_slug.strip()
        if not cleaned_eval_slug:
            raise ValueError("Параметр eval_shard_slug не должен быть пустым.")

    if stage3_shard_slug is None:
        if len(cleaned_slugs) == 0 and cleaned_eval_slug is None:
            # В dry-run без шардов генерируем синтаксически валидный скрипт с явной ошибкой при запуске.
            return (
                "raise FileNotFoundError(\n"
                "    'Не примонтирован ни один шард в /kaggle/input для calibrate-stage3 / eval-benchmark.'\n"
                ")"
            )
        if len(cleaned_slugs) == 0 and cleaned_eval_slug is not None:
            resolved_stage3_slug = cleaned_eval_slug
        elif len(cleaned_slugs) == 1:
            resolved_stage3_slug = cleaned_slugs[0]
        else:
            raise ValueError(
                "При нескольких shard_dataset_slugs требуется явно указать stage3_shard_slug."
            )
    else:
        resolved_stage3_slug = stage3_shard_slug.strip()
        if not resolved_stage3_slug:
            raise ValueError("Параметр stage3_shard_slug не должен быть пустым.")

    stage3_candidates = _kaggle_mount_candidates(resolved_stage3_slug)
    if cleaned_eval_slug is not None:
        eval_candidates_paths = _kaggle_mount_candidates(cleaned_eval_slug)
    else:
        eval_slug_list = [
            slug
            for slug in cleaned_slugs
            if slug != resolved_stage3_slug and slug != cleaned_train_slug
        ]
        if len(eval_slug_list) == 0:
            eval_candidates_paths = stage3_candidates
        elif len(eval_slug_list) == 1:
            eval_candidates_paths = _kaggle_mount_candidates(eval_slug_list[0])
        else:
            raise ValueError(
                "Найдено несколько кандидатов eval-шарда; укажите eval_shard_slug явно."
            )

    train_block = ""
    train_args_block = ""
    if cleaned_train_slug is not None:
        train_candidates_paths = _kaggle_mount_candidates(cleaned_train_slug)
        resolved_events_rel = "events.parquet" if cleaned_events_rel is None else cleaned_events_rel
        train_block = (
            f"train_shard_dir = _resolve_single_shard({train_candidates_paths!r}, 'train_ood')\n"
            f"train_events_path = train_shard_dir / {resolved_events_rel!r}\n"
            f"if not train_events_path.is_file():\n"
            f"    raise FileNotFoundError(f'Не найден файл событий train OOD: {{train_events_path}}')\n"
        )
        train_args_block = (
            "    eval_cmd.extend(['--train-shard-dir', str(train_shard_dir), "
            "'--train-events', str(train_events_path)])\n"
        )

    return f"""import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault('PYTHONUNBUFFERED', '1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

_REGIME_BY_DS = {_EVAL_REGIME_BY_DATASET_ID!r}

{_notebook_finite_session_helper_code()}

{_notebook_shard_validator_code()}

def _read_ds_id(shard_dir: Path) -> str:
    try:
        return str(json.loads((shard_dir / 'manifest.json').read_text(encoding='utf-8')).get('dataset_id', '')).strip() or shard_dir.name
    except Exception:
        return shard_dir.name

def _resolve_single_shard(mount_candidates, label: str) -> Path:
    for raw_root in mount_candidates:
        root_path = Path(raw_root)
        if (root_path / 'manifest.json').is_file():
            valid_single = _filter_valid_shards([root_path])
            if valid_single:
                return valid_single[0]
            continue
        if root_path.exists():
            found = _filter_valid_shards(sorted(mf.parent for mf in root_path.rglob('manifest.json')))
            if len(found) == 1:
                return found[0]
            if len(found) > 1:
                raise RuntimeError(f'В {{root_path}} найдено несколько шардов ({{label}}): {{[str(p) for p in found]}}')
    raise FileNotFoundError(f'Не найден шард ({{label}}) в {{mount_candidates}}')

def _resolve_stage3_shards(mount_candidates):
    for raw_root in mount_candidates:
        root_path = Path(raw_root)
        if (root_path / 'manifest.json').is_file():
            valid_single = _filter_valid_shards([root_path])
            if valid_single:
                return valid_single
            continue
        if root_path.exists():
            found = _filter_valid_shards(sorted(mf.parent for mf in root_path.rglob('manifest.json')))
            if not found:
                continue
            pretrain_only = [d for d in found if not (d / 'events.parquet').is_file()]
            pool = pretrain_only if pretrain_only else found
            best = {{}}
            for d in pool:
                ds_id = _read_ds_id(d)
                rk = (1 if (d / 'waves.fp16.bin').is_file() else 0, (d / 'tokens.bin').stat().st_size if (d / 'tokens.bin').is_file() else 0, str(d))
                if ds_id not in best or rk > best[ds_id][0]:
                    best[ds_id] = (rk, d)
            return [v[1] for v in sorted(best.values(), key=lambda p: p[1].name)]
    raise FileNotFoundError(f'Не найдены шарды калибровки Этапа 3 в {{mount_candidates}}')

def _resolve_eval_targets(mount_candidates, default_regime: str):
    for raw_root in mount_candidates:
        root_path = Path(raw_root)
        if (root_path / 'manifest.json').is_file():
            valid_single = _filter_valid_shards([root_path])
            if valid_single:
                return [(valid_single[0], default_regime, False)]
            continue
        if root_path.exists():
            found = _filter_valid_shards(sorted(mf.parent for mf in root_path.rglob('manifest.json')))
            if not found:
                continue
            if len(found) == 1:
                return [(found[0], default_regime, False)]
            with_events = [d for d in found if (d / 'events.parquet').is_file()]
            non_synth = [d for d in with_events if not _read_ds_id(d).startswith('synthetic')]
            chosen = non_synth if non_synth else with_events
            if not chosen:
                raise FileNotFoundError(f'В {{root_path}} нет шардов с events.parquet для eval-benchmark.')
            return [(d, _REGIME_BY_DS.get(_read_ds_id(d), default_regime), True) for d in sorted(chosen, key=lambda p: p.name)]
    raise FileNotFoundError(f'Не найдены шарды оценки в {{mount_candidates}}')

# Приоритет отдаём более позднему этапу (Этап 2 > Этап 1), затем большему global_step с конечным last_loss.
candidates = _select_valid_checkpoint_candidates(Path('/kaggle/input'))
if not candidates:
    raise FileNotFoundError('Не найден валидный checkpoint.pt (с конечным last_loss) для оценки.')
ckpt_path = candidates[0]['ckpt_file']

stage3_dirs = _resolve_stage3_shards({stage3_candidates!r})
eval_targets = _resolve_eval_targets({eval_candidates_paths!r}, {eval_regime!r})
{train_block}
out_dir = Path('/kaggle/working/eval_results')
out_dir.mkdir(parents=True, exist_ok=True)
stage3_path = out_dir / 'stage3_artifacts.pt'

stage3_cmd = [sys.executable, '-m', 'medaittt.cli', 'calibrate-stage3']
for sdir in stage3_dirs:
    stage3_cmd.extend(['--shard-dir', str(sdir)])
stage3_cmd.extend([
    '--checkpoint', str(ckpt_path),
    '--out', str(stage3_path),
    '--preset', 'base_12m',
    '--n-segments', {str(stage3_n_segments)!r},
    '--seq-len', {str(stage3_seq_len)!r},
])
subprocess.check_call(stage3_cmd)

copied_root_report = False
for eval_shard_dir, eff_regime, is_multi in eval_targets:
    target_out = out_dir / eval_shard_dir.name if is_multi else out_dir
    target_out.mkdir(parents=True, exist_ok=True)
    eval_cmd = [
        sys.executable, '-m', 'medaittt.cli', 'eval-benchmark',
        '--shard-dir', str(eval_shard_dir),
        '--checkpoint', str(ckpt_path),
        '--stage3', str(stage3_path),
        '--out-dir', str(target_out),
        '--preset', 'base_12m',
        '--regime', {eval_regime!r},
        '--clinical-rule', 'auto',
    ]
    if is_multi:
        eval_cmd[eval_cmd.index('--regime') + 1] = eff_regime
{train_args_block}    subprocess.check_call(eval_cmd)
    if is_multi and not copied_root_report:
        for fname in ('benchmark_report.json', 'benchmark_report.md'):
            src = target_out / fname
            if src.is_file():
                shutil.copy2(src, out_dir / fname)
        copied_root_report = True"""


class KagglePackageGenerator:
    """Генерирует воспроизводимые Kaggle-пакеты кода, CPU-шардинга и GPU Ping-Pong."""

    def __init__(self, kaggle_username: str) -> None:
        """Инициализирует генератор с проверенным именем аккаунта Kaggle.

        Args:
            kaggle_username: Непустой slug пользователя Kaggle без пробелов и ``/``.

        Raises:
            ValueError: Если ``kaggle_username`` пуст или содержит недопустимые символы.
        """
        cleaned = kaggle_username.strip()
        if not cleaned or "/" in cleaned or any(ch.isspace() for ch in cleaned):
            raise ValueError(f"Некорректное имя пользователя Kaggle: {kaggle_username!r}")
        self.kaggle_username = cleaned

    @property
    def code_dataset_slug(self) -> str:
        """Полный slug датасета с wheel-пакетом ``medaittt``."""
        return f"{self.kaggle_username}/{_CODE_DATASET_SLUG}"

    def _kernel_id(self, slug: str) -> str:
        """Формирует полный идентификатор Kaggle Kernel."""
        return f"{self.kaggle_username}/{slug}"

    def generate_code_dataset(self, wheel_path: Path, out_dir: Path) -> Path:
        """Готовит директорию датасета кода с ``.whl`` и ``dataset-metadata.json`` без BOM.

        Args:
            wheel_path: Путь к собранному файлу ``.whl``.
            out_dir: Целевая директория пакета датасета.

        Returns:
            Путь к подготовленной директории ``out_dir``.
        """
        src_wheel = Path(wheel_path)
        if not src_wheel.is_file():
            raise FileNotFoundError(f"Файл wheel не найден: {src_wheel}")
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_wheel, target_dir / src_wheel.name)
        metadata: dict[str, Any] = {
            "title": "MedAITTT Code Wheel",
            "id": self.code_dataset_slug,
            "licenses": [{"name": "apache-2.0"}],
            "isPrivate": True,
        }
        write_json_utf8_no_bom(target_dir / "dataset-metadata.json", metadata)
        return target_dir

    def generate_cloud_sharding_kernels(
        self,
        out_dir: Path,
        public_datasets: bool = True,
        *,
        source_dataset_slugs: Mapping[str, str] | None = None,
        license_overrides: Mapping[str, str] | None = None,
    ) -> list[Path]:
        """Создаёт CPU-ноутбуки облачного шардинга Open Access датасетов.

        Шардинг выполняется строго без GPU-квоты (``enable_gpu: False``) и с доступом
        в интернет (``enable_internet: True``). Выходной датасет получает отдельный
        slug ``<user>/<job>-out`` и честную лицензию Open Access.

        Args:
            out_dir: Корневая директория для подпапок ноутбуков шардинга.
            public_datasets: Публиковать ли выходные шарды публично (обход квоты 100 ГБ).
            source_dataset_slugs: Необязательная карта ``{dataset_id: "owner/raw-dataset"}``.
            license_overrides: Необязательная карта ``{dataset_id: "license-name"}``.

        Returns:
            Список путей к сгенерированным директориям ядер.
        """
        root = Path(out_dir)
        created_dirs: list[Path] = []
        src_map = {} if source_dataset_slugs is None else source_dataset_slugs
        lic_map = {} if license_overrides is None else license_overrides
        for slug, dataset_id, default_license in SHARDING_JOB_SPECS:
            job_dir = root / slug
            job_dir.mkdir(parents=True, exist_ok=True)
            source_slug = src_map.get(dataset_id)
            kernel_id = self._kernel_id(slug)
            if source_slug is not None and source_slug == kernel_id:
                raise ValueError(f"Источник данных не может совпадать с id ядра: {source_slug}")
            output_dataset_slug = self._kernel_id(f"{slug}-out")
            dataset_license = lic_map.get(dataset_id, default_license)

            notebook = _build_notebook_dict(
                [
                    _install_wheel_cell(_CODE_DATASET_SLUG),
                    _sharding_cell(
                        slug,
                        output_dataset_slug,
                        public_datasets,
                        dataset_id,
                        dataset_license,
                        source_slug,
                    ),
                ]
            )
            nb_name = f"{slug}.ipynb"
            write_json_utf8_no_bom(job_dir / nb_name, notebook)
            dataset_sources = [self.code_dataset_slug]
            if source_slug is not None:
                dataset_sources.append(source_slug)
            metadata: dict[str, Any] = {
                "id": kernel_id,
                "title": slug,
                "code_file": nb_name,
                "language": "python",
                "kernel_type": "notebook",
                "is_private": not public_datasets,
                "enable_gpu": False,
                "enable_tpu": False,
                "enable_internet": True,
                "dataset_sources": dataset_sources,
                "competition_sources": [],
                "kernel_sources": [],
            }
            write_json_utf8_no_bom(job_dir / "kernel-metadata.json", metadata)
            created_dirs.append(job_dir)
        return created_dirs

    def _write_gpu_kernel(
        self,
        root: Path,
        slug: str,
        code_cells: Sequence[str],
        dataset_sources: Sequence[str],
        kernel_sources: Sequence[str],
    ) -> Path:
        """Записывает один GPU-воркер без интернета и без секретов в UTF-8 без BOM."""
        kernel_dir = root / slug
        kernel_dir.mkdir(parents=True, exist_ok=True)
        nb_name = f"{slug}.ipynb"
        write_json_utf8_no_bom(kernel_dir / nb_name, _build_notebook_dict(code_cells))
        metadata: dict[str, Any] = {
            "id": self._kernel_id(slug),
            "title": slug,
            "code_file": nb_name,
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": False,
            "dataset_sources": list(dataset_sources),
            "competition_sources": [],
            "kernel_sources": list(kernel_sources),
        }
        write_json_utf8_no_bom(kernel_dir / "kernel-metadata.json", metadata)
        return kernel_dir

    def generate_ping_pong_kernels(
        self,
        out_dir: Path,
        shard_dataset_slugs: list[str],
        max_hours: float = 10.75,
        *,
        init_max_hours: float = 0.5,
        train_stage: int = 1,
        train_steps: int = 10000,
        eval_regime: str = "intraop_fast",
        stage3_shard_slug: str | None = None,
        eval_shard_slug: str | None = None,
        stage3_n_segments: int = 10000,
        stage3_seq_len: int = 1024,
        train_shard_slug: str | None = None,
        train_events_relpath: str | None = None,
    ) -> dict[str, Path]:
        """Генерирует зеркальную четвёрку GPU-ядер Ping-Pong (``init``, ``a``, ``b``, ``eval``).

        Все тренировочные ядра изолированы от интернета (``enable_internet: False``) и не
        используют ``Kaggle Secrets``. Ядро ``medaittt-train-init`` по умолчанию ограничено
        30-минутным smoke-прогоном (``init_max_hours=0.5``) сохранения/резюма перед циклом
        ``train-a`` ↔ ``train-b``.

        Args:
            out_dir: Корневая директория для папок ядер.
            shard_dataset_slugs: Список полных slug'ов датасетов шардов.
            max_hours: Целевой бюджет одной рабочей сессии обучения (``a``/``b``) в часах.
            init_max_hours: Бюджет независимого smoke-прогона ``medaittt-train-init`` в часах.
            train_stage: Номер этапа обучения (``1`` или ``2``).
            train_steps: Целевое число шагов ``--steps`` для тренировочного этапа.
            eval_regime: Имя пресета режима для ``eval-benchmark``.
            stage3_shard_slug: Явный slug шарда ``pretrain_val`` для ``calibrate-stage3``.
            eval_shard_slug: Явный slug шарда оценки для ``eval-benchmark``.
            stage3_n_segments: Число валидационных сегментов калибровки Этапа 3.
            stage3_seq_len: Длина сегмента калибровки Этапа 3.
            train_shard_slug: Опциональный slug train-шарда для OOD LightGBM-бейзлайна.
            train_events_relpath: Относительный путь к ``events.parquet`` внутри ``train_shard_slug``.

        Returns:
            Словарь ``{slug: path}`` для четырёх ядер Ping-Pong.
        """
        if isinstance(max_hours, bool) or not math.isfinite(max_hours) or max_hours <= 0.0:
            raise ValueError(f"Параметр max_hours должен быть конечным и > 0, получено: {max_hours!r}")
        if isinstance(init_max_hours, bool) or not math.isfinite(init_max_hours) or init_max_hours <= 0.0:
            raise ValueError(
                f"Параметр init_max_hours должен быть конечным и > 0, получено: {init_max_hours!r}"
            )
        _validate_train_stage_and_steps(train_stage, train_steps)
        cleaned_slugs = _clean_slug_list(shard_dataset_slugs)
        if eval_shard_slug is not None and not eval_shard_slug.strip():
            raise ValueError("Параметр eval_shard_slug не должен быть пустым.")
        root = Path(out_dir)
        # В dataset_sources Kaggle допускает строго 2-сегментный slug owner/dataset без подпутей.
        base_dataset_slugs = [_split_kaggle_slug_and_subpath(slug)[0] for slug in cleaned_slugs]
        datasets: list[str] = []
        for ds_slug in (self.code_dataset_slug, *base_dataset_slugs):
            if ds_slug not in datasets:
                datasets.append(ds_slug)
        eval_datasets = list(datasets)
        for extra_slug in (stage3_shard_slug, eval_shard_slug, train_shard_slug):
            if extra_slug is not None and extra_slug.strip():
                extra_base = _split_kaggle_slug_and_subpath(extra_slug)[0]
                if extra_base not in eval_datasets:
                    eval_datasets.append(extra_base)
        install_cell = _install_wheel_cell(_CODE_DATASET_SLUG)

        init_dir = self._write_gpu_kernel(
            root,
            _TRAIN_INIT_SLUG,
            [
                install_cell,
                _train_worker_cell(
                    _TRAIN_INIT_SLUG,
                    cleaned_slugs,
                    init_max_hours,
                    True,
                    train_stage=train_stage,
                    train_steps=train_steps,
                ),
            ],
            dataset_sources=datasets,
            kernel_sources=[],
        )
        train_a_dir = self._write_gpu_kernel(
            root,
            _TRAIN_A_SLUG,
            [
                install_cell,
                _train_worker_cell(
                    _TRAIN_A_SLUG,
                    cleaned_slugs,
                    max_hours,
                    False,
                    train_stage=train_stage,
                    train_steps=train_steps,
                ),
            ],
            dataset_sources=datasets,
            kernel_sources=[self._kernel_id(_TRAIN_B_SLUG)],
        )
        train_b_dir = self._write_gpu_kernel(
            root,
            _TRAIN_B_SLUG,
            [
                install_cell,
                _train_worker_cell(
                    _TRAIN_B_SLUG,
                    cleaned_slugs,
                    max_hours,
                    False,
                    train_stage=train_stage,
                    train_steps=train_steps,
                ),
            ],
            dataset_sources=datasets,
            kernel_sources=[self._kernel_id(_TRAIN_A_SLUG)],
        )
        eval_dir = self._write_gpu_kernel(
            root,
            _EVAL_SLUG,
            [
                install_cell,
                _eval_worker_cell(
                    cleaned_slugs,
                    eval_regime=eval_regime,
                    stage3_shard_slug=stage3_shard_slug,
                    eval_shard_slug=eval_shard_slug,
                    stage3_n_segments=stage3_n_segments,
                    stage3_seq_len=stage3_seq_len,
                    train_shard_slug=train_shard_slug,
                    train_events_relpath=train_events_relpath,
                ),
            ],
            dataset_sources=eval_datasets,
            kernel_sources=[self._kernel_id(_TRAIN_A_SLUG), self._kernel_id(_TRAIN_B_SLUG)],
        )
        return {
            _TRAIN_INIT_SLUG: init_dir,
            _TRAIN_A_SLUG: train_a_dir,
            _TRAIN_B_SLUG: train_b_dir,
            _EVAL_SLUG: eval_dir,
        }

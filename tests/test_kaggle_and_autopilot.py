"""Тесты генератора Kaggle Ping-Pong, BOM-guard, AutopilotOrchestrator и CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from medaittt.kaggle.autopilot import (
    AutopilotOrchestrator,
    AutopilotState,
    QuotaPolicy,
)
from medaittt.kaggle.generator import (
    UTF8_BOM,
    KagglePackageGenerator,
    assert_no_utf8_bom,
    wait_for_dataset_file_size,
    write_json_utf8_no_bom,
)


def _assert_tree_has_no_bom(root: Path) -> None:
    """Проверяет отсутствие UTF-8 BOM во всех файлах внутри указанного каталога."""
    for file_path in sorted(root.rglob("*")):
        if file_path.is_file():
            assert_no_utf8_bom(file_path)


def _make_fake_kaggle_dir(tmp_path: Path, username: str = "tester") -> Path:
    """Генерирует валидный пакет Ping-Pong ядер для тестов оркестратора."""
    gen = KagglePackageGenerator(username)
    gen.generate_ping_pong_kernels(
        tmp_path / "kernels",
        shard_dataset_slugs=[f"{username}/medaittt-shard-tier0"],
        max_hours=10.75,
    )
    return tmp_path / "kernels"


def _write_session_json(
    output_dir: Path,
    *,
    status: str = "time_budget_reached",
    global_step: int = 100,
    total_steps: int = 500,
    last_loss: float | None = 1.25,
    has_nan: bool = False,
    config_fingerprint: str = "abc123",
) -> None:
    """Записывает тестовый ``session.json`` в директорию имитации выхода Kaggle."""
    payload: dict[str, Any] = {
        "status": status,
        "stage": 1,
        "global_step": global_step,
        "total_steps": total_steps,
        "last_loss": last_loss,
        "has_nan": has_nan,
        "config_fingerprint": config_fingerprint,
    }
    write_json_utf8_no_bom(output_dir / "session.json", payload)


def test_ping_pong_topology_and_no_secrets_no_bom(tmp_path: Path) -> None:
    """Проверяет зеркальную топологию Ping-Pong, CPU-шардинг, отсутствие секретов и BOM."""
    gen = KagglePackageGenerator("meduser")
    fake_whl = tmp_path / "medaittt-0.1.0-py3-none-any.whl"
    fake_whl.write_bytes(b"wheel-bytes-payload")

    code_dir = gen.generate_code_dataset(fake_whl, tmp_path / "code_ds")
    code_meta = json.loads((code_dir / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert code_meta["id"] == "meduser/medaittt-code"
    assert (code_dir / fake_whl.name).read_bytes() == b"wheel-bytes-payload"

    shard_dirs = gen.generate_cloud_sharding_kernels(tmp_path / "sharding", public_datasets=True)
    assert len(shard_dirs) >= 1
    for shard_kernel_dir in shard_dirs:
        s_meta = json.loads((shard_kernel_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert s_meta["enable_gpu"] is False
        assert s_meta["enable_internet"] is True
        assert s_meta["is_private"] is False
    _assert_tree_has_no_bom(tmp_path / "sharding")

    kernels = gen.generate_ping_pong_kernels(
        tmp_path / "kernels",
        shard_dataset_slugs=["meduser/medaittt-shard-tier0"],
        max_hours=10.75,
    )
    assert set(kernels.keys()) == {
        "medaittt-train-init",
        "medaittt-train-a",
        "medaittt-train-b",
        "medaittt-eval",
    }

    meta_a = json.loads((kernels["medaittt-train-a"] / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta_b = json.loads((kernels["medaittt-train-b"] / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta_init = json.loads((kernels["medaittt-train-init"] / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta_eval = json.loads((kernels["medaittt-eval"] / "kernel-metadata.json").read_text(encoding="utf-8"))

    assert meta_a["kernel_sources"] == ["meduser/medaittt-train-b"]
    assert meta_b["kernel_sources"] == ["meduser/medaittt-train-a"]
    assert meta_init["kernel_sources"] == []
    assert meta_eval["kernel_sources"] == ["meduser/medaittt-train-a", "meduser/medaittt-train-b"]

    for meta in (meta_init, meta_a, meta_b, meta_eval):
        assert meta["enable_gpu"] is True
        assert meta["enable_internet"] is False
        assert "meduser/medaittt-code" in meta["dataset_sources"]
        assert "meduser/medaittt-shard-tier0" in meta["dataset_sources"]

    # Проверяем отсутствие секретов во всех сгенерированных файлах ядер и кода.
    for file_path in (tmp_path / "kernels").rglob("*"):
        if file_path.is_file():
            content = file_path.read_text(encoding="utf-8")
            assert "UserSecretsClient" not in content
            assert "kaggle_secrets" not in content
            assert "KAGGLE_KEY" not in content

    _assert_tree_has_no_bom(tmp_path / "code_ds")
    _assert_tree_has_no_bom(tmp_path / "kernels")


def test_bom_guard_and_wait_for_dataset_file_size_csv_and_json(tmp_path: Path) -> None:
    """Проверяет отказ на UTF-8 BOM и ожидание обновления размера `.whl` в CSV и JSON."""
    bom_file = tmp_path / "bad.json"
    bom_file.write_bytes(UTF8_BOM + b'{"ok": true}')
    with pytest.raises(ValueError, match="BOM"):
        assert_no_utf8_bom(bom_file)

    clean_file = tmp_path / "clean.json"
    write_json_utf8_no_bom(clean_file, {"ok": True, "label": "тест"})
    assert_no_utf8_bom(clean_file)
    assert not clean_file.read_bytes().startswith(UTF8_BOM)

    # Сценарий 1: CSV-вывод Kaggle CLI сначала отдаёт старый размер 10240, затем 20480.
    csv_responses = iter(
        [
            "name,size,creationDate\nmedaittt-0.1.0-py3-none-any.whl,10240,2026-12-28\n",
            "name,size,creationDate\nmedaittt-0.1.0-py3-none-any.whl,10240,2026-12-28\n",
            "name,size,creationDate\nmedaittt-0.1.0-py3-none-any.whl,20480,2026-12-28\n",
        ]
    )
    csv_calls: list[list[str]] = []

    def csv_runner(cmd: list[str]) -> str:
        csv_calls.append(cmd)
        return next(csv_responses)

    wait_for_dataset_file_size(
        csv_runner,
        "meduser/medaittt-code",
        "medaittt-0.1.0-py3-none-any.whl",
        expected_bytes=20480,
        max_attempts=5,
        poll_sec=0.0,
    )
    assert len(csv_calls) == 3

    # Сценарий 2: JSON-вывод Kaggle CLI переходит от 10240 к 20480.
    json_responses = iter(
        [
            json.dumps({"files": [{"name": "medaittt-0.1.0-py3-none-any.whl", "totalBytes": 10240}]}),
            json.dumps({"files": [{"name": "medaittt-0.1.0-py3-none-any.whl", "totalBytes": 20480}]}),
        ]
    )
    wait_for_dataset_file_size(
        lambda _cmd: next(json_responses),
        "meduser/medaittt-code",
        "medaittt-0.1.0-py3-none-any.whl",
        expected_bytes=20480,
        max_attempts=4,
        poll_sec=0.0,
    )

    # Сценарий 3: старый размер не меняется за max_attempts -> TimeoutError.
    with pytest.raises(TimeoutError, match="20480"):
        wait_for_dataset_file_size(
            lambda _cmd: "name,size\nmedaittt-0.1.0-py3-none-any.whl,10240\n",
            "meduser/medaittt-code",
            "medaittt-0.1.0-py3-none-any.whl",
            expected_bytes=20480,
            max_attempts=3,
            poll_sec=0.0,
        )


@pytest.mark.parametrize(
    ("remaining_hours", "expected_status", "expected_hours", "expect_push"),
    [
        (22.0, "RUNNING", 10.75, True),
        (7.0, "RUNNING", 5.75, True),
        (2.0, "WAITING_QUOTA", None, False),
    ],
)
def test_autopilot_quota_transitions(
    tmp_path: Path,
    remaining_hours: float,
    expected_status: str,
    expected_hours: float | None,
    expect_push: bool,
) -> None:
    """Проверяет выбор полной, fill-in и ожидающей стратегии по остатку GPU-квоты."""
    kernels_dir = _make_fake_kaggle_dir(tmp_path)
    state_path = tmp_path / "state.json"
    init_state = AutopilotState(
        status="RUNNING",
        active_slot="medaittt-train-a",
        next_slot="medaittt-train-b",
        remaining_gpu_hours=remaining_hours,
        last_loss=1.5,
        expected_fingerprint="abc123",
    )
    write_json_utf8_no_bom(state_path, init_state.to_dict())

    commands: list[list[str]] = []

    def fake_cli(cmd: list[str]) -> str:
        commands.append(cmd)
        if cmd[:3] == ["kaggle", "kernels", "status"]:
            return 'tester/medaittt-train-a has status "complete"'
        if cmd[:3] == ["kaggle", "kernels", "output"]:
            out_idx = cmd.index("-p") + 1
            _write_session_json(Path(cmd[out_idx]), config_fingerprint="abc123", last_loss=1.2)
            return "Output downloaded"
        if cmd[:3] == ["kaggle", "kernels", "push"]:
            return "Kernel pushed successfully"
        raise AssertionError(f"Неожиданная команда Kaggle CLI: {cmd}")

    orch = AutopilotOrchestrator(
        state_path=state_path,
        kernels_dir=kernels_dir,
        kaggle_username="tester",
        quota_policy=QuotaPolicy(
            weekly_gpu_hours=30.0,
            target_session_hours=10.75,
            safety_margin_hours=1.25,
            min_fill_in_hours=2.5,
        ),
        cli_runner=fake_cli,
        dry_run=False,
        work_download_dir=tmp_path / "dl",
    )
    result = orch.step(remaining_gpu_hours=remaining_hours)

    assert result.state.status == expected_status
    assert result.planned_hours == expected_hours

    output_cmds = [cmd for cmd in commands if cmd[:3] == ["kaggle", "kernels", "output"]]
    assert len(output_cmds) == 1
    assert "--file-pattern" in output_cmds[0]
    pattern_val = output_cmds[0][output_cmds[0].index("--file-pattern") + 1]
    assert pattern_val == r"(session\.json|metrics\.jsonl)$"

    push_cmds = [cmd for cmd in commands if cmd[:3] == ["kaggle", "kernels", "push"]]
    if expect_push:
        assert len(push_cmds) == 1
        assert push_cmds[0][-1].endswith("medaittt-train-b")
        assert result.state.active_slot == "medaittt-train-b"
        assert result.state.next_slot == "medaittt-train-a"
    else:
        assert len(push_cmds) == 0

    assert_no_utf8_bom(state_path)


def test_autopilot_anomalies_dry_run_and_transient_retry(tmp_path: Path) -> None:
    """Проверяет NaN/mismatch/loss-spike паузы, dry_run по умолчанию и однократный ретрай."""
    kernels_dir = _make_fake_kaggle_dir(tmp_path)

    # 1. has_nan -> PAUSED_NEEDS_HUMAN + payload для GitHub Issue.
    nan_state_path = tmp_path / "nan_state.json"
    write_json_utf8_no_bom(
        nan_state_path,
        AutopilotState(
            status="RUNNING",
            active_slot="medaittt-train-a",
            next_slot="medaittt-train-b",
            remaining_gpu_hours=25.0,
            last_loss=1.0,
            expected_fingerprint="fp_ok",
        ).to_dict(),
    )
    nan_cmds: list[list[str]] = []

    def nan_cli(cmd: list[str]) -> str:
        nan_cmds.append(cmd)
        if cmd[:3] == ["kaggle", "kernels", "status"]:
            return 'tester/medaittt-train-a has status "complete"'
        if cmd[:3] == ["kaggle", "kernels", "output"]:
            _write_session_json(
                Path(cmd[cmd.index("-p") + 1]),
                has_nan=True,
                last_loss=None,
                config_fingerprint="fp_ok",
            )
            return "ok"
        raise AssertionError(f"Не должен выполняться push при NaN: {cmd}")

    nan_orch = AutopilotOrchestrator(
        state_path=nan_state_path,
        kernels_dir=kernels_dir,
        kaggle_username="tester",
        cli_runner=nan_cli,
        dry_run=False,
        work_download_dir=tmp_path / "dl_nan",
    )
    nan_res = nan_orch.step(remaining_gpu_hours=25.0)
    assert nan_res.state.status == "PAUSED_NEEDS_HUMAN"
    assert nan_res.state.issue_payload is not None
    assert "nan" in nan_res.state.issue_payload["reason"]

    # 2. fingerprint_mismatch -> PAUSED_NEEDS_HUMAN.
    fp_state_path = tmp_path / "fp_state.json"
    write_json_utf8_no_bom(
        fp_state_path,
        AutopilotState(
            status="RUNNING",
            active_slot="medaittt-train-a",
            next_slot="medaittt-train-b",
            remaining_gpu_hours=25.0,
            last_loss=1.0,
            expected_fingerprint="fp_expected",
        ).to_dict(),
    )

    def fp_cli(cmd: list[str]) -> str:
        if cmd[:3] == ["kaggle", "kernels", "status"]:
            return 'tester/medaittt-train-a has status "complete"'
        if cmd[:3] == ["kaggle", "kernels", "output"]:
            _write_session_json(
                Path(cmd[cmd.index("-p") + 1]),
                last_loss=1.0,
                config_fingerprint="fp_wrong",
            )
            return "ok"
        raise AssertionError(f"Не должен выполняться push при mismatch: {cmd}")

    fp_res = AutopilotOrchestrator(
        state_path=fp_state_path,
        kernels_dir=kernels_dir,
        kaggle_username="tester",
        cli_runner=fp_cli,
        dry_run=False,
        work_download_dir=tmp_path / "dl_fp",
    ).step(remaining_gpu_hours=25.0)
    assert fp_res.state.status == "PAUSED_NEEDS_HUMAN"
    assert fp_res.state.issue_payload is not None
    assert fp_res.state.issue_payload["reason"] == "fingerprint_mismatch"

    # 3. Значение dry_run по умолчанию == True (ни одного вызова push).
    dry_state_path = tmp_path / "dry_state.json"
    write_json_utf8_no_bom(
        dry_state_path,
        AutopilotState(
            status="RUNNING",
            active_slot="medaittt-train-a",
            next_slot="medaittt-train-b",
            remaining_gpu_hours=25.0,
        ).to_dict(),
    )
    dry_cmds: list[list[str]] = []

    def dry_cli(cmd: list[str]) -> str:
        dry_cmds.append(cmd)
        if cmd[:3] == ["kaggle", "kernels", "status"]:
            return 'tester/medaittt-train-a has status "complete"'
        if cmd[:3] == ["kaggle", "kernels", "output"]:
            _write_session_json(Path(cmd[cmd.index("-p") + 1]), last_loss=1.0)
            return "ok"
        raise AssertionError(f"В dry_run push запрещён: {cmd}")

    dry_orch = AutopilotOrchestrator(
        state_path=dry_state_path,
        kernels_dir=kernels_dir,
        kaggle_username="tester",
        cli_runner=dry_cli,
        work_download_dir=tmp_path / "dl_dry",
    )
    assert dry_orch.dry_run is True
    dry_res = dry_orch.step(remaining_gpu_hours=25.0)
    assert dry_res.planned_hours == 10.75
    assert any(cmd[:3] == ["kaggle", "kernels", "push"] for cmd in dry_res.planned_commands)
    assert not any(cmd[:3] == ["kaggle", "kernels", "push"] for cmd in dry_cmds)

    # 4. Однократный ретрай на ошибке Kaggle CLI, затем пауза при повторном сбое.
    retry_state_path = tmp_path / "retry_state.json"
    write_json_utf8_no_bom(
        retry_state_path,
        AutopilotState(
            status="RUNNING",
            active_slot="medaittt-train-a",
            next_slot="medaittt-train-b",
            remaining_gpu_hours=25.0,
        ).to_dict(),
    )
    retry_cmds: list[list[str]] = []

    def err_cli(cmd: list[str]) -> str:
        retry_cmds.append(cmd)
        if cmd[:3] == ["kaggle", "kernels", "status"]:
            return 'tester/medaittt-train-a has status "error"'
        if cmd[:3] == ["kaggle", "kernels", "push"]:
            return "retry pushed"
        raise AssertionError(f"Неожиданная команда: {cmd}")

    retry_orch = AutopilotOrchestrator(
        state_path=retry_state_path,
        kernels_dir=kernels_dir,
        kaggle_username="tester",
        cli_runner=err_cli,
        dry_run=False,
        work_download_dir=tmp_path / "dl_retry",
    )
    first_err = retry_orch.step(remaining_gpu_hours=25.0)
    assert first_err.state.status == "RUNNING"
    assert first_err.state.retry_count == 1
    assert any(cmd[:3] == ["kaggle", "kernels", "push"] for cmd in retry_cmds)

    second_err = retry_orch.step(remaining_gpu_hours=25.0)
    assert second_err.state.status == "PAUSED_NEEDS_HUMAN"
    assert second_err.state.issue_payload is not None
    assert second_err.state.issue_payload["reason"] == "transient_error_exhausted"


def test_cli_end_to_end_smoke_cpu(tmp_path: Path) -> None:
    """Сквозной smoke-test CLI: shard -> train-session -> calibrate-stage3 -> eval-benchmark."""
    py = sys.executable
    medaittt_bin = Path(py).parent / ("medaittt.exe" if sys.platform == "win32" else "medaittt")
    cli_entry = [str(medaittt_bin)] if medaittt_bin.is_file() else [py, "-m", "medaittt.cli"]
    shard_dir = tmp_path / "shard"
    work_dir = tmp_path / "train"
    stage3_path = tmp_path / "stage3_artifacts.pt"
    eval_dir = tmp_path / "eval"

    # При n_subjects=4 субъект synth_0002 детерминированно попадает в pretrain_val,
    # а 64 токена по 60 с (3840 с) перекрывают skip+t_cal=2700 с режима intraop_fast.
    commands = [
        [
            *cli_entry,
            "shard",
            "--synthetic",
            "--out-dir",
            str(shard_dir),
            "--n-subjects",
            "4",
            "--n-tokens",
            "64",
            "--cal-tokens",
            "20",
            "--dt-sec",
            "60",
            "--seed",
            "7",
        ],
        [
            py,
            "-m",
            "medaittt.cli",
            "train-session",
            "--shard-dir",
            str(shard_dir),
            "--work-dir",
            str(work_dir),
            "--preset",
            "tiny",
            "--steps",
            "4",
            "--batch-size",
            "2",
            "--seq-len",
            "32",
            "--checkpoint-every",
            "2",
        ],
        [
            py,
            "-m",
            "medaittt.cli",
            "calibrate-stage3",
            "--shard-dir",
            str(shard_dir),
            "--checkpoint",
            str(work_dir / "checkpoint.pt"),
            "--out",
            str(stage3_path),
            "--preset",
            "tiny",
            "--n-segments",
            "2",
            "--seq-len",
            "32",
        ],
        [
            *cli_entry,
            "eval-benchmark",
            "--shard-dir",
            str(shard_dir),
            "--checkpoint",
            str(work_dir / "checkpoint.pt"),
            "--stage3",
            str(stage3_path),
            "--out-dir",
            str(eval_dir),
            "--preset",
            "tiny",
            "--regime",
            "intraop_fast",
            "--clinical-rule",
            "auto",
            "--rank-scan",
            "1",
            "--monitor-n-cal-steps",
            "1",
        ],
    ]

    for cmd in commands:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        assert proc.returncode == 0, f"Команда завершилась с ошибкой {cmd}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    report_path = eval_dir / "benchmark_report.json"
    assert report_path.exists()
    assert (eval_dir / "benchmark_report.md").exists()
    assert_no_utf8_bom(work_dir / "session.json")
    assert_no_utf8_bom(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert "clinical_rule_nightsignal" in report["configurations"]
    assert "full_medaittt" in report["configurations"]

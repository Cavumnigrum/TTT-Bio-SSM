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
    """Проверяет зеркальную топологию Ping-Pong, CPU-шардинг, лицензии, отсутствие секретов и BOM."""
    gen = KagglePackageGenerator("meduser")
    fake_whl = tmp_path / "medaittt-0.1.0-py3-none-any.whl"
    fake_whl.write_bytes(b"wheel-bytes-payload")

    code_dir = gen.generate_code_dataset(fake_whl, tmp_path / "code_ds")
    code_meta = json.loads((code_dir / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert code_meta["id"] == "meduser/medaittt-code"
    assert (code_dir / fake_whl.name).read_bytes() == b"wheel-bytes-payload"

    shard_dirs = gen.generate_cloud_sharding_kernels(
        tmp_path / "sharding",
        public_datasets=True,
        source_dataset_slugs={"cinc2019": "physionet/cinc2019-raw"},
        license_overrides={"stanford_covid": "CC-BY-4.0"},
    )
    assert len(shard_dirs) == 3
    for shard_kernel_dir in shard_dirs:
        s_meta = json.loads((shard_kernel_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert s_meta["enable_gpu"] is False
        assert s_meta["enable_internet"] is True
        assert s_meta["is_private"] is False
        assert s_meta["id"] not in s_meta["dataset_sources"]
        nb_text = (shard_kernel_dir / s_meta["code_file"]).read_text(encoding="utf-8")
        assert "CC0-1.0" not in nb_text
        assert "CC-BY-4.0" in nb_text
        assert f"{s_meta['id']}-out" in nb_text
        if s_meta["title"] == "medaittt-shard-clinical":
            assert "physionet/cinc2019-raw" in s_meta["dataset_sources"]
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

    # Проверяем продакшен-флаги base_12m, 30-мин smoke-бюджет init и DEFAULT_MAX_HOURS.
    nb_init_text = (kernels["medaittt-train-init"] / "medaittt-train-init.ipynb").read_text(encoding="utf-8")
    nb_a_text = (kernels["medaittt-train-a"] / "medaittt-train-a.ipynb").read_text(encoding="utf-8")
    nb_b_text = (kernels["medaittt-train-b"] / "medaittt-train-b.ipynb").read_text(encoding="utf-8")
    assert "DEFAULT_MAX_HOURS = 0.5000" in nb_init_text
    assert "DEFAULT_MAX_HOURS = 10.7500" in nb_a_text
    assert "DEFAULT_MAX_HOURS = 10.7500" in nb_b_text
    assert "'--batch-size', '4'" in nb_a_text
    assert "'--seq-len', '1024'" in nb_a_text
    assert "'--checkpoint-every', '100'" in nb_a_text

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
        assert expected_hours is not None
        nb_b_path = kernels_dir / "medaittt-train-b" / "medaittt-train-b.ipynb"
        assert f"DEFAULT_MAX_HOURS = {expected_hours:.4f}" in nb_b_path.read_text(encoding="utf-8")
        assert_no_utf8_bom(nb_b_path)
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
    assert nan_res.should_open_issue is True
    assert nan_res.state.issue_payload is not None
    assert "nan" in nan_res.state.issue_payload["reason"]
    nan_repeat = nan_orch.step(remaining_gpu_hours=25.0)
    assert nan_repeat.should_open_issue is False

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
    assert dry_res.state.active_slot == "medaittt-train-a"
    assert dry_res.state.next_slot == "medaittt-train-b"
    assert "dry_run_push" in dry_res.state.last_decision

    # 3б. dry_run=True из IDLE не должен переводить state.status в RUNNING.
    dry_idle_path = tmp_path / "dry_idle.json"
    write_json_utf8_no_bom(
        dry_idle_path,
        AutopilotState(status="IDLE", active_slot="medaittt-train-a", next_slot="medaittt-train-a").to_dict(),
    )
    dry_idle_res = AutopilotOrchestrator(
        state_path=dry_idle_path,
        kernels_dir=kernels_dir,
        kaggle_username="tester",
        cli_runner=dry_cli,
        work_download_dir=tmp_path / "dl_dry_idle",
    ).step(remaining_gpu_hours=20.0)
    assert dry_idle_res.state.status == "IDLE"
    assert dry_idle_res.state.active_slot == "medaittt-train-a"
    assert dry_idle_res.planned_hours == 10.75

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
    """Сквозной smoke-test CLI: --help (subprocess) + shard -> train-session -> calibrate-stage3 -> eval-benchmark."""
    from medaittt.cli import main as cli_main

    py = sys.executable
    medaittt_bin = Path(py).parent / ("medaittt.exe" if sys.platform == "win32" else "medaittt")
    cli_entry = [str(medaittt_bin)] if medaittt_bin.is_file() else [py, "-m", "medaittt.cli"]
    shard_dir = tmp_path / "shard"
    work_dir = tmp_path / "train"
    stage3_path = tmp_path / "stage3_artifacts.pt"
    eval_dir = tmp_path / "eval"

    # Проверяем реальный установленный бинарник CLI через лёгкий stdlib --help.
    help_cmd = [*cli_entry, "--help"]
    proc = subprocess.run(
        help_cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc.returncode == 0, f"Команда завершилась с ошибкой {help_cmd}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    # При n_subjects=4 субъект synth_0002 детерминированно попадает в pretrain_val,
    # а 20 токенов по 180 с (3600 с) перекрывают skip+t_cal=2700 с режима intraop_fast (окно 1200 с -> 7 точек).
    in_process_cmds = [
        [
            "shard",
            "--synthetic",
            "--out-dir",
            str(shard_dir),
            "--n-subjects",
            "4",
            "--n-tokens",
            "20",
            "--cal-tokens",
            "10",
            "--dt-sec",
            "180",
            "--seed",
            "7",
        ],
        [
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
            "16",
            "--checkpoint-every",
            "2",
        ],
        [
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
            "16",
        ],
        [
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
    for argv in in_process_cmds:
        assert cli_main(argv) == 0, f"Команда CLI вернула ненулевой код: {argv}"

    report_path = eval_dir / "benchmark_report.json"
    assert report_path.exists()
    assert (eval_dir / "benchmark_report.md").exists()
    assert_no_utf8_bom(work_dir / "session.json")
    assert_no_utf8_bom(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert "clinical_rule_nightsignal" in report["configurations"]
    assert "full_medaittt" in report["configurations"]


def test_cli_lazy_imports_and_workflow_injection_safety() -> None:
    """Проверяет отсутствие импорта torch/numpy в medaittt.cli и безопасность autopilot.yml."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, medaittt.cli; assert 'torch' not in sys.modules; assert 'numpy' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"CLI тянет тяжёлые импорты при старте:\n{proc.stderr}"

    wf_path = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "autopilot.yml"
    wf_text = wf_path.read_text(encoding="utf-8")
    assert_no_utf8_bom(wf_path)
    assert "listForRepo" in wf_text
    assert "actions/checkout@v4" in wf_text
    assert "x-access-token:${{ secrets.GITHUB_TOKEN }}" not in wf_text
    # Проверяем, что state_checkout не сохраняет extraheader и не дублирует AUTHORIZATION при push.
    state_block = wf_text.split("Checkout existing autopilot-state branch", 1)[1].split("- name:", 1)[0]
    assert "persist-credentials: false" in state_block
    # Проверяем очистку полуинициализированного state/.git после неудавшегося checkout.
    init_state_block = wf_text.split("Initialize autopilot-state only when branch does not exist", 1)[1].split("- name:", 1)[0]
    assert "rm -rf state" in init_state_block
    assert init_state_block.index("rm -rf state") < init_state_block.index("mkdir -p state")
    assert "git checkout -B autopilot-state" in init_state_block
    # Проверяем, что jobs.autopilot.env не использует запрещённые контексты (runner/steps/job/env).
    job_env_block = wf_text.split("    env:\n", 1)[1].split("    steps:\n", 1)[0]
    for forbidden_ctx in ("${{ runner.", "${{ steps.", "${{ job.", "${{ env."):
        assert forbidden_ctx not in job_env_block, f"Запрещённый контекст {forbidden_ctx} в jobs.autopilot.env"
    # Проверяем, что kaggle-pkg генерируется вне state/ и KAGGLE_PKG_DIR задан на уровне steps.
    assert "runner.temp" in wf_text
    assert "state/kaggle-pkg" not in wf_text
    assert "git add -A" not in wf_text
    assert "git add -- state.json" in wf_text
    assert "git add -- session_plan.json" in wf_text
    assert "code/dist/*.whl" not in wf_text
    assert "Prepare Kaggle package and optional wheel deploy" in wf_text
    prep_block = wf_text.split("Prepare Kaggle package and optional wheel deploy", 1)[1].split("- name:", 1)[0]
    assert "KAGGLE_PKG_DIR: ${{ runner.temp }}/kaggle-pkg" in prep_block
    assert "KAGGLE_API_TOKEN" in prep_block
    assert "medaittt kaggle-make" in prep_block
    assert "if: github.event_name" not in prep_block
    assert "--stage3-shard-slug" in prep_block
    run_step_block = wf_text.split("- name: Run autopilot step", 1)[1].split("- name:", 1)[0]
    assert "KAGGLE_PKG_DIR: ${{ runner.temp }}/kaggle-pkg" in run_step_block
    assert "KAGGLE_API_TOKEN" in run_step_block
    assert "--target-stage" in wf_text

    # Проверяем, что ни один run:-блок не интерполирует github.event.inputs напрямую.
    in_run_block = False
    run_indent = 0
    for line_no, line in enumerate(wf_text.splitlines(), start=1):
        stripped = line.lstrip()
        indent = len(line) - len(stripped)
        if in_run_block and stripped and indent <= run_indent:
            in_run_block = False
        if stripped.startswith("run:"):
            in_run_block = True
            run_indent = indent
            assert "github.event.inputs" not in stripped, f"Инъекция в run: на строке {line_no}"
            continue
        if in_run_block:
            assert "github.event.inputs" not in line, f"Инъекция в run-блоке на строке {line_no}: {line}"
            assert "${{ vars." not in line, f"Прямая интерполяция vars в run-блоке на строке {line_no}"


def test_autopilot_stale_session_cleanup_quota_deduction_and_continue_slot(tmp_path: Path) -> None:
    """Проверяет очистку старого session.json, списание elapsed_sec и перезапуск active_slot."""
    kernels_dir = _make_fake_kaggle_dir(tmp_path)

    # 1. Старый session.json удаляется перед output; если скачивание не дало новый файл -> ретрай.
    stale_dl = tmp_path / "dl_stale" / "medaittt-train-a"
    stale_dl.mkdir(parents=True, exist_ok=True)
    _write_session_json(stale_dl, last_loss=0.5, config_fingerprint="fp_old")
    (stale_dl / "metrics.jsonl").write_text('{"loss": 0.5}\n', encoding="utf-8")
    stale_state_path = tmp_path / "stale_state.json"
    write_json_utf8_no_bom(
        stale_state_path,
        AutopilotState(status="RUNNING", active_slot="medaittt-train-a", next_slot="medaittt-train-b").to_dict(),
    )

    def empty_output_cli(cmd: list[str]) -> str:
        if cmd[:3] == ["kaggle", "kernels", "status"]:
            return 'tester/medaittt-train-a has status "complete"'
        if cmd[:3] == ["kaggle", "kernels", "output"]:
            return "downloaded nothing"
        if cmd[:3] == ["kaggle", "kernels", "push"]:
            return "retried"
        raise AssertionError(f"Неожиданная команда: {cmd}")

    stale_res = AutopilotOrchestrator(
        state_path=stale_state_path,
        kernels_dir=kernels_dir,
        kaggle_username="tester",
        cli_runner=empty_output_cli,
        dry_run=False,
        work_download_dir=tmp_path / "dl_stale",
    ).step()
    assert stale_res.action == "retry"
    assert stale_res.state.retry_count == 1
    assert not (stale_dl / "session.json").exists()
    assert not (stale_dl / "metrics.jsonl").exists()

    # 2. Автоматическое списание elapsed_sec / 3600.0 из remaining_gpu_hours.
    quota_state_path = tmp_path / "quota_state.json"
    write_json_utf8_no_bom(
        quota_state_path,
        AutopilotState(
            status="RUNNING",
            active_slot="medaittt-train-a",
            next_slot="medaittt-train-b",
            remaining_gpu_hours=20.0,
            last_loss=1.0,
            expected_fingerprint="fp_ok",
        ).to_dict(),
    )

    def elapsed_cli(cmd: list[str]) -> str:
        if cmd[:3] == ["kaggle", "kernels", "status"]:
            return 'tester/medaittt-train-a has status "complete"'
        if cmd[:3] == ["kaggle", "kernels", "output"]:
            out_dir = Path(cmd[cmd.index("-p") + 1])
            write_json_utf8_no_bom(
                out_dir / "session.json",
                {
                    "status": "time_budget_reached",
                    "stage": 1,
                    "global_step": 50,
                    "total_steps": 500,
                    "last_loss": 0.9,
                    "elapsed_sec": 18000.0,
                    "config_fingerprint": "fp_ok",
                },
            )
            return "ok"
        if cmd[:3] == ["kaggle", "kernels", "push"]:
            return "pushed"
        raise AssertionError(f"Неожиданная команда: {cmd}")

    quota_res = AutopilotOrchestrator(
        state_path=quota_state_path,
        kernels_dir=kernels_dir,
        kaggle_username="tester",
        cli_runner=elapsed_cli,
        dry_run=False,
        work_download_dir=tmp_path / "dl_quota",
    ).step()
    assert quota_res.state.remaining_gpu_hours == pytest.approx(15.0)
    assert quota_res.planned_hours == 10.75

    # 3. action == "continue" перезапускает именно упавший active_slot (train-b), а не соседний train-a.
    cont_state_path = tmp_path / "cont_state.json"
    write_json_utf8_no_bom(
        cont_state_path,
        AutopilotState(
            status="PAUSED_NEEDS_HUMAN",
            active_slot="medaittt-train-b",
            next_slot="medaittt-train-a",
            remaining_gpu_hours=18.0,
            issue_payload={"title": "paused", "ts_utc": "2026-12-28T00:00:00+00:00"},
            issue_opened_for_ts="2026-12-28T00:00:00+00:00",
        ).to_dict(),
    )
    pushed_slots: list[str] = []

    def cont_cli(cmd: list[str]) -> str:
        if cmd[:3] == ["kaggle", "kernels", "push"]:
            pushed_slots.append(Path(cmd[-1]).name)
            return "ok"
        raise AssertionError(f"Неожиданная команда: {cmd}")

    cont_res = AutopilotOrchestrator(
        state_path=cont_state_path,
        kernels_dir=kernels_dir,
        kaggle_username="tester",
        cli_runner=cont_cli,
        dry_run=False,
        work_download_dir=tmp_path / "dl_cont",
    ).step(action="continue")
    assert pushed_slots == ["medaittt-train-b"]
    assert cont_res.state.status == "RUNNING"
    assert cont_res.state.active_slot == "medaittt-train-b"
    assert cont_res.state.next_slot == "medaittt-train-a"
    assert cont_res.state.issue_opened_for_ts is None


def test_cli_shard_lazy_factories_and_dataset_id_in_process(tmp_path: Path) -> None:
    """[C1] In-process проверка ``main(["shard", ...])`` для ``cinc2019`` и ``wearable_pretrain``."""
    from medaittt.cli import main as cli_main

    cinc_in = tmp_path / "cinc_raw"
    cinc_in.mkdir()
    (cinc_in / "p00001.psv").write_text(
        "HR|O2Sat|Temp|SBP|MAP|DBP|Resp|ICULOS|SepsisLabel\n"
        "72|98|36.8|120|85|70|14|1|0\n"
        "80|97|37.0|118|84|69|16|2|0\n",
        encoding="utf-8",
    )
    cinc_out = tmp_path / "cinc_shard"
    assert cli_main(["shard", "--dataset", "cinc2019", "--input-dir", str(cinc_in), "--out-dir", str(cinc_out)]) == 0
    cinc_manifest = json.loads((cinc_out / "manifest.json").read_text(encoding="utf-8"))
    assert cinc_manifest["dataset_id"] == "cinc2019"

    wear_in = tmp_path / "wear_raw"
    wear_in.mkdir()
    (wear_in / "w01.csv").write_text(
        "t_sec,HR,EDA,TEMP\n"
        "0,70,0.5,33.1\n"
        "60,72,0.6,33.2\n",
        encoding="utf-8",
    )
    wear_default_out = tmp_path / "wear_default_shard"
    assert (
        cli_main(["shard", "--dataset", "wearable_pretrain", "--input-dir", str(wear_in), "--out-dir", str(wear_default_out)])
        == 0
    )
    assert json.loads((wear_default_out / "manifest.json").read_text(encoding="utf-8"))["dataset_id"] == "wearable_pretrain"

    wear_custom_out = tmp_path / "wear_custom_shard"
    assert (
        cli_main(
            [
                "shard",
                "--dataset",
                "wearable_pretrain",
                "--dataset-id",
                "wildppg",
                "--input-dir",
                str(wear_in),
                "--out-dir",
                str(wear_custom_out),
            ]
        )
        == 0
    )
    assert json.loads((wear_custom_out / "manifest.json").read_text(encoding="utf-8"))["dataset_id"] == "wildppg"


def test_parse_kernel_status_strips_enum_prefix_and_mid_session_spike_and_dry_run_quota(
    tmp_path: Path,
) -> None:
    """[I1][I5][I6] Проверяет префикс ``KernelWorkerStatus.``, всплеск в хвосте и квоту в ``dry_run``."""
    from medaittt.kaggle.autopilot import _parse_kernel_status

    assert _parse_kernel_status("KernelWorkerStatus.COMPLETE") == "complete"
    assert _parse_kernel_status('tester/medaittt-train-a has status "KernelWorkerStatus.RUNNING"') == "running"
    assert _parse_kernel_status(json.dumps({"status": "KernelWorkerStatus.ERROR"})) == "error"

    kernels_dir = _make_fake_kaggle_dir(tmp_path)

    # [I5b] В dry_run=True elapsed_sec не должен списывать remaining_gpu_hours.
    dry_state_path = tmp_path / "dry_quota_state.json"
    write_json_utf8_no_bom(
        dry_state_path,
        AutopilotState(
            status="RUNNING",
            active_slot="medaittt-train-a",
            next_slot="medaittt-train-b",
            remaining_gpu_hours=20.0,
            last_loss=1.0,
            expected_fingerprint="fp_ok",
        ).to_dict(),
    )

    def dry_elapsed_cli(cmd: list[str]) -> str:
        if cmd[:3] == ["kaggle", "kernels", "status"]:
            return 'tester/medaittt-train-a has status "KernelWorkerStatus.COMPLETE"'
        if cmd[:3] == ["kaggle", "kernels", "output"]:
            out_dir = Path(cmd[cmd.index("-p") + 1])
            write_json_utf8_no_bom(
                out_dir / "session.json",
                {
                    "status": "time_budget_reached",
                    "stage": 1,
                    "global_step": 10,
                    "total_steps": 100,
                    "last_loss": 0.9,
                    "elapsed_sec": 18000.0,
                    "config_fingerprint": "fp_ok",
                },
            )
            return "ok"
        raise AssertionError(f"В dry_run push запрещён: {cmd}")

    dry_res = AutopilotOrchestrator(
        state_path=dry_state_path,
        kernels_dir=kernels_dir,
        kaggle_username="tester",
        cli_runner=dry_elapsed_cli,
        dry_run=True,
        work_download_dir=tmp_path / "dl_dry_quota",
    ).step()
    assert dry_res.action == "dry_run_push"
    assert dry_res.state.remaining_gpu_hours == pytest.approx(20.0)

    # [I6] Всплеск лосса на предпоследнем шаге (последний нормальный) обязан ставить паузу.
    spike_state_path = tmp_path / "spike_state.json"
    write_json_utf8_no_bom(
        spike_state_path,
        AutopilotState(
            status="RUNNING",
            active_slot="medaittt-train-a",
            next_slot="medaittt-train-b",
            remaining_gpu_hours=20.0,
            last_loss=1.0,
            expected_fingerprint="fp_ok",
        ).to_dict(),
    )

    def spike_cli(cmd: list[str]) -> str:
        if cmd[:3] == ["kaggle", "kernels", "status"]:
            return 'tester/medaittt-train-a has status "KernelWorkerStatus.COMPLETE"'
        if cmd[:3] == ["kaggle", "kernels", "output"]:
            out_dir = Path(cmd[cmd.index("-p") + 1])
            _write_session_json(out_dir, last_loss=1.0, config_fingerprint="fp_ok")
            losses = [1.0, 1.0, 1.0, 1.0, 20.0, 1.0]
            (out_dir / "metrics.jsonl").write_text(
                "\n".join(json.dumps({"loss": val}) for val in losses) + "\n",
                encoding="utf-8",
            )
            return "ok"
        raise AssertionError(f"Не должен выполняться push при всплеске лосса: {cmd}")

    spike_res = AutopilotOrchestrator(
        state_path=spike_state_path,
        kernels_dir=kernels_dir,
        kaggle_username="tester",
        cli_runner=spike_cli,
        dry_run=False,
        work_download_dir=tmp_path / "dl_spike",
    ).step()
    assert spike_res.state.status == "PAUSED_NEEDS_HUMAN"
    assert spike_res.state.issue_payload is not None
    assert spike_res.state.issue_payload["reason"] == "loss_spike"


def test_eval_worker_explicit_params_and_max_hours_finite_guard(tmp_path: Path) -> None:
    """[I2][I8][Minor #1] Проверяет явные параметры eval-ядра и защиту ``math.isfinite``."""
    import ast
    from medaittt.kaggle.generator import update_kernel_max_hours

    gen = KagglePackageGenerator("meduser")
    # При нескольких шардах без stage3_shard_slug -> ValueError.
    with pytest.raises(ValueError, match="stage3_shard_slug"):
        gen.generate_ping_pong_kernels(
            tmp_path / "bad_multi",
            shard_dataset_slugs=["meduser/tier0", "meduser/cinc2019"],
        )
    # Некорректные нечисловые бюджеты -> ValueError.
    for bad_hours in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="конечным"):
            gen.generate_ping_pong_kernels(
                tmp_path / "bad_hours",
                shard_dataset_slugs=["meduser/tier0"],
                max_hours=bad_hours,
            )
        with pytest.raises(ValueError, match="конечным"):
            gen.generate_ping_pong_kernels(
                tmp_path / "bad_init_hours",
                shard_dataset_slugs=["meduser/tier0"],
                init_max_hours=bad_hours,
            )
    with pytest.raises(ValueError, match="train_shard_slug"):
        gen.generate_ping_pong_kernels(
            tmp_path / "bad_events",
            shard_dataset_slugs=["meduser/tier0"],
            train_events_relpath="events.parquet",
        )
    with pytest.raises(ValueError, match="train_events_relpath"):
        gen.generate_ping_pong_kernels(
            tmp_path / "bad_rel",
            shard_dataset_slugs=["meduser/tier0"],
            train_shard_slug="meduser/clinic-a",
            train_events_relpath="../events.parquet",
        )

    kernels = gen.generate_ping_pong_kernels(
        tmp_path / "good_multi",
        shard_dataset_slugs=["meduser/tier0", "meduser/cinc2019"],
        max_hours=10.75,
        init_max_hours=0.5,
        eval_regime="icu_hourly",
        stage3_shard_slug="meduser/tier0",
        stage3_n_segments=256,
        stage3_seq_len=512,
        train_shard_slug="meduser/clinic-a",
        train_events_relpath="sub/events.parquet",
    )
    eval_meta = json.loads((kernels["medaittt-eval"] / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert "meduser/clinic-a" in eval_meta["dataset_sources"]
    eval_nb = json.loads((kernels["medaittt-eval"] / "medaittt-eval.ipynb").read_text(encoding="utf-8"))
    for cell in eval_nb["cells"]:
        ast.parse("".join(cell["source"]))
    eval_src = "".join(eval_nb["cells"][1]["source"])
    assert "'/kaggle/input/tier0'" in eval_src
    assert "'/kaggle/input/cinc2019'" in eval_src
    assert "'--n-segments', '256'" in eval_src
    assert "'--seq-len', '512'" in eval_src
    assert "'--regime', 'icu_hourly'" in eval_src
    assert "'--train-shard-dir'" in eval_src
    assert "'--train-events'" in eval_src
    assert "'sub/events.parquet'" in eval_src

    for bad_hours in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="конечным"):
            update_kernel_max_hours(kernels["medaittt-train-a"], bad_hours)


def test_cli_train_session_forwards_hyperparams_and_warns_fisher(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """[I3] In-process проверка проброса 10 флагов и предупреждения о ``--fisher-from``."""
    from medaittt.cli import main as cli_main
    from medaittt.config import ModelConfig
    from medaittt.model.backbone import MedAITTTModel
    from medaittt.shards.io import TokenShardReader
    from medaittt.train.sampler import DeterministicShardSampler
    from medaittt.train.stages import (
        TimeBudgetSessionRunner,
        TrainSessionConfig,
        run_stage3_calibration,
        save_stage3_artifacts,
    )

    shard_dir = tmp_path / "synth_shard"
    assert (
        cli_main(
            [
                "shard",
                "--synthetic",
                "--out-dir",
                str(shard_dir),
                "--n-subjects",
                "4",
                "--n-tokens",
                "40",
                "--cal-tokens",
                "12",
                "--dt-sec",
                "60",
                "--seed",
                "3",
            ]
        )
        == 0
    )
    model = MedAITTTModel(ModelConfig.tiny())
    with TokenShardReader(shard_dir) as reader:
        val_sampler = DeterministicShardSampler([reader], split="pretrain_val", seq_len=16)
        artifacts = run_stage3_calibration(model, val_sampler, n_segments=2, seed=5)
    stage3_path = tmp_path / "stage3.pt"
    save_stage3_artifacts(artifacts, stage3_path)

    captured_cfgs: list[TrainSessionConfig] = []

    def _fake_runner_init(
        self: Any,
        model: Any,
        sampler: Any,
        config: TrainSessionConfig,
        work_dir: Path,
        *,
        device: Any = None,
        fisher_diags: Any = None,
    ) -> None:
        captured_cfgs.append(config)
        self.fisher_diags = fisher_diags

    monkeypatch.setattr(TimeBudgetSessionRunner, "__init__", _fake_runner_init)
    monkeypatch.setattr(TimeBudgetSessionRunner, "run", lambda self, max_steps=None: {"status": "ok"})

    # 1. С --fisher-from и нулевыми beta_fisher/gamma_ewc должно быть предупреждение в stderr.
    rc1 = cli_main(
        [
            "train-session",
            "--shard-dir",
            str(shard_dir),
            "--work-dir",
            str(tmp_path / "w1"),
            "--preset",
            "tiny",
            "--stage",
            "2",
            "--fisher-from",
            str(stage3_path),
            "--cpu",
        ]
    )
    assert rc1 == 0
    err_text = capsys.readouterr().err
    assert "beta_fisher=0.0" in err_text and "gamma_ewc=0.0" in err_text

    # 2. Все 10 гиперпараметров пробрасываются в TrainSessionConfig без предупреждения.
    rc2 = cli_main(
        [
            "train-session",
            "--shard-dir",
            str(shard_dir),
            "--work-dir",
            str(tmp_path / "w2"),
            "--preset",
            "tiny",
            "--stage",
            "2",
            "--fisher-from",
            str(stage3_path),
            "--beta-fisher",
            "0.5",
            "--gamma-ewc",
            "0.1",
            "--max-frob-radius",
            "none",
            "--init-eta-cal",
            "0.08",
            "--lambda-vic",
            "2.0",
            "--lambda-aux",
            "0.25",
            "--mask-channel-prob",
            "0.1",
            "--modality-dropout-p",
            "0.2",
            "--weight-decay",
            "0.05",
            "--grad-clip-norm",
            "0.5",
            "--cpu",
        ]
    )
    assert rc2 == 0
    assert capsys.readouterr().err == ""
    cfg = captured_cfgs[-1]
    assert cfg.beta_fisher == pytest.approx(0.5)
    assert cfg.gamma_ewc == pytest.approx(0.1)
    assert cfg.max_frob_radius is None
    assert cfg.init_eta_cal == pytest.approx(0.08)
    assert cfg.lambda_vic == pytest.approx(2.0)
    assert cfg.lambda_aux == pytest.approx(0.25)
    assert cfg.mask_channel_prob == pytest.approx(0.1)
    assert cfg.modality_dropout_p == pytest.approx(0.2)
    assert cfg.weight_decay == pytest.approx(0.05)
    assert cfg.grad_clip_norm == pytest.approx(0.5)


def test_cli_kaggle_make_multi_shard_stage2_and_windows_path_guards(tmp_path: Path) -> None:
    """Проверяет 0/1/2+ шардов в kaggle-make, переход 1->2, Windows-пути и пустой dataset-id."""
    import ast
    from medaittt.cli import main as cli_main

    # 1. 0 шардов: генерация проходит, все ячейки валидны по синтаксису.
    out_zero = tmp_path / "pkg_zero"
    assert cli_main(["kaggle-make", "--username", "meduser", "--out-dir", str(out_zero)]) == 0
    zero_eval_nb = json.loads((out_zero / "kernels" / "medaittt-eval" / "medaittt-eval.ipynb").read_text(encoding="utf-8"))
    for cell in zero_eval_nb["cells"]:
        ast.parse("".join(cell["source"]))
    assert "FileNotFoundError" in "".join(zero_eval_nb["cells"][1]["source"])

    # 2. 1 шард: работает без --stage3-shard-slug.
    out_one = tmp_path / "pkg_one"
    assert (
        cli_main(
            [
                "kaggle-make",
                "--username",
                "meduser",
                "--out-dir",
                str(out_one),
                "--shard-slug",
                "meduser/tier0",
            ]
        )
        == 0
    )
    one_eval_src = "".join(
        json.loads((out_one / "kernels" / "medaittt-eval" / "medaittt-eval.ipynb").read_text(encoding="utf-8"))["cells"][1]["source"]
    )
    assert "'/kaggle/input/tier0'" in one_eval_src

    # 3. 3 шарда с явными --stage3-shard-slug, --eval-shard-slug, --train-stage 2, --train-steps 5000.
    out_multi = tmp_path / "pkg_multi"
    assert (
        cli_main(
            [
                "kaggle-make",
                "--username",
                "meduser",
                "--out-dir",
                str(out_multi),
                "--shard-slug",
                "meduser/tier0",
                "--shard-slug",
                "meduser/cinc2019",
                "--shard-slug",
                "meduser/stanford",
                "--stage3-shard-slug",
                "meduser/tier0",
                "--eval-shard-slug",
                "meduser/stanford",
                "--eval-regime",
                "wearable_5min",
                "--train-stage",
                "2",
                "--train-steps",
                "5000",
            ]
        )
        == 0
    )
    multi_a_nb = json.loads((out_multi / "kernels" / "medaittt-train-a" / "medaittt-train-a.ipynb").read_text(encoding="utf-8"))
    for cell in multi_a_nb["cells"]:
        ast.parse("".join(cell["source"]))
    multi_a_src = "".join(multi_a_nb["cells"][1]["source"])
    assert "'--stage', '2'" in multi_a_src
    assert "'--steps', '5000'" in multi_a_src
    assert "'--cal-len', '500'" in multi_a_src
    assert "'--init-from'" in multi_a_src

    multi_eval_nb = json.loads((out_multi / "kernels" / "medaittt-eval" / "medaittt-eval.ipynb").read_text(encoding="utf-8"))
    for cell in multi_eval_nb["cells"]:
        ast.parse("".join(cell["source"]))
    multi_eval_src = "".join(multi_eval_nb["cells"][1]["source"])
    assert "'/kaggle/input/tier0'" in multi_eval_src
    assert "'/kaggle/input/stanford'" in multi_eval_src
    assert "'--regime', 'wearable_5min'" in multi_eval_src
    assert "_select_valid_checkpoint_candidates(Path('/kaggle/input'))" in multi_eval_src

    # 4. Windows-пути в train_events_relpath и неоднозначность eval_shard_slug -> ValueError.
    gen = KagglePackageGenerator("meduser")
    for bad_rel in ("C:\\events.parquet", "sub\\events.parquet", "/abs/events.parquet", "../events.parquet"):
        with pytest.raises(ValueError, match="train_events_relpath"):
            gen.generate_ping_pong_kernels(
                tmp_path / "bad_win",
                shard_dataset_slugs=["meduser/tier0"],
                train_shard_slug="meduser/clinic-a",
                train_events_relpath=bad_rel,
            )
    with pytest.raises(ValueError, match="eval_shard_slug"):
        gen.generate_ping_pong_kernels(
            tmp_path / "ambig_eval",
            shard_dataset_slugs=["meduser/tier0", "meduser/cinc", "meduser/stanford"],
            stage3_shard_slug="meduser/tier0",
        )
    with pytest.raises(ValueError, match="пустыми"):
        gen.generate_ping_pong_kernels(
            tmp_path / "empty_slug",
            shard_dataset_slugs=["meduser/tier0", "   "],
        )

    # 5. Пустой и пробельный --dataset-id для wearable_pretrain отклоняются.
    wear_in = tmp_path / "wear_empty_id"
    wear_in.mkdir()
    for bad_id in ("", "   "):
        with pytest.raises(ValueError, match="dataset_id"):
            cli_main(
                [
                    "shard",
                    "--dataset",
                    "wearable_pretrain",
                    "--dataset-id",
                    bad_id,
                    "--input-dir",
                    str(wear_in),
                    "--out-dir",
                    str(tmp_path / "wear_bad_out"),
                ]
            )


def test_autopilot_missing_metadata_and_stage1_to_stage2_transition(tmp_path: Path) -> None:
    """Проверяет FileNotFoundError без kernel-metadata.json и автопереход COMPLETED(stage=1) -> stage=2."""
    # 1. Отсутствие kernel-metadata.json в боевом режиме -> FileNotFoundError.
    empty_kernels = tmp_path / "empty_kernels"
    (empty_kernels / "medaittt-train-a").mkdir(parents=True)
    missing_state_path = tmp_path / "missing_meta_state.json"
    write_json_utf8_no_bom(
        missing_state_path,
        AutopilotState(status="IDLE", active_slot="medaittt-train-a", next_slot="medaittt-train-a").to_dict(),
    )
    with pytest.raises(FileNotFoundError, match="kernel-metadata.json"):
        AutopilotOrchestrator(
            state_path=missing_state_path,
            kernels_dir=empty_kernels,
            kaggle_username="tester",
            cli_runner=lambda _cmd: "ok",
            dry_run=False,
        ).step(remaining_gpu_hours=20.0)

    # 2. Переход COMPLETED (stage=1, active=train-a) -> target_stage=2 запускает противоположный train-b.
    kernels_dir = _make_fake_kaggle_dir(tmp_path)
    stage_state_path = tmp_path / "stage_state.json"
    write_json_utf8_no_bom(
        stage_state_path,
        AutopilotState(
            status="COMPLETED",
            active_slot="medaittt-train-a",
            next_slot="medaittt-train-a",
            stage=1,
            global_step=10000,
            total_steps=10000,
            last_loss=0.4,
            expected_fingerprint="stage1_fp",
            remaining_gpu_hours=22.0,
        ).to_dict(),
    )
    pushed: list[str] = []

    def push_cli(cmd: list[str]) -> str:
        if cmd[:3] == ["kaggle", "kernels", "push"]:
            pushed.append(Path(cmd[-1]).name)
            return "pushed"
        raise AssertionError(f"Неожиданная команда: {cmd}")

    res = AutopilotOrchestrator(
        state_path=stage_state_path,
        kernels_dir=kernels_dir,
        kaggle_username="tester",
        cli_runner=push_cli,
        dry_run=False,
        work_download_dir=tmp_path / "dl_stage",
    ).step(target_stage=2)

    assert pushed == ["medaittt-train-b"]
    assert res.state.status == "RUNNING"
    assert res.state.stage == 2
    assert res.state.active_slot == "medaittt-train-b"
    assert res.state.next_slot == "medaittt-train-a"
    assert res.state.global_step == 0
    assert res.state.total_steps == 0
    assert res.state.last_loss is None
    assert res.state.expected_fingerprint is None


def test_unified_multishard_dataset_filters_eval_deduplicates_and_runs_eval(tmp_path: Path) -> None:
    """Единый датасет отсекает ``events.parquet``, дедуплицирует ``dataset_id`` и поддерживает подпуть."""
    import ast
    from medaittt.kaggle.generator import (
        resolve_eval_shards_with_regimes,
        resolve_pretrain_shard_dirs,
    )

    gen = KagglePackageGenerator("alerov")
    kernels = gen.generate_ping_pong_kernels(
        tmp_path / "kernels",
        shard_dataset_slugs=["alerov/medaittt-shards"],
        eval_shard_slug="alerov/medaittt-shards/vitaldb_eval",
    )
    eval_meta = json.loads((kernels["medaittt-eval"] / "kernel-metadata.json").read_text(encoding="utf-8"))
    # В dataset_sources допустим только двухсегментный slug owner/dataset без /vitaldb_eval.
    assert eval_meta["dataset_sources"] == ["alerov/medaittt-code", "alerov/medaittt-shards"]

    for slug in ("medaittt-train-init", "medaittt-train-a", "medaittt-train-b", "medaittt-eval"):
        nb = json.loads((kernels[slug] / f"{slug}.ipynb").read_text(encoding="utf-8"))
        for cell in nb["cells"]:
            ast.parse("".join(cell["source"]))
        install_src = "".join(nb["cells"][0]["source"])
        assert "/kaggle/input/datasets/" in install_src or "rglob('medaittt-*.whl')" in install_src

    train_src = "".join(
        json.loads((kernels["medaittt-train-a"] / "medaittt-train-a.ipynb").read_text(encoding="utf-8"))["cells"][1]["source"]
    )
    assert "/kaggle/input/datasets/alerov/medaittt-shards" in train_src
    eval_src = "".join(
        json.loads((kernels["medaittt-eval"] / "medaittt-eval.ipynb").read_text(encoding="utf-8"))["cells"][1]["source"]
    )
    assert "/kaggle/input/medaittt-shards/vitaldb_eval" in eval_src
    assert "/kaggle/input/datasets/alerov/medaittt-shards/vitaldb_eval" in eval_src

    # Имитируем реальный единый датасет пользователя alerov/medaittt-shards.
    ds_root = tmp_path / "medaittt-shards"

    def _mk_shard(name: str, dataset_id: str, tok_size: int, *, has_waves: bool = False, has_events: bool = False) -> Path:
        sdir = ds_root / name
        sdir.mkdir(parents=True)
        write_json_utf8_no_bom(sdir / "manifest.json", {"dataset_id": dataset_id, "schema_version": 1})
        (sdir / "tokens.bin").write_bytes(b"\x00" * tok_size)
        if has_waves:
            (sdir / "waves.fp16.bin").write_bytes(b"\x00" * 64)
        if has_events:
            (sdir / "events.parquet").write_bytes(b"PAR1")
        return sdir

    _mk_shard("wildppg", "wildppg", 1024, has_waves=True)
    _mk_shard("vitaldb_pretrain", "vitaldb", 4096, has_waves=True)
    _mk_shard("vitaldb_tier0", "vitaldb", 512, has_waves=False)
    _mk_shard("stanford_covid_phase2", "stanford_covid_phase2", 8192)
    _mk_shard("vitaldb_eval", "vitaldb", 512, has_events=True)
    _mk_shard("tolife_copd", "tolife_copd", 256, has_events=True)

    pretrain_dirs = resolve_pretrain_shard_dirs(ds_root)
    assert [p.name for p in pretrain_dirs] == ["stanford_covid_phase2", "vitaldb_pretrain", "wildppg"]

    eval_pairs = resolve_eval_shards_with_regimes(ds_root, default_regime="intraop_fast")
    assert [(p.name, reg) for p, reg in eval_pairs] == [
        ("tolife_copd", "chronic_daily"),
        ("vitaldb_eval", "intraop_fast"),
    ]


def test_autopilot_cold_start_strips_missing_kernel_source_and_preserves_cli_stderr(tmp_path: Path) -> None:
    """На холодном старте сбрасывает отсутствующий ``kernel_sources``; при ``global_step > 0`` — не трогает."""
    kernels_dir = _make_fake_kaggle_dir(tmp_path)
    state_path = tmp_path / "cold_state.json"
    write_json_utf8_no_bom(
        state_path,
        AutopilotState(
            status="IDLE",
            active_slot="medaittt-train-a",
            next_slot="medaittt-train-a",
            global_step=0,
            last_loss=None,
            remaining_gpu_hours=20.0,
        ).to_dict(),
    )
    push_attempts: list[list[str]] = []

    def cold_cli(cmd: list[str]) -> str:
        if cmd[:3] == ["kaggle", "kernels", "push"]:
            meta_file = Path(cmd[-1]) / "kernel-metadata.json"
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            push_attempts.append(list(meta.get("kernel_sources", [])))
            if meta.get("kernel_sources"):
                raise RuntimeError("404 Not Found: Kernel source tester/medaittt-train-b")
            return "Kernel pushed"
        raise AssertionError(f"Неожиданная команда: {cmd}")

    res = AutopilotOrchestrator(
        state_path=state_path,
        kernels_dir=kernels_dir,
        kaggle_username="tester",
        cli_runner=cold_cli,
        dry_run=False,
    ).step(remaining_gpu_hours=20.0)
    assert res.state.status == "RUNNING"
    assert push_attempts == [["tester/medaittt-train-b"], []]
    meta_a_path = kernels_dir / "medaittt-train-a" / "kernel-metadata.json"
    assert_no_utf8_bom(meta_a_path)
    assert json.loads(meta_a_path.read_text(encoding="utf-8"))["kernel_sources"] == []

    # При global_step > 0 ошибка push НЕ сбрасывает kernel_sources.
    warm_kernels_dir = _make_fake_kaggle_dir(tmp_path / "warm")
    warm_state_path = tmp_path / "warm_state.json"
    write_json_utf8_no_bom(
        warm_state_path,
        AutopilotState(
            status="IDLE",
            active_slot="medaittt-train-a",
            next_slot="medaittt-train-a",
            global_step=100,
            last_loss=0.8,
            remaining_gpu_hours=20.0,
        ).to_dict(),
    )

    def failing_cli(cmd: list[str]) -> str:
        raise RuntimeError(f"500 Server Error: {cmd}")

    with pytest.raises(RuntimeError, match="500 Server Error"):
        AutopilotOrchestrator(
            state_path=warm_state_path,
            kernels_dir=warm_kernels_dir,
            kaggle_username="tester",
            cli_runner=failing_cli,
            dry_run=False,
        ).step(remaining_gpu_hours=20.0)
    warm_meta_a = json.loads((warm_kernels_dir / "medaittt-train-a" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert warm_meta_a["kernel_sources"] == ["tester/medaittt-train-b"]


def test_wait_for_dataset_file_size_handles_transient_404_and_human_kb_units() -> None:
    """Проверяет ретраи транзиентного 404 и разбор округлённых единиц Kaggle CLI (``145KB``, ``512B``)."""
    responses: list[str | Exception] = [
        RuntimeError("404 Not Found: dataset is still indexing"),
        RuntimeError("404 Not Found: dataset is still indexing"),
        "name,size,creationDate\nmedaittt-0.1.0-py3-none-any.whl,145KB,2026-12-29\n",
    ]
    calls = 0

    def _flaky_runner(_cmd: list[str]) -> str:
        nonlocal calls
        item = responses[calls]
        calls += 1
        if isinstance(item, Exception):
            raise item
        return item

    wait_for_dataset_file_size(
        _flaky_runner,
        "alerov/medaittt-code",
        "medaittt-0.1.0-py3-none-any.whl",
        expected_bytes=148210,
        max_attempts=5,
        poll_sec=0.0,
    )
    assert calls == 3

    # Старый округлённый размер 80KB не должен приниматься вместо 148210 байт.
    with pytest.raises(TimeoutError, match="148210"):
        wait_for_dataset_file_size(
            lambda _cmd: "name,size,creationDate\nmedaittt-0.1.0-py3-none-any.whl,80KB,2026-12-29\n",
            "alerov/medaittt-code",
            "medaittt-0.1.0-py3-none-any.whl",
            expected_bytes=148210,
            max_attempts=2,
            poll_sec=0.0,
        )

    # Точная сверка для суффикса B: 512 проходит, 511 отклоняется.
    wait_for_dataset_file_size(
        lambda _cmd: "name,size,creationDate\nmedaittt-0.1.0-py3-none-any.whl,512B,2026-12-29\n",
        "alerov/medaittt-code",
        "medaittt-0.1.0-py3-none-any.whl",
        expected_bytes=512,
        max_attempts=2,
        poll_sec=0.0,
    )
    with pytest.raises(TimeoutError, match="511"):
        wait_for_dataset_file_size(
            lambda _cmd: "name,size,creationDate\nmedaittt-0.1.0-py3-none-any.whl,512B,2026-12-29\n",
            "alerov/medaittt-code",
            "medaittt-0.1.0-py3-none-any.whl",
            expected_bytes=511,
            max_attempts=2,
            poll_sec=0.0,
        )


def test_multishard_resolver_skips_truncated_zero_byte_shard_with_warning(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Проверяет отбраковку 0-байтовых и усечённых волновых шардов до дедупликации в CLI и ноутбуках."""
    import ast
    import sys

    from medaittt.kaggle.generator import (
        check_shard_dir_integrity,
        resolve_eval_shards_with_regimes,
        resolve_pretrain_shard_dirs,
    )

    ds_root = tmp_path / "medaittt-shards"
    itemsize = 184
    wave_bytes = 4 * 320 * 2

    def _mk_full_shard(
        name: str,
        dataset_id: str,
        *,
        declared_tokens: int,
        actual_tokens_bytes: int,
        declared_waves: int = 0,
        actual_waves_bytes: int | None = None,
        has_events: bool = False,
    ) -> Path:
        sdir = ds_root / name
        sdir.mkdir(parents=True)
        write_json_utf8_no_bom(
            sdir / "manifest.json",
            {
                "dataset_id": dataset_id,
                "schema_version": 1,
                "token_dtype_itemsize": itemsize,
                "total_tokens": declared_tokens,
                "total_waves": declared_waves,
                "has_waves": declared_waves > 0,
            },
        )
        (sdir / "tokens.bin").write_bytes(b"\x00" * actual_tokens_bytes)
        if actual_waves_bytes is not None:
            (sdir / "waves.fp16.bin").write_bytes(b"\x00" * actual_waves_bytes)
        if has_events:
            (sdir / "events.parquet").write_bytes(b"PAR1")
        return sdir

    _mk_full_shard(
        "wildppg",
        "wildppg",
        declared_tokens=10,
        actual_tokens_bytes=10 * itemsize,
        declared_waves=10,
        actual_waves_bytes=10 * wave_bytes,
    )
    _mk_full_shard(
        "vitaldb_pretrain",
        "vitaldb",
        declared_tokens=20,
        actual_tokens_bytes=20 * itemsize,
        declared_waves=20,
        actual_waves_bytes=2 * wave_bytes,  # Намеренно усечённый waves.fp16.bin.
    )
    _mk_full_shard(
        "vitaldb_tier0",
        "vitaldb",
        declared_tokens=8,
        actual_tokens_bytes=8 * itemsize,
        declared_waves=0,
    )
    _mk_full_shard(
        "stanford_covid_phase2",
        "stanford_covid_phase2",
        declared_tokens=57050143,
        actual_tokens_bytes=0,
        declared_waves=0,
    )
    _mk_full_shard(
        "vitaldb_eval",
        "vitaldb",
        declared_tokens=5,
        actual_tokens_bytes=5 * itemsize,
        declared_waves=0,
        has_events=True,
    )
    _mk_full_shard(
        "broken_eval",
        "tolife_copd",
        declared_tokens=5,
        actual_tokens_bytes=0,
        declared_waves=0,
        has_events=True,
    )

    ok_phase2, reason_phase2 = check_shard_dir_integrity(ds_root / "stanford_covid_phase2")
    assert ok_phase2 is False
    assert "tokens.bin" in reason_phase2

    pretrain_dirs = resolve_pretrain_shard_dirs(ds_root)
    assert [p.name for p in pretrain_dirs] == ["vitaldb_tier0", "wildppg"]
    err_pretrain = capsys.readouterr().err
    assert "WARNING:" in err_pretrain
    assert "stanford_covid_phase2" in err_pretrain
    assert "vitaldb_pretrain" in err_pretrain

    eval_pairs = resolve_eval_shards_with_regimes(ds_root, default_regime="intraop_fast")
    assert [(p.name, reg) for p, reg in eval_pairs] == [("vitaldb_eval", "intraop_fast")]
    err_eval = capsys.readouterr().err
    assert "WARNING:" in err_eval
    assert "broken_eval" in err_eval

    # Проверяем идентичность встроенных резолверов внутри сгенерированных ноутбуков.
    gen = KagglePackageGenerator("alerov")
    kernels = gen.generate_ping_pong_kernels(
        tmp_path / "kernels",
        shard_dataset_slugs=["alerov/medaittt-shards"],
    )

    def _exec_defs(cell_src: str, names: set[str], extra_ns: dict[str, object]) -> dict[str, object]:
        tree = ast.parse(cell_src)
        selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        assert {node.name for node in selected} == names
        ns: dict[str, object] = {"json": json, "Path": Path, "sys": sys, **extra_ns}
        mod = ast.Module(body=selected, type_ignores=[])
        exec(compile(mod, "<generated-cell>", "exec"), ns)
        return ns

    train_cell = "".join(
        json.loads((kernels["medaittt-train-a"] / "medaittt-train-a.ipynb").read_text(encoding="utf-8"))["cells"][1]["source"]
    )
    train_ns = _exec_defs(
        train_cell,
        {"_check_shard_complete", "_filter_valid_shards", "_resolve_pretrain_dirs"},
        {},
    )
    nb_pretrain = train_ns["_resolve_pretrain_dirs"]([str(ds_root)])  # type: ignore[operator]
    assert [p.name for p in nb_pretrain] == ["vitaldb_tier0", "wildppg"]
    assert "stanford_covid_phase2" in capsys.readouterr().err

    eval_cell = "".join(
        json.loads((kernels["medaittt-eval"] / "medaittt-eval.ipynb").read_text(encoding="utf-8"))["cells"][1]["source"]
    )
    eval_ns = _exec_defs(
        eval_cell,
        {"_check_shard_complete", "_filter_valid_shards", "_read_ds_id", "_resolve_stage3_shards", "_resolve_eval_targets"},
        {"_REGIME_BY_DS": {"vitaldb": "intraop_fast", "tolife_copd": "chronic_daily"}},
    )
    nb_stage3 = eval_ns["_resolve_stage3_shards"]([str(ds_root)])  # type: ignore[operator]
    assert [p.name for p in nb_stage3] == ["vitaldb_tier0", "wildppg"]
    nb_eval = eval_ns["_resolve_eval_targets"]([str(ds_root)], "intraop_fast")  # type: ignore[operator]
    assert [(p.name, reg, is_multi) for p, reg, is_multi in nb_eval] == [("vitaldb_eval", "intraop_fast", True)]
    assert "broken_eval" in capsys.readouterr().err


def test_generated_notebooks_skip_nan_checkpoints_and_enable_live_logs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Проверяет живой вывод ``--log-every 20`` и пропуск чекпоинтов с ``last_loss: NaN``."""
    import ast
    import math
    import sys

    gen = KagglePackageGenerator("alerov")
    kernels = gen.generate_ping_pong_kernels(
        tmp_path / "kernels",
        shard_dataset_slugs=["alerov/medaittt-shards"],
    )
    train_src = "".join(
        json.loads((kernels["medaittt-train-a"] / "medaittt-train-a.ipynb").read_text(encoding="utf-8"))["cells"][1]["source"]
    )
    eval_src = "".join(
        json.loads((kernels["medaittt-eval"] / "medaittt-eval.ipynb").read_text(encoding="utf-8"))["cells"][1]["source"]
    )
    ast.parse(train_src)
    ast.parse(eval_src)
    assert "PYTHONUNBUFFERED" in train_src
    assert "'--log-every', '20'" in train_src
    assert "PYTHONUNBUFFERED" in eval_src

    fake_in = tmp_path / "fake_input"
    poisoned = fake_in / "slot_a"
    healthy = fake_in / "slot_b"
    poisoned.mkdir(parents=True)
    healthy.mkdir(parents=True)
    (poisoned / "checkpoint.pt").write_bytes(b"bad")
    (poisoned / "session.json").write_text(
        '{"stage": 1, "global_step": 10000, "last_loss": NaN}',
        encoding="utf-8",
    )
    (healthy / "checkpoint.pt").write_bytes(b"good")
    (healthy / "session.json").write_text(
        '{"stage": 1, "global_step": 400, "last_loss": 3.25}',
        encoding="utf-8",
    )

    def _exec_helper(cell_src: str) -> dict[str, object]:
        tree = ast.parse(cell_src)
        selected = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_select_valid_checkpoint_candidates"
        ]
        assert len(selected) == 1, "В ячейке отсутствует хелпер _select_valid_checkpoint_candidates"
        ns: dict[str, object] = {"json": json, "math": math, "Path": Path, "sys": sys}
        exec(compile(ast.Module(body=selected, type_ignores=[]), "<nb>", "exec"), ns)
        return ns

    train_ns = _exec_helper(train_src)
    eval_ns = _exec_helper(eval_src)
    for ns in (train_ns, eval_ns):
        chosen = ns["_select_valid_checkpoint_candidates"](fake_in)  # type: ignore[operator]
        assert [(item["stage"], item["global_step"], item["session_file"].parent.name) for item in chosen] == [
            (1, 400, "slot_b")
        ]
        err = capsys.readouterr().err
        assert "WARNING:" in err and "slot_a" in err

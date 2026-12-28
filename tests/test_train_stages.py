"""Тесты детерминированного сэмплера, 3-этапного тренера и TimeBudgetSessionRunner."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor

from medaittt.config import ModelConfig
from medaittt.model.backbone import MedAITTTModel
from medaittt.model.ettt import LoRAFastState
from medaittt.shards.adapters.synthetic import SyntheticBifurcationAdapter
from medaittt.shards.io import TokenShardReader, TokenShardWriter
from medaittt.shards.schema import (
    EXO_DIM,
    EXO_MASK_DIM,
    NUM_CHANNELS,
    TOKEN_DTYPE,
    TokenBatch,
    WAVE_CHANNELS,
    WAVE_SAMPLES,
)
from medaittt.train import (
    CheckpointFingerprintMismatchError,
    DeterministicShardSampler,
    Stage3Artifacts,
    TimeBudgetSessionRunner,
    TrainSessionConfig,
    build_stage2_optimizer,
    gaussian_jepa_nll,
    load_stage3_artifacts,
    run_stage1_step,
    run_stage2_bilevel_step,
    run_stage3_calibration,
    save_stage3_artifacts,
    vicreg_loss,
)

_ENGRAM_FLOOR: float = 1.0 / (2.0 * math.log(2.0))


def _build_synthetic_shard(
    shard_dir: Path,
    *,
    n_subjects: int = 8,
    n_tokens: int = 64,
    short_subject_tokens: int | None = None,
    with_waves: bool = True,
) -> Path:
    """Создаёт синтетический шард со сплитами pretrain_train и pretrain_val."""
    adapter = SyntheticBifurcationAdapter(
        n_subjects=n_subjects,
        n_tokens=n_tokens,
        cal_tokens=max(4, n_tokens // 4),
        seed=7,
        dataset_id="synth_train_test",
    )
    rng = np.random.default_rng(1234)
    with TokenShardWriter(shard_dir, dataset_id="synth_train_test", val_ratio=0.5) as writer:
        for idx, (stream, _events) in enumerate(adapter.iter_subjects()):
            cur_len = len(stream.t_sec)
            if short_subject_tokens is not None and idx == 0:
                cur_len = short_subject_tokens
            tokens = np.zeros(cur_len, dtype=TOKEN_DTYPE)
            tokens["t_sec"] = stream.t_sec[:cur_len]
            dt = np.diff(stream.t_sec[:cur_len], prepend=stream.t_sec[0] - 60.0)
            tokens["dt_sec"] = np.clip(dt, 1.0, 3600.0).astype(np.float32)
            tokens["x_num"] = stream.x_num[:cur_len]
            tokens["m_num"] = np.ones((cur_len, NUM_CHANNELS), dtype=np.float32)
            tokens["delta_num"] = np.zeros((cur_len, NUM_CHANNELS), dtype=np.float32)
            tokens["sqi"] = np.ones(cur_len, dtype=np.float32)
            u_exo = np.zeros((cur_len, EXO_DIM), dtype=np.float32)
            u_exo[:, 0] = np.sin(np.linspace(0.0, 4.0, cur_len, dtype=np.float32))
            u_exo[:, 8] = stream.u_exo[:cur_len, 0] if stream.u_exo is not None else 0.0
            tokens["u_exo"] = np.nan_to_num(u_exo, nan=0.0)
            tokens["m_exo"] = np.ones((cur_len, EXO_MASK_DIM), dtype=np.float32)
            waves = None
            if with_waves:
                waves = rng.normal(0.0, 0.5, size=(cur_len, WAVE_CHANNELS, WAVE_SAMPLES)).astype(np.float16)
            split = "pretrain_train" if idx % 2 == 0 else "pretrain_val"
            writer.append_subject(stream.subject_id, tokens, waves=waves, split=split)
        writer.finalize()
    return shard_dir


def _assert_utf8_no_bom(path: Path) -> str:
    """Проверяет отсутствие UTF-8 BOM и возвращает декодированный текст файла."""
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), f"Обнаружен UTF-8 BOM в {path}"
    return raw.decode("utf-8")


def _max_state_dict_diff(state_a: dict[str, Tensor], state_b: dict[str, Tensor]) -> float:
    """Вычисляет максимальное поэлементное расхождение между двумя state_dict."""
    assert set(state_a.keys()) == set(state_b.keys())
    max_diff = 0.0
    for key, tensor_a in state_a.items():
        diff = float((tensor_a.float() - state_b[key].float()).abs().max().item())
        if diff > max_diff:
            max_diff = diff
    return max_diff


def _clone_batch_with_tail_corruption(batch: TokenBatch, valid_len: int) -> TokenBatch:
    """Клонирует батч и заполняет хвостовые позиции NaN/большими числами при valid_mask=False."""
    mask = torch.zeros_like(batch.valid_mask)
    mask[:, :valid_len] = True

    def _corrupt(tensor: Tensor) -> Tensor:
        out = tensor.clone()
        out[:, valid_len:] = 1.0e4
        return out

    return TokenBatch(
        t_sec=batch.t_sec.clone(),
        dt_sec=batch.dt_sec.clone(),
        x_num=_corrupt(batch.x_num),
        m_num=batch.m_num.clone(),
        delta_num=batch.delta_num.clone(),
        sqi=batch.sqi.clone(),
        u_exo=_corrupt(batch.u_exo),
        m_exo=batch.m_exo.clone(),
        x_wave=_corrupt(batch.x_wave),
        m_wave=batch.m_wave.clone(),
        valid_mask=mask,
    )


def test_losses_gaussian_jepa_nll_and_masking() -> None:
    """Проверяет точное значение NLL в натах на координату и изоляцию паддинга."""
    mean = torch.zeros((2, 4, 8), dtype=torch.float32, requires_grad=True)
    logvar = torch.zeros((2, 4, 8), dtype=torch.float32, requires_grad=True)
    target = torch.zeros((2, 4, 8), dtype=torch.float32)
    mask = torch.ones((2, 4), dtype=torch.bool)
    mask[:, 2:] = False

    target_corrupted = target.clone()
    target_corrupted[:, 2:] = float("nan")
    loss = gaussian_jepa_nll(mean, logvar, target_corrupted, mask)
    expected = 0.5 * math.log(2.0 * math.pi)
    assert torch.isfinite(loss)
    assert abs(float(loss.item()) - expected) < 1e-6

    loss.backward()
    assert mean.grad is not None and logvar.grad is not None
    assert torch.isfinite(mean.grad).all() and torch.isfinite(logvar.grad).all()
    assert float(mean.grad[:, 2:].abs().max().item()) == 0.0
    assert float(logvar.grad[:, 2:].abs().max().item()) == 0.0

    # Полностью маскированный батч возвращает конечный ноль без NaN.
    zero_loss = gaussian_jepa_nll(mean.detach(), logvar.detach(), target, torch.zeros_like(mask))
    assert torch.isfinite(zero_loss) and float(zero_loss.item()) == 0.0


def test_losses_vicreg_anti_collapse_and_signature() -> None:
    """Проверяет контракт Ruling #3, штраф за коллапс и маскирование VICReg."""
    constant = torch.ones((4, 8, 6), dtype=torch.float32, requires_grad=True)
    mask = torch.ones((4, 8), dtype=torch.bool)
    loss_collapsed = vicreg_loss(constant, mask=mask, std_target=1.0, cov_weight=0.04)
    expected_var = 1.0 - math.sqrt(1e-4)
    assert abs(float(loss_collapsed.item()) - expected_var) < 1e-5
    loss_collapsed.backward()
    assert constant.grad is not None and torch.isfinite(constant.grad).all()

    # Матрица с единичной выборочной дисперсией и нулевой ковариацией даёт минимальный штраф.
    eye = torch.eye(6, dtype=torch.float32)
    balanced = torch.cat((eye, -eye), dim=0) * math.sqrt(12.0 / 12.0)
    # Масштабируем так, чтобы смещённая дисперсия была ровно 1.0.
    balanced = balanced * math.sqrt(6.0)
    loss_balanced = vicreg_loss(balanced, mask=None, std_target=1.0, cov_weight=0.04)
    assert float(loss_balanced.item()) < 0.02

    # Менее 2 активных точек возвращает конечный ноль.
    tiny_mask = torch.zeros((4, 8), dtype=torch.bool)
    tiny_mask[0, 0] = True
    assert float(vicreg_loss(constant.detach(), mask=tiny_mask).item()) == 0.0


def test_sampler_determinism_no_rng_mutation_and_bilevel_filter(tmp_path: Path) -> None:
    """Проверяет чистоту сэмплера от (seed, step), фильтр длин и отсутствие утечек."""
    shard_dir = _build_synthetic_shard(tmp_path / "shard", n_subjects=6, n_tokens=48, short_subject_tokens=20)
    with TokenShardReader(shard_dir) as reader:
        sampler = DeterministicShardSampler([reader], split="pretrain_train", seq_len=16)

        torch.manual_seed(99)
        np.random.seed(99)
        torch_state_before = torch.get_rng_state().clone()
        np_state_before = copy.deepcopy(np.random.get_state())

        b1_first = sampler.sample_stage1_batch(run_seed=42, global_step=3, batch_size=2, mask_channel_prob=0.3)
        b1_other = sampler.sample_stage1_batch(run_seed=42, global_step=7, batch_size=2, mask_channel_prob=0.3)
        b1_repeat = sampler.sample_stage1_batch(run_seed=42, global_step=3, batch_size=2, mask_channel_prob=0.3)

        assert torch.equal(b1_first.x_num, b1_repeat.x_num)
        assert torch.equal(b1_first.m_num, b1_repeat.m_num)
        assert not torch.equal(b1_first.x_num, b1_other.x_num)
        assert torch.equal(torch_state_before, torch.get_rng_state())
        np_state_after = np.random.get_state()
        assert np_state_before[0] == np_state_after[0]
        assert np.array_equal(np_state_before[1], np_state_after[1])

        # Этап 2 отбирает только субъектов с длиной >= cal_len + gap_steps + eval_len = 36.
        cal_b, eval_b = sampler.sample_stage2_bilevel_batch(
            run_seed=42,
            global_step=1,
            batch_size=4,
            cal_len=12,
            eval_len=12,
            gap_steps=12,
        )
        assert cal_b.x_num.shape == (4, 12, NUM_CHANNELS)
        assert eval_b.x_num.shape == (4, 12, NUM_CHANNELS)
        assert bool((eval_b.t_sec[:, 0] > cal_b.t_sec[:, -1]).all())

        with pytest.raises(ValueError):
            sampler.sample_stage2_bilevel_batch(
                run_seed=42, global_step=0, batch_size=2, cal_len=30, eval_len=30, gap_steps=12
            )

    train_dir = Path(__file__).resolve().parents[1] / "src" / "medaittt" / "train"
    for py_file in train_dir.glob("*.py"):
        assert "events.parquet" not in py_file.read_text(encoding="utf-8")


def test_deterministic_resume_six_steps_vs_split_3_plus_3(tmp_path: Path) -> None:
    """Проверяет побитовую/1e-6 воспроизводимость 6 шагов подряд против 3 + чекпоинт + 3."""
    shard_dir = _build_synthetic_shard(tmp_path / "shard", n_subjects=6, n_tokens=48)
    session_cfg = TrainSessionConfig(
        stage=1,
        run_seed=101,
        total_steps=6,
        batch_size=2,
        seq_len=24,
        lr=3e-4,
        max_hours=1.0,
        checkpoint_every=3,
        modality_dropout_p=0.5,
    )

    with TokenShardReader(shard_dir) as reader:
        sampler = DeterministicShardSampler([reader], split="pretrain_train", seq_len=24)

        torch.manual_seed(777)
        np.random.seed(777)
        model_full = MedAITTTModel(ModelConfig.tiny())
        runner_full = TimeBudgetSessionRunner(
            model=model_full,
            sampler=sampler,
            config=session_cfg,
            work_dir=tmp_path / "run_full",
        )
        summary_full = runner_full.run()

        torch.manual_seed(777)
        np.random.seed(777)
        model_split = MedAITTTModel(ModelConfig.tiny())
        runner_part1 = TimeBudgetSessionRunner(
            model=model_split,
            sampler=sampler,
            config=session_cfg,
            work_dir=tmp_path / "run_split",
        )
        summary_part1 = runner_part1.run(max_steps=3)
        assert summary_part1["global_step"] == 3

        model_resumed = MedAITTTModel(ModelConfig.tiny())
        runner_part2 = TimeBudgetSessionRunner(
            model=model_resumed,
            sampler=sampler,
            config=session_cfg,
            work_dir=tmp_path / "run_split",
        )
        summary_part2 = runner_part2.run()
        assert summary_part2["global_step"] == 6

        max_diff = _max_state_dict_diff(model_full.state_dict(), model_resumed.state_dict())
        loss_diff = abs(float(summary_full["last_loss"]) - float(summary_part2["last_loss"]))
        print(f"stage1_resume max_diff={max_diff:.3e} loss_diff={loss_diff:.3e}")
        assert max_diff < 1e-6, f"Расхождение весов после резюма: {max_diff}"
        assert loss_diff < 1e-6, f"Расхождение лосса 6-го шага: {loss_diff}"

        session_json = json.loads(_assert_utf8_no_bom(tmp_path / "run_split" / "session.json"))
        metrics_text = _assert_utf8_no_bom(tmp_path / "run_split" / "metrics.jsonl")
        metrics_lines = [json.loads(line) for line in metrics_text.strip().splitlines()]
        assert session_json["status"] == "completed"
        assert session_json["global_step"] == 6
        assert len(metrics_lines) == 6
        assert [row["global_step"] for row in metrics_lines] == [0, 1, 2, 3, 4, 5]


def test_stage1_and_stage2_gradients_all_projections(tmp_path: Path) -> None:
    """Проверяет ненулевые градиенты BioSSM и P_K/P_V/P_U/P_Delta (Stage 1) и eta_cal (Stage 2)."""
    shard_dir = _build_synthetic_shard(tmp_path / "shard", n_subjects=6, n_tokens=64)
    with TokenShardReader(shard_dir) as reader:
        sampler = DeterministicShardSampler([reader], split="pretrain_train", seq_len=32)
        batch = sampler.sample_stage1_batch(run_seed=11, global_step=0, batch_size=2, mask_channel_prob=0.25)

        torch.manual_seed(13)
        model = MedAITTTModel(ModelConfig.tiny())
        opt1 = torch.optim.AdamW(model.parameters(), lr=1e-3)
        metrics1 = run_stage1_step(model, batch, opt1, modality_dropout_p=0.0)
        assert math.isfinite(metrics1.total_loss)

        for idx, ssm in enumerate(model.ssm_layers):
            ssm_grad_sum = sum(
                float(p.grad.abs().sum().item()) for p in ssm.parameters() if p.grad is not None
            )
            assert ssm_grad_sum > 0.0, f"Нулевой градиент в ssm_layers[{idx}]"

        for idx, ettt in enumerate(model.ettt_layers):
            for proj_name in ("p_k", "p_v", "p_u", "p_delta"):
                proj_grad = getattr(ettt, proj_name).weight.grad
                assert proj_grad is not None, f"Отсутствует градиент {proj_name} в ettt_layers[{idx}]"
                assert torch.isfinite(proj_grad).all()
                assert float(proj_grad.abs().sum().item()) > 0.0, (
                    f"Нулевой градиент {proj_name} в ettt_layers[{idx}]"
                )

        # Проверка изоляции паддинга на Этапе 1 (включая маску Aux-TTT valid_mask[:, :-1] & [:, 1:]).
        from medaittt.train.stages import _compute_aux_ttt_loss

        batch_a = _clone_batch_with_tail_corruption(batch, valid_len=16)
        batch_b = _clone_batch_with_tail_corruption(batch, valid_len=16)
        batch_b.x_num[:, 16:] = -9.0e3
        batch_b.u_exo[:, 16:] = -9.0e3
        model.eval()
        with torch.no_grad():
            fs = model.init_fast_states()
            out_a = model.forward_sequence(batch_a, fast_states=fs)
            out_b = model.forward_sequence(batch_b, fast_states=fs)
            aux_a = _compute_aux_ttt_loss(model, batch_a, out_a, fs)
            aux_b = _compute_aux_ttt_loss(model, batch_b, out_b, fs)
        assert torch.allclose(out_a.h_top[:, :16], out_b.h_top[:, :16], atol=1e-5)
        assert torch.allclose(aux_a, aux_b, atol=1e-5)

        # Этап 2: внешний градиент обязан обновить log_eta_cal и проекции E-TTT через k_inner=3.
        cal_batch, eval_batch = sampler.sample_stage2_bilevel_batch(
            run_seed=11, global_step=0, batch_size=2, cal_len=16, eval_len=16, gap_steps=12
        )
        torch.manual_seed(17)
        model2 = MedAITTTModel(ModelConfig.tiny())
        from medaittt.train.stages import _ensure_nonzero_residual_basis

        model2.eval()
        with torch.no_grad():
            eval_h_before = model2.forward_sequence(eval_batch).h_top.clone()
        _ensure_nonzero_residual_basis(model2)
        with torch.no_grad():
            eval_h_after_basis = model2.forward_sequence(eval_batch).h_top.clone()
        assert torch.allclose(eval_h_before, eval_h_after_basis, atol=1e-5)
        log_eta_cal = torch.nn.Parameter(torch.full((2,), -3.0, dtype=torch.float32))
        eta_before = log_eta_cal.detach().clone()
        pk_before = model2.ettt_layers[0].p_k.weight.detach().clone()
        opt2 = build_stage2_optimizer(model2, log_eta_cal, lr=5e-3)

        metrics2 = run_stage2_bilevel_step(
            model=model2,
            cal_batch=cal_batch,
            eval_batch=eval_batch,
            optimizer=opt2,
            log_eta_cal=log_eta_cal,
            k_inner=3,
        )
        assert math.isfinite(metrics2.eval_nll)
        assert log_eta_cal.grad is not None and float(log_eta_cal.grad.abs().sum().item()) > 0.0
        assert not torch.equal(eta_before, log_eta_cal.detach())
        for idx, ettt in enumerate(model2.ettt_layers):
            for proj_name in ("p_k", "p_u", "p_delta", "p_q", "p_o"):
                grad = getattr(ettt, proj_name).weight.grad
                assert grad is not None and float(grad.abs().sum().item()) > 0.0, (
                    f"Нулевой внешний градиент {proj_name} в ettt_layers[{idx}]"
                )
        assert not torch.equal(pk_before, model2.ettt_layers[0].p_k.weight.detach())


def test_deterministic_resume_stage2_2_plus_2_vs_4(tmp_path: Path) -> None:
    """Проверяет детерминированный резюм Этапа 2 включая log_eta_cal и компенсированный базис."""
    shard_dir = _build_synthetic_shard(tmp_path / "shard", n_subjects=6, n_tokens=64)
    cfg = TrainSessionConfig(
        stage=2,
        run_seed=212,
        total_steps=4,
        batch_size=2,
        seq_len=32,
        cal_len=16,
        eval_len=16,
        gap_steps=12,
        k_inner=3,
        lr=1e-3,
        checkpoint_every=2,
    )
    with TokenShardReader(shard_dir) as reader:
        sampler = DeterministicShardSampler([reader], split="pretrain_train", seq_len=32)

        torch.manual_seed(55)
        np.random.seed(55)
        model_full = MedAITTTModel(ModelConfig.tiny())
        r_full = TimeBudgetSessionRunner(model_full, sampler, cfg, tmp_path / "s2_full")
        s_full = r_full.run()

        torch.manual_seed(55)
        np.random.seed(55)
        model_part = MedAITTTModel(ModelConfig.tiny())
        r_p1 = TimeBudgetSessionRunner(model_part, sampler, cfg, tmp_path / "s2_split")
        assert r_p1.run(max_steps=2)["global_step"] == 2

        model_res = MedAITTTModel(ModelConfig.tiny())
        r_p2 = TimeBudgetSessionRunner(model_res, sampler, cfg, tmp_path / "s2_split")
        s_p2 = r_p2.run()

        max_diff = _max_state_dict_diff(model_full.state_dict(), model_res.state_dict())
        eta_diff = float((r_full.log_eta_cal.detach() - r_p2.log_eta_cal.detach()).abs().max().item())
        loss_diff = abs(float(s_full["last_loss"]) - float(s_p2["last_loss"]))
        print(f"stage2_resume max_diff={max_diff:.3e} eta_diff={eta_diff:.3e} loss_diff={loss_diff:.3e}")
        assert max_diff < 1e-6
        assert eta_diff < 1e-6
        assert loss_diff < 1e-6


def test_stage3_calibration_fisher_svd_engram_and_persistence(tmp_path: Path) -> None:
    """Проверяет невырожденность SVD, F0 > 0, Engram kappa для 5 рангов и сохранение артефактов."""
    shard_dir = _build_synthetic_shard(tmp_path / "shard", n_subjects=6, n_tokens=48)
    with TokenShardReader(shard_dir) as reader:
        val_sampler = DeterministicShardSampler([reader], split="pretrain_val", seq_len=24)
        torch.manual_seed(29)
        model = MedAITTTModel(ModelConfig.tiny())
        model.eval()
        probe_batch = val_sampler.sample_stage1_batch(run_seed=0, global_step=0, batch_size=2, mask_channel_prob=0.0)
        with torch.no_grad():
            h_before = model.forward_sequence(probe_batch).h_top.clone()

        artifacts = run_stage3_calibration(model, val_sampler, n_segments=6, seed=19)
        assert isinstance(artifacts, Stage3Artifacts)
        assert artifacts.anchor_segments.x_num.shape[0] == 6

        # Компенсация SVD-базиса сохраняет прямой проход при нулевом смещении.
        with torch.no_grad():
            h_after = model.forward_sequence(probe_batch).h_top.clone()
        assert torch.allclose(h_before, h_after, atol=1e-4)

        for idx in range(2):
            basis = artifacts.svd_bases[idx]
            for sv in (basis.s1, basis.s2):
                assert torch.isfinite(sv).all()
                assert bool((sv[:-1] >= sv[1:] - 1e-6).all()), f"Сингулярные значения не упорядочены в слое {idx}"
            fisher: LoRAFastState = artifacts.fisher_diags[idx]
            for field_name in ("U1", "V1", "U2", "V2"):
                f_tensor = getattr(fisher, field_name)
                assert torch.isfinite(f_tensor).all()
                assert bool((f_tensor > 0.0).all()), f"fisher_diags[{idx}].{field_name} содержит <= 0"

        expected_ranks = {1, 2, 4, 8, 16}
        assert set(artifacts.engram_kappa_bits.keys()) == expected_ranks
        for rank, kappa in artifacts.engram_kappa_bits.items():
            assert math.isfinite(kappa), f"engram_kappa_bits[{rank}] не конечен"
            assert kappa >= _ENGRAM_FLOOR - 1e-12, f"engram_kappa_bits[{rank}] ниже нижней границы Engram"

        # Проверка round-trip сериализации для Task 10 CLI.
        artifact_path = tmp_path / "stage3_artifacts.pt"
        save_stage3_artifacts(artifacts, artifact_path)
        loaded = load_stage3_artifacts(artifact_path)
        assert loaded.engram_kappa_bits == artifacts.engram_kappa_bits
        assert loaded.config_fingerprint == artifacts.config_fingerprint
        assert torch.equal(loaded.anchor_segments.x_num, artifacts.anchor_segments.x_num)
        for idx in range(2):
            assert torch.equal(loaded.fisher_diags[idx].U1, artifacts.fisher_diags[idx].U1)
            assert torch.equal(loaded.svd_bases[idx].u1_init, artifacts.svd_bases[idx].u1_init)


def test_resume_fingerprint_mismatch_raises(tmp_path: Path) -> None:
    """Проверяет отказ резюма до первого шага при изменении d_model или total_steps."""
    shard_dir = _build_synthetic_shard(tmp_path / "shard", n_subjects=6, n_tokens=48)
    work_dir = tmp_path / "run_ckpt"
    base_cfg = TrainSessionConfig(
        stage=1,
        run_seed=5,
        total_steps=6,
        batch_size=2,
        seq_len=24,
        checkpoint_every=2,
    )

    with TokenShardReader(shard_dir) as reader:
        sampler = DeterministicShardSampler([reader], split="pretrain_train", seq_len=24)
        model_ok = MedAITTTModel(ModelConfig.tiny())
        runner_ok = TimeBudgetSessionRunner(model_ok, sampler, base_cfg, work_dir)
        runner_ok.run(max_steps=2)
        ckpt_bytes_before = (work_dir / "checkpoint.pt").read_bytes()

        # Изменённый d_model.
        tiny_dict = {
            "d_model": 16,
            "ssm_expand": 2,
            "n_modes": 4,
            "d_sel_rank": 8,
            "ttt_mlp_hidden": 32,
            "swiglu_hidden": 64,
            "lora_max_rank": 4,
            "jepa_horizons": (1, 4, 12),
        }
        model_wrong_d = MedAITTTModel(ModelConfig(**tiny_dict))
        param_before_d = model_wrong_d.frontend.e_no_wave.detach().clone()
        runner_wrong_d = TimeBudgetSessionRunner(model_wrong_d, sampler, base_cfg, work_dir)
        with pytest.raises(CheckpointFingerprintMismatchError):
            runner_wrong_d.run()
        assert torch.equal(param_before_d, model_wrong_d.frontend.e_no_wave.detach())

        # Изменённый total_steps.
        cfg_wrong_steps = TrainSessionConfig(
            stage=1,
            run_seed=5,
            total_steps=10,
            batch_size=2,
            seq_len=24,
            checkpoint_every=2,
        )
        model_wrong_steps = MedAITTTModel(ModelConfig.tiny())
        param_before_s = model_wrong_steps.frontend.e_no_wave.detach().clone()
        runner_wrong_steps = TimeBudgetSessionRunner(model_wrong_steps, sampler, cfg_wrong_steps, work_dir)
        with pytest.raises(CheckpointFingerprintMismatchError):
            runner_wrong_steps.run()
        assert torch.equal(param_before_s, model_wrong_steps.frontend.e_no_wave.detach())
        assert (work_dir / "checkpoint.pt").read_bytes() == ckpt_bytes_before


def test_time_budget_stop_saves_atomic_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Проверяет остановку по max_hours и сохранение валидного чекпоинта без .tmp хвостов."""
    shard_dir = _build_synthetic_shard(tmp_path / "shard", n_subjects=6, n_tokens=48)
    work_dir = tmp_path / "run_budget"
    # 1: start_time, 2: step 0 check (runs), 3: step 1 check (exceeds budget), 4: elapsed for session.json.
    clock_values = iter([100.0, 100.0, 5000.0, 5000.0])
    monkeypatch.setattr("medaittt.train.stages.time.monotonic", lambda: next(clock_values))

    cfg = TrainSessionConfig(
        stage=1,
        run_seed=3,
        total_steps=6,
        batch_size=2,
        seq_len=24,
        max_hours=0.5,
        checkpoint_every=10,
    )
    with TokenShardReader(shard_dir) as reader:
        sampler = DeterministicShardSampler([reader], split="pretrain_train", seq_len=24)
        model = MedAITTTModel(ModelConfig.tiny())
        runner = TimeBudgetSessionRunner(model, sampler, cfg, work_dir)
        summary = runner.run()
        assert summary["status"] == "time_budget_reached"
        assert summary["global_step"] == 1
        assert (work_dir / "checkpoint.pt").exists()
        assert not (work_dir / "checkpoint.pt.tmp").exists()
        assert not (work_dir / "session.json.tmp").exists()
        session = json.loads(_assert_utf8_no_bom(work_dir / "session.json"))
        assert session["status"] == "time_budget_reached"

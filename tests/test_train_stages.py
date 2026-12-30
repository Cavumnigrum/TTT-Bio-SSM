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

    # Вещественная маска с весами (включая 0, отрицательные значения и NaN на неактивных слотах).
    mean_w = torch.zeros((2, 3, 4), dtype=torch.float32, requires_grad=True)
    logvar_w = torch.zeros((2, 3, 4), dtype=torch.float32, requires_grad=True)
    target_w = torch.tensor(
        [
            [[0.0, 0.0, 0.0, 0.0], [2.0, 2.0, 2.0, 2.0], [float("nan")] * 4],
            [[float("nan")] * 4, [float("nan")] * 4, [float("nan")] * 4],
        ],
        dtype=torch.float32,
    )
    float_mask = torch.tensor([[1.0, 3.0, 0.0], [-2.0, float("nan"), 0.0]], dtype=torch.float32)
    loss_w = gaussian_jepa_nll(mean_w, logvar_w, target_w, float_mask)
    token_0 = 0.5 * math.log(2.0 * math.pi)
    token_1 = 0.5 * (math.log(2.0 * math.pi) + 4.0)
    expected_w = (1.0 * token_0 + 3.0 * token_1) / 4.0
    assert torch.isfinite(loss_w)
    assert abs(float(loss_w.item()) - expected_w) < 1e-6
    loss_w.backward()
    assert mean_w.grad is not None and logvar_w.grad is not None
    assert torch.isfinite(mean_w.grad).all() and torch.isfinite(logvar_w.grad).all()
    assert float(mean_w.grad[0, 2].abs().max().item()) == 0.0
    assert float(mean_w.grad[1].abs().max().item()) == 0.0
    zero_float = gaussian_jepa_nll(
        mean_w.detach(), logvar_w.detach(), target_w, torch.tensor([[0.0, -1.0, float("nan")]] * 2)
    )
    assert torch.isfinite(zero_float) and float(zero_float.item()) == 0.0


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


def test_stage2_fisher_diags_device_transfer_and_effect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Проверяет перенос fisher_diags на target_device и влияние beta_fisher/gamma_ewc в Stage 2."""
    import medaittt.train.stages as stages_mod

    shard_dir = _build_synthetic_shard(tmp_path / "shard", n_subjects=6, n_tokens=64)
    real_to_device = stages_mod._lora_state_to_device
    calls: list[torch.device] = []

    def _tracking_to_device(state: LoRAFastState, device: torch.device) -> LoRAFastState:
        calls.append(device)
        return real_to_device(state, device)

    monkeypatch.setattr(stages_mod, "_lora_state_to_device", _tracking_to_device)

    with TokenShardReader(shard_dir) as reader:
        sampler = DeterministicShardSampler([reader], split="pretrain_train", seq_len=32)
        cal_batch, eval_batch = sampler.sample_stage2_bilevel_batch(
            run_seed=21, global_step=0, batch_size=2, cal_len=16, eval_len=16, gap_steps=12
        )

        torch.manual_seed(31)
        model_ref = MedAITTTModel(ModelConfig.tiny())
        init_states = model_ref.init_fast_states()
        fisher_diags = tuple(
            LoRAFastState(
                U1=torch.full_like(s.U1, 2.0),
                V1=torch.full_like(s.V1, 2.0),
                U2=torch.full_like(s.U2, 2.0),
                V2=torch.full_like(s.V2, 2.0),
                U1_init=torch.zeros_like(s.U1_init),
                V1_init=torch.zeros_like(s.V1_init),
                U2_init=torch.zeros_like(s.U2_init),
                V2_init=torch.zeros_like(s.V2_init),
                active_rank=s.active_rank,
            )
            for s in init_states
        )
        fisher_pair = (fisher_diags[0], fisher_diags[1])

        log_eta_plain = torch.nn.Parameter(torch.full((2,), -2.0, dtype=torch.float32))
        opt_plain = build_stage2_optimizer(model_ref, log_eta_plain, lr=1e-3)
        metrics_plain = run_stage2_bilevel_step(
            model=model_ref,
            cal_batch=cal_batch,
            eval_batch=eval_batch,
            optimizer=opt_plain,
            log_eta_cal=log_eta_plain,
            k_inner=3,
            beta_fisher=0.0,
            gamma_ewc=0.0,
        )

        torch.manual_seed(31)
        model_ewc = MedAITTTModel(ModelConfig.tiny())
        log_eta_ewc = torch.nn.Parameter(torch.full((2,), -2.0, dtype=torch.float32))
        opt_ewc = build_stage2_optimizer(model_ewc, log_eta_ewc, lr=1e-3)
        cpu_device = torch.device("cpu")
        metrics_ewc = run_stage2_bilevel_step(
            model=model_ewc,
            cal_batch=cal_batch,
            eval_batch=eval_batch,
            optimizer=opt_ewc,
            log_eta_cal=log_eta_ewc,
            k_inner=3,
            fisher_diags=fisher_pair,
            beta_fisher=0.5,
            gamma_ewc=0.1,
            device=cpu_device,
        )
        assert calls == [cpu_device, cpu_device]
        assert math.isfinite(metrics_ewc.eval_nll)
        assert log_eta_ewc.grad is not None and torch.isfinite(log_eta_ewc.grad).all()
        assert float(log_eta_ewc.grad.abs().sum().item()) > 0.0
        assert abs(metrics_ewc.eval_nll - metrics_plain.eval_nll) > 1e-6

        calls.clear()
        cfg = TrainSessionConfig(
            stage=2,
            run_seed=21,
            total_steps=2,
            batch_size=2,
            seq_len=32,
            cal_len=16,
            eval_len=16,
            gap_steps=12,
            k_inner=2,
            beta_fisher=0.5,
            gamma_ewc=0.1,
        )
        runner = TimeBudgetSessionRunner(
            model_ewc, sampler, cfg, tmp_path / "runner_ewc", device=cpu_device, fisher_diags=fisher_pair
        )
        assert calls == [cpu_device, cpu_device]
        assert runner.fisher_diags is not None
        assert runner.fisher_diags[0] is not fisher_pair[0]


def test_stage3_load_artifacts_expected_fingerprint_mismatch(tmp_path: Path) -> None:
    """Проверяет сверку expected_fingerprint при загрузке Stage3Artifacts."""
    shard_dir = _build_synthetic_shard(tmp_path / "shard", n_subjects=4, n_tokens=48)
    with TokenShardReader(shard_dir) as reader:
        val_sampler = DeterministicShardSampler([reader], split="pretrain_val", seq_len=24)
        model = MedAITTTModel(ModelConfig.tiny())
        artifacts = run_stage3_calibration(model, val_sampler, n_segments=2, seed=7)
        path = tmp_path / "stage3_artifacts.pt"
        save_stage3_artifacts(artifacts, path)

        loaded = load_stage3_artifacts(path, expected_fingerprint=artifacts.config_fingerprint)
        assert loaded.config_fingerprint == artifacts.config_fingerprint
        with pytest.raises(CheckpointFingerprintMismatchError):
            load_stage3_artifacts(path, expected_fingerprint="deadbeef" * 8)


def test_stage1_nan_in_padding_isolated(tmp_path: Path) -> None:
    """Проверяет полную изоляцию настоящих NaN в паддинге при valid_mask=False."""
    from medaittt.train.stages import _compute_aux_ttt_loss

    shard_dir = _build_synthetic_shard(tmp_path / "shard", n_subjects=4, n_tokens=48)
    with TokenShardReader(shard_dir) as reader:
        sampler = DeterministicShardSampler([reader], split="pretrain_train", seq_len=24)
        batch = sampler.sample_stage1_batch(run_seed=9, global_step=0, batch_size=2, mask_channel_prob=0.0)
        batch_nan = _clone_batch_with_tail_corruption(batch, valid_len=12)
        batch_nan.x_num[:, 12:] = float("nan")
        batch_nan.u_exo[:, 12:] = float("nan")
        batch_nan.x_wave[:, 12:] = float("nan")

        batch_clean = _clone_batch_with_tail_corruption(batch, valid_len=12)
        batch_clean.x_num[:, 12:] = 0.0
        batch_clean.u_exo[:, 12:] = 0.0
        batch_clean.x_wave[:, 12:] = 0.0

        torch.manual_seed(41)
        model = MedAITTTModel(ModelConfig.tiny())
        model.eval()
        with torch.no_grad():
            fs = model.init_fast_states()
            out_nan = model.forward_sequence(batch_nan, fast_states=fs)
            out_clean = model.forward_sequence(batch_clean, fast_states=fs)
            aux_nan = _compute_aux_ttt_loss(model, batch_nan, out_nan, fs)
            aux_clean = _compute_aux_ttt_loss(model, batch_clean, out_clean, fs)
        assert torch.isfinite(out_nan.h_top[:, :12]).all()
        assert torch.allclose(out_nan.h_top[:, :12], out_clean.h_top[:, :12], atol=1e-5)
        assert torch.isfinite(aux_nan)
        assert torch.allclose(aux_nan, aux_clean, atol=1e-5)

        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        metrics = run_stage1_step(model, batch_nan, opt, modality_dropout_p=0.0)
        assert math.isfinite(metrics.total_loss)
        for name, param in model.named_parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all(), f"NaN/Inf градиент в {name}"


def test_cov_svd_pair_second_moment_symmetric_signs_and_canonicalization() -> None:
    """Проверяет ковариационный Gradient-SVD на симметричных ``±g`` (где ``E[g] == 0``) и канонизацию знака."""
    from medaittt.train.stages import _compute_cov_svd_pair

    g_pos = torch.tensor(
        [
            [3.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    g_neg = -g_pos
    # Средний градиент строго нулевой, поэтому старый svd(E[g]) полностью вырождался.
    assert torch.allclose(0.5 * (g_pos + g_neg), torch.zeros_like(g_pos), atol=1e-12)
    cov_l = 0.5 * (g_pos @ g_pos.t() + g_neg @ g_neg.t())
    cov_r = 0.5 * (g_pos.t() @ g_pos + g_neg.t() @ g_neg)

    u, v, sv = _compute_cov_svd_pair(cov_l, cov_r, rank=3, basis_scale=1.0)
    assert torch.allclose(u.t() @ u, torch.eye(3), atol=1e-6)
    assert torch.allclose(v.t() @ v, torch.eye(3), atol=1e-6)
    assert bool((sv[:-1] >= sv[1:] - 1e-6).all())
    assert torch.allclose(sv, torch.tensor([3.0, 1.0, 0.0], dtype=torch.float32), atol=1e-5)

    # Проверяем канонизацию знака: max-abs элемент каждого столбца неотрицателен.
    for mat in (u, v):
        for col in range(mat.shape[1]):
            idx = int(mat[:, col].abs().argmax().item())
            assert float(mat[idx, col].item()) >= 0.0

    # Проверка доминирующих направлений для первого сингулярного вектора.
    assert torch.allclose(u[:, 0], torch.tensor([1.0, 0.0, 0.0]), atol=1e-6)
    assert torch.allclose(v[:, 0], torch.tensor([1.0, 0.0, 0.0]), atol=1e-6)

    # Неквадратная ковариация и превышение ранга дают ValueError.
    with pytest.raises(ValueError):
        _compute_cov_svd_pair(torch.eye(2, dtype=torch.float64), torch.eye(3, dtype=torch.float64), rank=3, basis_scale=1.0)
    with pytest.raises(ValueError):
        _compute_cov_svd_pair(
            torch.zeros((3, 2), dtype=torch.float64),
            torch.eye(2, dtype=torch.float64),
            rank=1,
            basis_scale=1.0,
        )


def test_probe_engram_segment_unbiased_sum_before_clamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Проверяет суммирование (nll_base - nll_adapt) ДО clamp_min в _probe_engram_segment."""
    import medaittt.train.stages as stages_mod

    shard_dir = _build_synthetic_shard(tmp_path / "shard", n_subjects=2, n_tokens=32)
    with TokenShardReader(shard_dir) as reader:
        sampler = DeterministicShardSampler([reader], split="pretrain_val", seq_len=16)
        seg = sampler.sample_stage1_batch(run_seed=0, global_step=0, batch_size=1, mask_channel_prob=0.0)
        model = MedAITTTModel(ModelConfig.tiny())
        model.eval()
        fisher_pair = tuple(
            LoRAFastState(
                U1=torch.ones_like(s.U1),
                V1=torch.ones_like(s.V1),
                U2=torch.ones_like(s.U2),
                V2=torch.ones_like(s.V2),
                U1_init=torch.zeros_like(s.U1_init),
                V1_init=torch.zeros_like(s.V1_init),
                U2_init=torch.zeros_like(s.U2_init),
                V2_init=torch.zeros_like(s.V2_init),
                active_rank=s.active_rank,
            )
            for s in model.init_fast_states()
        )
        # Разность по токенам: [+1.0, -2.0] -> сумма -1.0 -> после clamp_min ровно 0.0 (без смещения вверх).
        nll_seq = iter([torch.tensor([3.0, 2.0]), torch.tensor([2.0, 4.0])])
        monkeypatch.setattr(stages_mod, "_token_nll_sum_nats", lambda *_args, **_kwargs: next(nll_seq))

        bits_per_param = stages_mod._probe_engram_segment(
            model=model,
            seg_dev=seg,
            fisher_dev=(fisher_pair[0], fisher_pair[1]),
            rank=2,
            probe_steps=1,
            probe_lr=0.05,
        )
        assert bits_per_param == 0.0


def test_stage3_empty_segments_raises_and_filters_anchors(tmp_path: Path) -> None:
    """Проверяет ValueError при valid_seg_count == 0 и фильтрацию невалидных якорей."""
    from medaittt.train.stages import _compute_fisher_diags

    shard_dir = _build_synthetic_shard(tmp_path / "shard", n_subjects=4, n_tokens=48)
    with TokenShardReader(shard_dir) as reader:
        base_sampler = DeterministicShardSampler([reader], split="pretrain_val", seq_len=24)

        class _AllEmptySampler:
            def sample_stage1_batch(
                self, run_seed: int, global_step: int, batch_size: int, mask_channel_prob: float = 0.0
            ) -> TokenBatch:
                batch = base_sampler.sample_stage1_batch(run_seed, global_step, batch_size, mask_channel_prob)
                batch.valid_mask.zero_()
                return batch

        class _MixedSampler:
            def sample_stage1_batch(
                self, run_seed: int, global_step: int, batch_size: int, mask_channel_prob: float = 0.0
            ) -> TokenBatch:
                batch = base_sampler.sample_stage1_batch(run_seed, global_step, batch_size, mask_channel_prob)
                if global_step == 0:
                    batch.valid_mask.zero_()
                return batch

        model = MedAITTTModel(ModelConfig.tiny())
        with pytest.raises(ValueError):
            run_stage3_calibration(model, _AllEmptySampler(), n_segments=3, seed=0)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            _compute_fisher_diags(
                model, _AllEmptySampler(), n_segments=3, seed=0, target_device=torch.device("cpu")  # type: ignore[arg-type]
            )

        artifacts = run_stage3_calibration(model, _MixedSampler(), n_segments=4, seed=0)  # type: ignore[arg-type]
        assert artifacts.anchor_segments.valid_mask.shape[0] == 3
        pair_masks = (
            artifacts.anchor_segments.valid_mask[:, :-1] & artifacts.anchor_segments.valid_mask[:, 1:]
        )
        assert bool(pair_masks.any(dim=1).all())


def test_resume_hyperparam_fingerprint_mismatch_raises(tmp_path: Path) -> None:
    """Проверяет CheckpointFingerprintMismatchError при изменении k_inner, lambda_vic и других параметров."""
    shard_dir = _build_synthetic_shard(tmp_path / "shard", n_subjects=6, n_tokens=64)
    work_dir = tmp_path / "run_hparam"
    base_cfg = TrainSessionConfig(
        stage=2,
        run_seed=15,
        total_steps=4,
        batch_size=2,
        seq_len=32,
        cal_len=16,
        eval_len=16,
        gap_steps=12,
        k_inner=3,
        lambda_vic=1.0,
        lr=1e-3,
        checkpoint_every=2,
    )
    with TokenShardReader(shard_dir) as reader:
        sampler = DeterministicShardSampler([reader], split="pretrain_train", seq_len=32)
        runner_ok = TimeBudgetSessionRunner(MedAITTTModel(ModelConfig.tiny()), sampler, base_cfg, work_dir)
        runner_ok.run(max_steps=2)

        for field_name, bad_val in (
            ("k_inner", 2),
            ("lambda_vic", 2.0),
            ("lambda_aux", 0.25),
            ("lr", 5e-4),
            ("weight_decay", 0.05),
            ("mask_channel_prob", 0.1),
            ("modality_dropout_p", 0.2),
            ("beta_fisher", 0.5),
            ("gamma_ewc", 0.1),
            ("max_frob_radius", 2.0),
            ("init_eta_cal", 0.1),
        ):
            cfg_bad = TrainSessionConfig(**{**base_cfg.__dict__, field_name: bad_val})
            runner_bad = TimeBudgetSessionRunner(MedAITTTModel(ModelConfig.tiny()), sampler, cfg_bad, work_dir)
            with pytest.raises(CheckpointFingerprintMismatchError, match="Отказ резюма"):
                runner_bad.run()


def test_resume_truncates_metrics_jsonl_without_duplicates(tmp_path: Path) -> None:
    """Проверяет атомарное усечение metrics.jsonl и отсутствие дублей при резюме со старого чекпоинта."""
    shard_dir = _build_synthetic_shard(tmp_path / "shard", n_subjects=6, n_tokens=48)
    work_dir = tmp_path / "run_crash_resume"
    cfg = TrainSessionConfig(
        stage=1,
        run_seed=44,
        total_steps=6,
        batch_size=2,
        seq_len=24,
        lr=3e-4,
        checkpoint_every=2,
    )
    with TokenShardReader(shard_dir) as reader:
        sampler = DeterministicShardSampler([reader], split="pretrain_train", seq_len=24)
        runner_p1 = TimeBudgetSessionRunner(MedAITTTModel(ModelConfig.tiny()), sampler, cfg, work_dir)
        assert runner_p1.run(max_steps=2)["global_step"] == 2

        # Имитация сбоя после дозаписи шагов 2–3 и оборванной строки до следующего чекпоинта.
        metrics_path = work_dir / "metrics.jsonl"
        with metrics_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps({"stage": 1, "global_step": 2, "loss": 99.0}) + "\n")
            fh.write(json.dumps({"stage": 1, "global_step": 3, "loss": 98.0}) + "\n")
            fh.write('{"stage": 1, "global_st')

        runner_p2 = TimeBudgetSessionRunner(MedAITTTModel(ModelConfig.tiny()), sampler, cfg, work_dir)
        summary = runner_p2.run()
        assert summary["global_step"] == 6
        assert not (work_dir / "metrics.jsonl.tmp").exists()

        metrics_text = _assert_utf8_no_bom(metrics_path)
        rows = [json.loads(line) for line in metrics_text.splitlines()]
        assert [row["global_step"] for row in rows] == [0, 1, 2, 3, 4, 5]
        assert rows[2]["loss"] != 99.0
        assert rows[3]["loss"] != 98.0


def test_fingerprint_grad_clip_total_steps_none_and_stage3_len_guard(tmp_path: Path) -> None:
    """Проверяет grad_clip_norm в fingerprint, total_steps=None и проверку len==2 в Stage3Artifacts."""
    shard_dir = _build_synthetic_shard(tmp_path / "shard", n_subjects=4, n_tokens=48)
    work_dir = tmp_path / "run_clip_fp"
    base_cfg = TrainSessionConfig(
        stage=1,
        run_seed=51,
        total_steps=4,
        batch_size=2,
        seq_len=24,
        grad_clip_norm=1.0,
        checkpoint_every=2,
    )
    with TokenShardReader(shard_dir) as reader:
        sampler = DeterministicShardSampler([reader], split="pretrain_train", seq_len=24)
        runner = TimeBudgetSessionRunner(MedAITTTModel(ModelConfig.tiny()), sampler, base_cfg, work_dir)
        runner.run(max_steps=2)

        # 1. Изменение grad_clip_norm меняет config_fingerprint -> CheckpointFingerprintMismatchError.
        cfg_bad_clip = TrainSessionConfig(**{**base_cfg.__dict__, "grad_clip_norm": 0.5})
        runner_bad = TimeBudgetSessionRunner(MedAITTTModel(ModelConfig.tiny()), sampler, cfg_bad_clip, work_dir)
        with pytest.raises(CheckpointFingerprintMismatchError, match="Отказ резюма"):
            runner_bad.run()

        # 2. Битый total_steps=None вызывает CheckpointFingerprintMismatchError, а не TypeError.
        ckpt = torch.load(runner.checkpoint_path, map_location="cpu", weights_only=True)
        ckpt["total_steps"] = None
        torch.save(ckpt, runner.checkpoint_path)
        with pytest.raises(CheckpointFingerprintMismatchError, match="total_steps=-1"):
            runner.load_checkpoint()

        # 3. Некорректное число слоёв E-TTT в Stage3Artifacts вызывает ValueError.
        val_sampler = DeterministicShardSampler([reader], split="pretrain_val", seq_len=24)
        artifacts = run_stage3_calibration(MedAITTTModel(ModelConfig.tiny()), val_sampler, n_segments=2, seed=7)
        s3_path = tmp_path / "stage3_bad.pt"
        save_stage3_artifacts(artifacts, s3_path)
        payload = torch.load(s3_path, map_location="cpu", weights_only=True)
        payload["svd_bases"] = payload["svd_bases"][:1]
        torch.save(payload, s3_path)
        with pytest.raises(ValueError, match="ровно 2 слоя"):
            load_stage3_artifacts(s3_path)


def test_sampler_rank_slicing_matches_full_global_batch(tmp_path: Path) -> None:
    """Проверяет побитовое равенство rank-срезов сэмплера полному глобальному батчу."""
    shard_dir = _build_synthetic_shard(tmp_path / "shard_rank", n_subjects=6, n_tokens=64)
    fields = (
        "t_sec",
        "dt_sec",
        "x_num",
        "m_num",
        "delta_num",
        "sqi",
        "u_exo",
        "m_exo",
        "x_wave",
        "m_wave",
        "valid_mask",
    )
    with TokenShardReader(shard_dir) as reader:
        sampler = DeterministicShardSampler([reader], split="pretrain_train", seq_len=16)

        full_s1 = sampler.sample_stage1_batch(run_seed=19, global_step=5, batch_size=4, mask_channel_prob=0.3)
        part0_s1 = sampler.sample_stage1_batch(
            run_seed=19, global_step=5, batch_size=4, mask_channel_prob=0.3, rank=0, world_size=2
        )
        part1_s1 = sampler.sample_stage1_batch(
            run_seed=19, global_step=5, batch_size=4, mask_channel_prob=0.3, rank=1, world_size=2
        )
        for name in fields:
            joined = torch.cat((getattr(part0_s1, name), getattr(part1_s1, name)), dim=0)
            assert torch.equal(joined, getattr(full_s1, name)), f"Расхождение Stage 1 поля {name}"

        full_cal, full_eval = sampler.sample_stage2_bilevel_batch(
            run_seed=23, global_step=3, batch_size=4, cal_len=12, eval_len=12, gap_steps=4
        )
        p0_cal, p0_eval = sampler.sample_stage2_bilevel_batch(
            run_seed=23, global_step=3, batch_size=4, cal_len=12, eval_len=12, gap_steps=4, rank=0, world_size=2
        )
        p1_cal, p1_eval = sampler.sample_stage2_bilevel_batch(
            run_seed=23, global_step=3, batch_size=4, cal_len=12, eval_len=12, gap_steps=4, rank=1, world_size=2
        )
        for name in fields:
            assert torch.equal(torch.cat((getattr(p0_cal, name), getattr(p1_cal, name)), dim=0), getattr(full_cal, name))
            assert torch.equal(torch.cat((getattr(p0_eval, name), getattr(p1_eval, name)), dim=0), getattr(full_eval, name))

        with pytest.raises(ValueError, match="делиться"):
            sampler.sample_stage1_batch(run_seed=1, global_step=0, batch_size=3, rank=0, world_size=2)
        with pytest.raises(ValueError, match="делиться"):
            sampler.sample_stage2_bilevel_batch(
                run_seed=1, global_step=0, batch_size=3, cal_len=12, eval_len=12, gap_steps=2, rank=0, world_size=2
            )


def test_ddp_multiprocess_stage1_and_stage2_cli_and_resume(tmp_path: Path) -> None:
    """Реальный 2-процессный DDP (gloo): Этап 1, резюм без префикса 'module.' и Этап 2."""
    from medaittt.train import resolve_ddp_world_size, run_ddp_train_session

    assert resolve_ddp_world_size("auto", batch_size=4, use_cpu=True) == 1
    assert resolve_ddp_world_size("2", batch_size=4, use_cpu=True) == 2
    with pytest.raises(ValueError):
        resolve_ddp_world_size("3", batch_size=4, use_cpu=True)

    shard_dir = _build_synthetic_shard(tmp_path / "shard_ddp", n_subjects=6, n_tokens=64)
    work_s1 = tmp_path / "ddp_stage1"
    work_s2 = tmp_path / "ddp_stage2"

    cfg_s1 = TrainSessionConfig(
        stage=1,
        run_seed=71,
        total_steps=4,
        batch_size=4,
        seq_len=24,
        checkpoint_every=2,
        lr=3e-4,
    )
    summary_p1 = run_ddp_train_session(
        preset="tiny",
        shard_dirs=[shard_dir],
        split="pretrain_train",
        session_cfg=cfg_s1,
        work_dir=work_s1,
        world_size=2,
        backend="gloo",
        use_cpu=True,
        max_steps=2,
    )
    assert summary_p1["status"] == "paused"
    assert summary_p1["global_step"] == 2
    assert summary_p1["world_size"] == 2

    ckpt_p1 = torch.load(work_s1 / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert not any(k.startswith("module.") for k in ckpt_p1["model_state_dict"])
    standalone_model = MedAITTTModel(ModelConfig.tiny())
    standalone_model.load_state_dict(ckpt_p1["model_state_dict"])

    lines_p1 = _assert_utf8_no_bom(work_s1 / "metrics.jsonl").strip().splitlines()
    assert len(lines_p1) == 2
    assert [json.loads(line)["global_step"] for line in lines_p1] == [0, 1]

    # Резюм Этапа 1 до завершения.
    summary_p2 = run_ddp_train_session(
        preset="tiny",
        shard_dirs=[shard_dir],
        split="pretrain_train",
        session_cfg=cfg_s1,
        work_dir=work_s1,
        world_size=2,
        backend="gloo",
        use_cpu=True,
    )
    assert summary_p2["status"] == "completed"
    assert summary_p2["global_step"] == 4
    lines_p2 = _assert_utf8_no_bom(work_s1 / "metrics.jsonl").strip().splitlines()
    assert len(lines_p2) == 4
    assert [json.loads(line)["global_step"] for line in lines_p2] == [0, 1, 2, 3]

    # Этап 2 с --init-from из чекпоинта Этапа 1.
    init_eta_before = _inv_softplus_test = math.log(math.expm1(0.05))
    cfg_s2 = TrainSessionConfig(
        stage=2,
        run_seed=72,
        total_steps=2,
        batch_size=4,
        seq_len=24,
        cal_len=12,
        eval_len=12,
        gap_steps=2,
        k_inner=2,
        checkpoint_every=2,
        lr=1e-2,
        init_eta_cal=0.05,
    )
    summary_s2 = run_ddp_train_session(
        preset="tiny",
        shard_dirs=[shard_dir],
        split="pretrain_train",
        session_cfg=cfg_s2,
        work_dir=work_s2,
        world_size=2,
        backend="gloo",
        use_cpu=True,
        init_from=work_s1 / "checkpoint.pt",
    )
    assert summary_s2["status"] == "completed"
    assert summary_s2["global_step"] == 2
    assert summary_s2["world_size"] == 2
    ckpt_s2 = torch.load(work_s2 / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert not any(k.startswith("module.") for k in ckpt_s2["model_state_dict"])
    log_eta = ckpt_s2["log_eta_cal"]
    assert torch.isfinite(log_eta).all()
    assert float((log_eta - init_eta_before).abs().max().item()) > 0.0
    for line in _assert_utf8_no_bom(work_s2 / "metrics.jsonl").strip().splitlines():
        rec = json.loads(line)
        assert math.isfinite(rec["loss"]) and math.isfinite(rec["eta_cal_mean"])


def test_runner_live_logging_nonfinite_guard_and_circuit_breaker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Проверяет живые логи, неизменность fingerprint, пропуск NaN и circuit-breaker."""
    import medaittt.train.stages as stages_mod

    shard_dir = _build_synthetic_shard(tmp_path / "shard_log", n_subjects=6, n_tokens=64)

    with TokenShardReader(shard_dir) as reader:
        sampler = DeterministicShardSampler([reader], split="pretrain_train", seq_len=24)

        # 1. log_every и max_consecutive_nonfinite не меняют config_fingerprint.
        cfg_silent = TrainSessionConfig(
            stage=1, run_seed=91, total_steps=4, batch_size=2, seq_len=24, checkpoint_every=2, log_every=0
        )
        cfg_logged = TrainSessionConfig(
            stage=1,
            run_seed=91,
            total_steps=4,
            batch_size=2,
            seq_len=24,
            checkpoint_every=2,
            log_every=2,
            max_consecutive_nonfinite=3,
        )
        r_silent = TimeBudgetSessionRunner(MedAITTTModel(ModelConfig.tiny()), sampler, cfg_silent, tmp_path / "ws_s")
        r_logged = TimeBudgetSessionRunner(MedAITTTModel(ModelConfig.tiny()), sampler, cfg_logged, tmp_path / "ws_l")
        assert r_silent.config_fingerprint == r_logged.config_fingerprint

        # 2. Интерактивный вывод метрик и поля grad_norm / skipped в metrics.jsonl.
        summary_ok = r_logged.run()
        assert summary_ok["status"] == "completed"
        assert summary_ok["skipped_steps"] == 0
        out_text = capsys.readouterr().out
        for token in ("[MedAITTT]", "[stage=1", "loss=", "ema=", "jepa=", "vic=", "aux=", "gnorm=", "tok/s", "eta="):
            assert token in out_text, f"В живом логе отсутствует {token!r}:\n{out_text}"
        metric_lines = [json.loads(ln) for ln in _assert_utf8_no_bom(r_logged.metrics_path).splitlines()]
        assert len(metric_lines) == 4
        assert all("grad_norm" in rec and rec["skipped"] is False for rec in metric_lines)

        # 3. Единичный NaN пропускается, last_loss и веса остаются конечными, skipped_steps == 1.
        orig_jepa = stages_mod._compute_multih_jepa_loss
        call_counter = {"n": 0}

        def _nan_once(model: MedAITTTModel, batch: TokenBatch, out: object) -> Tensor:
            call_counter["n"] += 1
            val = orig_jepa(model, batch, out)  # type: ignore[arg-type]
            if call_counter["n"] == 2:
                return val * float("nan")
            return val

        monkeypatch.setattr(stages_mod, "_compute_multih_jepa_loss", _nan_once)
        r_skip = TimeBudgetSessionRunner(MedAITTTModel(ModelConfig.tiny()), sampler, cfg_logged, tmp_path / "ws_skip")
        summary_skip = r_skip.run()
        assert summary_skip["status"] == "completed"
        assert summary_skip["skipped_steps"] == 1
        assert summary_skip["last_loss"] is not None and math.isfinite(float(summary_skip["last_loss"]))
        skip_out = capsys.readouterr().out
        assert "[WARN]" in skip_out
        for name, param in r_skip.model.named_parameters():
            assert torch.isfinite(param).all(), f"Параметр {name} испортился на NaN-шаге"

        # 4. Предохранитель (3 подряд NaN): RuntimeError без перезаписи валидного checkpoint.pt.
        monkeypatch.setattr(stages_mod, "_compute_multih_jepa_loss", orig_jepa)
        ws_cb = tmp_path / "ws_cb"
        r_cb = TimeBudgetSessionRunner(
            MedAITTTModel(ModelConfig.tiny()),
            sampler,
            TrainSessionConfig(
                stage=1,
                run_seed=92,
                total_steps=6,
                batch_size=2,
                seq_len=24,
                checkpoint_every=2,
                log_every=1,
                max_consecutive_nonfinite=3,
            ),
            ws_cb,
        )
        r_cb.run(max_steps=2)
        ckpt_bytes_before = (ws_cb / "checkpoint.pt").read_bytes()

        def _always_nan(model: MedAITTTModel, batch: TokenBatch, out: object) -> Tensor:
            return orig_jepa(model, batch, out) * float("nan")  # type: ignore[arg-type]

        monkeypatch.setattr(stages_mod, "_compute_multih_jepa_loss", _always_nan)
        with pytest.raises(RuntimeError, match="non-finite"):
            r_cb.run()
        assert (ws_cb / "checkpoint.pt").read_bytes() == ckpt_bytes_before


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Требуется CUDA GPU")
def test_cuda_amp_fp16_gradscaler_extreme_exo_and_live_vram_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Проверяет AMP FP16 + GradScaler на CUDA с выбросами u_exo/x_num и выводом scale/mem."""
    shard_dir = _build_synthetic_shard(tmp_path / "shard_cuda_amp", n_subjects=6, n_tokens=64)
    device = torch.device("cuda:0")
    with TokenShardReader(shard_dir) as reader:
        sampler = DeterministicShardSampler([reader], split="pretrain_train", seq_len=24)
        orig_sample = sampler.sample_stage1_batch

        def _sample_with_extreme_step(
            run_seed: int,
            global_step: int,
            batch_size: int,
            mask_channel_prob: float = 0.3,
            **kwargs: object,
        ) -> TokenBatch:
            batch = orig_sample(run_seed, global_step, batch_size, mask_channel_prob, **kwargs)  # type: ignore[arg-type]
            if global_step != 1:
                return batch
            u_exo = batch.u_exo.clone()
            u_exo[..., 8] = 75000.0
            x_num = batch.x_num.clone()
            x_num[..., 0] = 80000.0
            return TokenBatch(
                t_sec=batch.t_sec,
                dt_sec=batch.dt_sec,
                x_num=x_num,
                m_num=batch.m_num,
                delta_num=batch.delta_num,
                sqi=batch.sqi,
                u_exo=u_exo,
                m_exo=batch.m_exo,
                x_wave=batch.x_wave,
                m_wave=batch.m_wave,
                valid_mask=batch.valid_mask,
            )

        monkeypatch.setattr(sampler, "sample_stage1_batch", _sample_with_extreme_step)
        cfg = TrainSessionConfig(
            stage=1, run_seed=97, total_steps=4, batch_size=2, seq_len=24, checkpoint_every=4, log_every=1
        )
        model = MedAITTTModel(ModelConfig.tiny()).to(device)
        runner = TimeBudgetSessionRunner(model, sampler, cfg, tmp_path / "ws_cuda", device=device)
        summary = runner.run()
        out_text = capsys.readouterr().out
        assert summary["amp_enabled"] is True
        assert summary["status"] == "completed"
        assert summary["last_loss"] is not None and math.isfinite(float(summary["last_loss"]))
        assert "scale=" in out_text and "mem=" in out_text
        for name, param in runner.model.named_parameters():
            assert torch.isfinite(param).all(), f"Неконечный параметр на CUDA: {name}"

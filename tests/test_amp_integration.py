import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import torch

from graduation.paths import A1_DIAGONAL_MOTIONS, AMP_A1_MOTIONS, AMP_FOR_HARDWARE
from graduation.methods.s_him.export import check_and_export
from graduation.evaluation.energy import SynapticMeter
from graduation.methods.s_him.policy import SHIM, shim_spike_inputs
from graduation.rl.amp import (
    AMP_OBS_DIM,
    AmpDiscriminator,
    AmpMotionDataset,
    AmpReplayBuffer,
    RunningMomentNormalizer,
    a1_foot_positions_base,
    a1_inverse_kinematics_base,
    amp_obs_dim,
    attach_amp_terminal_hook,
    extract_him_amp_observations,
    resolve_amp_motion_files,
    synthesize_a1_procedural_omni,
    synthesize_a1_procedural_stair_omni,
    synthesize_go2_procedural_omni,
)


class _DummyCore:
    def __init__(self, q_legacy, qd_legacy, lin_vel, ang_vel, base_height):
        self.dof_pos = q_legacy.clone()
        self.dof_vel = qd_legacy.clone()
        self.base_lin_vel = lin_vel.clone()
        self.base_ang_vel = ang_vel.clone()
        self._height = base_height.clone()
        self.root_states = torch.zeros(len(q_legacy), 13)
        self.root_states[:, 2] = base_height

    def _get_base_heights(self):
        return self._height

    def compute_termination_observations(self, env_ids):
        return torch.ones(len(env_ids), 238)


class AmpAndFeedbackTests(unittest.TestCase):
    def test_go2_geometry_height_and_named_amp_order(self):
        feet = a1_foot_positions_base(torch.zeros(1, 12), robot="go2").reshape(4, 3)
        torch.testing.assert_close(feet, torch.tensor([
            [0.1934, 0.1420, -0.426], [0.1934, -0.1420, -0.426],
            [-0.1934, 0.1420, -0.426], [-0.1934, -0.1420, -0.426],
        ]))
        q = torch.arange(12, dtype=torch.float32).reshape(1, 12)
        core = _DummyCore(q, q + 20, torch.zeros(1, 3), torch.zeros(1, 3), torch.tensor([0.30]))
        core.dof_names = [f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR")
                          for joint in ("hip", "thigh", "calf")]
        torch.testing.assert_close(extract_him_amp_observations(core, "joint24"),
                                   torch.cat((q, q + 20), dim=1))
        for _, _, _, frames in synthesize_go2_procedural_omni():
            self.assertTrue((abs(frames[:, 2] - 0.30) < 1e-6).all())
            torch.testing.assert_close(
                a1_foot_positions_base(torch.tensor(frames[:, 7:19]), robot="go2"),
                torch.tensor(frames[:, 19:31]), atol=1e-6, rtol=1e-5)

    def test_go2_asset_preparation_removes_massless_leaf_links(self):
        """Every collision-bearing Go2 body must keep a strictly positive mass."""
        from graduation.legacy import load_config
        from graduation.sim.himloco import prepare_blind_asset

        cfg, _ = load_config("s_him_go2_rough")
        if not Path(cfg.asset.file).is_file():
            self.skipTest("Go2 URDF submodule is not vendored in this repository")
        prepare_blind_asset(cfg)
        root = ET.parse(cfg.asset.file).getroot()
        names = {link.get("name") for link in root.findall("link")}
        self.assertTrue({"base", "FL_calf", "FL_foot", "RR_foot"} <= names)
        self.assertFalse(names & {"imu", "radar"})
        for leg in ("FL", "FR", "RL", "RR"):
            self.assertNotIn(f"{leg}_calflower", names)
            self.assertNotIn(f"{leg}_calflower1", names)
        for link in root.findall("link"):
            mass = link.find("inertial/mass")
            self.assertIsNotNone(mass, f"missing inertia: {link.get('name')}")
            self.assertGreater(float(mass.get("value")), 0.0, link.get("name"))
        self.assertTrue(all(str(mesh.get("filename")).startswith("/") for mesh in root.iter("mesh")))

    def test_a1_fk_and_terminal_hook_match_mocap_ordering(self):
        trot0 = AMP_A1_MOTIONS / "trot0.txt"
        self.assertTrue(trot0.is_file())
        self.assertTrue((AMP_FOR_HARDWARE / "datasets/mocap_motions/trot0.txt").is_file())
        payload = json.loads(trot0.read_text())
        frames = torch.tensor(payload["Frames"], dtype=torch.float32)
        q_canon = frames[:, 7:19]
        foot_ref = frames[:, 19:31]
        foot_fk = a1_foot_positions_base(q_canon)
        self.assertLess(float((foot_fk - foot_ref).abs().mean()), 1e-3)
        self.assertLess(float((foot_fk - foot_ref).abs().max()), 3e-3)

        # Convert canonical [FL, FR, RL, RR] into Legacy [FR, FL, RR, RL] for HIMLabEnv parity check.
        canon_to_legacy = torch.tensor((3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8), dtype=torch.long)
        q_legacy = q_canon.index_select(1, canon_to_legacy)
        qd_legacy = frames[:, 37:49].index_select(1, canon_to_legacy)
        core = _DummyCore(q_legacy, qd_legacy, frames[:, 31:34], frames[:, 34:37], frames[:, 2])
        amp_obs = extract_him_amp_observations(core)
        self.assertEqual(amp_obs.shape, (len(frames), AMP_OBS_DIM))
        self.assertTrue(torch.allclose(amp_obs[:, :12], q_canon))
        self.assertLess(float((amp_obs[:, 12:24] - foot_ref).abs().max()), 3e-3)
        self.assertTrue(torch.allclose(amp_obs[:, 24:30], frames[:, 31:37]))
        self.assertTrue(torch.allclose(amp_obs[:, 30:42], frames[:, 37:49]))
        self.assertTrue(torch.allclose(amp_obs[:, 42], frames[:, 2]))

        env = SimpleNamespace(core=core)
        attach_amp_terminal_hook(env)
        ids = torch.tensor([0, 2])
        expected = amp_obs[ids].clone()
        term = core.compute_termination_observations(ids)
        self.assertEqual(term.shape, (2, 238))
        core.dof_pos.zero_()
        self.assertTrue(torch.allclose(core._amp_terminal_obs, expected))

        for mode, dim in (("wmp30", 30), ("joint24", 24), ("full43", 43)):
            with self.subTest(mode=mode):
                attach_amp_terminal_hook(env, obs_mode=mode)
                self.assertEqual(core._amp_terminal_obs.shape, (0, dim))
                expected = extract_him_amp_observations(core, obs_mode=mode)[ids]
                self.assertTrue(torch.equal(core.compute_termination_observations(ids), term))
                torch.testing.assert_close(core._amp_terminal_obs, expected, atol=0, rtol=0)

    def test_diagonal_motion_presets(self):
        forward = [A1_DIAGONAL_MOTIONS / name for name in ("trot1.txt", "trot2.txt")]
        self.assertEqual(resolve_amp_motion_files(), (forward, "fr_fl_rr_rl"))
        turns = [
            AMP_FOR_HARDWARE / "datasets/mocap_motions" / name
            for name in ("leftturn0.txt", "rightturn0.txt")
        ]
        for preset, expected in (
            ("a1_diagonal", forward),
            ("a1_diagonal_turn", forward + turns),
        ):
            with self.subTest(preset=preset):
                files, order = resolve_amp_motion_files(preset)
                self.assertEqual(files, expected)
                dataset = AmpMotionDataset(files, preload_transitions=0, leg_order=order)
                mean_feet = torch.cat(dataset.trajectories)[:, [13, 16]].mean(dim=0)
                self.assertGreater(float(mean_feet[0]), 0.10)
                self.assertLess(float(mean_feet[1]), -0.05)
                for path, obs in zip(files, dataset.trajectories):
                    with self.subTest(clip=path.name):
                        error = a1_foot_positions_base(obs[:, :12]) - obs[:, 12:24]
                        self.assertLess(float(error.abs().mean()), 1e-2)
                        if preset == "a1_diagonal":
                            hips = obs[:, [0, 3, 6, 9]].mean(dim=0)
                            self.assertGreater(float(hips[0]), 0.05)
                            self.assertLess(float(hips[1]), -0.05)
                            self.assertGreater(float(hips[2]), 0.05)
                            self.assertLess(float(hips[3]), -0.05)
                            self.assertLess(float(obs[:, 26].std()), 0.08)
                            foot_z_corr = torch.corrcoef(obs[:, [14, 23]].T)
                            thigh_corr = torch.corrcoef(obs[:, [1, 10]].T)
                            self.assertGreater(float(foot_z_corr[0, 1]), 0.80)
                            self.assertGreater(float(thigh_corr[0, 1]), 0.90)

    def test_multispeed_diagonal_motions_preserve_pure_diagonal_symmetry_and_bidirectionality(self):
        files, order = resolve_amp_motion_files("a1_diagonal_multispeed")
        self.assertEqual(len(files), 5)
        dataset = AmpMotionDataset(
            files, preload_transitions=256, leg_order=order, obs_mode="wmp30",
            seed=0, mirror_symmetry=True, bidirectional=True,
        )
        self.assertEqual(len(dataset.trajectories), 20)
        self.assertTrue(all(torch.isfinite(clip).all() for clip in dataset.trajectories))
        for clip in dataset.trajectories:
            corr = torch.corrcoef(clip[:, [1, 4, 7, 10]].T)
            self.assertGreater(float(corr[0, 3]), 0.60)
            self.assertGreater(float(corr[1, 2]), 0.60)
            self.assertLess(float(corr[0, 1]), -0.75)
            self.assertLess(float(corr[2, 3]), -0.75)

        weights = torch.tensor(dataset.weights, dtype=torch.float32)
        traj_means = torch.stack([clip.mean(dim=0) for clip in dataset.trajectories])
        weighted_mean = (weights.unsqueeze(1) * traj_means).sum(dim=0)
        torch.testing.assert_close(weighted_mean[0], -weighted_mean[3], atol=1e-6, rtol=0)
        torch.testing.assert_close(weighted_mean[6], -weighted_mean[9], atol=1e-6, rtol=0)
        torch.testing.assert_close(weighted_mean[1], weighted_mean[4], atol=1e-6, rtol=0)
        torch.testing.assert_close(weighted_mean[7], weighted_mean[10], atol=1e-6, rtol=0)
        self.assertAlmostEqual(float(weighted_mean[13]), 0.0, places=6)
        self.assertAlmostEqual(float(weighted_mean[17]), 0.0, places=6)

        joint_dataset = AmpMotionDataset(
            files, preload_transitions=32, leg_order=order, obs_mode="joint24",
            seed=0, mirror_symmetry=True, bidirectional=True,
        )
        state, successor = next(iter(joint_dataset.sample_minibatches(1, 16)))
        self.assertEqual(state.shape, (16, 24))
        self.assertEqual(successor.shape, state.shape)
        self.assertGreater(float((successor - state).abs().max()), 0.0)

    def test_procedural_omni_motions_have_exact_ik_upright_clearance_and_diagonal_symmetry(self):
        clips = synthesize_a1_procedural_omni()
        self.assertEqual(len(clips), 11)
        for name, dt, weight, frames in clips:
            self.assertAlmostEqual(dt, 0.02, places=6)
            self.assertGreater(weight, 0.0)
            self.assertEqual(frames.shape[1], 49)
            self.assertTrue(torch.isfinite(torch.from_numpy(frames)).all())
            self.assertAlmostEqual(float(frames[:, 2].mean()), 0.30, places=4)
            fk = a1_foot_positions_base(torch.from_numpy(frames[:, 7:19]))
            torch.testing.assert_close(fk, torch.from_numpy(frames[:, 19:31]), atol=1e-5, rtol=0)
            re_q = a1_inverse_kinematics_base(frames[:, 19:31])
            torch.testing.assert_close(torch.from_numpy(re_q), torch.from_numpy(frames[:, 7:19]), atol=1e-5, rtol=0)
            fz = frames[:, (21, 24, 27, 30)]
            self.assertGreater(float((fz.max(axis=0) - fz.min(axis=0)).min()), 0.09)
            corr = torch.corrcoef(torch.from_numpy(frames[:, (8, 11, 14, 17)]).T)
            self.assertGreater(float(corr[0, 3]), 0.70)
            self.assertGreater(float(corr[1, 2]), 0.70)
            if name.startswith(("forward", "backward", "arc")):
                self.assertLess(float(corr[0, 1]), -0.70)

        files, order = resolve_amp_motion_files("a1_procedural_omni")
        self.assertEqual(order, "fl_fr_rl_rr")
        dataset = AmpMotionDataset(files, preload_transitions=64, leg_order=order, obs_mode="joint24", seed=0)
        self.assertEqual(len(dataset.trajectories), 11)
        state, successor = next(iter(dataset.sample_minibatches(1, 16)))
        self.assertEqual(state.shape, (16, 24))
        self.assertEqual(successor.shape, (16, 24))

    def test_procedural_stairs_supply_reachable_ascending_and_descending_amp_transitions(self):
        clips = synthesize_a1_procedural_stair_omni()
        for name, _, _, frames in clips:
            if name.startswith("stair_"):
                q = torch.from_numpy(frames[:, 7:19])
                torch.testing.assert_close(a1_foot_positions_base(q), torch.from_numpy(frames[:, 19:31]),
                                           atol=1e-5, rtol=0)
        files, order = resolve_amp_motion_files("a1_procedural_stair_omni")
        dataset = AmpMotionDataset(files, preload_transitions=128, leg_order=order, obs_mode="wmp30", seed=4)
        state, successor = next(dataset.sample_minibatches(1, 128))
        self.assertEqual(successor.shape, (128, 30))
        self.assertGreater(float(state[:, 14].max()), 0.10)
        self.assertLess(float(state[:, 14].min()), -0.10)
        self.assertGreater(float(state[:, 15:17].abs().max()), 0.10)

    def test_diagonal_omni_observation_layouts_match_policy_channels(self):
        files, order = resolve_amp_motion_files("a1_diagonal_omni")
        self.assertEqual(order, "auto")
        self.assertEqual(files, [
            A1_DIAGONAL_MOTIONS / "trot1.txt",
            A1_DIAGONAL_MOTIONS / "trot2.txt",
            AMP_FOR_HARDWARE / "datasets/mocap_motions/leftturn0.txt",
            AMP_FOR_HARDWARE / "datasets/mocap_motions/rightturn0.txt",
            AMP_A1_MOTIONS / "trot_reverse0.txt",
        ])
        # This permutation swaps the left and right legs in either direction.
        swap_legs = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
        self.assertEqual(amp_obs_dim(), 30)
        for mode, dim in (("wmp30", 30), ("joint24", 24), ("full43", 43)):
            with self.subTest(mode=mode):
                self.assertEqual(amp_obs_dim(mode), dim)
                dataset = AmpMotionDataset(files, preload_transitions=32, leg_order=order, obs_mode=mode)
                for batch in next(dataset.sample_minibatches(1, 8)):
                    self.assertEqual(batch.shape, (8, dim))
                    self.assertTrue(torch.isfinite(batch).all())

                for path, expert in zip(files, dataset.trajectories, strict=True):
                    with self.subTest(clip=path.name):
                        frames = torch.tensor(json.loads(path.read_text())["Frames"], dtype=torch.float32)
                        q, qd = frames[:, 7:19], frames[:, 37:49]
                        foot_ref = frames[:, 19:31]
                        if path.name == "trot_reverse0.txt":
                            # Canonical [FL, FR, RL, RR] file converted to URDF [FR, FL, RR, RL] for _DummyCore.
                            q, qd = q[:, swap_legs], qd[:, swap_legs]
                        elif path.name in ("leftturn0.txt", "rightturn0.txt"):
                            foot_ref = foot_ref[:, swap_legs]
                        else:
                            # A1_DIAGONAL_MOTIONS stores joints in [FR, FL, RR, RL] with unpermuted foot_pos.
                            foot_ref = a1_foot_positions_base(q[:, swap_legs])
                        core = _DummyCore(q, qd, frames[:, 31:34], frames[:, 34:37], frames[:, 2])
                        policy = extract_him_amp_observations(core, obs_mode=mode)
                        self.assertEqual(expert.shape, (len(frames), dim))
                        if mode == "full43":
                            torch.testing.assert_close(expert[:, 12:24], foot_ref, atol=0, rtol=0)
                            # Mocap foot positions differ slightly from runtime forward kinematics.
                            torch.testing.assert_close(policy[:, 12:24], foot_ref, atol=0.016, rtol=0)
                            channels = [*range(12), *range(24, 43)]
                            expert, policy = expert[:, channels], policy[:, channels]
                        torch.testing.assert_close(expert, policy, atol=0, rtol=0)

    def test_amp_dataset_replay_normalizer_and_discriminator_step(self):
        up_files, up_order = resolve_amp_motion_files("upstream_trot")
        up_dataset = AmpMotionDataset(up_files, time_between_frames=0.02, preload_transitions=128,
                                      seed=1, leg_order=up_order)
        up_s, _ = next(up_dataset.sample_minibatches(1, 32))
        self.assertGreater(float(up_s[:, 13].mean()), 0.05)  # Canonical FL foot y > 0
        self.assertLess(float(up_s[:, 16].mean()), -0.05)    # Canonical FR foot y < 0

        files, leg_order = resolve_amp_motion_files("a1_trot")
        self.assertNotIn("right_turn1.txt", [p.name for p in files])
        dataset = AmpMotionDataset(files, time_between_frames=0.02, preload_transitions=256,
                                   seed=1, leg_order=leg_order)
        exp_batches = list(dataset.sample_minibatches(4, 32))
        self.assertEqual(len(exp_batches), 4)
        self.assertEqual(exp_batches[0][0].shape, (32, AMP_OBS_DIM))
        self.assertTrue(torch.isfinite(exp_batches[0][0]).all())

        replay = AmpReplayBuffer(AMP_OBS_DIM, buffer_size=48, device="cpu")
        replay.insert(torch.randn(30, AMP_OBS_DIM), torch.randn(30, AMP_OBS_DIM))
        replay.insert(torch.randn(30, AMP_OBS_DIM), torch.randn(30, AMP_OBS_DIM))
        self.assertEqual(replay.num_samples, 48)
        pol_batches = list(replay.sample_minibatches(4, 32))

        norm = RunningMomentNormalizer(AMP_OBS_DIM)
        disc = AmpDiscriminator(AMP_OBS_DIM, hidden_dims=(64, 32), amp_reward_coef=2.0, task_reward_lerp=0.0, dt=0.02)
        opt = torch.optim.Adam(disc.parameters(), lr=1e-3)
        before = [p.detach().clone() for p in disc.parameters()]
        metrics = disc.update_from_batches(pol_batches, exp_batches, opt, normalizer=norm)
        self.assertTrue(all(k in metrics for k in ("amp_loss", "amp_grad_pen", "amp_expert_d", "amp_policy_d")))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, disc.parameters())))
        self.assertGreater(float(norm.count), 1.0)

        task_r = torch.zeros(32)
        comb, style_sec, _ = disc.predict_reward(exp_batches[0][0], exp_batches[0][1], task_r, normalizer=norm)
        self.assertTrue(torch.allclose(comb, style_sec * 0.02, atol=1e-6))

        disc_lerp = AmpDiscriminator(AMP_OBS_DIM, hidden_dims=(64, 32), amp_reward_coef=2.0, task_reward_lerp=0.3, dt=0.02)
        task_ones = torch.full((32,), 0.05)
        comb_l, style_l, _ = disc_lerp.predict_reward(exp_batches[0][0], exp_batches[0][1], task_ones, normalizer=norm)
        self.assertTrue(torch.allclose(comb_l, 0.7 * (style_l * 0.02) + 0.3 * task_ones, atol=1e-6))

    def test_discriminator_logit_penalty_changes_the_head_gradient(self):
        torch.manual_seed(0)
        baseline = AmpDiscriminator(obs_dim=24, hidden_dims=(8,))
        regularized = AmpDiscriminator(obs_dim=24, hidden_dims=(8,), logit_reg=0.05)
        regularized.load_state_dict(baseline.state_dict())
        expert = [(torch.randn(8, 24), torch.randn(8, 24))]
        policy = [(torch.randn(8, 24), torch.randn(8, 24))]
        expected_penalty = 0.05 * baseline.head.weight.detach().square().sum()
        optimizer = torch.optim.Adam(baseline.parameters(), lr=0.0)
        baseline_metrics = baseline.update_from_batches(policy, expert, optimizer, max_grad_norm=100.0)
        optimizer = torch.optim.Adam(regularized.parameters(), lr=0.0, weight_decay=1e-4)
        metrics = regularized.update_from_batches(policy, expert, optimizer, max_grad_norm=100.0)
        self.assertNotIn("amp_logit_pen", baseline_metrics)
        self.assertAlmostEqual(metrics["amp_logit_pen"], float(expected_penalty))
        torch.testing.assert_close(
            regularized.head.weight.grad - baseline.head.weight.grad, 0.1 * baseline.head.weight.detach(),
        )

        anti_sat = AmpDiscriminator(
            obs_dim=24, hidden_dims=(16,), logit_reg=0.05,
            target_scale=0.8, grad_pen_mix=True, obs_noise_std=0.02,
        )
        anti_opt = torch.optim.Adam(anti_sat.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(25):
            sat_metrics = anti_sat.update_from_batches(policy, expert, anti_opt)
        self.assertGreater(sat_metrics["amp_policy_d"], -0.95)
        self.assertLess(sat_metrics["amp_expert_d"], 0.95)

    def test_lif_intra_feedback_trains_meters_and_exports(self):
        torch.manual_seed(0)
        options = dict(actor_widths=(16, 8), population=4, ticks=5, actor_threshold=0.5, actor_readout_mode="nlif")
        baseline = SHIM(45, 238, 12, **options).eval()
        model = SHIM(45, 238, 12, actor_intra_feedback=True, **options).eval()
        with torch.no_grad():
            baseline.actor.layers[0].bias.fill_(0.75)
            baseline.actor.layers[1].bias.fill_(0.75)
        missing, unexpected = model.load_state_dict(baseline.state_dict(), strict=False)
        self.assertEqual(set(missing), {"actor.recurrent.0.weight", "actor.recurrent.1.weight"})
        self.assertEqual(unexpected, [])
        obs = torch.randn(16, 5 * 45)
        torch.testing.assert_close(model(obs), baseline(obs), atol=0, rtol=0)

        with SynapticMeter(model, shim_spike_inputs(model)) as meter:
            model(obs).square().mean().backward()
        self.assertGreater(float(model.actor.recurrent[0].weight.grad.norm()), 0.0)
        for index in range(2):
            row = meter.rows[f"actor.recurrent.{index}"]
            self.assertEqual(row["calls"], model.actor.ticks - 1)
            self.assertEqual(row["mac"], 0)
            self.assertGreater(row["ac"], 0)

        torch.optim.SGD(model.actor.recurrent.parameters(), lr=0.1).step()
        with tempfile.TemporaryDirectory() as tmp:
            metrics = check_and_export(model, obs, Path(tmp) / "policy.pt")
        self.assertEqual(metrics["deployment"], "fused")
        self.assertLessEqual(metrics["fusion_max_error"], 1e-5)

    def test_popsan_intra_feedback_parity_grad_and_export(self):
        torch.manual_seed(0)
        obs = torch.randn(16, 5 * 45)
        base = SHIM(
            45, 238, 12,
            actor_type="popsan", actor_widths=(32, 16), population=6, ticks=5,
            en_pop_dim=8, en_mean_range=(-1.5, 1.5), en_std=0.2,
            freeze_encoder=True, actor_intra_feedback=False,
        )
        fb = SHIM(
            45, 238, 12,
            actor_type="popsan", actor_widths=(32, 16), population=6, ticks=5,
            en_pop_dim=8, en_mean_range=(-1.5, 1.5), en_std=0.2,
            freeze_encoder=True, actor_intra_feedback=True,
        )
        missing, unexpected = fb.load_state_dict(base.state_dict(), strict=False)
        self.assertEqual(set(missing), {"actor.intra_weight", "actor.intra_bias"})
        self.assertEqual(unexpected, [])
        self.assertFalse(fb.actor.encoder.mean.requires_grad)
        self.assertFalse(fb.actor.encoder.std.requires_grad)
        self.assertTrue(torch.allclose(base(obs), fb(obs), atol=1e-6))

        loss = fb(obs).square().mean()
        loss.backward()
        self.assertGreater(float(fb.actor.intra_weight.grad.norm()), 0.0)
        self.assertGreater(float(fb.actor.intra_bias.grad.norm()), 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            metrics = check_and_export(fb, obs, Path(tmp) / "policy.pt")
            self.assertTrue(metrics["fusion_verified"])
            self.assertLessEqual(metrics["fusion_max_error"], 1e-5)


if __name__ == "__main__":
    unittest.main()


def test_go2_stairs_receipts(tmp_path):
    """Check distribution, versioned records and permissive resume.

    --- [教学导读] ---
    先比对理论概率，再从实际预加载器抽样。切换数据池只告警，保留历史证据。
    """
    from graduation.rl.amp_manifest import save_manifest
    import numpy as np

    def dataset(name):
        paths, order = resolve_amp_motion_files(name)
        return AmpMotionDataset(paths, leg_order=order, preload_transitions=0)

    old = dataset("go2_procedural_omni")
    new = dataset("go2_omni_stairs_v1")
    paths, order = resolve_amp_motion_files("go2_supermimic_v1")
    assert order == "fl_fr_rl_rr"
    pool = AmpMotionDataset(paths, obs_mode="wmp30", leg_order=order, preload_transitions=0)
    assert [p.stem for p in paths] == "F01 F02 F03 F04 F05 F06 U01 U02 U03 D01 D02".split()
    np.testing.assert_allclose(pool.weights, [0.7 / 6] * 6 + [0.2 / 3] * 3 + [0.05] * 2)
    assert pool.trajectories[8].shape == (91, 30)
    for path, trajectory in zip(paths, pool.trajectories):
        frames = np.asarray(json.loads(path.read_text())["Frames"], dtype=np.float32)
        assert np.isfinite(frames).all()
        np.testing.assert_array_equal(trajectory.numpy(), np.c_[frames[:, 7:19], frames[:, 31:49]])
    assert len(old.clips) == 11 and len(new.clips) == 15
    assert not any("arc_" in c["name"] for c in new.clips)
    for index in range(9):
        assert torch.equal(old.trajectories[index], new.trajectories[index])
    np.testing.assert_allclose([new.weights[:9].sum(), new.weights[9:12].sum(), new.weights[12:].sum()],
                               [.50, .35, .15])
    new._preload(4096, 17)
    counts = new.preload_counts
    np.testing.assert_allclose(np.array([counts[:9].sum(), counts[9:12].sum(), counts[12:].sum()]) / 4096,
                               [.50, .35, .15], atol=.03)
    assert torch.isfinite(new.preloaded_s_next).all()
    first = save_manifest(tmp_path, "go2", "run", "old", old.clips)
    second = save_manifest(tmp_path, "go2", "run", "mixed", new.clips, "a.pt", first)
    assert second["resume"] == "changed"
    assert len(list((tmp_path / "amp_history").glob("*.json"))) == 1
    assert save_manifest(tmp_path, "go2", "run", "mixed", new.clips, "b.pt", second)["resume"] == "same"

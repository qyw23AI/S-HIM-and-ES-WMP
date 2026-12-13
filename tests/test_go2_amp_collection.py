import json

import numpy as np
import torch

from graduation.experiments.go2_amp_approach import FIRST_RISER_X, START_POSITIONS
from graduation.experiments.go2_amp_bootstrap import reference_actions
from graduation.experiments.go2_amp_quality import (
    DEFAULT_THRESHOLDS, check_motion, consecutive_support, full_cycles, shortlist, supported_levels, write_candidate,
)
from graduation.experiments.go2_amp_references import DT, EDGE, MOTIONS, TREAD, digest, write_json
from graduation.experiments.go2_amp_rollout import eligible_long_episode, flat_goal_lookahead, stable_window
from graduation.rl.amp import AmpMotionDataset
from graduation.rl.amp_motions.common import synthesize_omni
from graduation.experiments.go2_amp_dynamics import stair_treads
from scripts import go2_amp_queue
from scripts.go2_amp_queue import Queue


def flat_rollout(samples=101):
    frame = np.arange(samples)
    frames = np.zeros((samples, 49), dtype=np.float32)
    frames[:, 0] = MOTIONS[0].vx * DT * frame
    frames[:, 2] = .3
    frames[:, 6] = 1.
    frames[:, 7:19] = .15 * np.sin(2 * np.pi * frame[:, None] / 25)
    frames[:, 31] = MOTIONS[0].vx
    support = np.zeros((samples, 4, 4))
    support[(frame + 5) % 25 < 12] = 20.
    return dict(frames=frames, reference=np.concatenate((frames[:, :3], frames[:, 7:19]), axis=1),
                substep=np.zeros((samples, 4, 5)), support=support, slip=np.full((samples, 4, 4), .04),
                saturated=np.zeros((samples, 4, 12), dtype=bool), terminated=np.zeros(samples, dtype=bool),
                reset=np.zeros(samples, dtype=bool), assist=np.zeros(samples, dtype=bool))


def test_motion_gate_and_wmp30_readback(tmp_path):
    data = flat_rollout()
    assert check_motion(MOTIONS[0], data, DEFAULT_THRESHOLDS)["passed"]
    cropped, signature = full_cycles(data)
    assert signature.shape == (32, 12)
    assert check_motion(MOTIONS[0], cropped, DEFAULT_THRESHOLDS)["passed"]
    path = tmp_path / "F01.txt"
    frames = cropped["frames"]
    write_json(path, {"FrameDuration": DT, "MotionWeight": 1., "Frames": frames.tolist()})
    dataset = AmpMotionDataset([path], obs_mode="wmp30", preload_transitions=0, leg_order="fl_fr_rl_rr")
    np.testing.assert_array_equal(dataset.trajectories[0].numpy(), np.c_[frames[:, 7:19], frames[:, 31:49]])
    data["reset"][50] = True
    data["saturated"][20:30, :, 0] = True
    rejects = check_motion(MOTIONS[0], data, DEFAULT_THRESHOLDS)["failures"]
    assert "termination_reset_or_assistance" in rejects
    assert "saturation_run_s" in rejects


def test_flat_goals_continue_only_beyond_scored_reference_end(tmp_path):
    class Goals:
        def __init__(self, files, kin, device, src_fps):
            self.x = torch.tensor(np.loadtxt(files[0], delimiter=",")[:, 0], device=device)
            self.num_frames = len(self.x)

        def goal(self, frames, width):
            future = frames[:, None] + torch.arange(1, width + 1)
            return self.x[future.clamp(max=self.num_frames - 1)] - self.x[frames, None]

    motion = MOTIONS[0]
    frames = next(rows for name, _, _, rows in synthesize_omni(robot="go2") if name == motion.source)
    csv = tmp_path / "F01.csv"
    np.savetxt(csv, frames[:, :19], delimiter=",", fmt="%.10f")
    original = digest(csv)
    library = Goals([csv], None, "cpu", 1 / DT)
    goal = flat_goal_lookahead(motion, library, None, "cpu", csv.with_suffix(".json"), tmp_path, 3)
    phases = torch.tensor([0, len(frames) - 3, len(frames) - 1])
    expected = torch.arange(1, 4).to(library.x.dtype) * DT * motion.vx
    torch.testing.assert_close(goal(phases), expected.expand(3, 3), atol=1e-7, rtol=1e-5)
    torch.testing.assert_close(goal(phases)[:2, :2], library.goal(phases, 3)[:2, :2])
    assert digest(csv) == original and library.num_frames == len(frames)


def test_cyclic_collection_excludes_partial_steps_at_both_ends():
    data = flat_rollout()
    support = data["support"]
    support.fill(0)
    for start in (1, 13, 38, 63, 76):
        support[start:start + 5] = 20.
    cut, _ = full_cycles(data, period_frames=25)
    np.testing.assert_array_equal(cut["frames"], data["frames"][13:64])
    support[38:43] = 0.
    assert full_cycles(data, period_frames=25) == (None, None)


def test_long_flat_window_keeps_eight_measured_cycles_after_settling():
    drift = {"failures": ["cross_track_m", "root_rmse_m"]}
    assert eligible_long_episode(drift, 1000)
    assert not eligible_long_episode(drift, 999)
    assert not eligible_long_episode({"failures": ["max_nonfoot_force_n", "root_rmse_m"]}, 1000)
    data = flat_rollout(1000)
    data["substep"][150, :, 2] = 1.
    clip, signature, interval = stable_window(MOTIONS[0], data, DEFAULT_THRESHOLDS, 25)
    first, last = interval
    assert first > 151 and last - first == 200 and signature.shape == (32, 12)
    np.testing.assert_array_equal(clip["frames"], data["frames"][first - 1:last])
    data["reset"][::100] = True
    assert stable_window(MOTIONS[0], data, DEFAULT_THRESHOLDS, 25) == (None, None, None)


def test_stairs_require_measured_ordered_support_in_both_directions():
    levels = np.repeat(np.arange(4), 3)
    for riser in (.06, -.06):
        positions = np.zeros((12, 4, 3))
        positions[..., 0] = EDGE + (levels[:, None] + .5) * TREAD
        positions[..., 2] = levels[:, None] * riser + .022
        support = np.ones((12, 4), dtype=bool)
        measured, matched = supported_levels(positions, support, riser)
        assert consecutive_support(measured, matched) == 4
        assert consecutive_support(measured[::-1], matched[::-1]) == 1
        positions[3:6, 0, 2] += .08
        measured, matched = supported_levels(positions, support, riser)
        assert consecutive_support(measured, matched) == 2


def test_shortlist_dedup_ranking_and_maximum(tmp_path):
    data = flat_rollout()
    entries = []
    for order, offset in enumerate((.1, .2, .3, .4, .101)):
        signature = np.full((32, 12), offset)
        metrics = {"ranking": [5 - order]}
        identity = write_candidate(tmp_path, data, signature, metrics, {"motion": "F01", "seed": order})
        entries.append({"id": identity, "metrics": metrics})
    retained = shortlist(tmp_path, entries, .035)
    assert retained == [entries[4], entries[3], entries[2]]
    assert len(list(tmp_path.glob("*.npz"))) == 3
    assert shortlist(tmp_path, [], .035) == retained


def test_flat_barrier_and_exclusive_claim():
    import threading

    queue = object.__new__(Queue)
    queue.lock = threading.Lock()
    queue.active = set()
    queue.approach = False
    queue.state = {"pending": ["F06", "U01", "D01"], "paused": None, "actions": {
        m.id: {"status": "skipped" if m.id != "F06" else "pending"} for m in MOTIONS}}
    assert queue.claim() == "F06"
    assert queue.claim() is None
    queue.state["actions"]["F06"]["status"] = "auto_pass"
    assert queue.claim() == "stairs-pilot"
    assert queue.claim() is None
    queue.state["stair_pilot"] = {"passed": True}
    assert queue.claim() == "U01"
    assert queue.claim() == "D01"


def test_expanded_queue_respects_inflight_gpu_affinity():
    import threading

    queue = object.__new__(Queue)
    queue.lock = threading.Lock()
    queue.active = set()
    queue.approach = False
    queue.gpus = ["gpu0", "gpu1", "gpu2", "gpu3"]
    queue.state = {"pending": ["F01", "F02", "F03", "F04"], "paused": None, "actions": {
        m.id: {"status": "training", "inflight": {"gpu": f"gpu{int(m.id[1:]) - 1}"}}
        for m in MOTIONS[:6]}}
    assert queue.claim("gpu3") == "F04"
    assert queue.claim("gpu0") == "F01"
    assert queue.claim("gpu1") == "F02"
    assert queue.claim("gpu2") == "F03"
    assert queue.claim("gpu3") is None


def test_gpu_handoff_rechecks_a_stale_utilization_window(monkeypatch):
    captured = iter(("GPU-test, 24109, 49", "", "GPU-test, 24109, 0", ""))
    monkeypatch.setattr(go2_amp_queue.subprocess, "check_output", lambda *args, **kwargs: next(captured))
    monkeypatch.setattr(go2_amp_queue.time, "sleep", lambda seconds: None)
    assert go2_amp_queue.gpu_ready("GPU-test") == {"uuid": "GPU-test", "free_mib": 24109, "utilization_percent": 0}


def test_course_geometry_matches_nominal_tread_height_and_depth():
    for motion in MOTIONS[6:]:
        stairs = list(stair_treads(motion.riser))
        assert len(stairs) == 13
        for index, (x, y, z), (depth, width, height) in stairs:
            assert np.isclose(x - depth / 2, EDGE + index * TREAD)
            assert y == 0. and depth == .3 and width == 2. and height > 0
            assert np.isclose(z + height / 2, index * motion.riser)


def test_approach_is_level_and_course_keeps_target_riser():
    assert list(START_POSITIONS) == sorted(START_POSITIONS, reverse=True)
    for motion in MOTIONS[6:]:
        plan = list(stair_treads(motion.riser, approach=True))
        assert len(plan) == 7
        _, (x, _, z), (dx, _, dz) = plan[0]
        assert np.isclose(x + dx / 2., FIRST_RISER_X)
        assert np.isclose(z + dz / 2., 0.)
        assert FIRST_RISER_X - START_POSITIONS[-1] >= 1.2
        heights = [position[2] + size[2] / 2 for _, position, size in plan]
        np.testing.assert_allclose(np.diff(heights), motion.riser)
        below = np.array([[[-.5, 0., .022]]])
        _, touches = supported_levels(below, np.ones((1, 1), dtype=bool), motion.riser, approach=True)
        assert not touches.any()


def test_revised_stairs_wait_for_requested_course_review(tmp_path):
    import threading

    queue = object.__new__(Queue)
    queue.lock = threading.Lock()
    queue.active = set()
    queue.approach = True
    queue.root = tmp_path
    queue.save = lambda: None
    queue.state = {"pending": ["U01"], "paused": None, "inputs": {"approach/references.json": "reviewed-hash"},
        "actions": {m.id: {"status": "skipped" if not m.riser else "pending"} for m in MOTIONS}}
    assert queue.claim() is None
    assert queue.state["awaiting_stair_review"]
    write_json(tmp_path / "stair-review.json", {"decision": "approved", "reviewer": "user", "approach_sha256": "wrong"})
    assert queue.claim() is None
    write_json(tmp_path / "stair-review.json", {"decision": "approved", "reviewer": "user", "approach_sha256": "reviewed-hash"})
    assert queue.claim() == "stairs-pilot"


def test_bootstrap_targets_use_the_existing_controller_and_clipping():
    neutral = torch.tensor([0., 1., -1.5])
    q = torch.tensor([.1, .9, 0.])
    qd = torch.tensor([2., -2., 0.])
    result = reference_actions(q, qd, neutral, 40., 1., .25, 4.)
    torch.testing.assert_close(result, torch.tensor([.6, -.6, 4.]))


def test_approved_bootstrap_retry_preserves_cold_checkpoint_and_budget(tmp_path):
    cold = tmp_path / "old.pt"
    cold.write_bytes(b"original-checkpoint")
    status = {"iteration": 5000, "budget": 5000, "train_retries": 0, "streak": 0,
              "latest": str(cold), "best": None, "qualified_best": None}
    queue = object.__new__(Queue)
    queue.bootstrap_allowed = True
    assert queue.train_retry("F01", status, "budget_without_convergence")
    assert status["iteration"] == 0 and status["budget"] == 5000 and status["bootstrap_reference"]
    assert status["latest"] is None and status["train_retries"] == 1
    assert status["previous_initializations"][0]["latest"] == str(cold)
    assert cold.read_bytes() == b"original-checkpoint"


def test_continuing_value_and_finite_endpoint():
    from scripts.go2_amp_backend import bootstrap_value

    raw = torch.tensor([[-40000., 25., 3.], [1., -1., 4.]])
    frames = torch.tensor([[6, 7, 8], [7, 8, 9]])
    for flat in (True, False):
        value = bootstrap_value(raw, frames, 9, flat, 10.)
        assert value[0].tolist() == [-10., 10., 3.]
        assert value[-1, -1].item() == (4. if flat else 0.)
    assert raw[0, 0].item() == -40000.


def test_persistent_loss_alert_and_clean_retry(tmp_path):
    from argparse import Namespace
    from scripts.go2_amp_backend import monitor_loss

    folder = tmp_path / "training"
    folder.mkdir()
    args = Namespace(log_dir=folder, high_loss_windows=0)
    row = [0.] * 11
    row[6] = 1200.
    assert not monitor_loss(args, row)
    row[6] = .5
    assert not monitor_loss(args, row) and args.high_loss_windows == 0
    row[6] = 1200.
    for i in range(6):
        row[0] = (i + 1) * 25
        assert monitor_loss(args, row) == (i == 5)
        assert (folder / "warning.json").exists() == (i >= 2)
    queue = object.__new__(Queue)
    queue.bootstrap_allowed = True
    current = dict(iteration=250, latest="old.pt", train_retries=0, budget=5000, streak=2)
    assert queue.transition("F01", current, tmp_path, {"stage": "train"}, tmp_path, 0) == ("divergence", True)
    assert current["latest"] is None and current["iteration"] == current["streak"] == 0
    row[6] = float("nan")
    assert monitor_loss(args, row)


def test_training_goals_continue_across_last_frame(tmp_path):
    from argparse import Namespace
    from scripts.go2_amp_backend import training_library

    class Library:
        def __init__(self, files, kin=None, device=None, src_fps=None):
            self.rows = np.loadtxt(files[0], delimiter=",")
            self.num_frames = len(self.rows)

        def goal(self, f, K):
            return self.rows[f[:, None] + np.arange(1, K + 1), 2]

    ref = np.zeros((81, 19))
    ref[:, 0] = np.arange(len(ref)) / 50
    ref[:, 2] = np.arange(len(ref)) % 20
    path = tmp_path / "F02.csv"
    np.savetxt(path, ref, delimiter=",")
    args = Namespace(motion_config=str(path.with_suffix(".json")), device="cpu", goal_frames=10,
                     reference_sha256=digest(path))
    library = training_library(Library([path]), None, args, tmp_path)
    assert library.num_frames == 1001
    assert np.allclose(np.diff(library.rows[:, 0]), .02)
    assert library.goal(np.array([1000]), 10).tolist() == [list(range(1, 11))]


def test_one_verified_window_releases_training_slot(tmp_path):
    queue = object.__new__(Queue)
    queue.thresholds = tmp_path / "thresholds.json"
    write_json(queue.thresholds, {})
    model = tmp_path / "last.pt"
    model.write_bytes(b"snapshot")
    filtered = tmp_path / "filtered"
    filtered.mkdir()
    clip = tmp_path / "clip"
    clip.write_bytes(b"measured")
    key = digest(clip)
    clip.rename(filtered / (key + ".npz"))
    write_json(filtered / "index.json", {"candidates": [{"id": key, "metrics": {"passed": True},
                                                        "checkpoint_sha256": digest(model)}]})
    write_json(tmp_path / "evaluation.json", {"motion": "F01", "seed": 1, "thresholds_sha256": digest(queue.thresholds),
        "checkpoint_sha256": digest(model), "iteration": 1250, "ranking": [0], "passed": False,
        "retained": [key], "new_qualifying_candidates": 1})
    current = dict(latest=str(model), best=None)
    outcome = queue.transition("F01", current, tmp_path, {"stage": "evaluate", "seed": 1}, tmp_path, 0)
    assert outcome == ("ready_for_mujoco_review", False)
    assert current["status"] == "auto_pass" and digest(tmp_path / "best.pt") == digest(model)


def test_ascent_first_riser_exemption_is_spatial():
    from graduation.experiments.go2_amp_quality import ascent_clearance
    from graduation.experiments.go2_amp_references import TREAD
    p = np.zeros((12, 4, 4, 3))
    data = dict(foot_physics=p, frames=np.zeros((12, 49)))
    assert "missing_ascent_evidence" in ascent_clearance(data, .1)[1]
    force = data["foot_force"] = np.zeros_like(p)
    force[0, 0, 1, 0] = -80.
    p[0, 0, 1] = [FIRST_RISER_X - .021, 0, .05]
    assert not ascent_clearance(data, .1)[1]
    edge = FIRST_RISER_X + TREAD
    p[0, 0, 1] = [edge - .021, 0, .15]
    assert not ascent_clearance(data, .1)[1]
    p[0, 1, 1] = [edge + TREAD - .021, 0, .25]
    force[0, 1, 1, 0] = -50.
    assert "riser_collision" in ascent_clearance(data, .1)[1]
    p[:5, :, 1] = [edge - .021, 0, .15]
    force[:5, :, 1, 0] = -50.
    assert "riser_collision" in ascent_clearance(data, .1)[1]
    force.fill(0)
    p[-1, :, 1] = [edge + .01, 0, .20]
    assert not ascent_clearance(data, .1)[1]
    p[-1, :, 2] = [edge + .01, 0, .20]
    assert ascent_clearance(data, .1)[1] == ["low_crossing", "unflexed_crossing"]
    p[-1, :, 2] = 0.
    p[-2:, :, 1, 2] = .25
    data["frames"][-2, 12] = -.2
    assert not ascent_clearance(data, .1)[1]


def test_ascent_shaping_gradient_and_course_limits():
    from scripts.go2_amp_backend import ascent_cost
    feet = torch.tensor([[[EDGE + n * TREAD - .02, 0., (n - 1) * .10 + .022]]
                         for n in (1, 2, 6, 7)], requires_grad=True)
    cost = ascent_cost(feet, .10)
    assert cost.shape == (4,) and cost[0] == cost[3] == 0
    assert cost[1] > .5 and cost[2] > .5
    cost.sum().backward()
    assert feet.grad[1, 0, 2] < 0 and feet.grad[1, 0, 0] > 0
    assert ascent_cost(feet.detach() + torch.tensor([0., 0., .15]), .10).max() < .01


def test_touchdown_anchor_preserves_physics_and_leg_order():
    data = flat_rollout()
    data["support"][..., 0] = 0.
    assert full_cycles(data)[0] is None
    clip, signature = full_cycles(data, leg=1)
    assert signature.shape == (32, 12)
    assert not clip["support"][..., 0].any()
    assert (clip["support"][[0, -1], :, 1] > 8).all()
    np.testing.assert_array_equal(clip["frames"], data["frames"][20:20 + len(clip["frames"])])


def test_full_course_sampling_is_bound_to_the_experiment():
    import pytest
    from scripts.go2_amp_backend import launch_fraction

    assert launch_fraction(None, {}, "U03", True) == .10
    assert launch_fraction(.50, {}, "U03", False) == .50
    assert launch_fraction(None, {"launch_probe_fraction": .50}, "U03", True) == .50
    for value, motion, same in ((.50, "U03", True), (.50, "U02", False), (1., "U03", False)):
        with pytest.raises(ValueError):
            launch_fraction(value, {}, motion, same)


def test_world_foothold_cost_keeps_a_gradient_for_delayed_strides():
    from scripts.go2_amp_backend import foothold_cost
    goal = torch.zeros(3, 2, 4, 3)
    feet = goal.clone()
    feet[1, :, :, 0] -= .20
    feet[2, :, 1, 2] -= .14
    cost = foothold_cost(feet.requires_grad_(), goal)
    assert cost.shape == (3, 2) and not cost[0].any()
    cost.sum().backward()
    assert torch.isfinite(feet.grad).all()
    assert (feet.grad[1, :, :, 0] < 0).all()
    assert (feet.grad[2, :, 1, 2] < 0).all()
    assert not feet.grad[2, :, 0].any()


def test_screening_jobs_preserve_checkpoint_identity(tmp_path):
    from argparse import Namespace
    from scripts.go2_amp_backend import screening_jobs
    import pytest

    a, b = tmp_path / "a.pt", tmp_path / "b.pt"
    a.write_bytes(b"one")
    b.write_bytes(b"two")
    manifest = tmp_path / "list.json"
    write_json(manifest, [str(a), str(a), str(b)])
    opt = Namespace(screen_list=manifest, output=tmp_path / "out", filtered=None,
                    long_flat=False, cyclic_flat_goals=False, motion_config=tmp_path / "U03.json")
    jobs = list(screening_jobs(opt))
    assert [j.checkpoint for j in jobs] == [a, b]
    assert jobs[0].filtered != jobs[1].filtered and jobs[0].filtered.is_dir()
    write_json(jobs[0].output, {"checkpoint_sha256": digest(a)})
    assert [j.checkpoint for j in screening_jobs(opt)] == [b]
    write_json(jobs[0].output, {"checkpoint_sha256": digest(b)})
    with pytest.raises(ValueError):
        list(screening_jobs(opt))

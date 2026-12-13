"""Contract and variant regression checks for single-stage S-HIM."""

import copy
import importlib.util
import unittest

import torch

from graduation.methods.s_him.export import check_and_export
from graduation.methods.s_him.policy import SHIM, shim_spike_inputs
from graduation.evaluation.energy import SynapticMeter
from graduation.rl.ppo import ppo_update, returns


class SHIMVariantsTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"), "CUDA + Triton")
    def test_fusion_thresholds_and_local_gradients(self):
        from graduation.methods.s_him.fusion import _GRSN, _LIF
        from graduation.snn.neurons import spike
        from graduation.snn.population_actor import _rect_spike

        def check(reference, actual, inputs):
            weights = tuple(torch.randn_like(x) for x in reference)
            for outputs in (reference, actual):
                self.assertTrue(all(x.isfinite().all() for x in outputs))
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            torch.testing.assert_close(torch.autograd.grad(actual, inputs, weights),
                                       torch.autograd.grad(reference, inputs, weights), rtol=0, atol=0)

        torch.manual_seed(37)
        x = torch.tensor([[-1e-6, 0., .499999, .5, .500001, 1., 1.000001, 1.4]], device="cuda",
                         requires_grad=True)
        v, j, f, g = [torch.zeros_like(x, requires_grad=True) for _ in range(4)]
        beta = torch.full((x.size(1),), .5, device="cuda", requires_grad=True)
        u = .5 * v + x
        p = _rect_spike(u, .5)
        check((u - .5 * p, p), _LIF.apply(x, v, None, .5), (x, v))
        cur = f * j + (1 - f) * g.relu()
        u = beta * v + (1 - beta) * (x + cur)
        p = spike(u - .7)
        args = (x, v, j, f, g, beta)
        check((u - .7 * p, cur, p), _GRSN.apply(*args, .7), args)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"), "CUDA + Triton")
    def test_temporal_fusion_preserves_nlif_trajectory_and_adjoint(self):
        from graduation.methods.s_him.fusion import _NLIF

        torch.manual_seed(84)
        for batch, ticks, width in ((13, 1, 25), (19, 3, 17), (37, 8, 60)):
            with self.subTest(batch=batch, ticks=ticks, width=width):
                x = torch.randn(batch, ticks, 2 * width, device="cuda")[:, :, ::2].requires_grad_()
                grad = torch.randn(batch, width, ticks, device="cuda").transpose(1, 2)
                voltage = torch.zeros_like(x[:, 0])
                voltages = []
                for tick in x.unbind(1):
                    voltage = .5 * voltage + tick
                    voltages.append(voltage)
                reference = torch.stack(voltages, dim=1)
                actual = _NLIF.apply(x)
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
                torch.testing.assert_close(torch.autograd.grad(actual, x, grad),
                                           torch.autograd.grad(reference, x, grad), rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"), "CUDA + Triton")
    def test_fusion_preserves_recurrent_outputs_and_vjps(self):
        from graduation.methods.s_him.fusion import configure_fusion

        torch.manual_seed(83)
        model = SHIM(45, 238, 12, history=6, actor_widths=(256, 128), ticks=8, actor_norm="none",
                     actor_intra_feedback=True, actor_surrogate="rect", actor_threshold=.5,
                     actor_readout_mode="nlif", grsn_threshold=.7).cuda()
        keys = tuple(model.state_dict())
        obs = torch.randn(37, 64, device="cuda", requires_grad=True)
        history = torch.randn(37, 270, device="cuda", requires_grad=True)
        target = torch.randn(37, 238, device="cuda")
        weight = torch.randn(37, 12, device="cuda")

        def run(mode, temporal=False):
            configure_fusion(model, mode, temporal=temporal)
            self.assertEqual(model.actor._fused_nlif is not None, temporal)
            self.assertEqual(keys, tuple(model.state_dict()))
            action = model.actor(obs)
            aux = model.auxiliary_loss(history, target, 1., estimator_stats="batch")[0]
            params = (obs, history, *model.parameters())
            grads = torch.autograd.grad((action * weight).sum() + aux, params, allow_unused=True)
            self.assertIsNotNone(grads[0])
            self.assertIsNotNone(grads[1])
            return action.detach(), aux.detach(), grads

        original = run("off")
        for mode, temporal in (("grsn", False), ("lif", False), ("both", False),
                               ("lif", True), ("both", True), ("off", False)):
            with self.subTest(mode=mode, temporal=temporal):
                torch.testing.assert_close(run(mode, temporal), original, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            configure_fusion(model, "grsn", temporal=True)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"), "CUDA + Triton")
    def test_graph_accumulation_live_weights_and_tail_batch(self):
        from graduation.methods.s_him.fusion import configure_fusion
        from graduation.methods.s_him.graphs import TrainingGraphs

        torch.manual_seed(123)
        ref = SHIM(45, 238, 12, history=6, actor_widths=(64, 32), ticks=8, actor_norm="none",
                   actor_intra_feedback=True, actor_surrogate="rect", actor_threshold=.5,
                   actor_readout_mode="nlif", grsn_threshold=.7).cuda()
        net = copy.deepcopy(ref)
        configure_fusion(ref, "both")
        configure_fusion(net, "both", temporal=True)
        graphs = TrainingGraphs(net, 1.)
        for n in (37, 37, 37, 9, 37):
            x = torch.randn(n, 270, device="cuda")
            y = torch.randn(n, 238, device="cuda")
            with torch.no_grad():
                features, action = graphs.rollout(x)
                torch.testing.assert_close(features, ref.actor_input(x), rtol=0, atol=0)
                torch.testing.assert_close(action, ref(x), rtol=0, atol=0)
            a = features.detach().clone().requires_grad_()
            b = a.detach().clone().requires_grad_()
            h, k = x.clone().requires_grad_(), x.clone().requires_grad_()
            expected = ref.actor(a).square().mean() + ref.auxiliary_loss(h, y, 1., estimator_stats="batch")[0]
            actual = graphs.actor(b).square().mean() + graphs.auxiliary(k, y)[0]
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
            expected.backward()
            actual.backward()
            torch.testing.assert_close((a.grad, h.grad), (b.grad, k.grad), rtol=0, atol=0)
            for p, q in zip(ref.parameters(), net.parameters(), strict=True):
                torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
            if graphs.actor.replays == 3 and n == 37:
                with torch.no_grad():
                    for model in (ref, net):
                        for p in model.parameters():
                            if p.grad is not None:
                                p.add_(p.grad, alpha=-1.e-4)
                        model.zero_grad(set_to_none=True)
                        model.calibrate(x)
        self.assertEqual((graphs.actor.replays, graphs.rollout.replays, graphs.auxiliary.replays), (4, 4, 4))

    @torch.no_grad()
    def test_rollout_snapshots_reuse_storage_and_match_clone_then_stack(self):
        from graduation.experiments.blind import store_rollout_step

        storage = None
        fields = (torch.empty(3, 270), torch.empty(3, 238), torch.empty(3, dtype=torch.bool),
                  torch.empty(12).expand(3, -1))
        addresses = None
        for epoch in range(2):
            expected = []
            for tick in range(5):
                for column, x in enumerate(fields):
                    x.fill_(tick % 2 if x.dtype == torch.bool else 100 * epoch + 10 * tick + column)
                expected.append(tuple(x.clone() for x in fields))
                storage = store_rollout_step(storage, fields, tick, 5)
                pointers = [x.data_ptr() for x in storage]
                if addresses is None:
                    addresses = pointers
                self.assertEqual(pointers, addresses)
            for x in fields:
                x.zero_()
            for actual, entries in zip(storage, zip(*expected), strict=True):
                self.assertTrue(actual.is_contiguous())
                self.assertTrue(torch.equal(actual, torch.stack(entries)))

    def test_full_rollout_visits_each_window_once_per_pass_with_bounded_updates(self):
        from graduation.experiments.blind import update_shim_estimator

        class Counter(torch.nn.Module):
            def __init__(self, size):
                super().__init__()
                self.param = torch.nn.Parameter(torch.tensor(0.0))
                self.hits = torch.zeros(size, dtype=torch.int32)
                self.largest = 0

            def auxiliary_loss(self, obs, successor, weight, **kwargs):
                self.hits.index_add_(0, obs, torch.ones_like(obs, dtype=torch.int32))
                self.largest = max(self.largest, len(obs))
                loss = self.param * 0.01
                return loss, loss.detach(), loss.detach()

        for size, passes, steps in ((160, 1, 1), (8193, 1, 4), (409600, 1, 4), (409600, 5, 20)):
            with self.subTest(size=size, passes=passes):
                x = torch.arange(size)
                model = Counter(size)
                params = list(model.parameters())
                optimizer = torch.optim.Adam(params)
                result = update_shim_estimator(
                    model, optimizer, params, x, x, samples=0, epochs=passes, accumulation=None,
                    microbatch=2048, swap_weight=1.0, estimator_stats="batch", diagnostics=False,
                )
                self.assertTrue((model.hits == passes).all())
                self.assertEqual(result["aux_sample_fraction"], 1.0)
                self.assertEqual(result["aux_sample_visits"], size * passes)
                self.assertEqual(result["aux_optimizer_steps"], steps)
                self.assertEqual(optimizer.state[model.param]["step"].item(), steps)
                self.assertLessEqual(model.largest, 2048)
                self.assertLessEqual(result["aux_step_samples_max"] - result["aux_step_samples_min"], 1)
                if size == 409600:
                    self.assertEqual(result["aux_microbatches"], 200 * passes)
                    self.assertEqual(result["aux_step_samples_min"], 102400)

    def test_estimator_clip_and_preclip_statistics(self):
        from graduation.experiments.blind import update_shim_estimator

        class Probe(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(0.0))

            def auxiliary_loss(self, obs, successor, weight, **kwargs):
                loss = self.scale * obs.mean()
                return loss, loss.detach(), loss.detach()

        obs = torch.tensor([2.0, 8.0])
        for clip, expected_step, fraction in ((1.0, -2.0, 1.0), (5.0, -7.0, 0.5), (10.0, -10.0, 0.0)):
            model = Probe()
            params = list(model.parameters())
            optimizer = torch.optim.SGD(params, lr=1.0)
            stats = update_shim_estimator(
                model, optimizer, params, obs, obs, samples=0, epochs=1, accumulation=1,
                microbatch=1, swap_weight=1.0, estimator_stats="batch", diagnostics=False,
                aux_max_grad_norm=clip,
            )
            self.assertAlmostEqual(model.scale.item(), expected_step, places=5)
            self.assertEqual(stats["aux_grad_norm_mean"], 5.0)
            self.assertEqual(stats["aux_grad_norm_max"], 8.0)
            self.assertEqual(stats["aux_clip_fraction"], fraction)

    def test_a6_auxiliary_loss_and_score_gradients_match_him_estimator(self):
        import importlib.util
        from unittest.mock import patch

        from graduation.paths import HIM

        spec = importlib.util.spec_from_file_location(
            "him_reference", HIM / "rsl_rl/rsl_rl/modules/him_estimator.py")
        upstream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(upstream)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            reference = upstream.HIMEstimator(2, 45, temperature=3.0)
            model = SHIM(45, 238, 12, swap_temperature=3.0, swap_reduction="mean", target_mode="himloco")
            history = torch.randn(64, 90)
            successor = torch.randn(64, 238)
        model.target = reference.target
        with torch.no_grad():
            model.prototypes.copy_(reference.proto.weight)
        original_log_softmax = torch.Tensor.log_softmax

        def capture(traces):
            def log_softmax(tensor, *args, **kwargs):
                tensor.retain_grad()
                traces.append(tensor)
                return original_log_softmax(tensor, *args, **kwargs)
            return log_softmax

        actual_scores, reference_scores = [], []
        with patch.object(model, "estimate_history", side_effect=lambda x, _: reference.encode(x)), \
                patch.object(torch.Tensor, "log_softmax", capture(actual_scores)):
            loss, velocity, swap = model.auxiliary_loss(history, successor, 1.0, estimator_stats="batch")
            loss.backward()
        with patch.object(torch.Tensor, "log_softmax", capture(reference_scores)), \
                patch.object(reference.optimizer, "step"):
            expected_velocity, expected_swap = reference.update(history, successor)
        self.assertAlmostEqual(velocity.item(), expected_velocity, places=6)
        self.assertAlmostEqual(swap.item(), expected_swap, places=7)
        self.assertEqual((len(actual_scores), len(reference_scores)), (2, 2))
        for actual, expected in zip(actual_scores, reference_scores, strict=True):
            torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)
            torch.testing.assert_close(actual.grad / 3, expected.grad / 3, atol=1e-8, rtol=1e-5)

    def test_estimator_sampling_and_weighted_tail(self):
        from graduation.experiments.blind import update_shim_estimator

        class Probe(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(0.0))
                self.seen = []

            def auxiliary_loss(self, obs, successor, weight, **kwargs):
                self.seen.extend(obs.tolist())
                loss = self.scale * obs.mean() / 100
                return loss, loss.detach(), loss.detach()

        for count, epochs, accumulation, unique, updates in ((0, 1, 3, 9, 1), (5, 2, 1, 5, 4), (99, 1, 2, 9, 2)):
            model = Probe()
            params = list(model.parameters())
            optimizer = torch.optim.SGD(params, lr=1.0)
            x = torch.arange(9, dtype=torch.float32)
            result = update_shim_estimator(
                model, optimizer, params, x, x, samples=count, epochs=epochs, accumulation=accumulation,
                microbatch=4, swap_weight=1.0, estimator_stats="batch", diagnostics=False,
            )
            self.assertEqual(len(set(model.seen)), unique)
            self.assertEqual(len(model.seen), unique * epochs)
            self.assertEqual(result["aux_sample_visits"], len(model.seen))
            self.assertEqual(result["aux_optimizer_steps"], updates)
            if count == 0:
                self.assertAlmostEqual(model.scale.item(), -0.04)

    def test_multiscale_trace_and_reflex_run_with_strict_spike_meter(self):
        policy = SHIM(45, 238, 12, history=12, estimator_width=128, multiscale_beta=True,
                      dual_spike_trace_readout=True, actor_intra_feedback=True, actor_proprio_error=True)
        obs = torch.randn(2, 12 * 45)
        features = policy.actor_input(obs)
        torch.testing.assert_close(features[:, -12:], 0.25 * obs[:, 33:45] - obs[:, 9:21])
        with SynapticMeter(policy, spike_inputs=shim_spike_inputs(policy)) as meter:
            self.assertEqual(policy(obs).shape, (2, 12))
        self.assertGreater(meter.rows["estimate_trace"]["sites"], 0)
        _, latent = policy.estimate_history(obs)
        latent[:, 0].sum().backward()
        self.assertIsNotNone(policy.estimate_trace.weight.grad)

    def test_backward_compatible_checkpoint_and_output_norm_fusion(self):
        torch.manual_seed(11)
        legacy = SHIM(45, 238, 12, grsn_threshold=0.6, critic_widths=(512, 256, 128))
        legacy_cfg = {
            "normalization": "care",
            "history": 5,
            "estimator_width": 64,
            "estimator_layers": 2,
            "population": 5,
            "estimator": "grsn",
            "grsn_threshold": 0.6,
            "grsn_bias": None,
            "critic_widths": (512, 256, 128),
        }
        reloaded = SHIM(45, 238, 12, recurrent=legacy_cfg.pop("estimator") == "grsn", **legacy_cfg)
        reloaded.load_state_dict(legacy.state_dict())
        obs = torch.randn(16, 270)
        torch.testing.assert_close(reloaded(obs), legacy(obs))

        out_norm = SHIM(45, 238, 12, grsn_threshold=0.6, critic_widths=(512, 256, 128), actor_output_norm=True)
        out_norm.eval()
        out_norm(obs, "adapt")
        report = check_and_export(out_norm, obs, None)
        self.assertTrue(report["fusion_verified"])
        self.assertLessEqual(report["fusion_max_error"], 1e-5)

    def test_zero_update_logp_ratio_and_microbatch_kl_invariance(self):
        torch.manual_seed(17)
        model = SHIM(45, 238, 12, actor_output_norm=True).eval()
        obs = torch.randn(24, 270)
        critic = torch.randn(24, 238)
        with torch.no_grad():
            feats = model.actor_input(obs)
            old_mu = model.actor(feats)
            old_sigma = model.log_std.clamp(-5, 2).exp().expand_as(old_mu)
            action = old_mu + 0.1 * torch.randn_like(old_mu)
            dist = torch.distributions.Normal(old_mu, old_sigma)
            old_logp = dist.log_prob(action).sum(-1)

        recomputed_mu = model.actor(feats)
        recomputed_dist = torch.distributions.Normal(recomputed_mu, model.log_std.clamp(-5, 2).exp())
        recomputed_logp = recomputed_dist.log_prob(action).sum(-1)
        self.assertLess(float((recomputed_logp - old_logp).abs().max()), 1e-6)
        torch.testing.assert_close((recomputed_logp - old_logp).exp(), torch.ones_like(old_logp))

        # Verify microbatch splitting preserves metrics, weights, and adaptive LR scheduling.
        with torch.no_grad():
            old_value = model.critic(critic).flatten()
        batch = (feats, critic, action, old_logp, old_value, torch.randn(24), torch.randn(24))
        runs = []
        for mb in (None, 5):
            copy_m = copy.deepcopy(model)
            opt = torch.optim.Adam([*copy_m.actor.parameters(), *copy_m.critic.parameters(), copy_m.log_std], lr=1e-3)
            torch.manual_seed(99)
            loss, metrics = ppo_update(
                lambda x, _: copy_m.actor(x),
                lambda _, c: copy_m.critic(c),
                copy_m.log_std,
                opt,
                batch,
                epochs=2,
                minibatches=2,
                microbatch=mb,
                old_mu=old_mu,
                old_sigma=old_sigma,
                desired_kl=0.01,
                max_grad_norm=10.0,
                separate_grad_clip=True,
                actor_params=list(copy_m.actor.parameters()),
                critic_params=list(copy_m.critic.parameters()),
                std_params=[copy_m.log_std],
                return_metrics=True,
            )
            runs.append((loss, metrics, list(copy_m.parameters())))
        self.assertAlmostEqual(runs[0][0], runs[1][0], places=6)
        self.assertAlmostEqual(runs[0][1]["ppo_kl_mean"], runs[1][1]["ppo_kl_mean"], places=6)
        self.assertAlmostEqual(runs[0][1]["learning_rate"], runs[1][1]["learning_rate"], places=9)
        for p0, p1 in zip(runs[0][2], runs[1][2]):
            torch.testing.assert_close(p0, p1, atol=1e-5, rtol=1e-4)

    def test_batch_aux_stats_freeze_buffers_and_gae_termination_bootstrap(self):
        torch.manual_seed(23)
        model = SHIM(45, 238, 12, swap_temperature=3.0, swap_reduction="mean", target_mode="himloco")
        before = {k: v.clone() for k, v in model.named_buffers()}
        obs = torch.randn(32, 270)
        succ = torch.randn(32, 238)
        loss, _, _, metrics = model.auxiliary_loss(obs, succ, 1.0, estimator_stats="batch", return_metrics=True)
        loss.backward()
        self.assertIn("prototype_entropy", metrics)
        for k, v in model.named_buffers():
            torch.testing.assert_close(v, before[k], rtol=0, atol=0)

        # Manual 2-step GAE check with one timeout and one hard termination.
        reward = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
        value = torch.tensor([[0.5, 0.5], [0.8, 0.8]])
        next_value = torch.tensor([[0.9, 0.0], [0.4, 0.4]])  # env0 step0 timeout bootstrapped=0.9; env1 step0 terminated=0.0
        done = torch.tensor([[True, True], [False, False]])
        target, _ = returns(reward, value, next_value, done, gamma=0.99, lam=0.95)
        expected_step0_env0 = (1.0 + 0.99 * 0.9 - 0.5) + 0.5
        expected_step0_env1 = (1.0 + 0.99 * 0.0 - 0.5) + 0.5
        self.assertAlmostEqual(float(target[0, 0]), expected_step0_env0, places=5)
        self.assertAlmostEqual(float(target[0, 1]), expected_step0_env1, places=5)

    def test_elu_actor_positive_control_and_target_modes(self):
        torch.manual_seed(29)
        obs = torch.randn(8, 270)
        succ = torch.randn(8, 238)
        for mode in ("obs", "zero_cmd", "himloco", "priv_vel_cmd"):
            m = SHIM(45, 238, 12, actor_type="elu", target_mode=mode)
            out = m(obs)
            self.assertEqual(out.shape, (8, 12))
            loss, _, _ = m.auxiliary_loss(obs, succ, 1.0)
            loss.backward()

    def test_lif_actor_layernorm_widths_ticks_and_readout_modes(self):
        import tempfile
        from pathlib import Path
        from graduation.methods.s_him.export import check_and_export
        from graduation.snn.population_actor import LIFActor

        torch.manual_seed(31)
        obs = torch.randn(12, 270)
        feat = torch.randn(12, 64)
        for out_spike, exp_norms in ((True, 3), (False, 2)):
            actor = LIFActor(64, 12, (32, 16), population=6, ticks=8, normalization="ln",
                             output_norm=True, threshold=0.6, output_spike=out_spike)
            self.assertEqual(len(actor.norms), exp_norms)
            self.assertTrue(all(isinstance(n, torch.nn.LayerNorm) for n in actor.norms))
            y = actor(feat, "fixed")
            y_stats, rates, silent = actor.forward_with_stats(feat, "fixed")
            torch.testing.assert_close(y, y_stats)
            self.assertEqual(len(rates), exp_norms)
            self.assertEqual(len(silent), exp_norms)
            y.pow(2).mean().backward()
            self.assertIsNotNone(actor.layers[0].weight.grad)

            model = SHIM(45, 238, 12, actor_widths=(32, 16), population=6, ticks=8,
                         actor_output_norm=True, actor_norm="ln", actor_threshold=0.6,
                         actor_output_spike=out_spike).eval()
            model.calibrate(obs)
            with tempfile.TemporaryDirectory() as tmpdir:
                out_file = Path(tmpdir) / "policy.pt"
                report = check_and_export(model, obs, out_file)
                self.assertTrue(report["fusion_verified"])
                self.assertEqual(report["deployment"], "fused")
                loaded = torch.jit.load(str(out_file))
                torch.testing.assert_close(loaded(obs), model(obs), rtol=1e-5, atol=1e-5)

    def test_popsan_actor_grsn_fusion_spike_inputs_and_export(self):
        import tempfile
        from pathlib import Path
        from graduation.methods.s_him.export import check_and_export
        from graduation.methods.s_him.policy import shim_spike_inputs

        torch.manual_seed(37)
        obs = torch.randn(10, 270)
        model = SHIM(45, 238, 12, actor_widths=(64, 32), population=10, ticks=5,
                     actor_type="popsan", en_pop_dim=8).eval()
        y = model(obs)
        y_stats, rates, silent = model.actor.forward_with_stats(torch.randn(10, 64))
        self.assertEqual(y.shape, (10, 12))
        self.assertEqual(y_stats.shape, (10, 12))
        self.assertEqual(len(rates), 3)
        self.assertEqual(len(silent), 3)
        y.pow(2).mean().backward()
        self.assertIsNotNone(model.actor.encoder.mean.grad)
        self.assertIsNotNone(model.actor.layers[0].weight.grad)

        spike_inputs = shim_spike_inputs(model)
        self.assertIn("actor.layers.0", spike_inputs)
        self.assertIn("actor.layers.1", spike_inputs)
        self.assertIn("actor.layers.2", spike_inputs)

        model.calibrate(obs)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "popsan.pt"
            report = check_and_export(model, obs, out_file)
            self.assertTrue(report["fusion_verified"])
            self.assertEqual(report["deployment"], "fused")
            loaded = torch.jit.load(str(out_file))
            torch.testing.assert_close(loaded(obs), model(obs), rtol=1e-5, atol=1e-5)

    def test_nlif_readout_and_rect_surrogate_compat(self):
        import tempfile
        from pathlib import Path
        from graduation.methods.s_him.export import check_and_export

        torch.manual_seed(41)
        obs = torch.randn(10, 270)
        model = SHIM(45, 238, 12, actor_widths=(64, 32), population=5, ticks=6,
                     actor_norm="none", actor_threshold=0.5,
                     actor_readout_mode="nlif", actor_surrogate="rect").eval()
        self.assertEqual(model.actor.readout_mode, "nlif")
        self.assertEqual(model.actor.surrogate, "rect")
        y = model(obs)
        y_stats, rates, silent = model.actor.forward_with_stats(torch.randn(10, 64))
        self.assertEqual(y.shape, (10, 12))
        self.assertEqual(y_stats.shape, (10, 12))
        self.assertEqual(len(rates), 2)
        self.assertEqual(len(silent), 2)
        y.pow(2).mean().backward()
        self.assertIsNotNone(model.actor.layers[0].weight.grad)
        self.assertIsNotNone(model.actor.layers[-1].weight.grad)

        model.calibrate(obs)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "nlif.pt"
            report = check_and_export(model, obs, out_file)
            self.assertTrue(report["fusion_verified"])
            loaded = torch.jit.load(str(out_file))
            torch.testing.assert_close(loaded(obs), model(obs), rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()

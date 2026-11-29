"""Tests for bidirectional S-HIM / ES-WMP repository sync and open-source isolation audit."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from scripts import sync_repos


class RepoSyncTest(unittest.TestCase):
    def test_package_rewrite_is_strictly_invertible_across_all_mapped_files(self):
        # Nested subpackages `.s_him.` and `.es_wmp.` must never be corrupted during reverse translation.
        tricky = (
            "from graduation.legacy.s_him.evaluation_config import SHIMA1StairEvalCfg\n"
            "from graduation.methods.es_wmp.student import EventSpikingWMP\n"
            'path = "graduation/legacy/s_him/foo.py"\n'
            'with patch("graduation.snn.population_actor.spike"):\n'
            "    pass\n"
        )
        for pkg in ("s_him", "es_wmp"):
            converted = sync_repos.translate_with_roundtrip_check(tricky, "graduation", pkg, "synthetic")
            self.assertNotIn("graduation", converted)
            self.assertIn(f"from {pkg}.legacy.s_him.evaluation_config", converted)
            self.assertIn(f"from {pkg}.methods.es_wmp.student", converted)
            restored = sync_repos.rewrite_package(converted, pkg, "graduation")
            self.assertEqual(restored, tricky)

        for spec in sync_repos.SPECS.values():
            for fmap in spec.maps:
                src = sync_repos.ROOT / fmap.grad_rel
                self.assertTrue(src.is_file(), f"Missing mapped file: {src}")
                text = src.read_text(encoding="utf-8")
                sync_repos.translate_with_roundtrip_check(text, "graduation", spec.pkg, fmap.grad_rel)
                projected = sync_repos.to_repo_source(text, spec.pkg, fmap.grad_rel)
                self.assertNotRegex(projected, r"\bgraduation\b")
                self.assertIsNone(sync_repos.CJK_PATTERN.search(projected))

    def test_bidirectional_pull_propagates_shared_core_and_detects_conflicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            grad = tmp_root / "grad"
            shim = tmp_root / "repos/S-HIM"
            eswmp = tmp_root / "repos/ES-WMP"

            mini_core = sync_repos.FileMap("graduation/snn/neurons.py", "{pkg}/snn/neurons.py", shared_core=True)
            shim_spec = sync_repos.RepoSpec(
                key="s-him",
                name="S-HIM",
                pkg="s_him",
                path=shim,
                remote_url="https://example.com/S-HIM.git",
                maps=(
                    sync_repos.FileMap("graduation/snn/neurons.py", "s_him/snn/neurons.py", shared_core=True),
                    sync_repos.FileMap("graduation/methods/s_him/policy.py", "s_him/methods/s_him/policy.py"),
                ),
                forbidden_patterns=(),
            )
            eswmp_spec = sync_repos.RepoSpec(
                key="es-wmp",
                name="ES-WMP",
                pkg="es_wmp",
                path=eswmp,
                remote_url="https://example.com/ES-WMP.git",
                maps=(
                    sync_repos.FileMap("graduation/snn/neurons.py", "es_wmp/snn/neurons.py", shared_core=True),
                    sync_repos.FileMap("graduation/methods/es_wmp/student.py", "es_wmp/methods/es_wmp/student.py"),
                ),
                forbidden_patterns=(),
            )
            del mini_core

            for rel, body in (
                ("graduation/snn/neurons.py", "from graduation.snn.normalization import CaReBN\nX = 1\n"),
                ("graduation/methods/s_him/policy.py", "from graduation.snn.neurons import X\n"),
                ("graduation/methods/es_wmp/student.py", "from graduation.snn.neurons import X\n"),
            ):
                p = grad / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(body, encoding="utf-8")

            fake_specs = {"s-him": shim_spec, "es-wmp": eswmp_spec}
            with patch.object(sync_repos, "ROOT", grad), patch.object(sync_repos, "SPECS", fake_specs):
                sync_repos.cmd_push([shim_spec, eswmp_spec])
                self.assertEqual(
                    (shim / "s_him/snn/neurons.py").read_text(encoding="utf-8"),
                    "from s_him.snn.normalization import CaReBN\nX = 1\n",
                )
                # Edit shared core inside S-HIM and pull -> should update Graduation AND propagate to ES-WMP
                (shim / "s_him/snn/neurons.py").write_text(
                    "from s_him.snn.normalization import CaReBN\nX = 42\n", encoding="utf-8"
                )
                sync_repos.cmd_pull([shim_spec], propagate_core=True)
                self.assertIn("X = 42", (grad / "graduation/snn/neurons.py").read_text(encoding="utf-8"))
                self.assertEqual(
                    (eswmp / "es_wmp/snn/neurons.py").read_text(encoding="utf-8"),
                    "from es_wmp.snn.normalization import CaReBN\nX = 42\n",
                )

                # Simultaneous diverging shared-core edits in both repos must raise RuntimeError on `pull all`
                (shim / "s_him/snn/neurons.py").write_text(
                    "from s_him.snn.normalization import CaReBN\nX = 100\n", encoding="utf-8"
                )
                (eswmp / "es_wmp/snn/neurons.py").write_text(
                    "from es_wmp.snn.normalization import CaReBN\nX = 200\n", encoding="utf-8"
                )
                with self.assertRaises(RuntimeError):
                    sync_repos.cmd_pull([shim_spec, eswmp_spec], propagate_core=True)

    def test_standalone_repositories_pass_full_history_audit_when_present(self):
        for spec in sync_repos.SPECS.values():
            if not (spec.path / ".git").exists():
                continue
            with self.subTest(repo=spec.name):
                # Allow dirty=False ensures both repos have clean git status and 100% parity
                errors = sync_repos.audit_repo(spec, allow_dirty=False)
                self.assertEqual(errors, [])

    def test_anonymous_export_strips_author_identity_while_preserving_commits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "standalone"
            umbrella = root / "umbrella"
            mapping = sync_repos.FileMap("graduation/example.py", "s_him/example.py")
            spec = replace(sync_repos.SPECS["s-him"], path=repo, maps=(mapping,))
            repo.mkdir()
            sync_repos._git(repo, "init", "-b", "main")
            sync_repos._git(repo, "remote", "add", "origin", spec.remote_url)
            sync_repos._git(repo, "config", "user.name", "Fixture Author")
            sync_repos._git(repo, "config", "user.email", "fixture@example.com")
            local_source = repo / mapping.repo_rel
            local_source.parent.mkdir()
            upstream_source = umbrella / mapping.grad_rel
            upstream_source.parent.mkdir(parents=True)
            for version, subject in enumerate(("Add example", "Update example"), start=1):
                source = f"VERSION = {version}\n"
                local_source.write_text(source, encoding="utf-8")
                upstream_source.write_text(source, encoding="utf-8")
                sync_repos._git(repo, "add", mapping.repo_rel)
                sync_repos._git(repo, "commit", "--no-gpg-sign", "-m", subject)

            anon_zip = root / "s_him_supp.zip"
            anon_git = root / "s_him_anon_git"
            with patch.object(sync_repos, "ROOT", umbrella):
                self.assertEqual(sync_repos.cmd_export_anonymous(spec, anon_zip, with_git=False), 0)
                self.assertEqual(sync_repos.cmd_export_anonymous(spec, anon_git, with_git=True), 0)
            with ZipFile(anon_zip) as archive:
                self.assertEqual(archive.read(f"{spec.name}/{mapping.repo_rel}"), b"VERSION = 2\n")

            identity = "Anonymous Authors <anonymous@example.com>"
            exported = sync_repos._git(anon_git, "log", "--format=%an <%ae>|%cn <%ce>|%s").splitlines()
            self.assertEqual(exported, [
                f"{identity}|{identity}|Update example",
                f"{identity}|{identity}|Add example",
            ])

    def test_dual_tier_pedagogical_projection_preserves_ast_and_strips_cjk(self):
        sample = '''"""Spiking neuron dynamics and surrogate gradients.

--- [教学导读] ---
本模块实现了脉冲神经元前向发放与替代梯度反向传播。
"""

from graduation.snn.normalization import CaReBN


class DemoNeuron:
    """Leaky integrate-and-fire cell.

    Args:
        threshold: Firing voltage threshold.

    --- [教学与调参指南] ---
    阈值过高会导致静默神经元（silent ratio > 0）。
    """

    def step(self, x):
        """Advance membrane potential by one tick.

        --- [教学导读] ---
        输入形状为 `(B, D)`。
        """
        # Preserve technical English comments in open-source output.
        # [教学] 下面这一行保持膜电位衰减计算，井号在字符串内 "# 保留" 不会被误删
        tag = "keep # literal"  # 中文行尾教学注释会被自动剥离
        return x, tag
'''
        projected = sync_repos.to_repo_source(sample, "s_him", "graduation/snn/demo.py")
        self.assertIsNone(sync_repos.CJK_PATTERN.search(projected))
        self.assertNotIn("教学", projected)
        self.assertIn("from s_him.snn.normalization import CaReBN", projected)
        self.assertIn("# Preserve technical English comments in open-source output.", projected)
        self.assertIn('tag = "keep # literal"', projected)
        self.assertIn("Args:\n        threshold: Firing voltage threshold.", projected)


if __name__ == "__main__":
    unittest.main()

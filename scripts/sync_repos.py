#!/usr/bin/env python3
"""Bidirectional synchronization and open-source isolation audit for S-HIM and ES-WMP.

Maintains strict separation between the two standalone paper repositories
(`repos/S-HIM` and `repos/ES-WMP`) while keeping shared core spiking/RL modules
and method implementations Effortlessly synchronized with the umbrella
`Graduation project` workspace.
"""

from __future__ import annotations

import argparse
import ast
import copy
from dataclasses import dataclass
import io
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tokenize
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
REPOS_DIR = ROOT / "repos"

CJK_PATTERN = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
BINARY_WEIGHT_SUFFIXES = {".pt", ".pth", ".onnx", ".ckpt", ".npz", ".npy", ".f32", ".zst"}
BINARY_ASSET_SUFFIXES = {".stl", ".dae", ".obj", ".usd", ".png", ".jpg", ".jpeg", ".gif", ".pdf", ".pyc"}
MAX_TRACKED_FILE_BYTES = 10 * 1024 * 1024  # 10 MiB ceiling per tracked git blob


@dataclass(frozen=True)
class FileMap:
    grad_rel: str
    repo_rel: str
    shared_core: bool = False


def _pkg_maps(pkg: str, subpaths: Iterable[str], *, shared_core: bool = False) -> tuple[FileMap, ...]:
    return tuple(
        FileMap(f"graduation/{sub}", f"{pkg}/{sub}", shared_core=shared_core)
        for sub in subpaths
    )


def _same_maps(paths: Iterable[str], *, shared_core: bool = False) -> tuple[FileMap, ...]:
    return tuple(FileMap(p, p, shared_core=shared_core) for p in paths)


SHARED_CORE_SUBPATHS: tuple[str, ...] = (
    "snn/__init__.py",
    "snn/neurons.py",
    "snn/normalization.py",
    "snn/population_actor.py",
    "evaluation/__init__.py",
    "evaluation/energy.py",
    "rl/__init__.py",
    "rl/ppo.py",
    "rl/amp_manifest.py",
    "sim/__init__.py",
    "sim/launch.py",
    "legacy/base/__init__.py",
    "legacy/base/base_config.py",
)

SHARED_CORE_ROOT_PATHS: tuple[str, ...] = (
    "tests/test_ppo_microbatch.py",
)

S_HIM_MAPS: tuple[FileMap, ...] = (
    *_pkg_maps("s_him", SHARED_CORE_SUBPATHS, shared_core=True),
    *_same_maps(SHARED_CORE_ROOT_PATHS, shared_core=True),
    *_pkg_maps(
        "s_him",
        (
            "rl/amp.py",
            "legacy/s_him/a1/__init__.py",
            "legacy/s_him/a1/ann.py",
            "legacy/s_him/a1/baselines.py",
            "legacy/s_him/a1/historical.py",
            "legacy/s_him/a1/robot.py",
            "legacy/s_him/a1/rough.py",
            "legacy/s_him/a1/spike.py",
            "legacy/s_him/common/__init__.py",
            "legacy/s_him/common/base.py",
            "legacy/s_him/common/rough.py",
            "legacy/s_him/go2/__init__.py",
            "legacy/s_him/go2/ablations.py",
            "legacy/s_him/go2/baselines.py",
            "legacy/s_him/go2/robot.py",
            "rl/amp_motions/__init__.py",
            "rl/amp_motions/a1.py",
            "rl/amp_motions/common.py",
            "rl/amp_motions/go2.py",
            "rl/amp_motions/stairs/12-go2_up_06cm.txt",
            "rl/amp_motions/stairs/13-go2_up_08cm.txt",
            "rl/amp_motions/stairs/14-go2_up_10cm.txt",
            "rl/amp_motions/stairs/15-go2_down_06cm.txt",
            "rl/amp_motions/stairs/16-go2_down_08cm.txt",
            "rl/amp_motions/go2_supermimic_v1/F01.txt",
            "rl/amp_motions/go2_supermimic_v1/F02.txt",
            "rl/amp_motions/go2_supermimic_v1/F03.txt",
            "rl/amp_motions/go2_supermimic_v1/F04.txt",
            "rl/amp_motions/go2_supermimic_v1/F05.txt",
            "rl/amp_motions/go2_supermimic_v1/F06.txt",
            "rl/amp_motions/go2_supermimic_v1/U01.txt",
            "rl/amp_motions/go2_supermimic_v1/U02.txt",
            "rl/amp_motions/go2_supermimic_v1/U03.txt",
            "rl/amp_motions/go2_supermimic_v1/D01.txt",
            "rl/amp_motions/go2_supermimic_v1/D02.txt",
            "rl/amp_motions/stairs/17-go2_down_10cm.txt",
            "methods/__init__.py",
            "methods/s_him/__init__.py",
            "methods/s_him/policy.py",
            "methods/s_him/fusion.py",
            "methods/s_him/graphs.py",
            "methods/s_him/export.py",
            "methods/ppo_mlp/__init__.py",
            "methods/ppo_mlp/policy.py",
            "methods/fully_snn/__init__.py",
            "methods/fully_snn/rma.py",
            "sim/blind_logic.py",
            "sim/himloco.py",
            "sim/shim_stairs.py",
            "experiments/__init__.py",
            "experiments/blind.py",
            "experiments/shim_runs.py",
            "experiments/shim_reports.py",
            "evaluation/go2_native_protocol.py",
            "evaluation/go2_native_replay.py",
            "legacy/__init__.py",
            "legacy/base/s_him_base_config.py",
            "legacy/s_him/__init__.py",
            "legacy/s_him/evaluation_config.py",
            "legacy/s_him/himloco_ann_rough_cmdcur_config.py",
            "legacy/s_him/s_him_rough_cmdcur_config.py",
            "legacy/s_him/s_him_spike_rough_cmdcur_config.py",
        ),
    ),
    *_same_maps(
        (
            "scripts/bench_blind.py",
            "scripts/train_shim.py",
            "scripts/report_shim.py",
            "tests/test_shim_runs.py",
            "scripts/eval_shim_panel.py",
            "scripts/eval_go2_native.py",
            "scripts/eval_shim_mujoco.py",
            "scripts/eval_shim_stairs.py",
            "scripts/play_shim.py",
            "scripts/audit_e0_contract.py",
            "scripts/monitor_shim_training.py",
            "scripts/supervise_shim_directions.py",
            "scripts/summarize_shim_run.py",
            "scripts/run_shim_exp.sh",
            "docker/Dockerfile.shim",
            "tests/test_amp_integration.py",
            "tests/test_bench_blind_cli.py",
            "tests/test_command_curriculum.py",
            "tests/test_himloco_amp_training.py",
            "tests/test_shim_export.py",
            "tests/test_shim_variants.py",
            "tests/test_go2_native_protocol.py",
        )
    ),
)

ES_WMP_MAPS: tuple[FileMap, ...] = (
    *_pkg_maps("es_wmp", SHARED_CORE_SUBPATHS, shared_core=True),
    *_same_maps(SHARED_CORE_ROOT_PATHS, shared_core=True),
    *_pkg_maps(
        "es_wmp",
        (
            "sensors/__init__.py",
            "sensors/events.py",
            "evaluation/episodes.py",
            "evaluation/pareto.py",
            "evaluation/stop_and_go.py",
            "methods/__init__.py",
            "methods/es_wmp/__init__.py",
            "methods/es_wmp/student.py",
            "methods/es_wmp/presets.py",
            "methods/wmp/__init__.py",
            "methods/wmp/teacher.py",
            "methods/wmp/freeze.py",
            "methods/wmp/profiling.py",
            "methods/wmp/rollout.py",
            "methods/es_parkour/__init__.py",
            "methods/es_parkour/presets.py",
            "methods/es_parkour/student.py",
            "methods/es_parkour/teacher.py",
            "methods/es_parkour/task.py",
            "sim/wmp.py",
            "sim/event_camera.py",
            "sim/parkour.py",
            "experiments/__init__.py",
            "experiments/event_wmp.py",
            "experiments/parkour.py",
            "legacy/__init__.py",
            "legacy/base/es_wmp_base_config.py",
            "legacy/es_wmp/__init__.py",
            "legacy/es_wmp/es_wmp_config.py",
        ),
    ),
    *_same_maps(
        (
            "scripts/train_event_wmp.py",
            "scripts/run_es_wmp_exp.sh",
            "scripts/run_es_parkour_exp.sh",
            "scripts/freeze_wmp.py",
            "scripts/bench_parkour.py",
            "scripts/summarize_experiments.py",
            "tests/test_es_parkour_repro.py",
            "tests/test_es_wmp_variants.py",
            "tests/test_event_motion.py",
            "tests/test_measurement.py",
            "tests/test_model_variants.py",
        )
    ),
)


@dataclass(frozen=True)
class RepoSpec:
    key: str
    name: str
    pkg: str
    path: Path
    remote_url: str
    maps: tuple[FileMap, ...]
    forbidden_patterns: tuple[tuple[str, re.Pattern[str]], ...]


COMMON_FORBIDDEN: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("umbrella package 'graduation'", re.compile(r"\bgraduation\b")),
    ("lab-private robot 'mybot*'", re.compile(r"\bmybot\w*\b", re.IGNORECASE)),
    ("lab-private robot 'wblwbl*'", re.compile(r"\bwblwbl\w*\b", re.IGNORECASE)),
    ("competition note 'robocon'", re.compile(r"\brobocon\w*\b", re.IGNORECASE)),
    ("hardcoded local home '/home/qyw'", re.compile(r"/home/qyw\b")),
)

SPECS: dict[str, RepoSpec] = {
    "s-him": RepoSpec(
        key="s-him",
        name="S-HIM",
        pkg="s_him",
        path=REPOS_DIR / "S-HIM",
        remote_url="https://github.com/qyw23AI/S-HIM.git",
        maps=S_HIM_MAPS,
        forbidden_patterns=(
            *COMMON_FORBIDDEN,
            ("sibling method 'es_wmp'", re.compile(r"\bes_wmp\b")),
            ("sibling method 'es_parkour'", re.compile(r"\bes_parkour\b")),
            ("sibling simulator 'wmp_lab'", re.compile(r"\bwmp_lab\b")),
            ("sibling class 'EventSpikingWMP'", re.compile(r"\bEventSpikingWMP\b")),
            ("sibling class 'FrozenWMP'", re.compile(r"\bFrozenWMP\b")),
            ("sibling class 'WMPDeploymentMeter'", re.compile(r"\bWMPDeploymentMeter\b")),
        ),
    ),
    "es-wmp": RepoSpec(
        key="es-wmp",
        name="ES-WMP",
        pkg="es_wmp",
        path=REPOS_DIR / "ES-WMP",
        remote_url="https://github.com/qyw23AI/ES-WMP.git",
        maps=ES_WMP_MAPS,
        forbidden_patterns=(
            *COMMON_FORBIDDEN,
            ("sibling method 's_him'", re.compile(r"\bs_him\b")),
            ("sibling simulator 'himloco_lab'", re.compile(r"\bhimloco_lab\b")),
            ("sibling method 'himloco'", re.compile(r"\bhimloco\b", re.IGNORECASE)),
            ("sibling class 'SHIM'", re.compile(r"\bSHIM\b")),
            ("sibling module 'shim_stairs'", re.compile(r"\bshim_stairs\b")),
            ("sibling helper 'shim_spike_inputs'", re.compile(r"\bshim_spike_inputs\b")),
            ("sibling env prefix 'SHIM_PYTHON/shim-mamba'", re.compile(r"\b(?:SHIM_PYTHON|SHIM_ENV_NAME|shim-mamba|shim_cache)\b")),
        ),
    ),
}


_LAUNCHER_GRAD_SNIPPET = """        "/content/drive/MyDrive/es_wmp_cache/wmp-a1-15000.pt" \\
        "/content/drive/MyDrive/es_wmp_cache/teachers/wmp-a1-15000.pt" \\
        "/content/drive/MyDrive/shim_cache/wmp-a1-15000.pt" \\
        "/content/drive/MyDrive/shim_cache/teachers/wmp-a1-15000.pt" \\"""

_LAUNCHER_REPO_SNIPPET = """        "/content/drive/MyDrive/es_wmp_cache/wmp-a1-15000.pt" \\
        "/content/drive/MyDrive/es_wmp_cache/teachers/wmp-a1-15000.pt" \\"""

_LAUNCHER_PY_GRAD_SNIPPET = """python_override=${ES_WMP_PYTHON:-${SHIM_PYTHON:-}}
if [[ -n $python_override ]]; then
    python=$(command -v -- "$python_override") || die "Cannot find Python interpreter: $python_override"
else
    env_name=${ES_WMP_ENV_NAME:-${SHIM_ENV_NAME:-es_wmp}}
    python=
    candidates=()
    if [[ -n ${MAMBA_ROOT_PREFIX:-} ]]; then
        candidates+=("$MAMBA_ROOT_PREFIX/envs/$env_name/bin/python")
    fi
    candidates+=(
        "/content/es-wmp-mamba/envs/$env_name/bin/python"
        "$HOME/.local/share/es-wmp-mamba/envs/$env_name/bin/python"
        "/content/shim-mamba/envs/${SHIM_ENV_NAME:-shim}/bin/python"
        "$HOME/.local/share/shim-mamba/envs/${SHIM_ENV_NAME:-shim}/bin/python"
        "$HOME/miniconda3/envs/wmp_lab/bin/python"
    )"""

_LAUNCHER_PY_REPO_SNIPPET = """python_override=${ES_WMP_PYTHON:-}
if [[ -n $python_override ]]; then
    python=$(command -v -- "$python_override") || die "Cannot find Python interpreter: $python_override"
else
    env_name=${ES_WMP_ENV_NAME:-es_wmp}
    python=
    candidates=()
    if [[ -n ${MAMBA_ROOT_PREFIX:-} ]]; then
        candidates+=("$MAMBA_ROOT_PREFIX/envs/$env_name/bin/python")
    fi
    candidates+=(
        "/content/es-wmp-mamba/envs/$env_name/bin/python"
        "$HOME/.local/share/es-wmp-mamba/envs/$env_name/bin/python"
        "$HOME/miniconda3/envs/wmp_lab/bin/python"
    )"""


def rewrite_package(text: str, src_pkg: str, dst_pkg: str) -> str:
    """Deterministically rewrite top-level package imports and module paths."""
    if src_pkg == dst_pkg:
        return text
    if src_pkg == "graduation" and dst_pkg == "es_wmp":
        text = text.replace(_LAUNCHER_GRAD_SNIPPET, _LAUNCHER_REPO_SNIPPET)
        text = text.replace(_LAUNCHER_PY_GRAD_SNIPPET, _LAUNCHER_PY_REPO_SNIPPET)
    elif src_pkg == "es_wmp" and dst_pkg == "graduation":
        text = text.replace(_LAUNCHER_REPO_SNIPPET, _LAUNCHER_GRAD_SNIPPET)
        text = text.replace(_LAUNCHER_PY_REPO_SNIPPET, _LAUNCHER_PY_GRAD_SNIPPET)
    # 1. `from <src_pkg> import ...` or `import <src_pkg>`
    text = re.sub(rf"(?<!\.)\b(from|import)\s+{re.escape(src_pkg)}\b", rf"\1 {dst_pkg}", text)
    # 2. Top-level `<src_pkg>.<submodule>` (never `.s_him.` / `.es_wmp.` mid-path!)
    text = re.sub(rf"(?<!\.)\b{re.escape(src_pkg)}(?=\.[A-Za-z_])", dst_pkg, text)
    # 3. Quoted root package file paths such as `"graduation/legacy/..."`
    text = re.sub(rf'(["\']){re.escape(src_pkg)}/', rf"\1{dst_pkg}/", text)
    return text


def translate_with_roundtrip_check(text: str, src_pkg: str, dst_pkg: str, label: str) -> str:
    converted = rewrite_package(text, src_pkg, dst_pkg)
    restored = rewrite_package(converted, dst_pkg, src_pkg)
    if restored != text:
        raise ValueError(
            f"Non-invertible package rewrite detected in {label} ({src_pkg} -> {dst_pkg}); "
            "aborting to prevent accidental identifier corruption."
        )
    return converted


_PEDAGOGICAL_DIVIDER_RE = re.compile(r"^[ \t]*---\s*\[教学.*$")
_PEDAGOGICAL_COMMENT_RE = re.compile(r"^#\s*\[教学")


def _strip_ast_docstrings(tree: ast.AST) -> ast.AST:
    """Return a deep copy of `tree` with module/class/function docstring nodes removed."""
    cloned = copy.deepcopy(tree)
    for node in ast.walk(cloned):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                body.pop(0)
                if not body and not isinstance(node, ast.Module):
                    body.append(ast.Pass())
    return cloned


def assert_ast_equivalent(grad_py: str, repo_py: str, dst_pkg: str, label: str) -> None:
    """Mathematically verify that executable Python ASTs are 100% identical after projection."""
    rewritten_grad = rewrite_package(grad_py, "graduation", dst_pkg)
    grad_dump = ast.dump(_strip_ast_docstrings(ast.parse(rewritten_grad)), include_attributes=False)
    repo_dump = ast.dump(_strip_ast_docstrings(ast.parse(repo_py)), include_attributes=False)
    if grad_dump != repo_dump:
        raise ValueError(
            f"AST executable mismatch after pedagogical note stripping in {label}; "
            "aborting to guarantee zero behavioral divergence."
        )


def strip_pedagogical_notes(text: str, rel_path: str) -> str:
    """Project dual-tier Graduation source (Academic English + Chinese teaching notes) to pure Academic English."""
    suffix = Path(rel_path).suffix.lower()
    if suffix == ".sh":
        out_lines = [
            ln for ln in text.splitlines()
            if not (ln.lstrip().startswith("#") and (CJK_PATTERN.search(ln) or _PEDAGOGICAL_COMMENT_RE.match(ln.lstrip())))
        ]
        return "\n".join(out_lines) + ("\n" if text.endswith("\n") else "")
    if suffix != ".py":
        return text

    # Pass 1: Slice `--- [教学...] ---` sections from AST docstring spans (bottom-up so line indices stay valid).
    tree = ast.parse(text)
    lines = text.splitlines()
    trailing_nl = text.endswith("\n")
    doc_nodes: list[ast.Expr] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                doc_nodes.append(node.body[0])
    doc_nodes.sort(key=lambda n: n.lineno, reverse=True)

    for expr_node in doc_nodes:
        start_idx = expr_node.lineno - 1
        end_idx = (expr_node.end_lineno or expr_node.lineno) - 1
        span = lines[start_idx : end_idx + 1]
        div_rel = next((i for i, ln in enumerate(span) if _PEDAGOGICAL_DIVIDER_RE.match(ln)), None)
        if div_rel is None:
            continue
        last_line = span[-1]
        quote = '"""' if '"""' in last_line else "'''"
        indent = re.match(r"^[ \t]*", span[0]).group(0)
        kept = span[:div_rel]
        while len(kept) > 1 and kept[-1].strip() == "":
            kept.pop()
        if len(kept) == 1:
            kept[0] = kept[0].rstrip() + quote
        else:
            kept.append(f"{indent}{quote}")
        lines[start_idx : end_idx + 1] = kept

    intermediate = "\n".join(lines) + ("\n" if trailing_nl else "")

    # Pass 2: Use Python's `tokenize` lexer to strip standalone or trailing teaching `#` comments safely.
    mod_lines = intermediate.splitlines()
    drop_rows: set[int] = set()
    for tok_type, tok_str, (srow, scol), _, line_str in tokenize.generate_tokens(io.StringIO(intermediate).readline):
        if tok_type != tokenize.COMMENT:
            continue
        if CJK_PATTERN.search(tok_str) or _PEDAGOGICAL_COMMENT_RE.match(tok_str):
            row_idx = srow - 1
            if line_str[:scol].strip() == "":
                drop_rows.add(row_idx)
            else:
                mod_lines[row_idx] = mod_lines[row_idx][:scol].rstrip()

    final_lines = [ln for idx, ln in enumerate(mod_lines) if idx not in drop_rows]
    return "\n".join(final_lines) + ("\n" if trailing_nl else "")


def to_repo_source(grad_text: str, dst_pkg: str, label: str) -> str:
    """Convert Graduation project source into clean standalone paper-repository source."""
    converted_pkg = translate_with_roundtrip_check(grad_text, "graduation", dst_pkg, label)
    projected = strip_pedagogical_notes(converted_pkg, label)
    if Path(label).suffix.lower() == ".py":
        assert_ast_equivalent(grad_text, projected, dst_pkg, label)
    return projected


def _copy_mode(src: Path, dst: Path) -> None:
    src_mode = stat.S_IMODE(src.stat().st_mode)
    dst.chmod(src_mode)


def _git(repo: Path, *args: str, check: bool = True) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=check,
    )
    return proc.stdout.strip()


def resolve_targets(target: str) -> list[RepoSpec]:
    if target == "all":
        return [SPECS["s-him"], SPECS["es-wmp"]]
    return [SPECS[target]]


def cmd_push(targets: list[RepoSpec], *, dry_run: bool = False) -> int:
    for spec in targets:
        if not spec.path.exists() and not dry_run:
            spec.path.mkdir(parents=True, exist_ok=True)
        updated = 0
        unchanged = 0
        for fmap in spec.maps:
            src = ROOT / fmap.grad_rel
            dst = spec.path / fmap.repo_rel
            if not src.is_file():
                raise FileNotFoundError(f"Missing source file in Graduation project: {src}")
            expected = to_repo_source(
                src.read_text(encoding="utf-8"),
                spec.pkg,
                fmap.grad_rel,
            )
            if dst.is_file() and dst.read_text(encoding="utf-8") == expected:
                unchanged += 1
                continue
            updated += 1
            action = "WOULD UPDATE" if dry_run else "UPDATED"
            print(f"[{spec.name}] {action}: {fmap.repo_rel} <- {fmap.grad_rel}")
            if not dry_run:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(expected, encoding="utf-8")
                _copy_mode(src, dst)
        print(f"[{spec.name}] push summary: {updated} updated, {unchanged} already in sync.")
    return 0


def cmd_pull(targets: list[RepoSpec], *, propagate_core: bool = True, dry_run: bool = False) -> int:
    # Detect conflicting shared-core edits if pulling from both repos simultaneously.
    if len(targets) > 1:
        core_Accumulator: dict[str, tuple[str, str]] = {}
        for spec in targets:
            for fmap in spec.maps:
                if not fmap.shared_core:
                    continue
                repo_file = spec.path / fmap.repo_rel
                if not repo_file.is_file():
                    continue
                grad_text = translate_with_roundtrip_check(
                    repo_file.read_text(encoding="utf-8"),
                    spec.pkg,
                    "graduation",
                    f"{spec.name}:{fmap.repo_rel}",
                )
                prev = core_Accumulator.get(fmap.grad_rel)
                if prev is not None and prev[1] != grad_text:
                    raise RuntimeError(
                        f"Shared core conflict on {fmap.grad_rel}: {prev[0]} and {spec.name} "
                        "contain diverging edits. Pull from the authoritative repo explicitly."
                    )
                core_Accumulator[fmap.grad_rel] = (spec.name, grad_text)

    touched_core = False
    for spec in targets:
        if not spec.path.is_dir():
            raise FileNotFoundError(f"Repository directory does not exist: {spec.path}")
        updated = 0
        unchanged = 0
        for fmap in spec.maps:
            src = spec.path / fmap.repo_rel
            dst = ROOT / fmap.grad_rel
            if not src.is_file():
                raise FileNotFoundError(f"Missing mapped file in {spec.name}: {src}")
            src_text = src.read_text(encoding="utf-8")
            # If Graduation's projected academic output already matches `src`, keep Graduation's teaching notes intact!
            if dst.is_file() and to_repo_source(dst.read_text(encoding="utf-8"), spec.pkg, fmap.grad_rel) == src_text:
                unchanged += 1
                continue
            expected = translate_with_roundtrip_check(
                src_text,
                spec.pkg,
                "graduation",
                f"{spec.name}:{fmap.repo_rel}",
            )
            if dst.is_file() and dst.read_text(encoding="utf-8") == expected:
                unchanged += 1
                continue
            updated += 1
            if fmap.shared_core:
                touched_core = True
            action = "WOULD PULL" if dry_run else "PULLED"
            print(f"[Graduation <- {spec.name}] {action}: {fmap.grad_rel} <- {fmap.repo_rel}")
            if not dry_run:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(expected, encoding="utf-8")
                _copy_mode(src, dst)
        print(f"[Graduation <- {spec.name}] pull summary: {updated} updated, {unchanged} already in sync.")

    if propagate_core and touched_core:
        for sibling in SPECS.values():
            if not sibling.path.is_dir():
                continue
            prop_count = 0
            for fmap in sibling.maps:
                if not fmap.shared_core:
                    continue
                grad_file = ROOT / fmap.grad_rel
                sib_file = sibling.path / fmap.repo_rel
                if not grad_file.is_file():
                    continue
                expected = to_repo_source(
                    grad_file.read_text(encoding="utf-8"),
                    sibling.pkg,
                    fmap.grad_rel,
                )
                if sib_file.is_file() and sib_file.read_text(encoding="utf-8") == expected:
                    continue
                prop_count += 1
                action = "WOULD PROPAGATE CORE" if dry_run else "PROPAGATED CORE"
                print(f"[{sibling.name}] {action}: {fmap.repo_rel}")
                if not dry_run:
                    sib_file.parent.mkdir(parents=True, exist_ok=True)
                    sib_file.write_text(expected, encoding="utf-8")
                    _copy_mode(grad_file, sib_file)
            if prop_count:
                print(f"[{sibling.name}] shared core propagation: {prop_count} file(s) aligned.")
    return 0


def check_parity(spec: RepoSpec) -> tuple[list[str], list[str]]:
    """Return (diffs, missing) between Graduation project and `spec`."""
    diffs: list[str] = []
    missing: list[str] = []
    for fmap in spec.maps:
        grad_file = ROOT / fmap.grad_rel
        repo_file = spec.path / fmap.repo_rel
        if not grad_file.is_file():
            missing.append(f"graduation missing: {fmap.grad_rel}")
            continue
        if not repo_file.is_file():
            missing.append(f"{spec.name} missing: {fmap.repo_rel}")
            continue
        try:
            expected = to_repo_source(grad_file.read_text(encoding="utf-8"), spec.pkg, fmap.grad_rel)
        except Exception as exc:
            diffs.append(f"{fmap.grad_rel} projection error: {exc}")
            continue
        actual = repo_file.read_text(encoding="utf-8")
        if actual != expected:
            tag = " [shared-core]" if fmap.shared_core else ""
            diffs.append(f"{fmap.grad_rel} <-> {spec.name}:{fmap.repo_rel}{tag}")
    return diffs, missing


def cmd_status(targets: list[RepoSpec]) -> int:
    print(f"Umbrella workspace: {ROOT}")
    for spec in targets:
        print(f"\n=== {spec.name} ({spec.path}) ===")
        if not (spec.path / ".git").exists():
            print("  Git repository: NOT INITIALIZED")
            continue
        branch = _git(spec.path, "rev-parse", "--abbrev-ref", "HEAD", check=False)
        head = _git(spec.path, "log", "-1", "--oneline", check=False)
        remote = _git(spec.path, "remote", "get-url", "origin", check=False)
        dirty_lines = [ln for ln in _git(spec.path, "status", "--porcelain", check=False).splitlines() if ln]
        diffs, missing = check_parity(spec)
        print(f"  Branch : {branch}")
        print(f"  HEAD   : {head}")
        print(f"  Origin : {remote or '(none)'}")
        print(f"  Working: {'CLEAN' if not dirty_lines else f'{len(dirty_lines)} uncommitted change(s)'}")
        print(f"  Sync   : {'100% IN SYNC' if not diffs and not missing else f'{len(diffs)} modified, {len(missing)} missing'}")
        for item in missing:
            print(f"    ! {item}")
        for item in diffs:
            print(f"    ~ {item}")
    return 0


def audit_repo(spec: RepoSpec, *, allow_dirty: bool = False) -> list[str]:
    errors: list[str] = []
    if not (spec.path / ".git").exists():
        return [f"[{spec.name}] Missing .git repository at {spec.path}"]

    branch = _git(spec.path, "rev-parse", "--abbrev-ref", "HEAD", check=False)
    if branch != "main":
        errors.append(f"[{spec.name}] Expected branch 'main', got {branch!r}")

    remote = _git(spec.path, "remote", "get-url", "origin", check=False)
    if remote != spec.remote_url:
        errors.append(f"[{spec.name}] Expected origin {spec.remote_url!r}, got {remote!r}")

    if not allow_dirty:
        dirty = _git(spec.path, "status", "--porcelain", check=False)
        if dirty:
            errors.append(f"[{spec.name}] Working tree has uncommitted/untracked files:\n{dirty}")

    # Check git commit messages for CJK or cross-method/thesis leaks
    log_text = _git(spec.path, "log", "--format=%H %s%n%b", check=False)
    if CJK_PATTERN.search(log_text):
        errors.append(f"[{spec.name}] Git commit history contains CJK/Chinese characters")
    for desc, pat in spec.forbidden_patterns:
        if pat.search(log_text):
            errors.append(f"[{spec.name}] Git commit history leaks forbidden marker ({desc})")

    # Inspect EVERY historical blob across ALL commits in git history (prevents old-commit leaks!)
    rev_objects = _git(spec.path, "rev-list", "--objects", "--all", check=False).splitlines()
    seen_blobs: set[str] = set()
    for entry in rev_objects:
        parts = entry.split(" ", 1)
        if len(parts) != 2:
            continue
        oid, obj_path = parts
        if oid in seen_blobs:
            continue
        seen_blobs.add(oid)
        suffix = Path(obj_path).suffix.lower()
        if suffix in BINARY_WEIGHT_SUFFIXES:
            errors.append(f"[{spec.name}] Historical git object contains weight/checkpoint: {obj_path} ({oid[:8]})")
            continue
        if suffix in BINARY_ASSET_SUFFIXES:
            continue
        obj_type = _git(spec.path, "cat-file", "-t", oid, check=False)
        if obj_type != "blob":
            continue
        obj_size = int(_git(spec.path, "cat-file", "-s", oid, check=False) or "0")
        if obj_size > MAX_TRACKED_FILE_BYTES:
            errors.append(f"[{spec.name}] Historical oversized blob ({obj_size / 1e6:.1f} MB): {obj_path} ({oid[:8]})")
            continue
        raw = subprocess.run(
            ["git", "-C", str(spec.path), "cat-file", "blob", oid],
            capture_output=True,
            check=False,
        ).stdout
        try:
            blob_text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        m_cjk = CJK_PATTERN.search(blob_text)
        if m_cjk:
            ln = blob_text[: m_cjk.start()].count("\n") + 1
            errors.append(f"[{spec.name}] Historical blob CJK character in {obj_path}:{ln} (blob {oid[:8]})")
        for desc, pat in spec.forbidden_patterns:
            m_forb = pat.search(blob_text)
            if m_forb:
                ln = blob_text[: m_forb.start()].count("\n") + 1
                errors.append(
                    f"[{spec.name}] Historical blob forbidden marker ({desc}: {m_forb.group(0)!r}) "
                    f"in {obj_path}:{ln} (blob {oid[:8]})"
                )

    # Inspect all tracked + non-ignored files in current working tree
    tracked = _git(spec.path, "ls-files").splitlines()
    untracked = _git(spec.path, "ls-files", "--others", "--exclude-standard").splitlines()
    all_rel_files = sorted(set(tracked) | set(untracked))
    if not tracked:
        errors.append(f"[{spec.name}] Repository has zero tracked files")

    for rel in all_rel_files:
        fpath = spec.path / rel
        if not fpath.is_file():
            continue
        suffix = fpath.suffix.lower()
        if suffix in BINARY_WEIGHT_SUFFIXES:
            errors.append(f"[{spec.name}] Binary weight/checkpoint not gitignored: {rel}")
            continue
        size = fpath.stat().st_size
        if size > MAX_TRACKED_FILE_BYTES:
            errors.append(f"[{spec.name}] Oversized tracked file ({size / 1e6:.1f} MB): {rel}")
        if suffix in BINARY_ASSET_SUFFIXES:
            continue
        try:
            content = fpath.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        match_cjk = CJK_PATTERN.search(content)
        if match_cjk:
            line_no = content[: match_cjk.start()].count("\n") + 1
            errors.append(f"[{spec.name}] CJK character found in {rel}:{line_no}")
        for desc, pat in spec.forbidden_patterns:
            match = pat.search(content)
            if match:
                line_no = content[: match.start()].count("\n") + 1
                errors.append(
                    f"[{spec.name}] Forbidden marker ({desc}: {match.group(0)!r}) in {rel}:{line_no}"
                )

    diffs, missing = check_parity(spec)
    for item in missing:
        errors.append(f"[{spec.name}] Sync parity missing: {item}")
    for item in diffs:
        errors.append(f"[{spec.name}] Out of sync with Graduation project: {item}")

    return errors


def cmd_audit(targets: list[RepoSpec], *, allow_dirty: bool = False) -> int:
    all_errors: list[str] = []
    for spec in targets:
        errs = audit_repo(spec, allow_dirty=allow_dirty)
        if errs:
            all_errors.extend(errs)
            print(f"[AUDIT FAILED] {spec.name}: {len(errs)} issue(s) found:")
            for err in errs:
                print(f"  - {err}")
        else:
            tracked_count = len(_git(spec.path, "ls-files").splitlines())
            commits_count = len(_git(spec.path, "log", "--oneline").splitlines())
            print(
                f"[AUDIT PASSED] {spec.name}: {tracked_count} tracked files, "
                f"{commits_count} commits, 0 cross-method/privacy/CJK leaks, 100% core & method parity."
            )
    return 1 if all_errors else 0


def cmd_export_anonymous(spec: RepoSpec, out: Path, *, with_git: bool = False) -> int:
    """Export a double-blind review bundle (.zip or anonymized git repository)."""
    errs = audit_repo(spec, allow_dirty=False)
    if errs:
        print(f"Refusing to export {spec.name}: audit failed with {len(errs)} issue(s).", file=sys.stderr)
        for err in errs:
            print(f"  - {err}", file=sys.stderr)
        return 1

    out = out.resolve()
    if not with_git:
        if out.suffix.lower() != ".zip":
            out = out.with_suffix(".zip")
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "-C", str(spec.path), "archive", "--format=zip", f"--prefix={spec.name}/", "-o", str(out), "HEAD"],
            check=True,
        )
        print(f"[EXPORTED ANONYMOUS ZIP] {spec.name} -> {out}")
        return 0

    if out.exists():
        raise FileExistsError(f"Destination directory already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--no-local", "-q", str(spec.path), str(out)], check=True)
    subprocess.run(["git", "-C", str(out), "remote", "remove", "origin"], check=True)
    subprocess.run(["git", "-C", str(out), "config", "user.name", "Anonymous Authors"], check=True)
    subprocess.run(["git", "-C", str(out), "config", "user.email", "anonymous@example.com"], check=True)
    env = os.environ.copy()
    env["FILTER_BRANCH_SQUELCH_WARNING"] = "1"
    subprocess.run(
        [
            "git",
            "-C",
            str(out),
            "filter-branch",
            "-f",
            "--env-filter",
            'export GIT_AUTHOR_NAME="Anonymous Authors" GIT_AUTHOR_EMAIL="anonymous@example.com" '
            'GIT_COMMITTER_NAME="Anonymous Authors" GIT_COMMITTER_EMAIL="anonymous@example.com"',
            "--",
            "--all",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    ref_orig = out / ".git/refs/original"
    if ref_orig.exists():
        import shutil

        shutil.rmtree(ref_orig)
    subprocess.run(["git", "-C", str(out), "reflog", "expire", "--expire=now", "--all"], check=True)
    subprocess.run(["git", "-C", str(out), "gc", "--prune=now", "--quiet"], check=True)
    print(f"[EXPORTED ANONYMOUS GIT REPO] {spec.name} -> {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Show git and bidirectional sync status")
    p_status.add_argument("target", nargs="?", choices=("all", "s-him", "es-wmp"), default="all")

    p_push = sub.add_parser("push", help="Sync mapped files from Graduation project -> standalone repo(s)")
    p_push.add_argument("target", nargs="?", choices=("all", "s-him", "es-wmp"), default="all")
    p_push.add_argument("--dry-run", action="store_true", help="Preview updates without writing files")

    p_pull = sub.add_parser("pull", help="Sync mapped files from standalone repo(s) -> Graduation project")
    p_pull.add_argument("target", choices=("all", "s-him", "es-wmp"))
    p_pull.add_argument(
        "--no-propagate-core",
        action="store_true",
        help="Do not automatically propagate updated shared core files to the sibling repo",
    )
    p_pull.add_argument("--dry-run", action="store_true", help="Preview updates without writing files")

    p_audit = sub.add_parser("audit", help="Verify open-source isolation, anonymity, and sync parity")
    p_audit.add_argument("target", nargs="?", choices=("all", "s-him", "es-wmp"), default="all")
    p_audit.add_argument("--allow-dirty", action="store_true", help="Allow uncommitted working-tree edits")

    p_anon = sub.add_parser("export-anonymous", help="Export double-blind supplementary .zip or anonymized git repo")
    p_anon.add_argument("target", choices=("s-him", "es-wmp"))
    p_anon.add_argument("--out", type=Path, required=True, help="Output .zip path or target directory")
    p_anon.add_argument("--with-git", action="store_true", help="Export a git repo with anonymized author history")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "export-anonymous":
        return cmd_export_anonymous(SPECS[args.target], args.out, with_git=args.with_git)
    targets = resolve_targets(args.target)
    if args.command == "status":
        return cmd_status(targets)
    if args.command == "push":
        return cmd_push(targets, dry_run=args.dry_run)
    if args.command == "pull":
        return cmd_pull(targets, propagate_core=not args.no_propagate_core, dry_run=args.dry_run)
    if args.command == "audit":
        return cmd_audit(targets, allow_dirty=args.allow_dirty)
    return 2


if __name__ == "__main__":
    os.chmod(Path(__file__), 0o755)
    sys.exit(main())

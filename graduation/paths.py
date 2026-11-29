"""Paths for the local Isaac Lab ports and author source trees."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOS_DIR = ROOT / "repos"
S_HIM_REPO = REPOS_DIR / "S-HIM"
ES_WMP_REPO = REPOS_DIR / "ES-WMP"
THIRD_PARTY = ROOT / "third_party"
HIM = THIRD_PARTY / "MyHIMLoco"
WMP = THIRD_PARTY / "WMP"
WMP_A1_MOTIONS = WMP / "datasets/mocap_motions"
A1_DIAGONAL_MOTIONS = WMP_A1_MOTIONS
FULLY_SNN = THIRD_PARTY / "upstream/FullySNNforLeggedRobots"
FULLY_SNN_RMA_SOURCE = (
    FULLY_SNN / "RMA/quadruped-robot-master/rl-robotics/rsl_rl/rsl_rl/modules/actor_critic.py"
)
FULLY_SNN_AMP = FULLY_SNN / "AMP/AMP_for_hardware-main"
AMP_FOR_HARDWARE = THIRD_PARTY / "upstream/AMP_for_hardware"
AMP_A1_MOTIONS = THIRD_PARTY / "amp_motions_a1"

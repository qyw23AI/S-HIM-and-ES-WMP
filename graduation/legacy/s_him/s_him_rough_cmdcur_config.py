"""Compatibility imports for recorded configurations.

--- [教学导读] ---
机型专属配置显式绑定本体与参考动作，历史任务保持原参数。
"""

from .a1.rough import (
    SHIMA1RoughCmdCurCfg,
    SHIMA1RoughCmdCurCfgPPO,
)
from .a1.historical import (
    SHIMStairAmpCfg,
    SHIMStairAmpCfgPPO,
    SHIMLookaheadCfg,
    SHIMLookaheadCfgPPO,
    SHIMLinearSwingCfg,
    SHIMAirtimeCfg,
    SHIMAirtimeCfgPPO,
    SHIMOutboundCfg,
    SHIMOutboundCfgPPO,
    SHIMMultiscaleCfg,
    SHIMMultiscaleCfgPPO,
    SHIMReflexCfg,
    SHIMReflexCfgPPO,
)
from .a1.baselines import (
    SHIMB0Cfg,
    SHIMB0CfgPPO,
    HIMLocoB0Cfg,
    HIMLocoB0CfgPPO,
)
from .go2.robot import (
    SHIMGo2HeightCfg,
    SHIMGo2HeightCfgPPO,
    SHIMGo2RoughCfg,
    SHIMGo2RoughCfgPPO,
    HIMLocoGo2RoughCfg,
    HIMLocoGo2RoughCfgPPO,
)
from .go2.baselines import (
    SHIMGo2B0Cfg,
    SHIMGo2B0CfgPPO,
    HIMLocoGo2B0Cfg,
    HIMLocoGo2B0CfgPPO,
)
from .go2.ablations import (
    SHIMGo2B0H8Cfg,
    SHIMGo2B0H8CfgPPO,
    HIMLocoGo2B0H8Cfg,
    HIMLocoGo2B0H8CfgPPO,
    SHIMGo2B0H12Cfg,
    SHIMGo2B0H12CfgPPO,
    HIMLocoGo2B0H12Cfg,
    HIMLocoGo2B0H12CfgPPO,
    SHIMGo2B0Stairs40Cfg,
    SHIMGo2B0Stairs40CfgPPO,
    HIMLocoGo2B0Stairs40Cfg,
    HIMLocoGo2B0Stairs40CfgPPO,
    SHIMGo2B0Swing09Cfg,
    SHIMGo2B0Swing09CfgPPO,
)

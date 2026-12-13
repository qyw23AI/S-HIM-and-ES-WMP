"""Legacy A1 asset and default motion library.

--- [教学导读] ---
机型专属配置显式绑定本体与参考动作，历史任务保持原参数。
"""

from ..common.base import BlindBaseCfg, BlindBaseCfgPPO


class SHIMBaseCfg(BlindBaseCfg):
    class asset(BlindBaseCfg.asset):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/a1/urdf/a1.urdf'
        name = "a1"


class SHIMBaseCfgPPO(BlindBaseCfgPPO):
    class amp(BlindBaseCfgPPO.amp):
        motion_set = 'a1_diagonal'

    class runner(BlindBaseCfgPPO.runner):
        experiment_name = 'rough_a1'

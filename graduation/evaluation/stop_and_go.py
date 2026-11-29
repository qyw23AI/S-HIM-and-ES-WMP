"""Four-phase command-only Stop-and-Go protocol for evaluating visual obstacle memory under event silence.

Transitions each parallel environment through `APPROACH -> BRAKE -> HOLD -> RESUME`
by zeroing velocity commands near the first obstacle until planar speed settles below
`speed_limit` for `hold_steps` consecutive control steps before restoring original commands.

--- [教学导读] ---
【为什么要设计 `StopAndGo` 实验？它是 `ES-WMP` 最核心的审稿杀手锏！】
动态事件相机（DVS）有一个致命物理特性：**只有画面发生相对运动产生亮度变化时才输出事件脉冲；当机器人在沟壑/高台前停下等待时，事件流瞬间变成全零（视觉致盲）！**
- 传统反应式脉冲策略（或普通漏电 LIF）在静止 25 步（0.5 秒）期间事件归零，障碍物记忆迅速遗忘，恢复前进指令后一脚踩空掉进沟里！
- `ES-WMP` 依靠门控脉冲世界模型（`GRSN` 遗忘门锁定 + `v3` 空帧零脉冲门控与黑障训练），能在静止零事件期间锁住潜状态中的地形几何记忆，恢复指令后依然准确起跳越障！
- 注意协议严谨性：这里**只把速度指令置零**（让策略自己主动刹车站稳），绝不作弊去强行冻结物理仿真或把关节力矩硬设为 0。
"""

import torch


class StopAndGo:
    """State machine managing command-driven braking, stationary hold verification, and post-hold recovery."""

    APPROACH, BRAKE, HOLD, RESUME = range(4)

    def __init__(self, commands, pause_at, hold_steps, speed_limit, trigger_distance=None):
        self.pause_at = pause_at
        self.hold_steps = hold_steps
        self.speed_limit = speed_limit
        self.trigger_distance = trigger_distance
        count = len(commands)
        self.phase = torch.zeros(count, device=commands.device, dtype=torch.long)
        self.hold = torch.zeros_like(self.phase)
        self.episode = torch.zeros_like(self.phase)
        self.trigger_step = torch.full_like(self.phase, -1)
        self.settled_step = torch.full_like(self.phase, -1)
        self.resume_step = torch.full_like(self.phase, -1)
        self.original = torch.zeros_like(commands[:, :3])
        self.resume_x = commands[:, 0].clone().zero_()
        self.recovery = self.resume_x.clone()
        self.peak_hold_speed = self.resume_x.clone()
        self.stop_action_peak = self.resume_x.clone()
        self.min_stop_speed = torch.full_like(self.resume_x, float("inf"))
        self.trigger_offset = torch.full_like(self.resume_x, float("nan"))
        self.raw_events = torch.zeros((count, 4), device=commands.device, dtype=torch.long)
        self.delivered_events = torch.zeros_like(self.raw_events)
        self.event_sites = torch.zeros_like(self.raw_events)
        self.records = []

    def prepare(self, step, commands, x, obstacle_x=None):
        """Update phase transitions prior to policy inference and zero commands for `BRAKE`/`HOLD` envs."""
        if self.trigger_distance is None:
            reached = step == self.pause_at
        else:
            gap = obstacle_x - x
            reached = (step >= self.pause_at) & (gap >= 0) & (gap <= self.trigger_distance)
        trigger = (self.phase == self.APPROACH) & reached
        self.phase[trigger] = self.BRAKE
        self.original[trigger] = commands[trigger, :3]
        self.trigger_step[trigger] = step
        if obstacle_x is not None:
            self.trigger_offset[trigger] = (obstacle_x - x)[trigger]

        release = (self.phase == self.HOLD) & (self.hold >= self.hold_steps)
        self.phase[release] = self.RESUME
        self.resume_step[release] = step
        self.resume_x[release] = x[release]
        commands[release, :3] = self.original[release]
        stopping = (self.phase == self.BRAKE) | (self.phase == self.HOLD)
        commands[stopping, :3] = 0.
        return stopping, trigger | stopping | release

    def events(self, frame, stopping, mask):
        """Record per-phase event density and optionally zero event frames during `BRAKE`/`HOLD`."""
        rows = torch.arange(len(frame), device=frame.device)
        raw = frame.flatten(1).count_nonzero(dim=1)
        self.raw_events[rows, self.phase] += raw
        self.event_sites[rows, self.phase] += frame[0].numel()
        self.delivered_events[rows, self.phase] += torch.where(stopping & mask, 0, raw)
        return frame.masked_fill(stopping[:, None, None, None], 0) if mask else frame

    def advance(self, step, end_x, speed, done, action):
        """Verify planar speed settling (`speed <= speed_limit`), increment hold counters, and track recovery distance."""
        stopping = (self.phase == self.BRAKE) | (self.phase == self.HOLD)
        settled = stopping & (speed <= self.speed_limit) & ~done
        self.min_stop_speed[stopping] = torch.minimum(self.min_stop_speed[stopping], speed[stopping])
        first = settled & (self.settled_step < 0)
        self.settled_step[first] = step + 1
        held = settled & (self.phase == self.HOLD)
        self.hold[held] += 1
        action_peak = action[stopping].abs().amax(dim=1)
        self.stop_action_peak[stopping] = torch.maximum(self.stop_action_peak[stopping], action_peak)
        # Any speed excursion above `speed_limit` resets the consecutive stationary hold counter!
        # [教学] 必须连续稳定停住 `hold_steps` 步才算完成静止保持，一旦中途晃动超速立即清零重计
        self.hold[stopping & ~settled] = 0
        self.peak_hold_speed[settled] = torch.maximum(self.peak_hold_speed[settled], speed[settled])
        self.peak_hold_speed[stopping & ~settled] = 0.
        self.phase[settled] = self.HOLD
        self.phase[stopping & ~settled] = self.BRAKE
        resumed = self.phase == self.RESUME
        self.recovery[resumed] = end_x[resumed] - self.resume_x[resumed]
        self._record(done, completed=True)
        self.episode += done
        self.phase[done] = self.APPROACH
        self.hold[done] = 0
        self.trigger_step[done] = self.settled_step[done] = self.resume_step[done] = -1
        self.trigger_offset[done] = float("nan")
        self.min_stop_speed[done] = float("inf")
        self.peak_hold_speed[done] = self.recovery[done] = self.stop_action_peak[done] = 0.
        self.raw_events[done] = self.delivered_events[done] = self.event_sites[done] = 0

    def _record(self, selected, completed):
        for index in (selected & (self.trigger_step >= 0)).nonzero().flatten().tolist():
            stages = {}
            for phase, name in enumerate(("approach", "brake", "hold", "resume")):
                sites = int(self.event_sites[index, phase])
                stages[name] = {"sampled_sites": sites,
                                "raw_density": int(self.raw_events[index, phase]) / sites if sites else None,
                                "delivered_density": int(self.delivered_events[index, phase]) / sites if sites else None}
            offset = float(self.trigger_offset[index])
            resume = int(self.resume_step[index])
            min_speed = float(self.min_stop_speed[index])
            self.records.append({
                "env": index, "episode": int(self.episode[index]), "completed_physical_episode": completed,
                "trigger_step": int(self.trigger_step[index]), "trigger_distance_m": offset if offset == offset else None,
                "original_command": self.original[index].tolist(), "settled_step": int(self.settled_step[index]),
                "resume_step": resume, "hold_start_step": resume - self.hold_steps if resume >= 0 else None,
                "min_planar_speed_mps": min_speed if min_speed < float("inf") else None,
                "hold_peak_planar_speed_mps": float(self.peak_hold_speed[index]),
                "stopping_action_max_abs": float(self.stop_action_peak[index]),
                "recovery_distance_m": float(self.recovery[index]), "event_density": stages,
            })

    def finish(self):
        """Flush any active post-trigger episodes at rollout horizon end and return all stop-and-go records."""
        self._record(self.trigger_step >= 0, completed=False)
        return self.records

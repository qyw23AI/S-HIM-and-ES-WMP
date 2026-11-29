"""First-outcome episode tracker with right-censoring for parallel obstacle courses.

--- [教学导读] ---
【为什么评测固定步数窗口时必须区分 `completed` 与 `censored`（右删失）？】
在并行 32 个环境跑 250 步时，当一个环境在第 230 步成功复位开启第 2 回合，到第 250 步评测结束时第 2 回合才走了 20 步（根本没来得及走到 3m 终点也没摔倒）。
如果把这 20 步算作“失败”，会严重惩罚走得快、开启回合数多的优秀策略！
因此 `CourseEpisodes` 严格遵循生存分析统计规范：未结束且已产生控制步的回合标记为 `"censored"`，计算 `success_rate` 时分母只统计真正完结（`success` / `failure` / `timeout`）的完整回合。
"""

import torch


class CourseEpisodes:
    """Track per-environment goal completion, falls, timeouts, and right-censored partial episodes."""

    def __init__(self, spawn, terrain_id, level, terrain_names, goal_distance):
        self.spawn = spawn.clone()
        self.terrain_id = terrain_id.clone()
        self.level = level.clone()
        self.terrain_names = terrain_names
        self.goal_distance = goal_distance
        self.number = torch.zeros_like(terrain_id)
        self.steps = torch.zeros_like(terrain_id)
        self.speed_samples = torch.zeros_like(terrain_id)
        self.progress = torch.zeros_like(spawn)
        self.speed_error = torch.zeros_like(spawn)
        self.resolved = torch.zeros_like(terrain_id, dtype=torch.bool)
        self.rows = []

    def _append(self, index, outcome):
        self.rows.append({
            "env": index, "episode": int(self.number[index]),
            "terrain": self.terrain_names[int(self.terrain_id[index])], "level": int(self.level[index]),
            "outcome": outcome, "success": outcome == "success", "completed": outcome != "censored",
            "fall": outcome == "failure", "distance_m": float(self.progress[index]),
            "control_steps": int(self.steps[index]), "speed_sq_error": float(self.speed_error[index]),
            "speed_samples": int(self.speed_samples[index]),
        })

    def advance(self, end_x, speed_error, sample_speed, failed, done, reset_x, terrain_id, level):
        """Update episode displacement and lock the first terminal outcome (`failure`, `success`, or `timeout`)."""
        active = ~self.resolved
        self.steps += active
        self.progress = torch.where(active, torch.maximum(self.progress, end_x - self.spawn), self.progress)
        valid_speed = active & sample_speed
        self.speed_error += torch.where(valid_speed, speed_error.square(), 0.)
        self.speed_samples += valid_speed

        reached = self.progress >= self.goal_distance
        resolved = active & (done | reached)
        for index in resolved.nonzero().flatten().tolist():
            # Failure on the exact goal-crossing step still counts as failure (`failed` takes precedence).
            outcome = "failure" if failed[index] else "success" if reached[index] else "timeout"
            self._append(index, outcome)
        self.resolved |= resolved
        self.resolved[done] = False
        self.number += done
        self.spawn[done] = reset_x[done]
        self.terrain_id[done] = terrain_id[done]
        self.level[done] = level[done]
        self.progress[done] = self.speed_error[done] = 0
        self.steps[done] = self.speed_samples[done] = 0

    def finish(self):
        """Flush ongoing non-empty episodes as `"censored"` and return all recorded episode dictionaries."""
        pending = (~self.resolved) & (self.steps > 0)
        for index in pending.nonzero().flatten().tolist():
            self._append(index, "censored")
        return self.rows

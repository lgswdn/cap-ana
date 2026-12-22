"""Analyze, replay, and render the bundled feedback policies."""

import sys
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from cap_ana.analyzer import PoseAnalyzer
from cap_ana.robot import IK_STEPS

FPS = 24
MOVE_FRAMES = 20


def ease(u):
    """Smooth acceleration and braking over the first and last quarter."""
    u = np.asarray(u)
    x = np.minimum(u, 1 - u)
    ramp = 0.25
    s = np.where(x < ramp, x / 2 - ramp / (2 * np.pi) * np.sin(np.pi * x / ramp), x - ramp / 2) / (1 - ramp)
    return np.where(u <= 0.5, s, 1 - s)


def retime(poses, flags, durations):
    spans = [i + ease(np.arange(1, n + 1) / n) for i, n in enumerate(durations)]
    times = np.r_[0.0, np.concatenate(spans)] * IK_STEPS
    lo, hi = np.floor(times).astype(int), np.ceil(times).astype(int)
    alpha = (times - lo)[None, :, None]
    return poses[:, lo] + alpha * (poses[:, hi] - poses[:, lo]), flags[:, hi]


def durations(events, fixed=False):
    prev = np.array([0.35, 0, 0.35])
    lengths = []
    for _, _, target in events:
        end = np.array(target)
        lengths.append(MOVE_FRAMES if fixed else round(FPS * np.clip(np.sqrt(np.linalg.norm(end - prev) / 0.25), 0.5, 1.2)))
        prev = end
    return lengths


@dataclass
class Policy:
    src: Path
    dest: Path
    reference: dict[str, list[bool]]
    orange: dict[str, bool]

    def __post_init__(self):
        self.source = self.src.read_text()
        self.program = compile(self.source, str(self.src), "exec")

    @cached_property
    def trajectories(self):
        """Follow the reference first. Queue the other answer at each new feedback call."""
        pending, paths = [()], []
        while pending:
            prefix = pending.pop()
            events, history = [], []
            answers = {k: iter(v) for k, v in self.reference.items()}

            def feedback(sensor):
                preferred = next(answers[sensor], True)
                if len(history) < len(prefix):
                    answer = prefix[len(history)][1]
                else:
                    answer = preferred
                    pending.append((*history, (sensor, not answer)))
                history.append((sensor, answer))
                return answer

            def sensor(lo, hi):
                if len(history) < len(prefix):
                    val = prefix[len(history)][1]
                else:
                    mid = (lo + hi) / 2.0
                    val = mid
                    for alt in (lo, (lo + mid) / 2.0, (mid + hi) / 2.0, hi):
                        pending.append((*history, ("sensor", alt)))
                history.append(("sensor", val))
                return val

            def move(target):
                events.append((sys._getframe(1).f_lineno, tuple(history), target))

            exec(self.program, {
                "__builtins__": {}, "range": range, "move_eef": move, "feedback": feedback, "sensor": sensor,
                "open_gripper": lambda: None, "close_gripper": lambda: None,
            })
            paths.append(events)
        return paths

    def prepare(self, arm, *, fixed=False):
        an = PoseAnalyzer(robot=arm)
        grid = an.analyze(self.source)
        paths = self.trajectories
        longest = max(paths, key=len)
        poses = np.zeros((len(paths), 1 + len(longest) * IK_STEPS, arm.dof))
        flags = np.full(poses.shape[:2], -1, dtype=np.int8)
        seen = set()
        for j, path in enumerate(paths):
            poses[j, 0] = an.q
            for i, (line, history, target) in enumerate(path):
                start = i * IK_STEPS
                frames = slice(start + 1, start + IK_STEPS + 1)
                poses[j, frames] = list(arm.controller(poses[j, start], target))[arm.ik_substeps - 1::arm.ik_substeps]
                if (line, history) not in seen:
                    seen.add((line, history))
                    flags[j, frames] = int(bool(history) and history[-1] in self.orange.items())
            end = len(path) * IK_STEPS
            poses[j, end + 1:] = poses[j, end]
        sampled, flags = retime(poses, flags, durations(longest, fixed))
        return grid, sampled[0], sampled, flags

    def render(self, cache, name, arm):
        from demos.blender import render_passes, setup

        grid, ref, poses, flags = self.prepare(arm)
        scene, transforms = setup(arm, grid, ref)
        render_passes(scene, transforms, cache, name, arm, grid, poses, flags, shell_samples=6)
        return len(ref)

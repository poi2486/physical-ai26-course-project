"""Run scripts/rollout.py unchanged, and also save a video and the utensil tracks of every episode.

    python scripts/experiments/rollout_video.py --video_dir outputs/videos/r1 <all rollout.py arguments>

Only observes: the policy, the environment and the success rule are those of scripts/rollout.py. Two
calls are inserted into its evaluation loop, and the script stops if it no longer finds those places.
Writes <video_dir>/ep000_succeeded.mp4 (front | wrist, 15 fps) and <video_dir>/tracks.jsonl
(knife, fork and hand position every 4 steps, env-local frame). One environment only.
"""

import pathlib
import sys

if "--video_dir" not in sys.argv:
    sys.exit("--video_dir is required")
_i = sys.argv.index("--video_dir")
VIDEO_DIR = pathlib.Path(sys.argv[_i + 1])
del sys.argv[_i : _i + 2]

OBSERVER = '''
import json as _vjson
import subprocess as _vsub


class _Observer:
    """Pipes every 4th camera frame to ffmpeg and keeps the object positions."""

    EVERY = 4

    def __init__(self, folder):
        self.dir = folder
        self.dir.mkdir(parents=True, exist_ok=False)
        self.tracks = open(self.dir / "tracks.jsonl", "w")
        self._clear()

    def _clear(self):
        self.n, self.pipe, self.rows, self.tmp = 0, None, [], self.dir / "_current.mp4"

    def step(self, env, obs):
        assert env.num_envs == 1, "rollout_video.py records one environment only"
        if self.n % self.EVERY == 0:
            frame = torch.cat([obs["front"][0], obs["wrist"][0]], dim=1).to(torch.uint8).cpu().numpy()
            if self.pipe is None:
                h, w = frame.shape[:2]
                self.pipe = _vsub.Popen(
                    ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "15",
                     "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", str(self.tmp)],
                    stdin=_vsub.PIPE)
            self.pipe.stdin.write(frame.tobytes())
            origin = env.scene.env_origins[0]
            robot = env.scene["robot"]
            row = [self.n] + [round(float(v), 4) for name in ("knife", "fork") for v in env.scene[name].data.root_pos_w[0] - origin]
            hand = robot.data.body_pos_w[0, robot.data.body_names.index("panda_hand")] - origin
            self.rows.append(row + [round(float(v), 4) for v in hand] + [round(float(robot.data.joint_pos[0, robot.data.joint_names.index(f"panda_finger_joint{i}")]), 4) for i in (1, 2)])
        self.n += 1

    def end(self, episode, status):
        if self.pipe is not None:
            self.pipe.stdin.close()
            self.pipe.wait()
            self.tmp.rename(self.dir / f"ep{episode:03d}_{status}.mp4")
        self.tracks.write(_vjson.dumps({"episode": episode, "status": status, "steps": self.n,
                                        "columns": ["step", "knife_x", "knife_y", "knife_z", "fork_x", "fork_y", "fork_z", "hand_x", "hand_y", "hand_z", "finger1", "finger2"],
                                        "track": self.rows}) + "\\n")
        self.tracks.flush()
        self._clear()


_OBSERVER = _Observer(_VIDEO_DIR)


def main():
'''


def insert(text, old, new):
    if text.count(old) != 1:
        sys.exit(f"scripts/rollout.py changed: expected exactly one occurrence of {old!r}")
    return text.replace(old, new)


path = pathlib.Path(__file__).resolve().parents[1] / "rollout.py"
source = path.read_text()
source = insert(source, "\ndef main():\n", OBSERVER)
source = insert(
    source,
    "                actions = policy.get_action(policy_obs_dict).to(env.device)\n",
    '                _OBSERVER.step(env, obs_dict["policy"])\n'
    "                actions = policy.get_action(policy_obs_dict).to(env.device)\n",
)
line = "            rollout_log.write_episode(episodes_done + e, status, round_factors[e], instruction)\n"
source = insert(source, line, line + "            _OBSERVER.end(episodes_done + e, status)\n")
exec(compile(source, str(path), "exec"), {"__name__": "__main__", "__file__": str(path), "_VIDEO_DIR": VIDEO_DIR.absolute()})

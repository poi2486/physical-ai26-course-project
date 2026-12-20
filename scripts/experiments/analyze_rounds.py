"""Compare the rounds: success rates, start positions, loss curves, and where failed episodes stop.

    .venv/bin/python scripts/experiments/analyze_rounds.py --out outputs/analysis \
        --round "Round 1" datasets/r1/all outputs/rollout/<r1>.jsonl <r1 train log> [tracks.jsonl] \
        --round "Round 2" datasets/r2/all outputs/rollout/<r2>.jsonl <r2 train log> [tracks.jsonl]

Use "-" for a file that does not exist yet. Writes summary.json, starts.png, loss.png.
"""

import argparse
import json
import math
import pathlib
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

AREA = {"knife": (6.90, 7.00, 3.10, 3.20), "fork": (7.00, 7.10, 3.00, 3.10)}  # eval/cutlery_arrangement_eval.py
TARGET = {"knife": (7.12, 2.90), "fork": (6.88, 2.90)}
HALF, TABLE_Z = 0.05, 0.72
DATA, OK, BAD, BOX = "#9aa0a6", "#0072B2", "#D55E00", "#222222"


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def mcnemar(a, b):
    """Exact two-sided McNemar test on paired outcomes."""
    x, y = sum(i and not j for i, j in zip(a, b)), sum(j and not i for i, j in zip(a, b))
    n = x + y
    return x, y, 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2**n)


def starts(dataset):
    files = sorted(pathlib.Path(dataset).glob("data/**/*.parquet"))
    cols = ["episode_index", "object_position.knife", "object_position.fork"]
    first = pa.concat_tables([pq.read_table(f, columns=cols) for f in files]).to_pandas().groupby("episode_index").first()
    return {o: np.stack(first[f"object_position.{o}"].values)[:, :2] for o in AREA}


def rollout(path):
    rows = [json.loads(line) for line in open(path)]
    return rows[0], [r for r in rows if r["type"] == "episode" and r["status"] != "aborted"]


def losses(path):
    unit = {"": 1, "K": 1e3, "M": 1e6}
    found = re.findall(r"step:([\d.]+)([KM]?) .*?loss:([\d.]+)", open(path, errors="ignore").read().replace("\r", "\n"))
    y = np.array([float(v) for *_, v in found])
    x = np.array([float(a) * unit[u] for a, u, _ in found])
    step = x[0] if len(x) else 0  # the log rounds large steps ("12K"), so rebuild them from the constant interval
    return step * np.arange(1, len(y) + 1), y


def stage(track):
    """Which part of the task an episode reached, from the 'tracks.jsonl' of rollout_video.py."""
    t = np.array(track["track"])
    c = {name: i for i, name in enumerate(track["columns"])}
    out = {}
    for o in AREA:
        x, y, z = (t[:, c[f"{o}_{a}"]] for a in "xyz")
        lifted = bool((z[5:] > TABLE_Z + 0.04).any())  # the first samples are the drop onto the table
        placed = abs(x[-1] - TARGET[o][0]) <= HALF and abs(y[-1] - TARGET[o][1]) <= HALF
        out[o] = "placed" if placed else "lifted, misplaced" if lifted else "never lifted"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round", nargs="+", action="append", required=True)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    rounds, summary = [], {}
    for name, data, log, train, *tracks in args.round:
        r = {"name": name, "starts": starts(data) if data != "-" else None, "eps": None, "loss": losses(train) if train != "-" else None}
        s = summary[name] = {"episodes_recorded": len(r["starts"]["knife"]) if r["starts"] else None}
        if log != "-":
            header, r["eps"] = rollout(log)
            ok = [e["status"] == "succeeded" for e in r["eps"]]
            s.update(seed=header["seed"], checkpoint=header["checkpoint"], successes=sum(ok), rollouts=len(ok), rate=sum(ok) / len(ok),
                     wilson95=[round(v, 3) for v in wilson(sum(ok), len(ok))])
        if tracks and tracks[0] != "-":
            counts = {}
            for line in open(tracks[0]):
                t = json.loads(line)
                if t["status"] == "failed":
                    key = " / ".join(f"{o} {v}" for o, v in stage(t).items())
                    counts[key] = counts.get(key, 0) + 1
            s["failed_episodes_by_stage"] = counts
        rounds.append(r)

    for i, a in enumerate(rounds):
        for b in rounds[i + 1 :]:
            if a["eps"] and b["eps"]:
                same = len(a["eps"]) == len(b["eps"]) and all(x["factors"] == y["factors"] for x, y in zip(a["eps"], b["eps"]))
                if same:
                    x, y, p = mcnemar(*[[e["status"] == "succeeded" for e in r["eps"]] for r in (a, b)])
                    summary[f"{a['name']} vs {b['name']}"] = {"only_first_succeeds": x, "only_second_succeeds": y, "mcnemar_p": p}
                else:
                    summary[f"{a['name']} vs {b['name']}"] = "start conditions differ: not paired"

    fig, axes = plt.subplots(1, len(rounds), figsize=(4.1 * len(rounds), 4.3), squeeze=False, sharex=True, sharey=True, layout="constrained")
    for ax, r in zip(axes[0], rounds):
        for o, (x0, x1, y0, y1) in AREA.items():
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=BOX, lw=1.4))
            above = o == "knife"  # the two boxes touch at a corner, so label the fork's from below
            ax.text((x0 + x1) / 2, y1 + 0.005 if above else y0 - 0.005, f"{o} (evaluation)", ha="center", va="bottom" if above else "top", fontsize=8)
            if r["starts"]:
                ax.scatter(*r["starts"][o].T, s=9, c=DATA, label="demonstration" if o == "knife" else None)
            for ok, color, mark, text in ((True, OK, "o", "rollout succeeded"), (False, BAD, "x", "rollout failed")):
                pts = np.array([e["factors"]["object_position"][o][:2] for e in r["eps"] or [] if (e["status"] == "succeeded") == ok])
                if len(pts):
                    ax.scatter(*pts.T, s=22, c=color, marker=mark, lw=1.3, label=text if o == "knife" else None)
        ax.set(title=r["name"], xlabel="x (m)", aspect="equal")
        ax.legend(fontsize=8, loc="lower left", frameon=False)
    axes[0][0].set_ylabel("y (m)")
    axes[0][0].set(xlim=(6.73, 7.18), ylim=(2.88, 3.24))
    fig.savefig(args.out / "starts.png", dpi=200)

    if any(r["loss"] is not None for r in rounds):
        fig, ax = plt.subplots(figsize=(5.6, 3.2), layout="constrained")
        for r, color, style in zip(rounds, (BAD, OK, "#009E73", "#CC79A7"), ("-", "--", "-.", ":")):
            if r["loss"] is not None and len(r["loss"][1]):
                ax.plot(r["loss"][0] / 1000, r["loss"][1], color=color, ls=style, lw=1.4, label=r["name"])
        ax.set(xlabel="training step (thousand)", ylabel="training loss (log scale)", yscale="log")
        ax.legend(frameon=False)
        fig.savefig(args.out / "loss.png", dpi=200)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

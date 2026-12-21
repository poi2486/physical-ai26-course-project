"""Classify rollout outcomes from tracks.jsonl (knife, fork, hand every 4 steps, env-local m).
usage: fail_class.py <video dir>...   prints one JSON line per directory.
Failures, first matching rule: knife never lifted / knife lifted but outside its square / fork never lifted /
fork outside its square (split: knife was moved out again while the fork was handled) / both inside (plate moved?).
Successes: fork still lifted at the success step (> 1 cm above its start height), utensil sunk > 1 cm into the table.
Squares: 10 x 10 cm, centers 12 cm left and right of the plate's start position (7.00, 2.90)."""
import sys, json, numpy as np
PL = np.array([7.00, 2.90]); C = {"fork": PL + [-0.12, 0], "knife": PL + [0.12, 0]}
inside = lambda o, p: bool(np.abs(p[:2] - C[o]).max() <= 0.05)
for d in sys.argv[1:]:
    res = {"dir": d.rstrip("/").split("/")[-1], "n": 0, "ok": 0, "fail": {}, "ok_fork_in_hand": 0, "ok_sunk": 0, "fail_eps": {}}
    for line in open(d + "/tracks.jsonl"):
        e = json.loads(line); a = np.array(e["track"]); res["n"] += 1
        K, F = a[:, 1:4], a[:, 4:7]                                  # the objects drop from 0.75 m and settle in the first rows
        z0k, z0f = np.median(K[5:15, 2]), np.median(F[5:15, 2])
        lk = 10 + np.where(K[10:, 2] > z0k + 0.01)[0]; lf = 10 + np.where(F[10:, 2] > z0f + 0.01)[0]
        if e["status"] == "succeeded":
            res["ok"] += 1; res["ok_fork_in_hand"] += int(F[-1, 2] > z0f + 0.01)
            res["ok_sunk"] += int(K[-1, 2] < z0k - 0.01 or F[-1, 2] < z0f - 0.01); continue
        if not len(lk): c = "knife never lifted"
        elif not len(lf) and not inside("knife", K[-1]): c = "knife outside square"
        elif not len(lf): c = "fork never lifted"
        elif not inside("fork", F[-1]) or not inside("knife", K[-1]):
            moved = len(lf) and inside("knife", K[lf[0]]) and not inside("knife", K[-1])
            c = "placed knife moved out" if moved else ("knife outside square" if not inside("knife", K[-1]) else "fork outside square")
        else: c = "both inside start-plate squares"
        res["fail"][c] = res["fail"].get(c, 0) + 1; res["fail_eps"].setdefault(c, []).append(e["episode"])
    print(json.dumps(res))

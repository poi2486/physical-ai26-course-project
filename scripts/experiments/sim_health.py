"""Flag episodes whose recorded simulation state is not physical (NaN, or a utensil or the hand far outside the scene).
rollout.py scores such an episode as a normal failure.   usage: sim_health.py <video dir>..."""
import sys, json, numpy as np
for d in sys.argv[1:]:
    n, bad = 0, []
    for line in open(d.rstrip("/") + "/tracks.jsonl"):
        e = json.loads(line); a = np.array(e["track"], dtype=float)[:, 1:10]; n += 1
        P = a.reshape(len(a), 3, 3)                                   # knife, fork, hand; x y z in m
        nan = ~np.isfinite(a).all(1)
        far = (np.abs(np.nan_to_num(P) - [7.0, 2.9, 0.8]) > 2.0).any((1, 2)) & ~nan
        if nan.any() or far.any(): bad.append((e["episode"], e["status"], int(np.argmax(nan | far))))
    print(f"{d.rstrip('/').split('/')[-1]:36s} episodes {n:3d}  not physical {len(bad):3d}  (episode, status, first row)", bad[:60])

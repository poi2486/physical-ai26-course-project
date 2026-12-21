"""Frame-level audit of the demonstrations. usage: demo_audit.py <dataset dir> [first N episodes]
Per episode, from the recorded utensil positions (env-local, m):
  order      which utensil is lifted first (lift = 1 cm above its start height)
  colift     the other utensil rises more than 1 cm while one is being handled (window: its first lift until
             the other's first lift, or the end)
  knocked    a resting utensil moves more than 2 cm horizontally while the other is handled
  margin     distance of each final position to the edge of its 10 x 10 cm square (plate assumed at its start, 7.00, 2.90)
  sank       a utensil ends more than 1 cm below its start height
"""
import os, sys, glob, json, numpy as np, pyarrow.parquet as pq, pandas as pd
d = sys.argv[1]; nmax = int(sys.argv[2]) if len(sys.argv) > 2 else None
t = pd.concat([pq.read_table(f, columns=["episode_index", "frame_index", "object_position.fork", "object_position.knife"]).to_pandas()
               for f in sorted(glob.glob(d + "/data/**/*.parquet", recursive=True))])
PLATE = np.array([7.00, 2.90]); TGT = {"fork": PLATE + [-0.12, 0], "knife": PLATE + [0.12, 0]}
rows = []
for e, g in t.sort_values(["episode_index", "frame_index"]).groupby("episode_index"):
    if nmax is not None and e >= nmax: continue
    P = {o: np.stack(g["object_position." + o].values) for o in ("fork", "knife")}
    lift = {o: np.where(P[o][:, 2] > P[o][0, 2] + 0.01)[0] for o in P}
    first = min((o for o in P if len(lift[o])), key=lambda o: lift[o][0], default=None)
    r = {"episode": int(e), "first": first}
    starts = sorted((lift[o][0], o) for o in P if len(lift[o]))
    for o in P:
        if not len(lift[o]): r[f"{o}_never_lifted"] = True
    for i, (a, o) in enumerate(starts):              # handling window of o: its first lift until the other's first lift
        other = "knife" if o == "fork" else "fork"
        b = starts[i + 1][0] if i + 1 < len(starts) else len(P[o])
        ref = P[other][a]
        r[f"colift_during_{o}"] = bool((P[other][a:b, 2] - ref[2]).max() > 0.01)
        r[f"knock_during_{o}"] = bool(np.linalg.norm(P[other][a:b, :2] - ref[:2], axis=1).max() > 0.02)
    for o in P:
        dxy = np.abs(P[o][-1, :2] - TGT[o]); r[f"margin_{o}_cm"] = round(float(0.05 - dxy.max()) * 100, 2)
        r[f"sank_{o}"] = bool(P[o][-1, 2] < P[o][0, 2] - 0.01)
    r["start_dx_cm"] = round(float(P["fork"][0, 0] - P["knife"][0, 0]) * 100, 2)
    rows.append(r)
df = pd.DataFrame(rows).fillna(False); n = len(df)
colift = df.get("colift_during_knife", False) | df.get("colift_during_fork", False)
knock = df.get("knock_during_knife", False) | df.get("knock_during_fork", False)
mm = df[["margin_fork_cm", "margin_knife_cm"]].min(axis=1)
out = {"dataset": d, "episodes": n, "knife_first": int((df["first"] == "knife").sum()),
       "colift": int(colift.sum()), "colift_during_knife": int(df.get("colift_during_knife", pd.Series(False)).sum()), "colift_during_fork": int(df.get("colift_during_fork", pd.Series(False)).sum()),
       "knocked": int(knock.sum()), "outside_square": int((mm < 0).sum()), "near_miss_below_1cm": int(((mm >= 0) & (mm < 1)).sum()),
       "min_margin_cm_median": round(float(mm.median()), 2), "knife_margin_median": round(float(df.margin_knife_cm.median()), 2), "fork_margin_median": round(float(df.margin_fork_cm.median()), 2),
       "sank_knife": int(df.sank_knife.sum()), "sank_fork": int(df.sank_fork.sum()), "any_defect": int((colift | knock | (mm < 1) | df.sank_knife | df.sank_fork).sum())}
print(json.dumps(out))
os.makedirs("outputs/analysis", exist_ok=True); df.to_csv("outputs/analysis/audit_" + d.strip("/").replace("/", "_") + ".csv", index=False)

"""One CSV row per rollout of a finished-placement evaluation.   usage: finished_summary.py <video dir>... > results.csv
official_by_start_plate: the official squares around the plate's START position were reached at some recorded step.
The plate position is not recorded; where the plate was pushed, this value can be wrong and the video has to be checked."""
import csv, json, sys

REST = {"fork": 0.7053, "knife": 0.7125}  # resting heights (m)
w = csv.writer(sys.stdout, lineterminator="\n")
w.writerow("run episode finished official_by_start_plate steps fork_dx_cm fork_dy_cm fork_dz_cm knife_dx_cm knife_dy_cm knife_dz_cm finger_open_cm".split())


def official(r):  # row: step, knife xyz, fork xyz, hand xyz, finger1, finger2; plate at (7.00, 2.90)
    return all(abs(v) <= 0.05 for v in (r[4] - 6.88, r[5] - 2.90, r[1] - 7.12, r[2] - 2.90))


for d in sys.argv[1:]:
    for line in open(d.rstrip("/") + "/tracks.jsonl"):
        e = json.loads(line)
        r = e["track"][-1]
        cm = [round(100 * v, 2) + 0.0 for v in (r[4] - 7, r[5] - 2.9, r[6] - REST["fork"], r[1] - 7, r[2] - 2.9, r[3] - REST["knife"], min(r[10:12]))]
        w.writerow([d.rstrip("/").split("/")[-1], e["episode"], int(e["status"] == "succeeded"), int(any(map(official, e["track"]))), e["steps"], *cm])

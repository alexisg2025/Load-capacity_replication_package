"""Check of the measurement model of the control before estimation (width of the HPD interval
against the within-country variation of the index).

Usage:  python s01e_control_measurement.py <control_extract.csv> <calibration_processes.json> <out_dir>
Output: control_measurement.csv
"""
import csv
import json
import math
import os
import sys

import numpy as np


def main(path, cal_path, out):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    cal = json.load(open(cal_path))
    res = []
    for i, c in enumerate(cal["panel"]):
        r = [x for x in rows if x["iso3"] == c]
        z = np.array([float(x["v2x_pubcorr"]) for x in r])
        s = np.array([(float(x["v2x_pubcorr_codehigh"]) - float(x["v2x_pubcorr_codelow"])) / 2 for x in r])
        dz = np.diff(z)
        sd_dz = float(dz.std(ddof=1))
        res.append(dict(iso3=c, anios_sin_cambio=int((dz == 0).sum()), n_dif=len(dz),
                        sd_dz=repr(sd_dz), s_media=repr(float(s.mean())),
                        cociente_sd_dz_sobre_raiz2_s=repr(sd_dz / (math.sqrt(2) * float(s.mean()))),
                        compatible_error_clasico=bool(sd_dz >= math.sqrt(2) * float(s.mean())),
                        phi_tilde=cal["phi_mu"][i], snr=cal["snr"][i]))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "control_measurement.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(res)
    for r in res:
        print(r["iso3"], r["anios_sin_cambio"], "/", r["n_dif"], round(float(r["cociente_sd_dz_sobre_raiz2_s"]), 2),
              r["compatible_error_clasico"], round(r["phi_tilde"], 3), round(r["snr"], 2))
    print("compatibles con el error clasico:", sum(r["compatible_error_clasico"] for r in res), "de", len(res))


if __name__ == "__main__":
    main(*sys.argv[1:4])

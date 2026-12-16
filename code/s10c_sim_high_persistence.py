"""Additional cells of the country-level Monte Carlo with rho = 0.95 (set C: 5,000 replications per
dynamic; set E: 2,000), seeds (14, .).

Usage: python s10c_sim_high_persistence.py <calibration.json> <chunk_dir> [n_processes]
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np
import s03a_sim_zones as E1

RHO = 0.95


def grid():
    out = []
    for D in (1, 2):
        for c in range(5):
            out.append(dict(id=f"C95_D{D}_{c}", set="C", D=D, rho=RHO, k=19, reps=1000, key=[14, 1, D, c]))
        for c in range(2):
            out.append(dict(id=f"E95_D{D}_{c}", set="E", D=D, rho=RHO, k=19, reps=1000, key=[14, 2, D, c]))
    return out


def worker(a):
    ch, cal_path, out_dir = a
    fn = os.path.join(out_dir, ch["id"] + ".npz")
    if os.path.exists(fn):
        return ch["id"], 0.0
    res = E1.run_chunk(ch, json.load(open(cal_path)))
    np.savez_compressed(fn + ".tmp.npz", **res)
    os.replace(fn + ".tmp.npz", fn)
    return ch["id"], float(res["seconds"])


if __name__ == "__main__":
    cal, out = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    os.makedirs(out, exist_ok=True)
    json.dump(grid(), open(os.path.join(out, "grid_high_persistence.json"), "w"), indent=0)
    from multiprocessing import Pool
    with Pool(n) as p:
        for cid, s in p.imap_unordered(worker, [(c, cal, out) for c in grid()]):
            print(cid, round(s, 1), flush=True)

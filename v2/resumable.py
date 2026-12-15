import sys as _s
import os as _o

_s.path.insert(
    0, _o.path.dirname(_o.path.abspath(__file__))
) 
import os
import json
import hashlib


def run_jobs(jobs, outdir, n_jobs):
    from joblib import Parallel, delayed

    os.makedirs(outdir, exist_ok=True)

    def one(key, fn, args):
        p = os.path.join(outdir, hashlib.md5(key.encode()).hexdigest() + ".json")
        if os.path.exists(p):
            return
        r = fn(*args)
        tmp = p + ".tmp"
        json.dump(r, open(tmp, "w"), default=float)
        os.replace(tmp, p)

    Parallel(n_jobs=n_jobs)(delayed(one)(k, f, a) for k, f, a in jobs)
    out = []
    for fn in sorted(os.listdir(outdir)):
        if fn.endswith(".json"):
            r = json.load(open(os.path.join(outdir, fn)))
            out += r if isinstance(r, list) else [r]
    return out

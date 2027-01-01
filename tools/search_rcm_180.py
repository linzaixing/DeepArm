"""Multi-start feasibility search for pure world-axis half turns at the half-height pivot."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from record_rcm_wide import AXES, HALF_RADIUS_M, START, Geometry, build_arm


POSITION_TOL = .0005
ANGLE_TOL = .75
STEP = 2
_geo = None


def search(axis, count):
    global _geo
    _geo = geo = Geometry(build_arm())
    high, _ = geo.pose(START)
    pivot = np.array([0., -HALF_RADIUS_M, high[2] / 2])
    rng = np.random.default_rng(724 + axis)
    results = []
    for seed in rng.uniform(geo.lo, geo.hi, (count, 5)):
        fit = least_squares(lambda q: geo.pose(q)[0]-pivot, seed, bounds=(geo.lo,geo.hi),
                            max_nfev=38, gtol=2e-9)
        q = fit.x
        if np.linalg.norm(fit.fun)>2e-5 or not geo.clear(q):
            continue
        if results and min(np.max(abs(q-np.array(x['seed']))) for x in results) < .04:
            continue
        paths = [geo.fixed_axis(q,pivot,axis,sign*180.) for sign in (-1,1)]
        results.append({'seed': q.tolist(), 'negative': -STEP*(len(paths[0])-1),
                        'positive': STEP*(len(paths[1])-1)})
    results.sort(key=lambda x:x['positive']-x['negative'], reverse=True)
    out = {'axis': 'XYZ'[axis], 'seeds': count, 'valid_unique': len(results),
           'best': results[:20], 'pivot': pivot.tolist()}
    print('axis', out['axis'], 'valid', out['valid_unique'], 'best', out['best'][:2], flush=True)
    return out


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--seeds',type=int,default=250)
    arg.add_argument('--output',type=Path,required=True)
    n = arg.parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(search, range(3), [n.seeds]*3))
    n.output.write_text(json.dumps(results,indent=2)+'\n')


if __name__ == '__main__':
    main()

"""Screen individual solver clocks from pickup. Never reuse another run's state."""
import argparse
from bay_trials import (ProcessPoolExecutor, Rejected, ROOT, Path, early, json,
                        winding as old_screen)


def winding(*args):
    old_screen(*args)
    name, dt = args[:2]
    reference = json.loads((ROOT/'bayf4_bay.json').read_text())
    limits = reference['pairs'][int(dt == .00025)]
    obs = json.loads((ROOT/(name+'_early.json')).read_text())
    if dt == .0005 and obs['fourth']['peak'] >= limits['after_native']['peak']:
        raise Rejected()
    for clock in ('native', 'common'):
        for result, limit in zip(obs[clock], limits['release_limits'][clock], strict=True):
            if any(result[k] >= limit[k] for k in ('peak', 'rms')):
                raise Rejected()


def trial(job):
    from nip_sim import simulate
    name, dt, cfg = job
    if (ROOT/(name+'.npz')).exists():
        raise FileExistsError(name)
    try:
        z = simulate(save=name, dt=dt, winding_review=winding, unload_review=early, **cfg)
    except Rejected:
        print(name, 'rejected before cutting', flush=True)
        return
    print(name, len(z['q']), z['bad_pairs'], z['uncut_projection'].min(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('keys', nargs='+')
    parser.add_argument('--grid', choices=['both', 'coarse', 'fine'], default='both')
    parser.add_argument('--jobs', type=int, default=6)
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name('nip_cases.json').read_text())
    grids = [('coarse', '', .0005), ('fine', 'Half', .00025)]
    tasks = [(key+suffix, dt, config[key]) for key in args.keys
             for label, suffix, dt in grids if args.grid in ('both', label)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(trial, tasks))

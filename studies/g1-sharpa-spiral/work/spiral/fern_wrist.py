"""Recheck the cutting pose and the unloaded fingers against rdfl4."""
from fern_evidence import BASE, ROOT, require
from reed_wrist import FREE, LINKS, RATE, SHEAR, distances, free_stats, read_edge, replay, sha


def check(key, write=False):
    return replay(key, write, baseline=BASE, stage='fern')

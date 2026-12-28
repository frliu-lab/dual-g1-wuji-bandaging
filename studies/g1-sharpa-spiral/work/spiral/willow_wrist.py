"""Recompute cutting pose and unloaded hand movement against cdi0."""
from willow_evidence import BASE, REFERENCES, require
from reed_wrist import replay


def check(key, write=False):
    require(key not in REFERENCES, 'need a new paired trial')
    return replay(key, write, baseline=BASE, stage='willow')

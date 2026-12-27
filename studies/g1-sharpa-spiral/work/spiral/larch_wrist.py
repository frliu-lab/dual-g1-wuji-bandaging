"""Recompute the cutting pose and post-release finger motion against irsf7."""
from larch_evidence import BASE
from reed_wrist import replay


def check(key, write=False):
    return replay(key, write, baseline=BASE, stage='larch')

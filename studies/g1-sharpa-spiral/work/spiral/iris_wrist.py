"""Recheck cutting pose and unloaded finger motion against fnqg1."""
from iris_evidence import BASE
from reed_wrist import replay


def check(key, write=False):
    return replay(key, write, baseline=BASE, stage='iris')

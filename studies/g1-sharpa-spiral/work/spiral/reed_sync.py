"""Local transfers. The heading shows 32 s RMS, the lower panel the transfer window."""
import sys

from bay_sync import run as render
from reed_movie import badge, comparison, deltas


def run(key):
    render(key, compare=comparison, badge=badge, deltas=deltas)


if __name__ == '__main__':
    run(sys.argv[1])

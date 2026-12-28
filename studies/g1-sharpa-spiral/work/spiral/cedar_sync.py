"""Local human/G1 handoff comparison with both native slip and contact impulses."""
import sys

from bay_sync import run as render
from cedar_movie import badge, render_report, deltas


def run(key):
    render(key, compare=render_report, badge=badge, deltas=deltas,
           highlight_index=True, show_index_slip=True)


if __name__ == '__main__':
    run(sys.argv[1])

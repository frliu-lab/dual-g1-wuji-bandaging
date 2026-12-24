"""Local 0.50 ms handoff and unload movies with index first force on both clocks."""
import sys

from bay_sync import run as render
from iris_movie import badge, render_report, deltas


def run(key):
    render(key, compare=render_report, badge=badge, deltas=deltas, highlight_index=True)


if __name__ == '__main__':
    run(sys.argv[1])

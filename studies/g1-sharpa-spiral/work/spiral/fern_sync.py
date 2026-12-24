"""Local 0.50 ms handoff and unload movies with peak changes on both clocks."""
import sys

from bay_sync import run as render
from fern_movie import badge, comparison, deltas


def run(key):
    render(key, compare=comparison, badge=badge, deltas=deltas)


if __name__ == '__main__':
    run(sys.argv[1])

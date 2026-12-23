"""Local-only transfer replay with both solver rates and the coarse peak badge."""
import sys
from bay_sync import run as render
from cove_movie import coarse_badge, comparison, deltas


def run(key):
    render(key, compare=comparison, badge=coarse_badge, deltas=deltas)


if __name__ == '__main__':
    run(sys.argv[1])

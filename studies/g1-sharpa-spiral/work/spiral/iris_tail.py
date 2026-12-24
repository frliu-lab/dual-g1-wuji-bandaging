"""Robot-only matched scissor and withdrawal replay against fnqg1."""
import argparse

import reed_tail
from iris_movie import comparison
from iris_wrist import check


def run(key):
    reed_tail.run(key, compare=comparison, wrist_check=check)


def verify(key):
    reed_tail.verify(key, compare=comparison, wrist_check=check)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    (verify if args.verify_only else run)(args.key)

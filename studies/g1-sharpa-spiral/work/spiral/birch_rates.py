"""Run and verify local synchronized fine/coarse and full-body films."""
import argparse

import birch_body_movie
import cove_rates
from birch_movie import comparison


def run(key):
    cove_rates.run(key, compare=comparison)
    birch_body_movie.run(key, compare=comparison)


def verify(key):
    cove_rates.verify(key, compare=comparison)
    birch_body_movie.verify(key, compare=comparison)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    parser.add_argument('--verify-only',action='store_true')
    args = parser.parse_args()
    (verify if args.verify_only else run)(args.key)

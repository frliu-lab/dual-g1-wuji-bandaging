"""Local fourth-handoff replay. Keep both native traces distinct from full RMS."""
import argparse

import cove_focus
from reed_movie import comparison, verify_badges


def run(key):
    cove_focus.run(key, compare=comparison, badges=verify_badges)


def verify(key):
    cove_focus.verify(key, compare=comparison, badges=verify_badges)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    parser.add_argument('--verify-only',action='store_true')
    args = parser.parse_args()
    (verify if args.verify_only else run)(args.key)

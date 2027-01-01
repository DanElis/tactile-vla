import argparse

from .study import main

parser = argparse.ArgumentParser(description="Matched B-time and frozen H/K forecasts")
parser.add_argument("mode", choices=("train", "evaluate"))
main(parser.parse_args().mode)

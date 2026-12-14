import argparse
import random

import numpy as np

from cfr_dispatch import simulation
from cfr_dispatch.presets import PRESETS


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--instances",
        type=int,
        default=100
    )

    parser.add_argument(
        "--replications",
        type=int,
        default=100
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0
    )

    parser.add_argument(
        "--dataset",
        choices=["training", "test"],
        required=True
    )

    parser.add_argument(
        "--preset",
        default="baseline",
        choices=PRESETS.keys()
    )

    args = parser.parse_args()

    np.random.seed(args.seed)
    random.seed(args.seed)

    config = PRESETS[args.preset]

    simulation.Simulate(
        n1=args.instances,
        n2=args.replications,
        config=config,
        dataset_name=args.dataset
    )


if __name__ == "__main__":
    main()
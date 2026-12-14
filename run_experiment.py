import argparse
import subprocess
import sys


PRESET_FILES = {

    "baseline": {
        "train":
            "data/generated/training/"
            "training_EMS12_acc0.14_poissonvol.txt",

        "test":
            "data/generated/test/"
            "test_EMS12_acc0.14_poissonvol.txt"
    },

    "high_acceptance": {
        "train":
            "data/generated/training/"
            "training_EMS12_acc0.5_poissonvol.txt",

        "test":
            "data/generated/test/"
            "test_EMS12_acc0.5_poissonvol.txt"
    },

    "sampled_ems": {
        "train":
            "data/generated/training/"
            "training_EMSsampled_acc0.14_poissonvol.txt",

        "test":
            "data/generated/test/"
            "test_EMSsampled_acc0.14_poissonvol.txt"
    },

    "fixed_volunteer_count": {
        "train":
            "data/generated/training/"
            "training_EMS12_acc0.14_fixedvol.txt",

        "test":
            "data/generated/test/"
            "test_EMS12_acc0.14_fixedvol.txt"
    }
}


def run_command(command):

    print()
    print("=" * 80)
    print("Running:")
    print(" ".join(command))
    print("=" * 80)

    subprocess.run(
        command,
        check=True
    )


def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--preset",
        required=True,
        choices=PRESET_FILES.keys()
    )

    p.add_argument(
        "--training-seed",
        type=int,
        default=0
    )

    p.add_argument(
        "--test-seed",
        type=int,
        default=1
    )

    p.add_argument(
        "--skip-generation",
        action="store_true"
    )

    args = p.parse_args()

    train_file = PRESET_FILES[
        args.preset
    ]["train"]

    test_file = PRESET_FILES[
        args.preset
    ]["test"]

    model_file = (
        "results/models/"
        f"dispatch_tree_{args.preset}.joblib"
    )

    best_static_file = (
        "results/models/"
        f"best_static_policy_{args.preset}.json"
    )

    if not args.skip_generation:

        run_command(
            [
                sys.executable,
                "experiments/02_generate_ml_dataset.py",
                "--dataset", "training",
                "--preset", args.preset,
                "--seed",
                str(args.training_seed)
            ]
        )

        run_command(
            [
                sys.executable,
                "experiments/02_generate_ml_dataset.py",
                "--dataset", "test",
                "--preset", args.preset,
                "--seed",
                str(args.test_seed)
            ]
        )

    run_command(
        [
            sys.executable,
            "experiments/03_train_tree.py",
            train_file,
            "--preset",
            args.preset
        ]
    )

    run_command(
        [
            sys.executable,
            "experiments/04_compare_strategies.py",
            test_file,
            "--model",
            model_file,
            "--best-static",
            best_static_file
        ]
    )

    print()
    print("=" * 80)
    print("Experiment completed successfully")
    print(f"Preset: {args.preset}")
    print("=" * 80)


if __name__ == "__main__":
    main()
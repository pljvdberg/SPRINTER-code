import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cfr_dispatch.ml import (
    load_dataset,
    load_model,
    load_best_static_policy,
    align_features,
    policy_means
)

from cfr_dispatch.policies import POLICY_NAMES


METRIC_COLUMNS = [
    "objectives",
    "survival",
    "redundant",
    "nofalerts",
    "responsetime",
]


def evaluate_selected_policy(
        data,
        selected,
        strategy_name):

    row = {
        "strategy": strategy_name
    }

    for metric in METRIC_COLUMNS:

        row[
            f"mean_{metric}"
        ] = float(

            np.mean(

                [
                    values[idx]
                    for values, idx
                    in zip(
                        data[metric],
                        selected
                    )
                ]

            )

        )

    return row


p = argparse.ArgumentParser()

p.add_argument(
    "test_data"
)

p.add_argument(
    "--model",
    required=True
)

p.add_argument(
    "--best-static",
    required=True
)

p.add_argument(
    "--output-dir",
    default="results/evaluation"
)

a = p.parse_args()

output_dir = Path(
    a.output_dir
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

test_data = load_dataset(
    a.test_data
)

policy_names = POLICY_NAMES + [
    "NZ current"
]

static_results = policy_means(
    test_data,
    policy_names
)

static_results.insert(
    0,
    "strategy_type",
    "static"
)

static_results.to_csv(
    output_dir /
    "all_static_policies.csv",
    index=False
)

bundle = load_model(
    a.model
)

best_static = (
    load_best_static_policy(
        a.best_static
    )
)

best_static_idx = int(
    best_static[
        "policy_index"
    ]
)

X_test = align_features(
    test_data,
    bundle["features"]
)

tree_policy = (

    bundle["model"]
    .predict(X_test)
    .astype(int)

)

oracle_policy = (

    test_data["optpolicy"]
    .astype(int)
    .to_numpy()

)

instance_rows = []

objectives = test_data["objectives"]
survival = test_data["survival"]

for i in range(len(test_data)):

    oracle_idx = int(oracle_policy[i])

    tree_idx = int(tree_policy[i])

    static_idx = int(best_static_idx)

    instance_rows.append({

        "instance_id": i,

	"n_volunteers":
  	    test_data.iloc[i]["n"],

	"triage":
    	    test_data.iloc[i]["triage"],

	"ems":
  	    test_data.iloc[i]["EMS"],

        "oracle_policy_index":
            oracle_idx,

        "oracle_policy_name":
            policy_names[oracle_idx],

        "tree_policy_index":
            tree_idx,

        "tree_policy_name":
            policy_names[tree_idx],

        "best_static_policy_index":
            static_idx,

        "best_static_policy_name":
            policy_names[static_idx],

        "oracle_objective":
            objectives.iloc[i][oracle_idx],

        "tree_objective":
            objectives.iloc[i][tree_idx],

        "best_static_objective":
            objectives.iloc[i][static_idx],

        "oracle_survival":
            survival.iloc[i][oracle_idx],

        "tree_survival":
            survival.iloc[i][tree_idx],

        "best_static_survival":
            survival.iloc[i][static_idx],

        "objective_loss_vs_oracle":
            objectives.iloc[i][oracle_idx]
            -
            objectives.iloc[i][tree_idx],

        "survival_loss_vs_oracle":
            survival.iloc[i][oracle_idx]
            -
            survival.iloc[i][tree_idx],

        "tree_matches_oracle":
            tree_idx == oracle_idx
    })

instance_df = pd.DataFrame(
    instance_rows
)

instance_df.to_csv(
    output_dir /
    "instance_level_comparison.csv",
    index=False
)

benchmark_rows = [

    evaluate_selected_policy(
        test_data,
        np.full(
            len(test_data),
            best_static_idx
        ),
        (
            "Best overall static: "
            + best_static["policy_name"]
        )
    ),

    evaluate_selected_policy(
        test_data,
        tree_policy,
        "Classification tree"
    ),

    evaluate_selected_policy(
        test_data,
        oracle_policy,
        "Instance-specific optimum (oracle)"
    )
]

benchmark_df = pd.DataFrame(
    benchmark_rows
)

benchmark_df.to_csv(
    output_dir /
    "strategy_benchmarks.csv",
    index=False
)

print()
print(
    "Best overall static policy selected on training data:"
)

print(
    best_static["policy_name"]
)

print()

print(
    "=== All static policies (test set) ==="
)

print(
    static_results.to_string(
        index=False
    )
)

print()

print(
    "=== Strategy benchmarks (test set) ==="
)

print(
    benchmark_df.to_string(
        index=False
    )
)
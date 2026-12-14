import argparse

from cfr_dispatch.ml import (
    load_dataset,
    train_tree,
    save_model,
    policy_means,
    save_best_static_policy
)

from cfr_dispatch.policies import POLICY_NAMES


p = argparse.ArgumentParser()

p.add_argument("training_data")

p.add_argument(
    "--preset",
    required=True
)

p.add_argument(
    "--model",
    default=None
)

p.add_argument(
    "--best-static",
    default=None
)

a = p.parse_args()

if a.model is None:

    a.model = (
        f"results/models/"
        f"dispatch_tree_{a.preset}.joblib"
    )

if a.best_static is None:

    a.best_static = (
        f"results/models/"
        f"best_static_policy_{a.preset}.json"
    )

training_data = load_dataset(
    a.training_data
)

model, features = train_tree(
    training_data
)

save_model(
    model,
    features,
    a.model
)

policy_names = POLICY_NAMES + [
    "NZ current"
]

static_results = policy_means(
    training_data,
    policy_names
)

best_static = static_results.loc[
    static_results.mean_objectives.idxmax()
]

save_best_static_policy(
    policy_index=
        best_static["policy_index"],

    policy_name=
        best_static["policy"],

    objective=
        best_static["mean_objectives"],

    path=a.best_static,

    preset=a.preset
)

print(
    f"Saved tree: {a.model}"
)

print(
    f"Saved best static policy: {a.best_static}"
)

print(
    f"Best policy: {best_static['policy']}"
)
import joblib
import numpy as np
import pandas as pd
import json
from pathlib import Path

from sklearn.tree import DecisionTreeClassifier

from .policies import POLICY_NAMES


METRIC_COLUMNS = [
    "objectives",
    "survival",
    "redundant",
    "nofalerts",
    "responsetime",
]


def _parse_vector(value):

    if isinstance(
        value,
        (list, tuple, np.ndarray)
    ):
        return np.asarray(
            value,
            dtype=float
        )

    text = (
        str(value)
        .strip()
        .replace("np.float64(", "")
        .replace(")", "")
    )

    text = text.strip("[]")

    return np.asarray(
        [
            float(x.strip())
            for x in text.split(",")
            if x.strip()
        ],
        dtype=float,
    )


def load_dataset(path):

    df = pd.read_table(
        path,
        delimiter=";"
    )

    for col in METRIC_COLUMNS:

        df[col] = (
            df[col]
            .map(_parse_vector)
        )

    return df


def build_features(data):

    walking = data["walkingtimes"].map(
        _parse_vector
    )

    width = max(
        (len(x) for x in walking),
        default=0
    )

    X = pd.DataFrame(
        {
            "triage":
                data["triage"].astype(float),
            "n":
                data["n"].astype(float),
        }
    )

    for j in range(width):

        X[f"vol{j+1}"] = [

            x[j]
            if j < len(x)
            else 100.0

            for x in walking
        ]

    return X


def train_tree(
        data,
        max_depth=4,
        min_samples_split=20,
        random_state=0):

    X = build_features(data)

    y = (
        data["optpolicy"]
        .astype(int)
        .to_numpy()
    )

    model = (
        DecisionTreeClassifier(
            criterion="entropy",
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state,
        )
    )

    model.fit(X, y)

    return model, list(X.columns)


def save_model(
        model,
        features,
        path):

    Path(path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        {
            "model": model,
            "features": features,
        },
        path,
    )


def load_model(path):

    return joblib.load(path)


def align_features(
        data,
        feature_names):

    X = build_features(data)

    return X.reindex(
        columns=feature_names,
        fill_value=100.0,
    )


def get_policy_names():

    return POLICY_NAMES + [
        "NZ current"
    ]


def policy_means(
        data,
        policy_names=None):

    if policy_names is None:

        policy_names = (
            get_policy_names()
        )

    rows = []

    n_policies = len(
        data.iloc[0]["objectives"]
    )

    for p in range(n_policies):

        row = {

            "policy_index": p,

            "policy": (
                policy_names[p]
                if p < len(policy_names)
                else f"Policy {p}"
            ),
        }

        for metric in METRIC_COLUMNS:

            row[
                f"mean_{metric}"
            ] = float(

                np.mean(

                    [
                        x[p]
                        for x
                        in data[metric]
                    ]
                )

            )

        rows.append(row)

    return pd.DataFrame(rows)


def selected_policy_summary(
        data,
        selected,
        label):

    row = {
        "strategy": label
    }

    for metric in METRIC_COLUMNS:

        row[
            f"mean_{metric}"
        ] = float(

            np.mean(

                [
                    x[p]
                    for x, p
                    in zip(
                        data[metric],
                        selected
                    )
                ]

            )

        )

    return row


def compare_strategies(
        train,
        test,
        bundle,
        policy_names=None):

    if policy_names is None:

        policy_names = (
            get_policy_names()
        )

    static_train = policy_means(
        train,
        policy_names
    )

    best_static = int(

        static_train.loc[
            static_train.mean_objectives.idxmax(),
            "policy_index",
        ]

    )

    static_test = policy_means(
        test,
        policy_names
    )

    pred = (

        bundle["model"]
        .predict(

            align_features(
                test,
                bundle["features"]
            )

        )
        .astype(int)

    )

    oracle = (

        test["optpolicy"]
        .astype(int)
        .to_numpy()

    )

    summaries = static_test.copy()

    summaries.insert(
        0,
        "strategy_type",
        "static",
    )

    extra = [

        selected_policy_summary(
            test,
            np.full(
                len(test),
                best_static,
            ),
            f"Best overall static: {policy_names[best_static]}",
        ),

        selected_policy_summary(
            test,
            pred,
            "Classification tree",
        ),

        selected_policy_summary(
            test,
            oracle,
            "Instance-specific optimum (oracle)",
        ),

    ]

    return (
        summaries,
        pd.DataFrame(extra),
        best_static,
        pred,
    )

def save_best_static_policy(
        policy_index,
        policy_name,
        objective,
        path,
        preset):

    Path(path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(path, "w") as f:

        json.dump(
            {
                "preset": preset,
                "policy_index": int(policy_index),
                "policy_name": policy_name,
                "mean_objective": float(objective)
            },
            f,
            indent=4
        )

def load_best_static_policy(path):

    with open(path, "r") as f:

        return json.load(f)
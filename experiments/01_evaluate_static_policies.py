import argparse
from pathlib import Path
from cfr_dispatch.ml import load_dataset, policy_means
p=argparse.ArgumentParser(); p.add_argument("dataset"); p.add_argument("--output",default="results/evaluation/static_policies.csv"); a=p.parse_args()
df=policy_means(load_dataset(a.dataset)); Path(a.output).parent.mkdir(parents=True,exist_ok=True); df.to_csv(a.output,index=False); print(df.to_string(index=False))

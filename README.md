\# Community First Responder Dispatch



This repository contains code for simulating community first responder (CFR) alerting strategies for out-of-hospital cardiac arrest (OHCA) incidents and for learning an instance-specific dispatch strategy using a classification tree.



The code supports the workflows used in:



1\. Simulation of phased alerting of community first responders for cardiac arrest (static policy evaluation)

2\. Learning to dispatch volunteers to out-of-hospital cardiac arrests (classification-tree policy selection)



The repository focuses on:



\- Simulation of static dispatch policies

\- Generation of labeled training data

\- Training of dispatch-policy classification trees

\- Comparison of static and tree-based strategies



The following components are intentionally excluded:



\- Markov Decision Process (MDP) extensions

\- AED-related analyses

\- Experimental policy variants not used in the published work



\---



\# Installation



Create a virtual environment:



```bash

python -m venv .venv

```



Activate:



Windows:



```bash

.venv\\\\Scripts\\\\activate

```



Linux/macOS:



```bash

source .venv/bin/activate

```



Install the package:



```bash

pip install -e .

```



or:



```bash

pip install -r requirements.txt

```



\---



\# Repository Structure



```text

community-first-responder-dispatch/



├── data/

│   ├── input/

│   └── generated/

│       ├── training/

│       └── test/

│

├── experiments/

│   ├── 01\\\_evaluate\\\_static\\\_policies.py

│   ├── 02\\\_generate\\\_ml\\\_dataset.py

│   ├── 03\\\_train\\\_tree.py

│   └── 04\\\_compare\\\_strategies.py

│

├── results/

│   ├── models/

│   └── evaluation/

│

├── src/

│   └── cfr\\\_dispatch/

│       ├── config.py

│       ├── presets.py

│       ├── policies.py

│       ├── simulation.py

│       └── ml.py

│

└── run\\\_experiment.py

```



\---



\# Input Data



The simulator requires:



```text

ambu\\\_travel\\\_times.csv

area\\\_unit\\\_densities.csv

new\\\_view\\\_times.csv

triage\\\_delays.csv

```



located in:



```text

data/input/

```



The example files included in this repository are illustrative only and do not contain the original research data.



Users should replace these files with data from their own region, volunteer responder system, or emergency medical service environment.



\---



\# Policies



The simulator evaluates:



\### Immediate-alert policies



```text

Send all at time 0

Send 0 at time 0

Send 1 at time 0

...

Send 10 at time 0

```



\### Keep-active policies



```text

Keep 1 active until time 3

Keep 2 active until time 3

...

Keep 10 active until time 3

```



\### Benchmark policy



```text

NZ current

```



\---



\# Configuration System



All experiment settings are represented by an `ExperimentConfig`.



Location:



```python

src/cfr\\\_dispatch/config.py

```



Important parameters include:



```python

acceptance\\\_probability



deterministic\\\_ems

deterministic\\\_ems\\\_time

ems\\\_busy\\\_fraction



volunteer\\\_density\\\_au\\\_dependent

fix\\\_n\\\_volunteers\\\_at\\\_expected\\\_value

signup\\\_rate



response\\\_time\\\_objective



redundant\\\_arrival\\\_penalty

alert\\\_penalty



bootstrap\\\_triage\\\_time

truncate\\\_triage\\\_time

```



\---



\# Presets



Presets are defined in:



```python

src/cfr\\\_dispatch/presets.py

```



\## baseline



Default HCMS scenario.



```python

acceptance\\\_probability = 0.14

deterministic\\\_ems = True

deterministic\\\_ems\\\_time = 12

```



\---



\## high\_acceptance



Increased volunteer acceptance.



```python

acceptance\\\_probability = 0.50

deterministic\\\_ems = True

deterministic\\\_ems\\\_time = 12

```



\---



\## sampled\_ems



Empirical ambulance travel-time distribution.



```python

deterministic\\\_ems = False

```



\---



\## fixed\_volunteer\_count



Removes randomness from volunteer availability by using expected volunteer counts rather than Poisson draws.



Area-unit differences in volunteer density are preserved.



```python

fix\\\_n\\\_volunteers\\\_at\\\_expected\\\_value = True

```



\---



\# Recommended Workflow



The easiest way to run an experiment is:



```bash

python run\\\_experiment.py --preset baseline

```



Available presets:



```bash

python run\\\_experiment.py --preset baseline



python run\\\_experiment.py --preset high\\\_acceptance



python run\\\_experiment.py --preset sampled\\\_ems



python run\\\_experiment.py --preset fixed\\\_volunteer\\\_count

```



This automatically performs:



1\. Generate training data

2\. Generate test data

3\. Train classification tree

4\. Determine best static policy

5\. Evaluate all strategies



\---



\# Manual Workflow



\## Step 1: Generate Training Data



```bash

python experiments/02\\\_generate\\\_ml\\\_dataset.py \\\\

\&#x20;   --dataset training \\\\

\&#x20;   --preset baseline

```



Example output:



```text

data/generated/training/

training\\\_EMS12\\\_acc0.14\\\_poissonvol.txt

```



\---



\## Step 2: Generate Test Data



```bash

python experiments/02\\\_generate\\\_ml\\\_dataset.py \\\\

\&#x20;   --dataset test \\\\

\&#x20;   --preset baseline \\\\

\&#x20;   --seed 1

```



Example output:



```text

data/generated/test/

test\\\_EMS12\\\_acc0.14\\\_poissonvol.txt

```



\---



\## Step 3: Train Classification Tree



```bash

python experiments/03\\\_train\\\_tree.py \\\\

\&#x20;   data/generated/training/training\\\_EMS12\\\_acc0.14\\\_poissonvol.txt \\\\

\&#x20;   --preset baseline

```



Outputs:



```text

results/models/

├── dispatch\\\_tree\\\_baseline.joblib

└── best\\\_static\\\_policy\\\_baseline.json

```



The JSON file stores the best fixed policy identified on the training set.



\---



\## Step 4: Evaluate Strategies



```bash

python experiments/04\\\_compare\\\_strategies.py \\\\

\&#x20;   data/generated/test/test\\\_EMS12\\\_acc0.14\\\_poissonvol.txt \\\\

\&#x20;   --model results/models/dispatch\\\_tree\\\_baseline.joblib \\\\

\&#x20;   --best-static results/models/best\\\_static\\\_policy\\\_baseline.json

```



No training dataset is required at this stage.



The best static policy has already been identified during training.



\---



\# Evaluation Procedure



Training data is used to:



1\. Train the classification tree.

2\. Identify the best overall static policy.



Test data is used to evaluate:



\- All static policies

\- Best overall static policy

\- Classification tree

\- Instance-specific optimal policy (oracle)



No policy selection is performed on the test set.



\---



\# Output Files



\## all\_static\_policies.csv



One row per policy:



```text

policy

mean\\\_objectives

mean\\\_survival

mean\\\_redundant

mean\\\_nofalerts

mean\\\_responsetime

```



Computed on the test set.



\---



\## strategy\_benchmarks.csv



Contains:



```text

Best overall static policy

Classification tree

Instance-specific optimum (oracle)

```



Computed on the test set.



\---



\## instance\_level\_comparison.csv



One row per test-set instance.



Contains:



```text

instance\\\_id



oracle\\\_policy\\\_name

tree\\\_policy\\\_name

best\\\_static\\\_policy\\\_name



oracle\\\_objective

tree\\\_objective

best\\\_static\\\_objective



oracle\\\_survival

tree\\\_survival

best\\\_static\\\_survival



objective\\\_loss\\\_vs\\\_oracle

survival\\\_loss\\\_vs\\\_oracle



tree\\\_matches\\\_oracle

```



This file is useful for:



\- confusion-matrix analysis;

\- identifying where the tree disagrees with the oracle;

\- quantifying the cost of tree mistakes;

\- understanding policy-selection behavior.



\---



\# Reproducibility



For reproducible experiments:



\- Use separate training and test datasets.

\- Store the preset used.

\- Store random seeds.

\- Preserve generated model and JSON files.

\- Avoid changing simulation logic when comparing against published results.



The repository reorganizes the original HCMS implementation while preserving the underlying simulation and policy-evaluation logic.



\---



\# Citation



If you use this repository in academic work, please cite the corresponding publications describing:



1\. Static CFR dispatch strategies.

2\. Classification-tree-based dispatch policy selection.


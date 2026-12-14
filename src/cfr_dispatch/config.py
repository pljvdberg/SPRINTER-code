from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "input"
GENERATED_DIR = PROJECT_ROOT / "data" / "generated"
RESULTS_DIR = PROJECT_ROOT / "results"


@dataclass
class ExperimentConfig:

    # Volunteer behaviour
    acceptance_probability: float = 0.14

    # EMS
    deterministic_ems: bool = True
    deterministic_ems_time: float = 12.0
    ems_busy_fraction: float = 0.30

    # Volunteer generation
    volunteer_density_au_dependent: bool = True
    fix_n_volunteers_at_expected_value: bool = False
    signup_rate: float = 0.001

    # Objective
    response_time_objective: bool = False
    redundant_arrival_penalty: float = 0.01
    alert_penalty: float = 0.0

    # Triage
    bootstrap_triage_time: bool = True
    truncate_triage_time: float = 10.0

    # Reproducibility
    random_seed: int = 0
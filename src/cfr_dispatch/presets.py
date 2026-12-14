from .config import ExperimentConfig

PRESETS = {

    "baseline": ExperimentConfig(),

    "high_acceptance":
        ExperimentConfig(
            acceptance_probability=0.50
        ),

    "sampled_ems":
        ExperimentConfig(
            deterministic_ems=False
        ),

    "fixed_volunteer_count":
        ExperimentConfig(
            fix_n_volunteers_at_expected_value=True,
	    volunteer_density_au_dependent=False

        )
}
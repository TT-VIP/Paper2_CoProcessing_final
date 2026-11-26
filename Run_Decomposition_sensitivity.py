"""Parameter sensitivity analysis on the EXACT saved benchmark instances.

The script reconstructs each saved instance from the original JSON's
'metadata/Parameters' and seed, verifies the saved baseline, and then
regenerates parameter-dependent data without resampling unrelated geography.
For waste generation density, kiln energy demands remain fixed; facility
capacities are fixed by default or may be regenerated from the generator.
Objective weights are changed in the per-run algorithm configuration.

Commands:
    python Run_Decomposition_sensitivity.py --dry-run
    python Run_Decomposition_sensitivity.py
    python Run_Decomposition_sensitivity.py --overwrite

One exported solution JSON per seed is written directly to each scenario
folder; logs are kept below that scenario's _logs/ directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import sys
import time
from collections.abc import Mapping
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict, fields, is_dataclass, replace
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any


#region EXPERIMENT DESIGN
# ============================================================================
# 1. EXPERIMENTAL DESIGN: CHANGE THESE SETTINGS
# ============================================================================

PROJECT_ROOT = Path(
    r"H:\Dissertation\Shanghai\Paper\Co-Processing\Git_Repo\Paper2_CoProcessing_final"
)
INSTANCE_FOLDER = "Instances_CaseStudy_V3"
SIZE_CLASS = "small"
REGIME = "balanced"
SEEDS = (7, 19, 37, 61, 89)

# Use the names of fields in Instances/instance_generator.py -> InstanceParameters.
# Also supports the algorithmic weights 'weight_env', 'weight_mon', and
# 'objective_weights' (a pair [weight_env, weight_mon]), as well as the
# generator input 'waste_gen_density'.
# Absolute 'budget_municipality' and 'budget_cem' are also supported.
PARAMETER_NAME = "moisture_reduction_factor_w"
PARAMETER_VARIATIONS = [[v, 0] for v in [i / 100 for i in range(0, 31, 5)]] + [[v, v - 0.3] for v in [i / 100 for i in range(35, 81, 5)]]
# [[v, v + 0.44] for v in [i / 100 for i in range(12, 40, 1)]]
# list(i/100000 for i in range(10,101,5))
# list(i/100 for i in range(0,110,5))
# [list(t) for t in zip(range(120,321,10), range(75,276,10))]
# list(range(0,201,10)) 
#[[v] for v in range(600,861,20)]


# For budget handling when PARAMETER_NAME is a budget-related generator input:
# 'generator': reproduce the generator's endogenous budget formulas.
#              Changing phi_max_w alters the municipal budget; changing the highest
#              c_invest_k can alter the cement investment budget.
# 'fixed_reference': freeze BOTH budgets at the original seed's baseline.
#                    This helps isolate cost/subsidy effects from changing budget levels.
# budget_mun influenced by: 
#   - budget_mun_availability           (direct)    generator
#   - phi_max_w                         (direct)    fixed_reference
#   - waste_gen_density                 (indirect)  fixed_reference
#   - high_moisture_share_total_network (indirect)
#   - Q_k_daily                         (indirect)  fixed_reference
#   - Q_s_class                         (indirect)
# budget_cem influenced by:
#   - budget_cem_availability           (direct)    generator
#   - c_k_invest                        (direct)    fixed_reference
#   - C_total                           (direct)
BUDGET_MODE = "fixed_reference"  # 'generator' | 'fixed_reference'

# For min and max bounds on the normalized objectives, there are two options:
# 'baseline': four normalization solves per seed, then hold their bounds fixed
#             across scenarios. Recommended for a controlled one-factor-at-a-time study.
# 'recompute': four fresh normalization solves per scenario/seed, as in the
#              original benchmark. The relative objective scaling may then change.
NORMALIZATION_MODE = "recompute"  # 'baseline' | 'recompute'

# For PARAMETER_NAME='waste_gen_density':
# 'fixed_reference': keep the original transfer/incineration/landfill
#                    capacities and kiln energy requirements; waste volumes and their
#                    dependent bounds change, with budgets following BUDGET_MODE.
#                    For a demand-only policy experiment, also use
#                    BUDGET_MODE='fixed_reference'. Values that exceed
#                    available disposal/transfer capacity raise a validation error.
# 'generator': regenerate the original generator's facility-capacity classes
#              to match the new demand. This is a joint demand/infrastructure scenario,
#              NOT a demand-only sensitivity. Kiln energy demands are still held fixed.
DENSITY_CAPACITY_MODE = "fixed_reference"  # 'fixed_reference' | 'generator'

# Identical to Run_Decomposition_benchmark_bigM.py, using analytical dual M.
ALGORITHM_CONFIG: dict[str, Any] = {
    "Verbose": True,
    "mp_normal_time_limit": 200,
    "mp_polish_time_limit": 600,
    "sp1_max_time": 60,
    "sp2_max_time": 60,
    "threads": 16,
    "lb_stall_trigger": 2,
    "mip_gap": 1e-4,
    "Xi": 1e-4,
    "max_iterations": 100,
    "sos1_cuts": False,
    "primal_dual_strenghtening": False,  # spelling in solver API
    "use_analytical_dual_bounds": True,
    "cutoff_bound_tolerance": 1e-3,
    "total_time_limit": 3630,
    "shutdown_buffer": 30,
    "weight_env": 1.0,
    "weight_mon": 1.0,
    "objective_scale": 100.0,
    "bound_cutoff": True,
}

INCLUDE_ZEROS = True
ZERO_TOLERANCE = 1e-8

# These parameters preserve the network's random realization when the same
# generator and seed are used. Exogenous structural/network changes are
# intentionally excluded: use a separate geographical-instance study for those.
ALLOWED_GENERATOR_PARAMETERS = frozenset({
    # Monetary costs and subsidy/budget policies
    "c_truck", 
    "c_land", 
    "c_inc", 
    "price_coal_f", 
    "c_preproc_w",
    "c_penalty", 
    "c_invest_k", 
    "phi_max_w",
    "budget_mun_availability", 
    "budget_cem_availability",
    # Emission factors
    "epsilon_truck", 
    "epsilon_land", 
    "epsilon_inc",
    "epsilon_kiln_w", 
    "epsilon_kiln_f",
    # Technical limits, fuel and waste characteristics
    "kappa_land", 
    "kappa_coproc", 
    "Q_k_daily", 
    "beta_f",
    "beta_w_nominal", 
    "moisture_reduction_factor_w",
    "alpha_c_daily_min", 
    "alpha_c_daily_max", 
    "alpha_c_daily_mode",
    "high_moisture_share_total_network", 
    "local_high_moisture_bounds_node",
    "waste_gen_density",
})
# Algorithm-level settings must be varied in the actual solver configuration,
# not merely on InstanceData. The paired option is convenient for weighted sums.
ALLOWED_CONFIGURATION_PARAMETERS = frozenset({
    "weight_env", "weight_mon", "objective_weights",
})
ABSOLUTE_BUDGET_PARAMETERS = frozenset({"budget_municipality", "budget_cem"})
DENSITY_PARAMETERS = frozenset({"waste_gen_density"})
WASTE_COMPOSITION_PARAMETERS = frozenset({
    "high_moisture_share_total_network", 
    "local_high_moisture_bounds_node",
    "waste_composition"
})
ENERGY_REQUIREMENT_PARAMETERS = frozenset({
    "alpha_c_daily_min", 
    "alpha_c_daily_max", 
    "alpha_c_daily_mode",
})

# These quantities must not change incidentally during a parameter sweep.
FIXED_NETWORK_FIELDS = (
    "G_coords", "S_coords", "I_coords", "L_coords", "C_coords",
    "TD_gs", "TD_si", "TD_sl", "TD_sc", "TD_si_avg",
    "Q_gen_total", "Q_s", "Q_i", "Q_l",
)

SUMMARY_FIELDS = (
    "timestamp_utc", "parameter", "scenario", "seed", "instance",
    "status", "termination_reason", "runtime_s", "iterations",
    "lower_bound", "upper_bound", "final_gap_proven", "source_json",
    "solution_json", "error",
)
#endregion EXPERIMENT DESIGN


#region IMPORTS
# ============================================================================
# 2. PARAMETER HANDLING AND CONSISTENCY CHECKS
# ============================================================================

def canonical(value: Any) -> Any:
    """Represent dataclass/JSON data identically (JSON stringifies dict keys)."""
    if is_dataclass(value) and not isinstance(value, type):
        return canonical(asdict(value))
    if isinstance(value, Mapping):
        return {str(k): canonical(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, range)):
        return [canonical(v) for v in value]
    return value


def format_number(number: float) -> str:
    if not math.isfinite(number):
        raise ValueError("Sensitivity values must be finite.")
    return f"{number:.12g}".replace("-", "m").replace(".", "p").replace("+", "")


def scenario_label(value: Any) -> str:
    """Examples: 150 -> '150'; [150,125] -> '150_125'."""
    if isinstance(value, (tuple, list)):
        return "_".join(scenario_label(v) for v in value)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Parameter variation must be numeric, got {value!r}.")
    return format_number(float(value))


def replace_numeric(original: Any, new_value: Any, parameter: str) -> Any:
    """Check the shape and preserve integer-valued generator parameters."""
    if isinstance(original, (tuple, list)):
        if not isinstance(new_value, (tuple, list)) or len(new_value) != len(original):
            raise ValueError(f"{parameter}: expected {len(original)} values.")
        return [replace_numeric(a, b, parameter) for a, b in zip(original, new_value)]
    if isinstance(original, bool) or not isinstance(original, (int, float)):
        raise TypeError(f"{parameter}: original field is not numeric.")
    if isinstance(new_value, bool) or not isinstance(new_value, (int, float)):
        raise TypeError(f"{parameter}: replacement must be numeric.")
    if not math.isfinite(float(new_value)):
        raise ValueError(f"{parameter}: replacement contains a non-finite number.")
    if isinstance(original, int):
        if not float(new_value).is_integer():
            raise ValueError(f"{parameter}: expected an integer; got {new_value}.")
        return int(new_value)
    return float(new_value)


def validate_numeric_range(name: str, value: Any) -> None:
    def flatten(v):
        if isinstance(v, (tuple, list)):
            for item in v:
                yield from flatten(item)
        else:
            yield float(v)

    values = list(flatten(value))
    strictly_positive = {
        "price_coal_f", "beta_f", "beta_w_nominal", "Q_k_daily",
        "alpha_c_daily_min", "alpha_c_daily_max", "alpha_c_daily_mode",
        "waste_gen_density",
    }
    if name in strictly_positive and any(v <= 0 for v in values):
        raise ValueError(f"{name} must be strictly positive.")
    if name not in {"epsilon_kiln_w", "epsilon_kiln_f"} and any(v < 0 for v in values):
        raise ValueError(f"{name}: negative values are unsupported in this study.")
    if name in {"kappa_land", "kappa_coproc", "high_moisture_share_total_network"}:
        if any(v > 1 for v in values):
            raise ValueError(f"{name} must not exceed 1.")
    if name == "kappa_coproc" and any(v >= 1 for v in values):
        raise ValueError("Analytical dual-bound derivation requires kappa_coproc < 1.")
    if name == "moisture_reduction_factor_w" and any(v >= 1 for v in values):
        raise ValueError("Moisture reduction factors must be strictly below 1.")
    if name == "local_high_moisture_bounds_node" and any(v > 1 for v in values):
        raise ValueError("Waste composition bounds must be <= 1.")


def validate_parameter_name() -> None:
    allowed = (ALLOWED_GENERATOR_PARAMETERS 
               | ABSOLUTE_BUDGET_PARAMETERS
               | ALLOWED_CONFIGURATION_PARAMETERS
               | WASTE_COMPOSITION_PARAMETERS)
    if PARAMETER_NAME not in allowed:
        raise ValueError(
            f"Unsupported PARAMETER_NAME={PARAMETER_NAME!r}. Choose from:\n"
            + ", ".join(sorted(allowed))
            + "\nFor derived parameters, use the generator's input name "
            "(e.g. price_coal_f instead of price_f, phi_max_w instead "
            "of phi_wh, Q_k_daily instead of Q_k)."
        )
    if BUDGET_MODE not in {"generator", "fixed_reference"}:
        raise ValueError("BUDGET_MODE must be 'generator' or 'fixed_reference'.")
    if NORMALIZATION_MODE not in {"baseline", "recompute"}:
        raise ValueError("NORMALIZATION_MODE must be 'baseline' or 'recompute'.")
    if DENSITY_CAPACITY_MODE not in {"fixed_reference", "generator"}:
        raise ValueError("DENSITY_CAPACITY_MODE must be 'fixed_reference' or 'generator'.")
    if (BUDGET_MODE == "fixed_reference" and PARAMETER_NAME in
            {"budget_mun_availability", "budget_cem_availability"}
            | ABSOLUTE_BUDGET_PARAMETERS):
        raise ValueError("Budget variations require BUDGET_MODE='generator'.")
    if not SEEDS or len(SEEDS) != len(set(SEEDS)):
        raise ValueError("SEEDS must be nonempty and unique.")
    if not PARAMETER_VARIATIONS:
        raise ValueError("PARAMETER_VARIATIONS is empty.")
    scenario_names = [scenario_label(value) for value in PARAMETER_VARIATIONS]
    if len(set(scenario_names)) != len(scenario_names):
        raise ValueError("Distinct variations would use the same scenario folder.")


def source_instance_path(root: Path, seed: int) -> Path:
    letter = {"small": "S", "medium": "M", "large": "L"}[SIZE_CLASS]
    name = f"TI_{letter}_{REGIME}_S{seed:03d}.json"
    return root / "Instances" / INSTANCE_FOLDER / SIZE_CLASS / REGIME / name


def read_reference(path: Path, seed: int, generator) -> tuple[Any, Any, dict, str]:
    """Check the actual saved JSON against a freshly reconstructed instance."""
    with path.open(encoding="utf-8") as file:
        source_json = json.load(file)
    metadata = source_json["metadata"]
    original_data = source_json["data"]
    declared = metadata["Parameters"]

    known_fields = {field.name for field in fields(generator.InstanceParameters)}
    unknown = set(declared) - known_fields
    if unknown:
        raise ValueError(f"Unexpected generator input fields in {path}: {sorted(unknown)}")

    inputs = generator.InstanceParameters(**deepcopy(declared))
    expected_name = path.stem
    if metadata.get("Seed") != seed or original_data.get("instance_name") != expected_name:
        raise ValueError(f"Instance name/seed metadata mismatch: {path}")

    with redirect_stdout(StringIO()):
        instance = generator.generate_instance(
            params=inputs,
            instance_name=expected_name,
            instance_size_class=SIZE_CLASS,
            instance_regime=REGIME,
            seed=seed,
        )

    reproduced = canonical(instance)
    differences = [name for name in set(original_data) | set(reproduced)
                   if original_data.get(name) != reproduced.get(name)]
    if differences:
        raise ValueError(
            f"The current Instances.instance_generator does NOT reproduce {path.name}.\n"
            f"Differing fields: {sorted(differences)}\n"
            "Use the exact benchmark generator version before sensitivity runs."
        )

    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    return inputs, instance, metadata, source_hash


def refresh_primal_bounds_after_density(instance) -> None:
    """Apply the generator's capacity/demand-dependent M_primal formulas.

    We restore the baseline kiln demands after regeneration to remove an
    unrelated RNG-stream effect. The M_dual derivation in the supplied
    instance generator depends on fuel/waste economics and distances, not
    on waste quantities or alpha_c; those bounds are regenerated already.
    """
    total_w = [sum(instance.Q_gw[g][w] for g in instance.G) for w in instance.W]
    instance.U_w = [
        min(total_w[w], sum(instance.Q_s), instance.Q_k_max * len(instance.C))
        for w in instance.W
    ]
    instance.M_primal["F4"] = {
        c: instance.alpha_c[c] * instance.kappa_coproc + 1
        for c in instance.C
    }
    instance.M_primal["F5"] = instance.Q_k_max + 1
    instance.M_primal["F6"] = {
        s: {w: float(min(total_w[w], instance.Q_s[s])) for w in instance.W}
        for s in instance.S
    }
    instance.M_primal["q_cf"] = {
        c: {
            f: instance.alpha_c[c] / instance.beta_f[f] + 1
            for f in instance.F
        } for c in instance.C
    }
    instance.M_primal["q_scw"] = {
        s: {
            c: {
                w: float(min(
                    instance.Q_s[s], instance.Q_k_max, total_w[w],
                    instance.kappa_coproc * instance.alpha_c[c] / instance.beta_w[w]
                )) + 1
                for w in instance.W
            } for c in instance.C
        } for s in instance.S
    }


def validate_objective_weights(config: Mapping[str, Any]) -> None:
    weights = (float(config["weight_env"]), float(config["weight_mon"]))
    if any(not math.isfinite(w) or w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError("Objective weights must be nonnegative with at least one positive.")


def scenario_algorithm_config(parameter: str, value: Any) -> dict[str, Any]:
    """Create fresh per-run config; never mutate the global benchmark config."""
    config = dict(ALGORITHM_CONFIG)
    if parameter == "objective_weights":
        original = [config["weight_env"], config["weight_mon"]]
        pair = replace_numeric(original, value, parameter)
        config["weight_env"], config["weight_mon"] = pair
    elif parameter in {"weight_env", "weight_mon"}:
        config[parameter] = replace_numeric(config[parameter], value, parameter)
    validate_objective_weights(config)
    return config


def build_variant(generator, inputs, baseline, parameter: str, value: Any, seed: int):
    """Regenerate generator-dependent values or vary the algorithm weights."""
    if parameter in ALLOWED_CONFIGURATION_PARAMETERS:
        modified = deepcopy(baseline)
        config = scenario_algorithm_config(parameter, value)
        if parameter == "objective_weights":
            replacement = [config["weight_env"], config["weight_mon"]]
        else:
            replacement = config[parameter]
        # Keep the instance's recorded weights consistent with the solver call.
        modified.weight_env = config["weight_env"]
        modified.weight_mon = config["weight_mon"]
        changed_fields = [
            f.name for f in fields(baseline)
            if canonical(getattr(baseline, f.name)) != canonical(getattr(modified, f.name))
        ]
        return modified, replacement, changed_fields

    if parameter in ABSOLUTE_BUDGET_PARAMETERS:
        replacement = replace_numeric(getattr(baseline, parameter), value, parameter)
        modified_inputs = inputs
    else:
        original = getattr(inputs, parameter)
        replacement = replace_numeric(original, value, parameter)
        modified_inputs = replace(inputs, **{parameter: replacement})
    validate_numeric_range(parameter, replacement)

    with redirect_stdout(StringIO()):
        modified = generator.generate_instance(
            params=modified_inputs,
            instance_name=baseline.instance_name,
            instance_size_class=SIZE_CLASS,
            instance_regime=REGIME,
            seed=seed,
        )

    # When an absolute budget is intentionally changed, override its derived
    # generator value; the dual-bound expressions do not depend on budgets.
    if parameter in ABSOLUTE_BUDGET_PARAMETERS:
        setattr(modified, parameter, replacement)

    if parameter in DENSITY_PARAMETERS:
        # Generator randomly upgrades capacities before sampling kiln energy
        # requirements, potentially changing alpha_c just because a different
        # number of upgrade draws was used. Preserve the baseline alpha_c.
        modified.alpha_c = deepcopy(baseline.alpha_c)
        if DENSITY_CAPACITY_MODE == "fixed_reference":
            modified.Q_s = deepcopy(baseline.Q_s)
            modified.Q_i = deepcopy(baseline.Q_i)
            modified.Q_l = deepcopy(baseline.Q_l)
        refresh_primal_bounds_after_density(modified)
        # In the original generator, this subsidy budget is endogenous to U_w.
        modified.budget_municipality = (
            inputs.budget_mun_availability
            * sum(modified.phi_max[w] * modified.U_w[w] for w in modified.W)
        )
        # Check the actual capacities and original kiln demands after freezing.
        with redirect_stdout(StringIO()):
            generator.validate_system_capacity(
                Q_gen_total=modified.Q_gen_total, Q_s=modified.Q_s,
                Q_i=modified.Q_i, Q_l=modified.Q_l, Q_k=modified.Q_k,
                C_total=modified.C_max, kappa_land=modified.kappa_land,
                kappa_coproc=modified.kappa_coproc,
                alpha_c=modified.alpha_c, beta_w=modified.beta_w,
            )

    if BUDGET_MODE == "fixed_reference":
        modified.budget_municipality = baseline.budget_municipality
        modified.budget_cem = baseline.budget_cem

    # Guard against accidental changes to the original network / other
    # random instance features. Intentional energy and waste changes are exempt.
    fixed_fields = list(FIXED_NETWORK_FIELDS)
    if parameter in DENSITY_PARAMETERS:
        # Demand changes by design. Generator capacity rescaling is optional.
        fixed_fields.remove("Q_gen_total")
        if DENSITY_CAPACITY_MODE == "generator":
            for field_name in ("Q_s", "Q_i", "Q_l"):
                fixed_fields.remove(field_name)
    if parameter not in ENERGY_REQUIREMENT_PARAMETERS:
        fixed_fields.append("alpha_c")
    if parameter not in WASTE_COMPOSITION_PARAMETERS | DENSITY_PARAMETERS:
        fixed_fields.append("Q_gw")
    changed_fixed = [name for name in fixed_fields
                     if canonical(getattr(modified, name)) != canonical(getattr(baseline, name))]
    if changed_fixed:
        raise ValueError(
            f"Changing {parameter} unexpectedly alters these frozen benchmark inputs: "
            f"{changed_fixed}. Use a separate structural/geographical study."
        )

    if any(not math.isfinite(float(v)) or v < 0 for v in modified.M_dual.values()):
        raise ValueError("Analytical M_dual contains invalid values.")
    changed_fields = [field.name for field in fields(baseline)
                      if canonical(getattr(baseline, field.name)) !=
                      canonical(getattr(modified, field.name))]
    return modified, replacement, changed_fields


def normalization_dict(instance) -> dict[str, float]:
    vals = {
        "emission_min": instance.Emission_min,
        "emission_max": instance.Emission_max,
        "cost_min": instance.Cost_min,
        "cost_max": instance.Cost_max,
    }
    if any(v is None or not math.isfinite(float(v)) for v in vals.values()):
        raise ValueError("Normalization did not provide four finite bounds.")
    if vals["emission_max"] <= vals["emission_min"] or vals["cost_max"] <= vals["cost_min"]:
        raise ValueError(f"Invalid normalization ranges: {vals}")
    return {k: float(v) for k, v in vals.items()}


def assign_normalization(instance, bounds: Mapping[str, float]) -> None:
    instance.Emission_min = bounds["emission_min"]
    instance.Emission_max = bounds["emission_max"]
    instance.Cost_min = bounds["cost_min"]
    instance.Cost_max = bounds["cost_max"]


def fingerprint(data: Mapping[str, Any]) -> str:
    raw = json.dumps(canonical(data), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def setup_logging(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
        handlers=[
            logging.FileHandler(path, mode="w", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def upsert_summary(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as file:
            saved = list(csv.DictReader(file))
    key = (str(row["scenario"]), str(row["seed"]))
    saved = [r for r in saved if (r["scenario"], str(r["seed"])) != key]
    saved.append(row)
    saved.sort(key=lambda r: (r["scenario"], int(r["seed"])))
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(saved)
    temporary.replace(path)


def summary_from_result(result: dict, base_row: dict) -> dict:
    recorded = result.get("result", {})
    return {
        **base_row,
        "status": recorded.get("status"),
        "termination_reason": recorded.get("termination_reason"),
        "runtime_s": recorded.get("total_solution_time"),
        "iterations": recorded.get("iterations"),
        "lower_bound": recorded.get("lower_bound"),
        "upper_bound": recorded.get("upper_bound"),
        "final_gap_proven": recorded.get("final_gap_proven"),
    }
#endregion IMPORTS


#region RUN EXPERIMENT
# ============================================================================
# 3. RUN THE EXPERIMENT
# ============================================================================

def run_study(*, project_root: Path, dry_run: bool, overwrite: bool) -> None:
    validate_parameter_name()
    paths = [source_instance_path(project_root, seed) for seed in SEEDS]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing frozen benchmark files:\n" + "\n".join(map(str, missing)))

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from Instances import instance_generator as generator  # type: ignore[import-not-found]

    print("Verifying source instances against the original generator...")
    references = {}
    for seed, path in zip(SEEDS, paths):
        inputs, baseline, metadata, source_hash = read_reference(path, seed, generator)
        references[seed] = (inputs, baseline, metadata, source_hash, path)
        print(f"  seed {seed:03d}: baseline reproduced exactly")

    scenarios = []
    for value in PARAMETER_VARIATIONS:
        label = scenario_label(value)
        for seed in SEEDS:
            inputs, baseline, metadata, source_hash, path = references[seed]
            modified, replacement, changed = build_variant(
                generator, inputs, baseline, PARAMETER_NAME, value, seed
            )
            algo_config = scenario_algorithm_config(PARAMETER_NAME, value)
            # All scenario generation and dependency checks happen BEFORE the
            # first expensive solve, including generator's capacity validation.
            scenarios.append({
                "seed": seed,
                "label": label,
                "source_path": path,
                "source_hash": source_hash,
                "baseline": baseline,
                "modified": modified,
                "value": replacement,
                "original_value": (
                    [ALGORITHM_CONFIG["weight_env"], ALGORITHM_CONFIG["weight_mon"]]
                    if PARAMETER_NAME == "objective_weights"
                    else ALGORITHM_CONFIG[PARAMETER_NAME]
                    if PARAMETER_NAME in ALLOWED_CONFIGURATION_PARAMETERS
                    else canonical(getattr(
                        baseline if PARAMETER_NAME in ABSOLUTE_BUDGET_PARAMETERS else inputs,
                        PARAMETER_NAME,
                    ))
                ),
                "algorithm_config": algo_config,
                "changed_fields": changed,
                "generator_version": metadata.get("Generator Version"),
            })

    target_root = project_root / "Solutions" / "sensitivity" / PARAMETER_NAME
    print(f"Parameter:       {PARAMETER_NAME}")
    print(f"Variations:      {len(PARAMETER_VARIATIONS)}")
    print(f"Seeds:           {SEEDS}")
    print(f"Runs:            {len(scenarios)}")
    print(f"Budget mode:     {BUDGET_MODE}")
    print(f"Normalization:   {NORMALIZATION_MODE}")
    if PARAMETER_NAME == "waste_gen_density":
        print(f"Density capacity mode: {DENSITY_CAPACITY_MODE}")
    print(f"Results:         {target_root}")
    for value in PARAMETER_VARIATIONS:
        s = next(s for s in scenarios if s["label"] == scenario_label(value))
        print(f"  {s['label']:19s} <- {value}, refreshed: {s['changed_fields']}")

    if dry_run:
        print("Dry run successful: all 5 benchmark baselines match and all scenarios validate.")
        print("No optimization performed; no output files written.")
        return

    # Defer Gurobi-dependent imports until all scenarios have been checked.
    from Yue_Decomposition_Algorithm.Decomposition_Algorithm import run_yue_decomposition
    from Yue_Decomposition_Algorithm.Normalization import determine_normalization_bounds
    from Yue_Decomposition_Algorithm.Bilevel_solution_export import (
        build_solution_dictionary, write_solution_json,
    )

    summary_path = target_root / "summary.csv"
    reference_normalizations: dict[int, dict[str, float]] = {}
    count = len(scenarios)

    for i, scenario in enumerate(scenarios, start=1):
        seed = scenario["seed"]
        label = scenario["label"]
        source_file = scenario["source_path"]
        scenario_dir = target_root / label
        destination = scenario_dir / source_file.name
        log_dir = scenario_dir / "_logs" / source_file.stem
        log_file = log_dir / f"{source_file.stem}.log"
        run_signature = fingerprint({
            "generator_version": scenario["generator_version"],
            "source_sha256": scenario["source_hash"],
            "parameter": PARAMETER_NAME,
            "value": scenario["value"],
            "budget_mode": BUDGET_MODE,
            "normalization_mode": NORMALIZATION_MODE,
            "density_capacity_mode": DENSITY_CAPACITY_MODE if PARAMETER_NAME in DENSITY_PARAMETERS else None,
            "algorithm_config": scenario["algorithm_config"],
        })

        base_row = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "parameter": PARAMETER_NAME,
            "scenario": label,
            "seed": seed,
            "instance": source_file.stem,
            "source_json": str(source_file),
            "solution_json": str(destination),
        }

        if destination.exists() and not overwrite:
            with destination.open(encoding="utf-8") as file:
                prior = json.load(file)
            prior_signature = prior.get("algorithm_config", {}).get("study_signature")
            if prior_signature != run_signature:
                raise RuntimeError(
                    f"Existing result does not match current settings: {destination}\n"
                    "Use --overwrite to replace, or use separate output folders."
                )
            print(f"[{i}/{count}] SKIP verified existing: {destination}")
            upsert_summary(summary_path, summary_from_result(prior, base_row))
            continue

        setup_logging(log_file)
        start = time.perf_counter()
        row = dict(base_row)
        logging.info("SENSITIVITY %d/%d | %s | seed %03d", i, count, label, seed)
        logging.info("Source benchmark: %s", source_file)
        logging.info("Original parameter: %s", scenario["original_value"])
        logging.info("Modified parameter: %s", scenario["value"])
        logging.info("Refreshed generator fields: %s", scenario["changed_fields"])
        logging.info("M_dual (recomputed): %s", scenario["modified"].M_dual)
        logging.info("M_primal (recomputed): %s", scenario["modified"].M_primal)
        logging.info("Municipal subsidy budget: %s", scenario["modified"].budget_municipality)
        logging.info("Cement investment budget: %s", scenario["modified"].budget_cem)
        logging.info("Normalization: %s | budget mode: %s", NORMALIZATION_MODE, BUDGET_MODE)
        if PARAMETER_NAME in DENSITY_PARAMETERS:
            logging.info("Density capacity mode: %s", DENSITY_CAPACITY_MODE)
        logging.info("Effective objective weights: env=%s, mon=%s",
                     scenario["algorithm_config"]["weight_env"],
                     scenario["algorithm_config"]["weight_mon"])

        try:
            if NORMALIZATION_MODE == "baseline":
                if seed not in reference_normalizations:
                    norm_instance = deepcopy(scenario["baseline"])
                    determine_normalization_bounds(norm_instance)
                    reference_normalizations[seed] = normalization_dict(norm_instance)
                bounds = reference_normalizations[seed]
            else:
                norm_instance = deepcopy(scenario["modified"])
                determine_normalization_bounds(norm_instance)
                bounds = normalization_dict(norm_instance)

            # The decomposition receives a fresh instance, not one modified
            # by the high-point relaxation/normalization solver.
            instance = deepcopy(scenario["modified"])
            assign_normalization(instance, bounds)
            logging.info("Normalization bounds: %s", bounds)
            decomp = run_yue_decomposition(
                **scenario["algorithm_config"],
                instance=instance,
                bigM_duals_unrestricted=None,
                solution_dir=log_dir,
            )

            export_config = {
                "study": "Sensitivity",
                "study_signature": run_signature,
                "instance_version": INSTANCE_FOLDER,
                "source_generator_version": scenario["generator_version"],
                "source_instance_sha256": scenario["source_hash"],
                "seed": seed,
                "parameter_name": PARAMETER_NAME,
                "parameter_original_value": scenario["original_value"],
                "parameter_new_value": canonical(scenario["value"]),
                "changed_generator_fields": scenario["changed_fields"],
                "budget_mode": BUDGET_MODE,
                "budget_mun": scenario["modified"].budget_municipality,
                "budget_cem": scenario["modified"].budget_cem,
                "normalization_mode": NORMALIZATION_MODE,
                "density_capacity_mode": DENSITY_CAPACITY_MODE if PARAMETER_NAME in DENSITY_PARAMETERS else None,
                "normalization_bounds": bounds,
                "effective_dual_bigM": deepcopy(instance.M_dual),
                "effective_primal_bigM": canonical(instance.M_primal),
                "complementarity_formulation": "Big-M",
                "bigM_duals_unrestricted": None,
                "analytical_dual_bound_margin": 1,
                "primal_dual_strengthening": None,
                **{k: v for k, v in scenario["algorithm_config"].items() if k != "Verbose"},
            }
            export = build_solution_dictionary(
                decomp_sol=decomp,
                instance=instance,
                method_tag="BigM-analytic",
                algorithm_config=export_config,
                include_zeros=INCLUDE_ZEROS,
                zero_tolerance=ZERO_TOLERANCE,
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".json.tmp")
            write_solution_json(solution=export, output_path=temporary)
            temporary.replace(destination)
            row = summary_from_result(export, base_row)
            logging.info("Solution written: %s", destination)
            logging.info("Solve + preprocessing wall time: %.2fs", time.perf_counter() - start)
        except Exception as exc:
            row.update({"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"})
            logging.exception("FAILED: %s", source_file.name)
        finally:
            upsert_summary(summary_path, row)
            logging.shutdown()

    print(f"Finished sensitivity study. Summary: {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Verify all scenario dependencies, no Gurobi.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite previously completed results.")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT,
                        help="Override root folder containing Instances and Solutions.")
    arguments = parser.parse_args()
    run_study(project_root=arguments.project_root, dry_run=arguments.dry_run,
              overwrite=arguments.overwrite)
#endregion RUN EXPERIMENT


if __name__ == "__main__":
    main()

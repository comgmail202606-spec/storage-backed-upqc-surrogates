"""Pre-registered Stage-2 screening matrix for the unified study."""

from __future__ import annotations

from dataclasses import dataclass


SCREEN_ARMS = ("B1", "B3", "B4", "M")
SCREEN_INIT_SEEDS = (17, 41)
FORMAL_INIT_SEEDS = (17, 41, 73, 101, 137)
SCREEN_TREATMENTS = (
    ("B1", "erm"), ("B3", "erm"), ("B4", "erm"), ("M", "group_dro")
)
ORTHOGONAL_ABLATIONS = (("M", "erm"), ("B4", "group_dro"))


@dataclass(frozen=True)
class RunSpec:
    name: str
    phase: str
    model_arm: str
    objective: str
    init_seed: int
    sample_seed: int
    physics_seed: int
    steps: int
    batch_size: int
    grad_accum_steps: int
    physics_scenarios: int
    physics_grid: int


def planned_runs(phase: str, *, include_b2: bool = False) -> list[RunSpec]:
    """Return a result-independent matrix with identical optimisation budgets."""
    if phase not in {"smoke", "screen", "formal", "ablation"}:
        raise ValueError(f"unknown suite phase: {phase!r}")
    treatments = SCREEN_TREATMENTS
    if include_b2:
        treatments = (*treatments, ("B2", "erm"))
    if phase == "smoke":
        steps, batch, accumulation, phys_scenarios, phys_grid = 2, 16, 1, 2, 5
        seeds = SCREEN_INIT_SEEDS[:1]
    elif phase == "screen":
        steps, batch, accumulation, phys_scenarios, phys_grid = \
            1500, 1024, 2, 8, 33
        seeds = SCREEN_INIT_SEEDS
    else:
        steps, batch, accumulation, phys_scenarios, phys_grid = \
            12000, 1024, 2, 12, 49
        seeds = FORMAL_INIT_SEEDS
        treatments = ORTHOGONAL_ABLATIONS if phase == "ablation" else \
            (*SCREEN_TREATMENTS, *ORTHOGONAL_ABLATIONS)
        if include_b2:
            treatments = (*treatments, ("B2", "erm"))
    return [
        RunSpec(
            name=f"{phase}_{model_arm.lower()}_{objective}_seed{seed}",
            phase=phase,
            model_arm=model_arm,
            objective=objective,
            init_seed=seed,
            sample_seed=1000 + seed,
            physics_seed=2000 + seed,
            steps=steps,
            batch_size=batch,
            grad_accum_steps=accumulation,
            physics_scenarios=phys_scenarios,
            physics_grid=phys_grid,
        )
        for model_arm, objective in treatments for seed in seeds
    ]

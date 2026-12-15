"""Humble lattice settings matched to the forward-walking local controller."""
from pathlib import Path


def lattice_parameters(package_share):
    return {
        'plugin': 'nav2_smac_planner/SmacPlannerLattice',
        'lattice_filepath': str(Path(package_share) / 'config/lattice_diff_4cm.json'),
        'tolerance': 0.0,
        'allow_unknown': True,
        'allow_reverse_expansion': False,
        'max_iterations': 500000,
        'max_on_approach_iterations': 1000,
        'max_planning_time': .35,
        'lookup_table_size': 10.0,
        # The rolling map changes with every scan. Never retain stale obstacle
        # heuristic costs across a dynamic obstacle's appearance/removal.
        'cache_obstacle_heuristic': False,
        'reverse_penalty': 2.0,
        'change_penalty': .10,
        'non_straight_penalty': 1.15,
        'cost_penalty': 2.0,
        'retrospective_penalty': 0.0,
        # Permit a short pivot before walking towards a rear goal.
        'rotation_penalty': 1.3,
        'analytic_expansion_ratio': 3.5,
        'analytic_expansion_max_length': 2.0,
        # Preserve collision-checked primitive poses and curvature for DWB.
        'smooth_path': False,
    }

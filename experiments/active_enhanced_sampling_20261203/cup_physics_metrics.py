"""Predeclared physical motion and geometry descriptors for cup replay."""

import numpy as np


ARM_JOINTS = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12)
LOW_MOTION_MRAD = 1.0
LIFT_METERS = 0.03
NEAR_TARGET_METERS = 0.05
OFF_TABLE_METERS = 0.10


def low_motion_fraction(joint, threshold_mrad=LOW_MOTION_MRAD):
    joint = np.asarray(joint, dtype=float)
    if joint.ndim != 2 or joint.shape[1] != 14 or len(joint) < 2 or not np.isfinite(joint).all():
        raise ValueError('Expected finite [physical steps + 1, 14] joint states')
    motion = np.sqrt(np.square(np.diff(joint[:, ARM_JOINTS], axis=0)).mean(axis=1))
    return float(np.mean(motion < threshold_mrad / 1000))


def failure_category(cup, coaster, success):
    cup = np.asarray(cup, dtype=float)
    coaster = np.asarray(coaster, dtype=float)
    if cup.shape != coaster.shape or cup.ndim != 2 or cup.shape[1] != 3 or not np.isfinite(cup - coaster).all():
        raise ValueError('Expected finite matched cup/coaster position trajectories')
    lift = float(np.max(cup[:, 2] - cup[0, 2]))
    horizontal = np.linalg.norm(cup[:, :2] - coaster[:, :2], axis=1)
    minimum_distance = float(horizontal.min())
    final_height = float(cup[-1, 2] - coaster[-1, 2])
    if success:
        stage, kind = 'complete', 'success'
    elif final_height < -OFF_TABLE_METERS:
        stage, kind = ('placement' if minimum_distance < NEAR_TARGET_METERS else 'transport'), 'off_table'
    elif lift < LIFT_METERS:
        stage, kind = 'grasp_lift', 'no_lift'
    elif minimum_distance >= NEAR_TARGET_METERS:
        stage, kind = 'transport', 'never_near_target'
    else:
        stage, kind = 'placement', 'near_target_not_success'
    return dict(stage=stage, type=kind, max_lift_m=lift,
                minimum_horizontal_distance_m=minimum_distance,
                final_height_relative_to_coaster_m=final_height)

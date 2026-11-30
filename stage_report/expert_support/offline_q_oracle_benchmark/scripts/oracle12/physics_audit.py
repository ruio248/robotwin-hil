"""Physical state snapshot used to verify deterministic anchor replay."""
import numpy as np
import sapien


def snapshot(env):
    objects = (env.left_shoe, env.right_shoe, env.shoe_box)
    poses, velocities = [], []
    for obj in objects:
        pose = obj.get_pose()
        poses.append(np.r_[pose.p, pose.q])
        dynamics = [c for c in obj.actor.get_components()
                    if isinstance(c, sapien.physx.PhysxRigidDynamicComponent)]
        assert len(dynamics) <= 1
        if dynamics:
            velocities.append(np.r_[dynamics[0].get_linear_velocity(),
                                      dynamics[0].get_angular_velocity()])
        else:
            velocities.append(np.zeros(6))
    robot_qpos = np.r_[env.robot.left_entity.get_qpos(), env.robot.right_entity.get_qpos()]
    robot_qvel = np.r_[env.robot.left_entity.get_qvel(), env.robot.right_entity.get_qvel()]
    return dict(object_pose=np.asarray(poses), object_velocity=np.asarray(velocities),
                robot_qpos=robot_qpos, robot_qvel=robot_qvel,
                task_step=int(env.take_action_cnt), task_stage=int(env.current_stage_id),
                step_limit=int(env.step_lim))


def verify(actual, expected, *, atol=1e-6):
    detail = {}
    for name in ('object_pose', 'object_velocity', 'robot_qpos', 'robot_qvel'):
        a, b = np.asarray(actual[name]), np.asarray(expected[name])
        assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), name
        error = float(np.max(np.abs(a-b)))
        detail[name + '_max_abs_error'] = error
        if error > atol:
            raise AssertionError(f'{name} replay mismatch: max_abs_error={error}')
    for name in ('task_step', 'task_stage', 'step_limit'):
        if int(actual[name]) != int(expected[name]):
            raise AssertionError(f'{name} replay mismatch: {actual[name]} != {expected[name]}')
    return detail

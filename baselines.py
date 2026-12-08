"""
baselines.py — hand-written driver for the sidewalk env (non-learned baseline)

    python evaluate.py --model heuristic --mode pivot --level all

Steers using two things only (no obstacle avoidance):
    heading  - the direction to the current waypoint (GPS + IMU)
    center   - where the sidewalk's center is in the camera row
Each step it aims at a blend of the two:
    waypoint roughly ahead (within ~34 deg) and sidewalk visible
        -> aim halfway between the waypoint and the sidewalk center
           (follows the path, smooths out GPS noise)
    waypoint far off to the side (usually a corner) or sidewalk not visible
        -> aim straight at the waypoint
Then the aim angle becomes a command:
    within ~14 deg -> forward; beyond ~52 deg -> sharp turn; otherwise gentle turn

Works on the 55-value observation of rover_bullet_env.py.
"""

import numpy as np

CAMERA_HFOV = np.radians(70.0)     # must match RoverBulletEnv.camera_hfov
CENTER_WEIGHT = 0.5                # how much the sidewalk center counts vs. the waypoint


def heuristic_policy(obs):
    bearing = np.arctan2(obs[53], obs[54])     # angle to the waypoint (radians, + = left)
    u, visible = obs[48], obs[51]              # sidewalk center in the image (+1 = left), visible flag

    target = bearing
    if visible and abs(bearing) < 0.6:
        # image position -> angle (inverse of the env's pinhole camera: u = tan(angle) / tan(hfov/2))
        center_angle = np.arctan(u * np.tan(CAMERA_HFOV / 2))
        target = (1 - CENTER_WEIGHT) * bearing + CENTER_WEIGHT * center_angle

    if abs(target) < 0.25:
        return 0                               # forward
    if abs(target) > 0.9:
        return 3 if target > 0 else 4          # left / right (sharp)
    return 1 if target > 0 else 2              # forward-left / forward-right (gentle)

import numpy as np

CAMERA_HFOV = np.radians(70.0)     
CENTER_WEIGHT = 0.5                


def heuristic_policy(obs):
    bearing = np.arctan2(obs[53], obs[54])     
    u, visible = obs[48], obs[51]              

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
"""
rover_bullet_env.py — PyBullet sidewalk navigation environment (Gymnasium)

The rover follows a list of GPS waypoints along a campus sidewalk network
(like the rover's Dijkstra planner output) while avoiding people, bikes,
scooters, posts and trees, and staying on the path.

World
    Sidewalks 1-2 m wide: a main route with 45/90 degree turns plus side
    branches, surrounded by grass. The rover starts on the main route and must
    reach each waypoint (route corners, then the goal) in order. Leaving the
    path ends the episode.

Objects (seen by the lidar)
    standing people, parked bikes, parked scooters  - static, on the path edge
    posts / sign poles                              - static, on or just off the edge
    trees                                           - static, on the grass beside paths
    pedestrians (0.8-1.4 m/s)                       - moving along paths
    scooter riders (2-4 m/s), cyclists (2.5-5 m/s)  - moving along paths
    Moving people and riders keep right, steer around parked objects and each
    other when there's room, and slow down or stop when there isn't. By default
    they ignore the rover entirely (avoiding them is the rover's job); set
    movers_avoid_rover=True to make them steer around / stop for it too.

Sticks (NOT seen by the lidar)
    Fallen sticks/branches lie on the path. They are below a 2D lidar's scan
    plane, so the rover just drives over them (they jolt it and can cause
    slip). Touching a stick is not a collision.

The rover: 14 in long x 6 in wide x 6 in tall (0.356 x 0.152 x 0.152 m,
wheels included), 5 cm ground clearance, lidar on top at 22 cm. Two builds:
    arc   -> 4 wheels, servo-steered front wheels (Ackermann), rear-wheel drive
             (like the current rover). left/right are tight forward arcs.
    pivot -> 2 drive wheels at the middle + ball casters front and back
             (differential drive). left/right turn in place.
A low-level controller tracks each command's (speed, turn rate): a speed loop on
the drive wheels, plus a turn-rate loop (pivot) or servo steering angle (arc).
(A 4-wheel skid-steer rover this long and narrow can't turn: side friction at
the far-apart axles beats the turning force across the narrow track.)

Observation per frame (55 values, all in [-1, 1]):
    [0:24]   object lidar, 24 bins (15 deg each), bin 0 = straight ahead,
             counter-clockwise; nearest object in the bin / max_range
    [24:48]  change in each object-lidar bin since the previous step
             (shows whether something is approaching)
    [48]     sidewalk center in the camera image: horizontal position of the
             center of the concrete along one image row (the row that sees the
             ground ~2 m ahead), -1 = right edge of the image, +1 = left edge.
             Objects between the camera and that row hide the concrete behind
             them (as in a real segmentation mask); the widest visible run counts.
             This is what the rover's segmentation already outputs:
             u = (W/2 - x_center_pixel) / (W/2)
    [49]     left edge of that sidewalk in the same image row, same units
             (+1 if the concrete runs past the left side of the image)
    [50]     right edge of that sidewalk in the same image row, same units
             (-1 if the concrete runs past the right side of the image)
             center = (left + right) / 2; left - right = how wide the sidewalk looks
    [51]     sidewalk visible: 1 if that row has any concrete, else 0 (then [48:51] = 0)
    [52]     distance to the current waypoint / 20 (clipped)
    [53]     sin(relative bearing to the current waypoint)
    [54]     cos(relative bearing to the current waypoint)

History (history=N, default 1): the observation is the last N of these 55-value
frames joined together, newest first (55 * N values). [0:55] is always the
current frame; [55:110] is the frame from 0.2 s ago, and so on. At the start
of an episode the first frame is repeated. On the rover: keep the last N
frames in a buffer and feed them in the same order.

Reward (per 0.2 s step):
    +1 per metre of progress toward the current waypoint
    +2 for reaching a corner waypoint, +10 for reaching the goal
    -10 for a collision, tipping over, or leaving the path (episode ends)
    -0.1 at most for being within 0.3 m of an object
    -0.05 at most for being within 0.1 m of the path edge
    -0.1 at most for traffic: a moving object within 3 m that will reach the
         rover in under 2 s at the current closing speed (scaled by how soon)
    -0.01 every step

Actions (Discrete(9)):
    0 forward, 1 forward-left, 2 forward-right, 3 left, 4 right,
    5 back-left, 6 back-right, 7 back, 8 stop

Uses plain `pybullet` only (NOT pybullet_envs, which pulls in the old `gym`).
"""

import bisect
import math

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pybullet as p
from pybullet_utils import bullet_client

ACTION_NAMES = ["forward", "forward_left", "forward_right", "left",
                "right", "back_left", "back_right", "back", "stop"]

# (speed v [m/s], curvature [1/m]); turn rate w = v * curvature
ARC_TABLE = [
    (0.75, 0.0),          # forward
    (0.40, 1 / 1.5),      # forward-left  (gentle arc, 1.5 m radius)
    (0.40, -1 / 1.5),     # forward-right
    (0.30, 1 / 0.8),      # left          (tight arc, 0.8 m radius)
    (0.30, -1 / 0.8),     # right
    (-0.25, 1 / 0.8),     # back-left
    (-0.25, -1 / 0.8),    # back-right
    (-0.50, 0.0),         # back
    (0.0, 0.0),           # stop
]
PIVOT_TURN_RATE = 1.2     # rad/s commanded for left/right in pivot mode

# curriculum level -> (min, max) for each setting
LEVELS = {
    # one straight, wide path, nothing on it
    0: {"width": (1.6, 3.0), "segments": (1, 2), "branches": (0, 0),
        "parked": (0, 0), "edge_posts": (0, 0), "roadside": (2, 5), "sticks": (0, 0),
        "pedestrians": (0, 0), "riders": (0, 0)},
    # turns and branches, parked bikes/scooters, standing people, sticks
    1: {"width": (1.2, 3.0), "segments": (2, 4), "branches": (0, 2),
        "parked": (2, 6), "edge_posts": (1, 3), "roadside": (4, 10), "sticks": (2, 6),
        "pedestrians": (0, 1), "riders": (0, 0)},
    # narrower paths, more clutter, a few pedestrians, maybe one rider
    2: {"width": (1.0, 3.0), "segments": (2, 5), "branches": (1, 3),
        "parked": (3, 6), "edge_posts": (1, 4), "roadside": (4, 10), "sticks": (3, 8),
        "pedestrians": (1, 3), "riders": (0, 1)},
    # busy walkway: pedestrians plus scooter riders and cyclists
    3: {"width": (1.0, 3.0), "segments": (2, 6), "branches": (1, 3),
        "parked": (4, 7), "edge_posts": (2, 4), "roadside": (4, 10), "sticks": (4, 10),
        "pedestrians": (2, 4), "riders": (1, 3)},
}

# Object shapes as vertical cylinders in the object's frame (x = forward):
# list of (x, y, radius, height). The lidar sees each cylinder.
SHAPES = {
    "person":        [(0.0, 0.0, 0.22, 1.70)],
    "scooter":       [(-0.40, 0.0, 0.09, 0.45), (0.0, 0.0, 0.09, 0.30),
                      (0.40, 0.0, 0.09, 1.10)],                      # rear wheel, deck, stem
    "bike":          [(-0.70, 0.0, 0.12, 0.70), (-0.25, 0.0, 0.10, 0.90),
                      (0.25, 0.0, 0.10, 0.90), (0.70, 0.0, 0.12, 0.95)],
}
SHAPES["scooter_rider"] = SHAPES["scooter"] + [(0.0, 0.0, 0.24, 1.70)]
SHAPES["bike_rider"] = SHAPES["bike"] + [(-0.10, 0.0, 0.26, 1.70)]

COLORS = {
    "person": [0.55, 0.35, 0.75, 1], "pedestrian": [0.55, 0.35, 0.75, 1],
    "scooter": [0.10, 0.65, 0.65, 1], "scooter_rider": [0.10, 0.65, 0.65, 1],
    "bike": [0.85, 0.20, 0.20, 1], "bike_rider": [0.85, 0.20, 0.20, 1],
    "post": [0.25, 0.25, 0.28, 1], "tree": [0.20, 0.45, 0.20, 1],
    "stick": [0.45, 0.30, 0.15, 1],
}

# moving object kinds: shape, speed range (m/s), lateral speed, accel, brake
MOVER_SPECS = {
    "pedestrian":    dict(shape="person",        speed=(0.8, 1.4), lat=0.5, acc=1.0, brake=2.5),
    "scooter_rider": dict(shape="scooter_rider", speed=(1.5, 4.0), lat=0.8, acc=1.5, brake=3.0),
    "bike_rider":    dict(shape="bike_rider",    speed=(2.0, 5.0), lat=1.0, acc=1.5, brake=3.0),
}


def action_to_vw(action, mode):
    v, curvature = ARC_TABLE[action]
    if mode == "pivot" and action in (3, 4):
        return 0.0, PIVOT_TURN_RATE if action == 3 else -PIVOT_TURN_RATE
    return v, v * curvature


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def shape_extent(shape):
    """Half-length (along x) and half-width (along y) of a cylinder list."""
    arr = np.array(shape)
    hl = float(np.max(np.abs(arr[:, 0]) + arr[:, 2]))
    hw = float(np.max(np.abs(arr[:, 1]) + arr[:, 2]))
    return hl, hw


# ============================================================================ paths
class Path:
    """A sidewalk centerline polyline with a width per segment."""

    BLEND = 0.6   # m around each corner over which the heading is blended

    def __init__(self, pts, widths):
        self.pts = np.asarray(pts, float)
        self.widths = np.asarray(widths, float)
        seg = np.diff(self.pts, axis=0)
        self.seglen = np.linalg.norm(seg, axis=1)
        self.u = seg / self.seglen[:, None]
        self.cum = np.concatenate([[0.0], np.cumsum(self.seglen)])
        self.total = float(self.cum[-1])
        # plain-Python copies: frame() runs for every moving object every physics tick
        self._p = [tuple(map(float, q)) for q in self.pts]
        self._u = [tuple(map(float, q)) for q in self.u]
        self._c = [float(c) for c in self.cum]
        self._hw = [float(w) / 2 for w in self.widths]

    def frame(self, s):
        """Centerline point, unit tangent (blended at corners), half-width at arc length s."""
        s = min(max(float(s), 0.0), self.total)
        i = min(max(bisect.bisect_right(self._c, s) - 1, 0), len(self._u) - 1)
        ux, uy = self._u[i]
        into = s - self._c[i]
        px, py = self._p[i][0] + into * ux, self._p[i][1] + into * uy
        tx, ty, hw = ux, uy, self._hw[i]
        c = self.BLEND
        if i > 0 and into < c:                                   # just after corner i
            a = 0.5 + 0.5 * into / c
            vx, vy = self._u[i - 1]
            tx, ty = (1 - a) * vx + a * ux, (1 - a) * vy + a * uy
            hw = min(hw, self._hw[i - 1])
        elif i < len(self._u) - 1 and self._c[i + 1] - s < c:    # just before corner i+1
            a = 0.5 + 0.5 * (self._c[i + 1] - s) / c
            vx, vy = self._u[i + 1]
            tx, ty = a * ux + (1 - a) * vx, a * uy + (1 - a) * vy
            hw = min(hw, self._hw[i + 1])
        n = math.hypot(tx, ty)
        return np.array([px, py]), np.array([tx / n, ty / n]), hw

    def place(self, s, d):
        """World position at arc length s, lateral offset d (positive = left)."""
        point, t, _ = self.frame(s)
        return point + d * np.array([-t[1], t[0]]), math.atan2(t[1], t[0])

    def project(self, q):
        """Nearest centerline point to q: (s, signed lateral offset, distance)."""
        best = (0.0, 0.0, np.inf)
        for i in range(len(self.seglen)):
            v = q - self.pts[i]
            tt = float(np.clip(v @ self.u[i], 0.0, self.seglen[i]))
            r = v - tt * self.u[i]
            dist = float(np.linalg.norm(r))
            if dist < best[2]:
                side = self.u[i][0] * r[1] - self.u[i][1] * r[0]
                best = (self.cum[i] + tt, float(np.sign(side) * dist), dist)
        return best


def segment_distance(points, a, b):
    """Distance from each point (N, 2) to segment a-b."""
    ab = b - a
    t = np.clip(((points - a) @ ab) / max(ab @ ab, 1e-9), 0.0, 1.0)
    return np.linalg.norm(points - (a + t[:, None] * ab), axis=1)


# ============================================================================ env
class RoverBulletEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 5}

    def __init__(self, mode="pivot", level=0, noise=True, render_mode=None,
                 world_size=30.0, n_bins=24, rays_per_bin=15,
                 max_range=6.0, max_steps=300, lidar_backend="analytic",
                 movers_avoid_rover=False, history=1):
        assert mode in ("arc", "pivot"), "mode must be 'arc' or 'pivot'"
        assert level in LEVELS, f"level must be one of {list(LEVELS)}"
        assert lidar_backend in ("analytic", "bullet")
        self.mode = mode
        self.level = level
        self.noise = noise
        self.render_mode = render_mode
        self.lidar_backend = lidar_backend
        # False: people and riders don't notice the rover (they still keep right and
        # avoid parked objects and each other). True: they also steer around / stop for it.
        self.movers_avoid_rover = movers_avoid_rover
        # number of observations stacked together, newest first (1 = just the current one)
        self.history = int(history)

        # ---------------- rover geometry (edit to match your rover) ----------
        # overall size, wheels included: 14 in long x 6 in wide x 6 in tall
        self.length, self.width, self.height = 0.356, 0.152, 0.152
        self.wheel_r = 0.05                       # wheel radius (m) = ground clearance under the chassis
        self.wheel_w = 0.03                       # wheel width (m)
        self.wheel_x = self.length / 2 - self.wheel_r          # front/rear axles flush with the ends
        self.track = self.width - self.wheel_w                 # left-right wheel spacing (center to center)
        self.chassis_half = [self.length / 2,                  # half length
                             self.track / 2 - self.wheel_w / 2 - 0.005,   # body fits between the wheels
                             (self.height - self.wheel_r) / 2]            # top of body at overall height
        self.chassis_mass = 1.5                   # kg
        self.com_drop = 0.03                      # battery low in the body: CoM 3 cm below the body center
        self.wheel_mass = 0.1                     # kg
        self.max_wheel_force = 3.0                # N*m motor torque limit per wheel
        # arc rover: servo-steered front wheels (Ackermann), rear-wheel drive
        self.wheelbase = 2 * self.wheel_x
        self.max_steer = np.radians(35)           # servo limit
        self.steer_speed = 7.0                    # rad/s (a typical hobby servo: 60 deg in ~0.15 s)
        self.steer_force = 2.0                    # N*m
        # pivot rover: 2 drive wheels at the middle, ball casters front and back
        self.caster_r = 0.025
        self.caster_friction = 0.02
        self.wheel_friction = 1.0
        self.ground_friction = 1.0
        # low-level PI controller that makes the rover track the commanded (v, w),
        # like a wheel-encoder / IMU yaw-rate loop on the real rover
        self.kp_v, self.ki_v = 1.0, 2.0
        self.kp_w, self.ki_w = 1.5, 4.0
        self.max_turn_boost = 4.0
        self.robot_r = 0.2            # circle around the rover's footprint (corners reach 0.19 m)

        # ---------------- world -----------------------------------------------
        self.W = world_size
        self.grid_res = 0.05          # path mask resolution (m)
        self.segment_len_range = (5.0, 10.0)
        self.branch_len_range = (3.0, 8.0)
        self.waypoint_r = 0.6         # reach radius for intermediate waypoints
        self.goal_r = 0.6             # reach radius for the final waypoint
        self.goal_dist_range = (5.0, 15.0)   # along the route
        self.min_passable = 0.75      # parked objects always leave this much path width
        self.stick_len_range = (0.2, 0.8)
        self.stick_r_range = (0.005, 0.0125)  # twigs 1-2.5 cm thick (thicker branches: camera's job)

        # ---------------- timing ----------------------------------------------
        self.dt = 0.2                 # policy step: 5 Hz
        self.sim_hz = 60              # physics rate
        self.substeps = int(round(self.dt * self.sim_hz))
        self.max_steps = max_steps

        # ---------------- sensors ---------------------------------------------
        self.n_bins = n_bins
        self.rays_per_bin = rays_per_bin
        self.max_range = max_range
        self.lidar_height = 0.22      # mounted on top of the 0.15 m tall body
        self.lidar_start = 0.05
        self.ray_offsets = self._ray_offsets(n_bins * rays_per_bin)
        # sidewalk-center camera: the image row that sees the ground this far ahead
        self.camera_hfov = np.radians(70.0)
        # both sidewalk edges must fit in the row: at 70 deg the row 2 m ahead spans
        # 2.8 m of ground (a 1 m row spans only 1.4 m and saturates on 2 m paths)
        self.center_lookahead = 2.0   # m
        self.center_step = 0.01       # m between sampled "pixels" along that row
        # reward only (not observed): distance to the path edge, from 24 short rays
        self.edge_offsets = self._ray_offsets(n_bins)
        self.edge_step = 0.02
        self.edge_check_range = 1.0

        # ---------------- noise -----------------------------------------------
        self.gps_std = 0.5
        self.heading_std = np.deg2rad(3.0)
        self.lidar_std = 0.02
        self.center_std = 0.03        # sidewalk-center pixel jitter (fraction of half image width)
        self.center_dropout = 0.02    # chance a frame's segmentation finds no sidewalk

        # ---------------- reward ----------------------------------------------
        self.progress_scale = 1.0
        self.waypoint_bonus = 2.0
        self.goal_bonus = 10.0
        self.collision_penalty = -10.0
        self.off_path_penalty = -10.0
        self.time_penalty = -0.01
        self.proximity_threshold = 0.5     # m of clearance from objects
        self.proximity_scale = -0.1
        self.edge_threshold = 0.1          # m of clearance from the path edge
        self.edge_scale = -0.05
        # traffic: penalize letting a moving object close in, before it's too late to react
        self.traffic_range = 3.0           # only objects this close (m, edge to edge) count
        self.traffic_ttc = 2.0             # s: penalty grows as time-to-contact drops below this
        self.traffic_scale = -0.1          # per step at time-to-contact 0

        self.frame_dim = 2 * n_bins + 4 + 3   # lidar, lidar change, sidewalk (center, left, right, visible), waypoint
        self.action_space = spaces.Discrete(8)
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(self.frame_dim * self.history,),
                                            dtype=np.float32)

        self.bc = bullet_client.BulletClient(connection_mode=p.DIRECT)
        self.rover = None
        self.paths = []
        self.statics, self.movers, self.sticks = [], [], []
        self.waypoints = np.zeros((0, 2))
        self.wp_idx = 0
        self._fig = None

    def _ray_offsets(self, n):
        # bin i is centered on angle i * (2*pi / n_bins), so bin 0 points straight ahead
        return (np.arange(n) + 0.5) / n * 2 * np.pi - np.pi / self.n_bins

    # ------------------------------------------------------------------ setters
    def set_level(self, level):
        self.level = int(level)

    def set_noise(self, noise):
        self.noise = bool(noise)

    def _rng(self, key):
        lo, hi = LEVELS[self.level][key]
        return lo, hi

    def _count(self, key):
        lo, hi = self._rng(key)
        return int(self.np_random.integers(lo, hi + 1)) if hi > 0 else 0

    # ================================================================== world gen
    def _in_bounds(self, q, margin=2.0):
        return np.all(q > margin) and np.all(q < self.W - margin)

    def _generate_paths(self):
            lo, hi = self._rng("width")
            n_seg = self._count("segments")
            for attempt in range(1000):
                # long routes rarely fit in the world: after every 200 failed tries, use one segment fewer
                if attempt > 0 and attempt % 200 == 0 and n_seg > 2:
                    n_seg -= 1
                pts = [self.np_random.uniform(5.0, self.W - 5.0, size=2)]
                heading = self.np_random.integers(0, 8) * np.pi / 4
                ok = True
                for k in range(n_seg):
                    if k > 0:   # turn: mostly 90 deg, sometimes 45 deg
                        turn = self.np_random.choice([np.pi / 2, np.pi / 4], p=[0.7, 0.3])
                        heading += turn * self.np_random.choice([-1, 1])
                    length = (self.np_random.uniform(18.0, 24.0) if n_seg == 1
                            else self.np_random.uniform(*self.segment_len_range))
                    nxt = pts[-1] + length * np.array([np.cos(heading), np.sin(heading)])
                    if not self._in_bounds(nxt):
                        ok = False
                        break
                    # don't let the route come back near itself
                    for j in range(len(pts) - 2):
                        if np.min(segment_distance(np.linspace(pts[-1], nxt, 20), pts[j], pts[j + 1])) < 3.0:
                            ok = False
                    if not ok:
                        break
                    pts.append(nxt)
                if ok:
                    break
            else:
                raise RuntimeError("could not generate a sidewalk route")
            widths = self.np_random.uniform(lo, hi, size=len(pts) - 1)
            main = Path(pts, widths)
            self.paths = [main]

            
            for _ in range(self._count("branches")):
                for _ in range(30):
                    s = self.np_random.uniform(1.5, main.total - 1.5)
                    if np.min(np.abs(main.cum[1:-1] - s), initial=np.inf) < 1.5:
                        continue
                    base, t, _ = main.frame(s)
                    side = self.np_random.choice([-1, 1])
                    direction = side * np.array([-t[1], t[0]])
                    length = self.np_random.uniform(*self.branch_len_range)
                    end = base + length * direction
                    if not self._in_bounds(end):
                        continue
                    # check the branch (beyond where it leaves the main path) stays clear of other paths
                    probe = np.linspace(base + 2.5 * direction, end, 20)
                    if any(np.min(segment_distance(probe, q.pts[j], q.pts[j + 1])) < 2.0
                        for q in self.paths for j in range(len(q.pts) - 1)):
                        continue
                    self.paths.append(Path([base, end], [self.np_random.uniform(lo, hi)]))
                    break

    def _rasterize(self):
        """Boolean grid: True where the ground is path (concrete)."""
        n = int(round(self.W / self.grid_res))
        self.mask = np.zeros((n, n), dtype=bool)
        for path in self.paths:
            for j in range(len(path.seglen)):
                a, b, hw = path.pts[j], path.pts[j + 1], path.widths[j] / 2
                lo = np.floor((np.minimum(a, b) - hw) / self.grid_res).astype(int).clip(0, n - 1)
                hi = np.ceil((np.maximum(a, b) + hw) / self.grid_res).astype(int).clip(0, n - 1)
                xs = (np.arange(lo[0], hi[0] + 1) + 0.5) * self.grid_res
                ys = (np.arange(lo[1], hi[1] + 1) + 0.5) * self.grid_res
                gx, gy = np.meshgrid(xs, ys, indexing="ij")
                pts = np.stack([gx.ravel(), gy.ravel()], 1)
                inside = segment_distance(pts, a, b) <= hw
                self.mask[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1] |= inside.reshape(gx.shape)

    def on_path(self, q):
        q = np.atleast_2d(q)
        idx = np.floor(q / self.grid_res).astype(int)
        n = self.mask.shape[0]
        valid = np.all((idx >= 0) & (idx < n), axis=1)
        out = np.zeros(len(q), dtype=bool)
        out[valid] = self.mask[idx[valid, 0], idx[valid, 1]]
        return out

    # ---------------------------------------------------------------- objects
    def _make_obj(self, kind, shape, pos, yaw, path_k=None, s=None, d=None):
        hl, hw = shape_extent(shape)
        return dict(kind=kind, shape=np.array(shape, float), pos=np.array(pos, float),
                    yaw=float(yaw), path=path_k, s=s, d=d, hl=hl, hw=hw, body=None)

    @staticmethod
    def _obj_circles(o):
        """World-frame circles (x, y, r) of an object."""
        c, s = np.cos(o["yaw"]), np.sin(o["yaw"])
        sh = o["shape"]
        x = o["pos"][0] + c * sh[:, 0] - s * sh[:, 1]
        y = o["pos"][1] + s * sh[:, 0] + c * sh[:, 1]
        return np.stack([x, y, sh[:, 2]], 1)

    def _circles_clear(self, circles, margin=0.15, skip=None):
        """True if circles don't overlap any existing static/moving object."""
        for o in self.statics + self.movers:
            if o is skip:
                continue
            oc = self._obj_circles(o)
            d = np.linalg.norm(circles[:, None, :2] - oc[None, :, :2], axis=2)
            if np.any(d < circles[:, None, 2] + oc[None, :, 2] + margin):
                return False
        return True

    def _away_from_route_points(self, circles, dist):
        pts = np.vstack([self.start[None], self.waypoints])
        d = np.linalg.norm(circles[:, None, :2] - pts[None], axis=2) - circles[:, None, 2]
        return np.all(d > dist)

    def _place_parked(self):
        """Standing people and parked bikes/scooters along the path edges."""
        n = self._count("parked")
        for _ in range(n):
            for _ in range(40):
                k = int(self.np_random.integers(len(self.paths)))
                path = self.paths[k]
                kind = self.np_random.choice(["person", "bike", "scooter"], p=[0.4, 0.3, 0.3])
                shape = SHAPES[kind]
                hl, hw = shape_extent(shape)
                s = self.np_random.uniform(hl + 0.3, path.total - hl - 0.3)
                if np.min(np.abs(path.cum[1:-1] - s), initial=np.inf) < hl + 1.0:
                    continue          # keep long objects off corners
                _, t, half = path.frame(s)
                if 2 * half - 2 * hw - 0.05 < self.min_passable:
                    continue          # path too narrow to park here and stay passable
                side = self.np_random.choice([-1, 1])
                d = side * (half - hw - 0.05)
                pos, yaw = path.place(s, d)
                yaw += self.np_random.normal(0, np.radians(8)) + (np.pi if self.np_random.random() < 0.5 else 0)
                o = self._make_obj(kind, shape, pos, yaw, k, s, d)
                circles = self._obj_circles(o)
                # objects on opposite sides at the same spot could block the path
                if not self._circles_clear(circles, margin=self.min_passable):
                    continue
                if not self._away_from_route_points(circles, 1.0):
                    continue
                if not np.all(self.on_path(circles[:, :2])):
                    continue
                self.statics.append(o)
                break

    def _place_edge_posts(self):
        """Sign poles / lamp posts right at the path edge (half on, half off)."""
        for _ in range(self._count("edge_posts")):
            for _ in range(40):
                k = int(self.np_random.integers(len(self.paths)))
                path = self.paths[k]
                s = self.np_random.uniform(0.5, path.total - 0.5)
                _, t, half = path.frame(s)
                r = self.np_random.uniform(0.04, 0.08)
                d = self.np_random.choice([-1, 1]) * (half - r * 0.5)
                if 2 * half - r * 1.5 < self.min_passable + 0.1:
                    continue
                pos, _ = path.place(s, d)
                o = self._make_obj("post", [(0.0, 0.0, r, 2.5)], pos, 0.0, k, s, d)
                c = self._obj_circles(o)
                if self._circles_clear(c, margin=self.min_passable) and self._away_from_route_points(c, 1.0):
                    self.statics.append(o)
                    break

    def _place_roadside(self):
        """Trees and posts on the grass beside the paths (lidar clutter)."""
        for _ in range(self._count("roadside")):
            for _ in range(40):
                path = self.paths[int(self.np_random.integers(len(self.paths)))]
                s = self.np_random.uniform(0.0, path.total)
                _, _, half = path.frame(s)
                tree = self.np_random.random() < 0.5
                r = self.np_random.uniform(0.2, 0.45) if tree else self.np_random.uniform(0.04, 0.08)
                d = self.np_random.choice([-1, 1]) * (half + r + self.np_random.uniform(0.15, 1.5))
                pos, _ = path.place(s, d)
                o = self._make_obj("tree" if tree else "post",
                                   [(0.0, 0.0, r, 3.0 if tree else 2.5)], pos, 0.0)
                ring = pos + r * np.stack([np.cos(np.linspace(0, 2 * np.pi, 12)),
                                           np.sin(np.linspace(0, 2 * np.pi, 12))], 1)
                if (np.any(self.on_path(np.vstack([ring, pos[None]])))
                        or not self._in_bounds(pos, 0.5)
                        or not self._circles_clear(self._obj_circles(o), margin=0.2)):
                    continue
                self.statics.append(o)
                break

    def _place_sticks(self):
        self.sticks = []
        for _ in range(self._count("sticks")):
            for _ in range(30):
                path = self.paths[int(self.np_random.integers(len(self.paths)))]
                s = self.np_random.uniform(0.0, path.total)
                _, _, half = path.frame(s)
                pos, _ = path.place(s, self.np_random.uniform(-half * 0.8, half * 0.8))
                if np.linalg.norm(pos - self.start) < 0.8:
                    continue
                self.sticks.append(dict(pos=pos, yaw=self.np_random.uniform(-np.pi, np.pi),
                                        length=self.np_random.uniform(*self.stick_len_range),
                                        r=self.np_random.uniform(*self.stick_r_range), body=None))
                break

    def _spawn_movers(self):
        self.movers = []
        kinds = (["pedestrian"] * self._count("pedestrians")
                 + list(self.np_random.choice(["scooter_rider", "bike_rider"], size=self._count("riders"))))
        for kind in kinds:
            spec = MOVER_SPECS[kind]
            shape = SHAPES[spec["shape"]]
            for _ in range(50):
                k = int(self.np_random.integers(len(self.paths)))
                path = self.paths[k]
                hl, hw = shape_extent(shape)
                if path.total < 2 * hl + 1.0:
                    continue
                s = self.np_random.uniform(hl + 0.3, path.total - hl - 0.3)
                direction = self.np_random.choice([-1, 1])
                _, _, half = path.frame(s)
                d = self._lane(half, hw, direction)
                pos, yaw = path.place(s, d)
                if np.linalg.norm(pos - self.start) < 4.0:
                    continue
                o = self._make_obj(kind, shape, pos, yaw if direction > 0 else yaw + np.pi, k, s, d)
                if not self._circles_clear(self._obj_circles(o), margin=0.3):
                    continue
                v_des = self.np_random.uniform(*spec["speed"])
                o.update(dir=int(direction), speed=v_des, v_des=v_des, target_v=v_des,
                         target_d=d, spec=spec)
                self.movers.append(o)
                break

    @staticmethod
    def _lane(half, hw, direction):
        """Keep-right lateral offset (positive = left of the path's direction)."""
        room = max(half - hw - 0.1, 0.0)
        return -direction * min(room, half / 2)

    def _generate_world(self):
        self.statics, self.movers, self.sticks = [], [], []
        self._generate_paths()
        self._rasterize()
        main = self.paths[0]

        # start and goal along the main route; waypoints = corners in between, then the goal
        lo, hi = self.goal_dist_range
        s0 = self.np_random.uniform(1.0, max(1.0, main.total - lo - 0.5))
        sg = s0 + self.np_random.uniform(lo, min(hi, main.total - 0.5 - s0))
        corners = [main.pts[i] for i in range(1, len(main.pts) - 1) if s0 + 0.5 < main.cum[i] < sg - 0.5]
        self.start, t0, _ = main.frame(s0)
        self.start_yaw = np.arctan2(t0[1], t0[0]) + self.np_random.uniform(-np.radians(30), np.radians(30))
        goal, _, _ = main.frame(sg)
        self.waypoints = np.array(corners + [goal]).reshape(-1, 2)
        self.route_len = sg - s0

        self._place_parked()
        self._place_edge_posts()
        self._place_roadside()
        self._place_sticks()
        self._spawn_movers()

    # ================================================================== bullet scene
    def _make_body(self, o):
        sh = o["shape"]
        n = len(sh)
        col = self.bc.createCollisionShapeArray(
            [p.GEOM_CYLINDER] * n, radii=sh[:, 2].tolist(), lengths=sh[:, 3].tolist(),
            collisionFramePositions=[[x, y, h / 2] for x, y, _, h in sh])
        vis = self.bc.createVisualShapeArray(
            [p.GEOM_CYLINDER] * n, radii=sh[:, 2].tolist(), lengths=sh[:, 3].tolist(),
            visualFramePositions=[[x, y, h / 2] for x, y, _, h in sh],
            rgbaColors=[COLORS[o["kind"]]] * n)
        o["body"] = self.bc.createMultiBody(
            0, col, vis, [o["pos"][0], o["pos"][1], 0.0],
            self.bc.getQuaternionFromEuler([0, 0, o["yaw"]]))

    def _build_world(self):
        bc = self.bc
        bc.resetSimulation()
        bc.setGravity(0, 0, -9.81)
        bc.setTimeStep(1.0 / self.sim_hz)
        # pyramid friction (cone off) behaves much better for skid-steer turning
        bc.setPhysicsEngineParameter(enableConeFriction=0, numSolverIterations=50)

        ground_col = bc.createCollisionShape(p.GEOM_PLANE)
        ground_vis = bc.createVisualShape(p.GEOM_BOX, halfExtents=[self.W, self.W, 0.001],
                                          rgbaColor=[0.45, 0.65, 0.35, 1],
                                          visualFramePosition=[self.W / 2, self.W / 2, -0.001])
        self.ground = bc.createMultiBody(0, ground_col, ground_vis)
        bc.changeDynamics(self.ground, -1, lateralFriction=self.ground_friction)

        # concrete paths: visual only (staying on them is checked against the path mask)
        concrete = [0.78, 0.78, 0.76, 1]
        for path in self.paths:
            for j in range(len(path.seglen)):
                a, b, hw = path.pts[j], path.pts[j + 1], path.widths[j] / 2
                mid, yaw = (a + b) / 2, np.arctan2(*(b - a)[::-1])
                vis = bc.createVisualShape(p.GEOM_BOX, rgbaColor=concrete, specularColor=[0, 0, 0],
                                           halfExtents=[path.seglen[j] / 2, hw, 0.002])
                bc.createMultiBody(0, -1, vis, [mid[0], mid[1], 0.002],
                                   bc.getQuaternionFromEuler([0, 0, yaw]))
                for end in (a, b):     # round the corners (slightly lower so the boxes win where they overlap)
                    vis = bc.createVisualShape(p.GEOM_CYLINDER, radius=hw, length=0.002,
                                               rgbaColor=concrete, specularColor=[0, 0, 0])
                    bc.createMultiBody(0, -1, vis, [end[0], end[1], 0.001])

        for o in self.statics + self.movers:
            self._make_body(o)
        self.static_ids = {o["body"] for o in self.statics}
        self.moving_ids = {o["body"] for o in self.movers}

        # sticks: light dynamic cylinders lying on the ground
        self.stick_ids = set()
        for st in self.sticks:
            col = bc.createCollisionShape(p.GEOM_CYLINDER, radius=st["r"], height=st["length"])
            vis = bc.createVisualShape(p.GEOM_CYLINDER, radius=st["r"], length=st["length"],
                                       rgbaColor=COLORS["stick"])
            orn = bc.getQuaternionFromEuler([np.pi / 2, 0, st["yaw"]])
            mass = 300.0 * np.pi * st["r"] ** 2 * st["length"] * 2   # light wood
            st["body"] = bc.createMultiBody(mass, col, vis, [st["pos"][0], st["pos"][1], st["r"]], orn)
            bc.changeDynamics(st["body"], -1, lateralFriction=0.8, rollingFriction=0.01)
            self.stick_ids.add(st["body"])
        # moving objects are teleported; don't let them knock sticks around
        for m in self.movers:
            for sid in self.stick_ids:
                bc.setCollisionFilterPair(m["body"], sid, -1, -1, 0)

        # waypoint markers (visual only)
        for i, w in enumerate(self.waypoints):
            last = i == len(self.waypoints) - 1
            vis = bc.createVisualShape(p.GEOM_CYLINDER, radius=self.goal_r if last else 0.15,
                                       length=0.01, rgbaColor=[0.2, 0.8, 0.2, 0.7] if last
                                       else [0.95, 0.85, 0.2, 0.9])
            bc.createMultiBody(0, -1, vis, [w[0], w[1], 0.006])

    def _build_rover(self, pos, yaw):
        """Arc mode: front-steered 4-wheeler. Pivot mode: 2 center drive wheels + 2 casters."""
        bc = self.bc
        hx, hy, hz = self.chassis_half
        body_color = [0.15, 0.35, 0.8, 1]
        # wheel cylinders are along z by default; rotate -90 deg about x so the
        # cylinder axis (local z) points along +y; positive spin then rolls forward (+x)
        axle_rot = bc.getQuaternionFromEuler([-np.pi / 2, 0, 0])
        wheel_col = bc.createCollisionShape(p.GEOM_CYLINDER, radius=self.wheel_r, height=self.wheel_w)
        wheel_vis = bc.createVisualShape(p.GEOM_CYLINDER, radius=self.wheel_r,
                                         length=self.wheel_w, rgbaColor=[0.1, 0.1, 0.1, 1])
        y, z = self.track / 2, -hz       # wheel axles at the bottom of the body
        start = [pos[0], pos[1], self.wheel_r + hz + 0.005]
        orn = bc.getQuaternionFromEuler([0, 0, yaw])

        if self.mode == "pivot":
            cx = hx - self.caster_r - 0.01
            cz = self.caster_r - self.wheel_r - hz          # casters touch the ground
            base_col = bc.createCollisionShapeArray(
                [p.GEOM_BOX, p.GEOM_SPHERE, p.GEOM_SPHERE],
                halfExtents=[[hx, hy, hz], [0, 0, 0], [0, 0, 0]],
                radii=[0, self.caster_r, self.caster_r],
                collisionFramePositions=[[0, 0, 0], [cx, 0, cz], [-cx, 0, cz]])
            base_vis = bc.createVisualShapeArray(
                [p.GEOM_BOX, p.GEOM_SPHERE, p.GEOM_SPHERE],
                halfExtents=[[hx, hy, hz], [0, 0, 0], [0, 0, 0]],
                radii=[0, self.caster_r, self.caster_r],
                visualFramePositions=[[0, 0, 0], [cx, 0, cz], [-cx, 0, cz]],
                rgbaColors=[body_color, [0.6, 0.6, 0.6, 1], [0.6, 0.6, 0.6, 1]])
            self.rover = bc.createMultiBody(
                baseMass=self.chassis_mass, baseCollisionShapeIndex=base_col,
                baseInertialFramePosition=[0, 0, -self.com_drop],
                baseVisualShapeIndex=base_vis, basePosition=start, baseOrientation=orn,
                linkMasses=[self.wheel_mass] * 2,
                linkCollisionShapeIndices=[wheel_col] * 2,
                linkVisualShapeIndices=[wheel_vis] * 2,
                linkPositions=[[0, y, z], [0, -y, z]],
                linkOrientations=[axle_rot] * 2,
                linkInertialFramePositions=[[0, 0, 0]] * 2,
                linkInertialFrameOrientations=[[0, 0, 0, 1]] * 2,
                linkParentIndices=[0, 0],
                linkJointTypes=[p.JOINT_REVOLUTE] * 2,
                linkJointAxis=[[0, 0, 1]] * 2)
            # the casters are part of the body: make them slide freely
            bc.changeDynamics(self.rover, -1, lateralFriction=self.caster_friction,
                              rollingFriction=0.0, spinningFriction=0.0)
            self.drive_left, self.drive_right = [0], [1]
            self.free_wheels, self.steer_joints = [], None
        else:
            base_col = bc.createCollisionShape(p.GEOM_BOX, halfExtents=[hx, hy, hz])
            base_vis = bc.createVisualShape(p.GEOM_BOX, halfExtents=[hx, hy, hz], rgbaColor=body_color)
            # links: 0 rear-left wheel, 1 rear-right wheel,
            #        2 front-left steering knuckle, 3 front-left wheel,
            #        4 front-right steering knuckle, 5 front-right wheel
            # (linkParentIndices: 0 = body, k = link k-1)
            fx, rx = self.wheel_x, -self.wheel_x
            self.rover = bc.createMultiBody(
                baseMass=self.chassis_mass, baseCollisionShapeIndex=base_col,
                baseInertialFramePosition=[0, 0, -self.com_drop],
                baseVisualShapeIndex=base_vis, basePosition=start, baseOrientation=orn,
                linkMasses=[self.wheel_mass, self.wheel_mass, 0.02, self.wheel_mass, 0.02, self.wheel_mass],
                linkCollisionShapeIndices=[wheel_col, wheel_col, -1, wheel_col, -1, wheel_col],
                linkVisualShapeIndices=[wheel_vis, wheel_vis, -1, wheel_vis, -1, wheel_vis],
                linkPositions=[[rx, y, z], [rx, -y, z], [fx, y, z], [0, 0, 0], [fx, -y, z], [0, 0, 0]],
                linkOrientations=[axle_rot, axle_rot, [0, 0, 0, 1], axle_rot, [0, 0, 0, 1], axle_rot],
                linkInertialFramePositions=[[0, 0, 0]] * 6,
                linkInertialFrameOrientations=[[0, 0, 0, 1]] * 6,
                linkParentIndices=[0, 0, 0, 3, 0, 5],
                linkJointTypes=[p.JOINT_REVOLUTE] * 6,
                linkJointAxis=[[0, 0, 1]] * 6)       # wheels spin about their axle, knuckles about vertical
            self.drive_left, self.drive_right = [0], [1]
            self.free_wheels = [3, 5]
            self.steer_joints = (2, 4)              # (left, right)
            for j in self.free_wheels:              # front wheels roll freely
                bc.setJointMotorControl2(self.rover, j, p.VELOCITY_CONTROL, targetVelocity=0, force=0)

        for j in self.drive_left + self.drive_right + self.free_wheels:
            bc.changeDynamics(self.rover, j, lateralFriction=self.wheel_friction,
                              rollingFriction=0.0, spinningFriction=0.0)
        for j in self.drive_left + self.drive_right:
            bc.setJointMotorControl2(self.rover, j, p.VELOCITY_CONTROL, targetVelocity=0, force=0)
        for _ in range(10):
            bc.stepSimulation()

    # ================================================================== moving objects
    def _plan_movers(self, rover_pos):
        """Once per policy step: each mover picks a target lane offset and speed."""
        for m in self.movers:
            path = self.paths[m["path"]]
            # based on the normal speed, so slowing down doesn't make the obstacle "disappear"
            lookahead = 1.5 + 1.5 * m["v_des"]
            # plan with the narrowest width coming up, not just the width here
            half = min(path.frame(m["s"] + m["dir"] * k)[2] for k in np.linspace(0, lookahead, 6))
            dmax = max(half - m["hw"] - 0.05, 0.0)

            # obstacles on this path ahead of the mover: (s, d, half-width, half-length, speed along dir)
            # obstacles on this path: (s, d, half-width incl. margin, half-length, speed along our dir)
            obstacles = []
            if self.movers_avoid_rover:
                s_r, d_r, dist_r = path.project(rover_pos)
                if dist_r < half + 0.6:
                    obstacles.append((s_r, d_r, 0.22 + 0.1, 0.22, 0.0))  # rover corners reach ~0.19 m
            for o in self.statics:
                if o["path"] == m["path"]:
                    obstacles.append((o["s"], o["d"], o["hw"] + 0.05, o["hl"], 0.0))
            for o in self.movers:
                if o is not m and o["path"] == m["path"]:
                    obstacles.append((o["s"], o["d"], o["hw"] + 0.15, o["hl"],
                                      o["speed"] * o["dir"] * m["dir"]))
            # relevant = ahead within the look-ahead, or alongside (not fully passed yet).
            # Alongside objects must stay in the list or movers swerve back into them;
            # objects fully behind must stay out or movers "follow" whatever is behind them.
            relevant = []
            for s, d, hw, hl, v in obstacles:
                ds = m["dir"] * (s - m["s"])            # how far ahead (center to center)
                if -(hl + m["hl"] + 0.15) < ds and ds - hl - m["hl"] < lookahead:
                    relevant.append((s, d, hw, hl, v))

            def clear(dc):
                return all(abs(dc - d) >= hw + m["hw"] - 1e-6 for _, d, hw, _, _ in relevant)

            def no_crossing(dc):
                # don't pick a line on the far side of something close: that means cutting across it
                for s, d, hw, hl, _ in relevant:
                    near = m["dir"] * (s - m["s"]) - hl - m["hl"] < 1.0
                    if near and (m["d"] - d) * (dc - d) < 0:
                        return False
                return True

            lane = float(np.clip(self._lane(half, m["hw"], m["dir"]), -dmax, dmax))
            if clear(lane):
                m["target_d"], m["target_v"] = lane, m["v_des"]
                continue
            options = [dc for dc in np.linspace(-dmax, dmax, 11) if clear(dc) and no_crossing(dc)]
            if options:            # pass on whichever side is open, a bit slower
                m["target_d"] = min(options, key=lambda dc: abs(dc - m["d"]))
                m["target_v"] = 0.7 * m["v_des"]
                continue
            # no room to pass: slow down as the gap closes and stop ~0.6 m short,
            # or follow along if the blocker is moving the same way
            # the blockers are whatever overlaps the lane the mover is in right now
            blockers = [o for o in relevant if abs(m["d"] - o[1]) < o[2] + m["hw"]]
            m["target_d"] = m["d"]
            if not blockers:
                m["target_v"] = 0.5 * m["v_des"]
                continue
            # slowest speed any blocker allows: follow it if it moves our way, and
            # stop ~0.6 m short of anything stopped (gap < 0 means alongside)
            v = m["v_des"]
            for s, d, hw, hl, vo in blockers:
                gap = m["dir"] * (s - m["s"]) - hl - m["hl"]
                v = min(v, max(vo, 0.0) + 0.8 * max(gap - 0.6, 0.0))
            m["target_v"] = v if v > 0.15 else 0.0
            # people don't wait forever: after 2-5 s stopped, turn around
            if m["target_v"] == 0.0 and m["speed"] < 0.05:
                m["wait"] = m.get("wait", 0.0) + self.dt
                if m["wait"] > m.setdefault("patience", float(self.np_random.uniform(2.0, 5.0))):
                    m["dir"] *= -1
                    m["wait"] = 0.0
                    m["patience"] = float(self.np_random.uniform(2.0, 5.0))
                    m["target_v"] = 0.5 * m["v_des"]
            else:
                m["wait"] = 0.0

    def _move_movers(self, h):
        """Every physics tick: move toward the planned speed / lane, turn around at path ends."""
        for m in self.movers:
            spec = m["spec"]
            path = self.paths[m["path"]]
            dv = m["target_v"] - m["speed"]
            m["speed"] += min(max(dv, -spec["brake"] * h), spec["acc"] * h)
            dd = m["target_d"] - m["d"]
            m["d"] += min(max(dd, -spec["lat"] * h), spec["lat"] * h)
            m["s"] += m["dir"] * m["speed"] * h
            lo, hi = m["hl"] + 0.2, path.total - m["hl"] - 0.2
            if m["s"] < lo or m["s"] > hi:          # end of the path: turn around
                m["s"] = min(max(m["s"], lo), hi)
                m["dir"] *= -1
                _, _, half = path.frame(m["s"])
                m["target_d"] = self._lane(half, m["hw"], m["dir"])
            point, t, half = path.frame(m["s"])
            dmax = max(half - m["hw"] - 0.05, 0.0)
            m["d"] = min(max(m["d"], -dmax), dmax)
            x, y = point[0] - m["d"] * t[1], point[1] + m["d"] * t[0]
            yaw = math.atan2(t[1], t[0]) + (math.pi if m["dir"] < 0 else 0.0)
            if m["speed"] > 0.05:   # lean into lane changes
                yaw += m["dir"] * math.atan2(max(min(dd, 1.0), -1.0) * spec["lat"], m["speed"]) * 0.5
            m["pos"][0], m["pos"][1], m["yaw"] = x, y, yaw
            self.bc.resetBasePositionAndOrientation(
                m["body"], [x, y, 0.0], [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)])

    # ================================================================== state
    def _pose(self):
        pos, orn = self.bc.getBasePositionAndOrientation(self.rover)
        yaw = self.bc.getEulerFromQuaternion(orn)[2]
        return np.array(pos[:2]), yaw, pos[2], orn

    def _tipped(self, orn):
        roll, pitch, _ = self.bc.getEulerFromQuaternion(orn)
        return abs(roll) > 0.8 or abs(pitch) > 0.8

    def _hit(self):
        """None, 'static', or 'moving' depending on what the rover is touching (sticks don't count)."""
        for c in self.bc.getContactPoints(bodyA=self.rover):
            if c[2] in self.moving_ids:
                return "moving"
            if c[2] in self.static_ids:
                return "static"
        return None

    def _all_circles(self):
        objs = self.statics + self.movers
        if not objs:
            return np.zeros((0, 3))
        return np.vstack([self._obj_circles(o) for o in objs])

    def _object_clearance(self, q):
        c = self._all_circles()
        if len(c) == 0:
            return np.inf
        return float(np.min(np.linalg.norm(c[:, :2] - q, axis=1) - c[:, 2]))

    # ================================================================== sensors
    def _raycast(self, pos, heading):
        if self.lidar_backend == "bullet":
            return self._raycast_bullet(pos, heading)
        return self._raycast_analytic(pos, heading)

    def _raycast_analytic(self, pos, heading):
        """Exact ray vs. object cylinders (sticks are below the scan plane)."""
        ang = heading + self.ray_offsets
        d = np.stack([np.cos(ang), np.sin(ang)], axis=1)
        dist = np.full(len(ang), self.max_range)
        circles = self._all_circles()
        if len(circles):
            f = pos - circles[:, :2]
            b = d @ f.T
            c = np.sum(f ** 2, axis=1) - circles[:, 2] ** 2
            disc = b ** 2 - c
            t = -b - np.sqrt(np.maximum(disc, 0.0))
            t = np.where((disc >= 0) & (t > self.lidar_start), t, np.inf)
            dist = np.minimum(dist, t.min(axis=1))
        return np.clip(dist, 0.0, self.max_range)

    def _raycast_bullet(self, pos, heading):
        """PyBullet ray test (slower; kept to cross-check the analytic version)."""
        ang = heading + self.ray_offsets
        d = np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], axis=1)
        origin = np.array([pos[0], pos[1], self.lidar_height])
        hits = self.bc.rayTestBatch((origin + self.lidar_start * d).tolist(),
                                    (origin + self.max_range * d).tolist(), numThreads=1)
        dist = np.full(len(ang), self.max_range)
        span = self.max_range - self.lidar_start
        for i, h in enumerate(hits):
            if h[0] not in (-1, self.rover):
                dist[i] = self.lidar_start + h[2] * span
        return dist

    def _edge_clearance(self, pos, heading):
        """Distance to the nearest path edge within 1 m (used for the reward only)."""
        ang = heading + self.edge_offsets
        d = np.stack([np.cos(ang), np.sin(ang)], axis=1)
        ts = np.arange(self.edge_step, self.edge_check_range + 1e-9, self.edge_step)
        pts = pos[None, None, :] + ts[None, :, None] * d[:, None, :]
        off = ~self.on_path(pts.reshape(-1, 2)).reshape(len(ang), len(ts))
        hit = off.any(axis=1)
        if not hit.any():
            return self.edge_check_range
        return float(np.min(ts[off[hit].argmax(axis=1)]))

    def _occluded(self, cam, points):
        """True for each ground point hidden behind an object (seen from the camera).

        Every object is at least 0.3 m tall, taller than the camera, so any object
        crossing the line of sight blocks it; in the segmentation mask those pixels
        show the object, not concrete. Sticks lie flat and don't block anything.
        """
        circles = self._all_circles()
        if len(circles) == 0:
            return np.zeros(len(points), dtype=bool)
        d = points - cam                                              # (N, 2) sight lines
        f = circles[:, :2] - cam                                      # (M, 2)
        t = np.clip((d @ f.T) / np.maximum(np.sum(d * d, axis=1), 1e-9)[:, None], 0.0, 1.0)   # (N, M)
        closest = cam + t[:, :, None] * d[:, None, :]                 # nearest point on each sight line
        dist = np.linalg.norm(closest - circles[None, :, :2], axis=2)
        return np.any(dist < circles[None, :, 2], axis=1)

    def _sidewalk_center(self, pos, heading):
        """(center, left, right, visible): where the sidewalk appears along one camera row.

        The row sees a line on the ground `center_lookahead` m ahead, spanning the
        camera's field of view. Pixels whose view is blocked by a person, bike,
        scooter, post or tree don't count as concrete. The widest remaining run of
        concrete on that line is the sidewalk; its two edge pixels and their midpoint are converted to
        normalized image positions (pinhole camera):
        u = tan(angle) / tan(hfov / 2), +1 = left edge of the image, -1 = right.
        An edge that runs off the image reads +1 (left) or -1 (right).
        """
        L = self.center_lookahead
        half_span = L * np.tan(self.camera_hfov / 2)
        n = int(round(2 * half_span / self.center_step)) + 1
        lat = np.linspace(-half_span, half_span, n)        # + = left; both image borders included
        fwd = np.array([np.cos(heading), np.sin(heading)])
        left = np.array([-fwd[1], fwd[0]])
        ground = pos + L * fwd + lat[:, None] * left                     # what each pixel looks at
        concrete = self.on_path(ground)
        concrete &= ~self._occluded(pos + (self.length / 2) * fwd, ground)
        if not concrete.any():
            return 0.0, 0.0, 0.0, 0.0
        # widest contiguous run of concrete pixels in the row
        edges = np.diff(np.concatenate([[0], concrete.astype(int), [0]]))
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        k = int(np.argmax(ends - starts))
        u_left = float(np.clip(lat[ends[k] - 1] / half_span, -1, 1))     # lat increases to the left
        u_right = float(np.clip(lat[starts[k]] / half_span, -1, 1))
        return 0.5 * (u_left + u_right), u_left, u_right, 1.0

    def _get_obs(self):
        pos, yaw, _, _ = self._pose()
        rays = self._raycast(pos, yaw)
        self.last_edge_clearance = self._edge_clearance(pos, yaw)
        u, u_left, u_right, visible = self._sidewalk_center(pos, yaw)
        if self.noise:
            rays = np.clip(rays + self.np_random.normal(0, self.lidar_std, rays.shape), 0, self.max_range)
            if self.np_random.random() < self.center_dropout:
                u, u_left, u_right, visible = 0.0, 0.0, 0.0, 0.0
            elif visible:
                # each edge pixel jitters on its own; the center is their midpoint
                u_left = float(np.clip(u_left + self.np_random.normal(0, self.center_std), -1, 1))
                u_right = float(np.clip(u_right + self.np_random.normal(0, self.center_std), -1, 1))
                u = 0.5 * (u_left + u_right)
        lidar = rays.reshape(self.n_bins, self.rays_per_bin).min(axis=1) / self.max_range
        if self.prev_scan is None:
            self.prev_scan = lidar
        delta = lidar - self.prev_scan
        self.prev_scan = lidar

        pos_est, yaw_est = pos, yaw
        if self.noise:
            pos_est = pos + self.np_random.normal(0, self.gps_std, 2)
            yaw_est = yaw + self.np_random.normal(0, self.heading_std)
        dx, dy = self.waypoints[self.wp_idx] - pos_est
        dist = np.hypot(dx, dy)
        bearing = wrap_angle(np.arctan2(dy, dx) - yaw_est)
        goal_obs = [min(dist, 20.0) / 20.0, np.sin(bearing), np.cos(bearing)]
        obs = np.concatenate([lidar, delta, [u, u_left, u_right, visible], goal_obs])
        return np.clip(obs, -1.0, 1.0).astype(np.float32)

    # ================================================================== control
    def _measured_vw(self):
        lin, ang = self.bc.getBaseVelocity(self.rover)
        _, orn = self.bc.getBasePositionAndOrientation(self.rover)
        x, y, z, w_ = orn
        yaw = np.arctan2(2 * (w_ * z + x * y), 1 - 2 * (y * y + z * z))
        return lin[0] * np.cos(yaw) + lin[1] * np.sin(yaw), ang[2]

    def _set_wheels(self, v_left, v_right):
        for j in self.drive_left:
            self.bc.setJointMotorControl2(self.rover, j, p.VELOCITY_CONTROL,
                                          targetVelocity=v_left / self.wheel_r, force=self.max_wheel_force)
        for j in self.drive_right:
            self.bc.setJointMotorControl2(self.rover, j, p.VELOCITY_CONTROL,
                                          targetVelocity=v_right / self.wheel_r, force=self.max_wheel_force)

    def _control_step(self, v, w):
        """One physics tick of the low-level controller."""
        h = 1.0 / self.sim_hz
        v_meas, w_meas = self._measured_vw()
        ev = v - v_meas
        self.int_v = np.clip(self.int_v + ev * h, -0.5, 0.5)
        v_cmd = v + self.kp_v * ev + self.ki_v * self.int_v
        half = self.track / 2

        if self.steer_joints is None:
            # pivot rover (differential drive): PI loop on speed and turn rate
            ew = w - w_meas
            self.int_w = np.clip(self.int_w + ew * h, -1.0, 1.0)
            w_cmd = w + self.kp_w * ew + self.ki_w * self.int_w
            lim = self.max_turn_boost * max(abs(w), 0.3)
            w_cmd = np.clip(w_cmd, -lim, lim)
            self._set_wheels(v_cmd - w_cmd * half, v_cmd + w_cmd * half)
            return

        # arc rover: the servo sets the front wheels to the Ackermann angles for the
        # commanded curvature; the rear wheels drive (speed loop) like an open differential
        curv = w / v if abs(v) > 1e-6 else 0.0
        for joint, y in zip(self.steer_joints, (half, -half)):
            delta = np.arctan(self.wheelbase * curv / (1.0 - curv * y))
            self.bc.setJointMotorControl2(self.rover, joint, p.POSITION_CONTROL,
                                          targetPosition=float(np.clip(delta, -self.max_steer, self.max_steer)),
                                          force=self.steer_force, maxVelocity=self.steer_speed)
        self._set_wheels(v_cmd * (1.0 - curv * half), v_cmd * (1.0 + curv * half))

    # ================================================================== gym API
    def _begin_episode(self):
        self._build_world()
        self._build_rover(self.start, self.start_yaw)
        self.steps = 0
        self.path_length = 0.0
        self.int_v = self.int_w = 0.0
        self.last_cmd = None
        self.prev_scan = None
        self.wp_idx = 0
        pos, _, _, _ = self._pose()
        self.prev_pos = pos
        self.prev_dist = float(np.linalg.norm(self.waypoints[0] - pos))
        self.trail = [pos.copy()]
        frame = self._get_obs()
        self.frames = [frame] * self.history     # at the start, "history" is just the first frame repeated
        return self._stack()

    def _stack(self):
        """Newest frame first, so obs[0:55] is always the current observation."""
        return np.concatenate(self.frames) if self.history > 1 else self.frames[0]

    def _traffic_penalty(self, pos, rover_vel):
        """Penalty for the most urgent moving object that is closing in on the rover."""
        worst = 0.0
        for m in self.movers:
            circles = self._obj_circles(m)
            gaps = np.linalg.norm(circles[:, :2] - pos, axis=1) - circles[:, 2] - self.robot_r
            gap = float(gaps.min())
            if gap > self.traffic_range:
                continue
            rel = m["pos"] - pos
            dist = float(np.linalg.norm(rel)) + 1e-6
            mover_vel = m["speed"] * np.array([np.cos(m["yaw"]), np.sin(m["yaw"])])
            closing = -float(rel @ (mover_vel - rover_vel)) / dist     # m/s toward each other
            if closing <= 0.1:
                continue
            ttc = max(gap, 0.0) / closing
            worst = max(worst, 1.0 - ttc / self.traffic_ttc)
        return self.traffic_scale * worst

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if options and "level" in options:
            self.set_level(options["level"])
        self._generate_world()
        return self._begin_episode(), {}

    def step(self, action):
        v, w = action_to_vw(int(action), self.mode)
        if self.last_cmd != (v, w):
            self.int_v, self.int_w = 0.0, 0.0
            self.last_cmd = (v, w)

        rover_pos, _, _, _ = self._pose()
        self._plan_movers(rover_pos)
        hit = None
        h = 1.0 / self.sim_hz
        for _ in range(self.substeps):
            self._move_movers(h)
            self._control_step(v, w)
            self.bc.stepSimulation()
            hit = self._hit()
            if hit:
                break

        pos, yaw, _, orn = self._pose()
        if hit is None and self._tipped(orn):
            hit = "tipped"
        off_path = hit is None and not self.on_path(pos)[0]

        self.steps += 1
        rover_vel = (pos - self.prev_pos) / self.dt
        self.path_length += float(np.linalg.norm(pos - self.prev_pos))
        self.prev_pos = pos
        self.trail.append(pos.copy())

        # waypoint progress
        reward = self.time_penalty
        dist = float(np.linalg.norm(self.waypoints[self.wp_idx] - pos))
        reward += self.progress_scale * (self.prev_dist - dist)
        last = self.wp_idx == len(self.waypoints) - 1
        reached = False
        if dist < (self.goal_r if last else self.waypoint_r):
            if last:
                reached = True
            else:
                reward += self.waypoint_bonus
                self.wp_idx += 1
                dist = float(np.linalg.norm(self.waypoints[self.wp_idx] - pos))
        self.prev_dist = dist

        # closeness to objects and to the path edge
        clearance = self._object_clearance(pos) - self.robot_r
        if clearance < self.proximity_threshold:
            reward += self.proximity_scale * (1.0 - max(clearance, 0.0) / self.proximity_threshold)

        reward += self._traffic_penalty(pos, rover_vel)

        self.frames = [self._get_obs()] + self.frames[:-1]
        obs = self._stack()
        edge_clear = self.last_edge_clearance - self.robot_r
        if edge_clear < self.edge_threshold:
            reward += self.edge_scale * (1.0 - max(edge_clear, 0.0) / self.edge_threshold)

        failed = hit is not None or off_path
        terminated = failed or reached
        if hit is not None:
            reward += self.collision_penalty
        elif off_path:
            reward += self.off_path_penalty
        elif reached:
            reward += self.goal_bonus
        truncated = (self.steps >= self.max_steps) and not terminated

        info = {}
        if terminated or truncated:
            success = reached and not failed
            info = {
                "is_success": float(success),
                "collision": float(hit is not None),
                "hit_static": float(hit == "static"),
                "hit_moving": float(hit == "moving"),
                "tipped": float(hit == "tipped"),
                "off_path": float(off_path),
                "timeout": float(truncated),
                "waypoints_reached": self.wp_idx + int(success),
                "path_efficiency": min(1.0, (self.route_len - self.goal_r) / max(self.path_length, 1e-6))
                if success else 0.0,
                "episode_steps": self.steps,
            }
        return obs, float(reward), terminated, truncated, info

    # ================================================================== render
    def render(self):
        """Side-by-side frame: 3D chase camera (left) and top-down map (right)."""
        if self.render_mode != "rgb_array":
            return None
        return np.concatenate([self._render_3d(), self._render_topdown()], axis=1)

    def _render_3d(self, size=480):
        pos, yaw, _, _ = self._pose()
        eye = [pos[0] - 1.6 * np.cos(yaw), pos[1] - 1.6 * np.sin(yaw), 1.3]
        target = [pos[0] + 1.5 * np.cos(yaw), pos[1] + 1.5 * np.sin(yaw), 0.0]
        view = self.bc.computeViewMatrix(eye, target, [0, 0, 1])
        proj = self.bc.computeProjectionMatrixFOV(fov=70, aspect=1.0, nearVal=0.05, farVal=40)
        _, _, rgba, _, _ = self.bc.getCameraImage(size, size, view, proj, renderer=p.ER_TINY_RENDERER)
        return np.asarray(rgba, dtype=np.uint8).reshape(size, size, 4)[..., :3].copy()

    def _render_topdown(self, size=480, view=12.0):
        """Map centered on the rover, `view` m across."""
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.patches import Circle, Polygon
        from matplotlib.colors import ListedColormap

        if self._fig is None:
            self._fig = Figure(figsize=(size / 100, size / 100), dpi=100)
            FigureCanvasAgg(self._fig)
        fig = self._fig
        fig.clf()
        ax = fig.add_axes([0.02, 0.02, 0.96, 0.91])
        pos, yaw, _, _ = self._pose()
        ax.set_xlim(pos[0] - view / 2, pos[0] + view / 2)
        ax.set_ylim(pos[1] - view / 2, pos[1] + view / 2)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{self.mode} | level {self.level} | step {self.steps} | "
                     f"waypoint {self.wp_idx + 1}/{len(self.waypoints)}", fontsize=9)
        ax.imshow(self.mask.T, origin="lower", extent=[0, self.W, 0, self.W],
                  cmap=ListedColormap(["#8bb174", "#c9c9c4"]), interpolation="nearest")

        for st in self.sticks:
            if st["body"] is not None:
                sp, so = self.bc.getBasePositionAndOrientation(st["body"])
                ax_dir = np.array(self.bc.getMatrixFromQuaternion(so)).reshape(3, 3)[:2, 2]
                a, b = np.array(sp[:2]) - ax_dir * st["length"] / 2, np.array(sp[:2]) + ax_dir * st["length"] / 2
                ax.plot([a[0], b[0]], [a[1], b[1]], color="#6b4a22", lw=1.5)
        for o in self.statics + self.movers:
            color = COLORS[o["kind"]][:3]
            for x, y, r in self._obj_circles(o):
                ax.add_patch(Circle((x, y), r, color=color))
        for m in self.movers:
            if np.max(np.abs(m["pos"] - pos)) > view / 2:      # off the map view: no arrow
                continue
            tip = m["pos"] + 1.0 * m["speed"] * np.array([np.cos(m["yaw"]), np.sin(m["yaw"])])
            ann = ax.annotate("", xy=tip, xytext=m["pos"],
                              arrowprops=dict(arrowstyle="->", color="k", lw=1.0))
            ann.arrow_patch.set_clip_box(ax.bbox)

        rays = self._raycast(pos, yaw)
        ang = yaw + self.ray_offsets
        ends = pos + rays[:, None] * np.stack([np.cos(ang), np.sin(ang)], 1)
        for e in ends[::3]:
            ax.plot([pos[0], e[0]], [pos[1], e[1]], color="tab:red", lw=0.3, alpha=0.4)
        for i, wp in enumerate(self.waypoints):
            last = i == len(self.waypoints) - 1
            ax.add_patch(Circle(wp, self.goal_r if last else 0.15,
                                color="tab:green" if last else "gold", alpha=0.6 if last else 0.9))
        trail = np.array(self.trail)
        ax.plot(trail[:, 0], trail[:, 1], color="tab:blue", lw=1)
        # rover footprint (length x width), rotated to its heading
        c, s = np.cos(yaw), np.sin(yaw)
        corners = np.array([[self.length / 2, self.width / 2], [self.length / 2, -self.width / 2],
                            [-self.length / 2, -self.width / 2], [-self.length / 2, self.width / 2]])
        ax.add_patch(Polygon(pos + corners @ np.array([[c, s], [-s, c]]), color="tab:blue"))
        nose = pos + 0.5 * np.array([np.cos(yaw), np.sin(yaw)])
        ax.plot([pos[0], nose[0]], [pos[1], nose[1]], color="k", lw=2)
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())[..., :3][:size, :size].copy()

    def close(self):
        self._fig = None
        try:
            self.bc.disconnect()
        except Exception:
            pass
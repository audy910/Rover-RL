"""
test_bullet_env.py — run this after every change to rover_bullet_env.py

    python test_bullet_env.py

Checks: Gymnasium API, each command's motion, object lidar (analytic vs.
PyBullet), sidewalk camera input (and occlusion by objects), leaving the path, waypoint switching, collisions
with parked and moving objects, pedestrians yielding / passing, driving over
sticks, movers staying on the paths, parked objects leaving room to pass,
random-agent results per level, speed. Saves an image of every level and a
short video of each level for both rovers (videos/).
"""

import time
import numpy as np
from gymnasium.utils.env_checker import check_env
from rover_bullet_env import (RoverBulletEnv, Path, ACTION_NAMES, LEVELS, SHAPES,
                              MOVER_SPECS)


# ---------------------------------------------------------------- scene helpers
def env_at(level=0, **kw):
    env = RoverBulletEnv(level=level, noise=False, **kw)
    env.reset(seed=0)            # seeds np_random; scenes below replace the random one
    return env


def custom_scene(env, paths, start, yaw, waypoints, statics=(), movers=(), sticks=(),
                 open_ground=False):
    """Hand-made scene. statics: (kind, path_k, s, d, yaw_offset) or ('post', pos, r).
    movers: (kind, path_k, s, d, dir, speed). sticks: (pos, yaw, length, r)."""
    env.paths = paths
    env._rasterize()
    if open_ground:
        env.mask[:] = True
    env.statics, env.movers, env.sticks = [], [], []
    env.start, env.start_yaw = np.array(start, float), float(yaw)
    env.waypoints = np.array(waypoints, float).reshape(-1, 2)
    env.route_len = float(np.sum(np.linalg.norm(np.diff(np.vstack([env.start, env.waypoints]), axis=0), axis=1)))
    for st in statics:
        if st[0] == "post":
            _, pos, r = st
            env.statics.append(env._make_obj("post", [(0.0, 0.0, r, 2.5)], pos, 0.0))
        else:
            kind, k, s, d, dyaw = st
            pos, pyaw = paths[k].place(s, d)
            env.statics.append(env._make_obj(kind, SHAPES[kind], pos, pyaw + dyaw, k, s, d))
    for kind, k, s, d, direction, speed in movers:
        spec = MOVER_SPECS[kind]
        pos, pyaw = paths[k].place(s, d)
        o = env._make_obj(kind, SHAPES[spec["shape"]], pos, pyaw if direction > 0 else pyaw + np.pi, k, s, d)
        o.update(dir=direction, speed=speed, v_des=speed, target_v=speed, target_d=d, spec=spec)
        env.movers.append(o)
    for pos, syaw, length, r in sticks:
        env.sticks.append(dict(pos=np.array(pos, float), yaw=syaw, length=length, r=r, body=None))
    return env._begin_episode()


def straight(width=2.0, y=10.0, x0=2.0, x1=28.0):
    return Path([(x0, y), (x1, y)], [width])


def run(env, action, steps):
    info, total = {}, 0.0
    for _ in range(steps):
        _, r, term, trunc, info = env.step(action)
        total += r
        if term or trunc:
            break
    return info, total


# ---------------------------------------------------------------- tests
def test_api():
    for mode in ("arc", "pivot"):
        env = RoverBulletEnv(mode=mode, level=3)
        check_env(env, skip_render_check=True)
        assert env.observation_space.shape == (55,)
        env.close()
    print("[ok] Gymnasium API check passed (obs = 55 values)")


def test_actions():
    """Drive each command for 2 s on open ground and report motion in the rover's frame."""
    for mode in ("arc", "pivot"):
        print(f"\n{mode} mode — motion after 2 s of each command (rover frame):")
        for a, name in enumerate(ACTION_NAMES):
            env = env_at(mode=mode)
            custom_scene(env, [straight()], (15, 15), 0.3, [(2, 2)], open_ground=True)
            p0, y0, _, _ = env._pose()
            run(env, a, 10)
            p1, y1, _, _ = env._pose()
            d = p1 - p0
            fwd = d[0] * np.cos(y0) + d[1] * np.sin(y0)
            side = -d[0] * np.sin(y0) + d[1] * np.cos(y0)
            dyaw = np.degrees((y1 - y0 + np.pi) % (2 * np.pi) - np.pi)
            print(f"  {name:14s} forward={fwd:+.2f} m  side={side:+.2f} m  turned={dyaw:+7.1f} deg")
            env.close()


def test_object_lidar():
    """A post of radius 1 centered 3 m ahead: front bin must read 2.0 m."""
    env = env_at()
    custom_scene(env, [straight()], (7, 10), 0.0, [(20, 10)], statics=[("post", (10, 10), 1.0)])
    pos, yaw, _, _ = env._pose()
    rays = env._raycast(pos, yaw)
    front = rays.reshape(env.n_bins, env.rays_per_bin).min(axis=1)[0]
    expected = 2.0 - (pos[0] - 7.0)
    assert abs(front - expected) < 0.01, f"front bin {front:.3f}, expected {expected:.3f}"
    print(f"[ok] object lidar: front bin {front:.3f} m (expected {expected:.3f})")
    env.close()


def test_lidar_backends_agree(scenes=8):
    """Fast analytic lidar must match PyBullet's ray test on busy random scenes
    (a ray grazing a cylinder's edge by < 1 mm may differ, so allow a few)."""
    total, bad = 0, 0
    for s in range(scenes):
        env = RoverBulletEnv(level=3, noise=False)
        env.reset(seed=200 + s)
        run(env, 3, 3)
        pos, yaw, _, _ = env._pose()
        d = np.abs(env._raycast_analytic(pos, yaw) - env._raycast_bullet(pos, yaw))
        total += len(d)
        bad += int(np.sum(d > 0.02))
        env.close()
    assert bad / total < 0.005, f"{bad}/{total} rays disagree"
    print(f"[ok] analytic lidar matches PyBullet ray test on {total - bad}/{total} rays")


def test_sidewalk_center():
    """Sidewalk pixels in one camera row: center and both edges.
    Centered on a 2 m path -> edges symmetric; offset left -> sidewalk shifts right;
    wide path seen close up -> edges run off the image (+/-1); facing grass -> not visible."""
    env = env_at()
    half_span = env.center_lookahead * np.tan(env.camera_hfov / 2)   # ground width seen by the row / 2

    obs = custom_scene(env, [straight(width=2.0)], (10, 10.0), 0.0, [(20, 10)])
    c0, l0, r0, vis0 = obs[48:52]
    assert vis0 == 1.0 and abs(c0) < 0.05, f"centered: center={c0:.3f}, visible={vis0}"
    assert abs(l0 - 1.0 / half_span) < 0.03 and abs(r0 + 1.0 / half_span) < 0.03, \
        f"centered edges: left={l0:.3f}, right={r0:.3f}, expected +/-{1 / half_span:.3f}"

    obs = custom_scene(env, [straight(width=2.0)], (10, 10.3), 0.0, [(20, 10)])
    pos, _, _, _ = env._pose()
    off = pos[1] - 10.0
    c1, l1, r1 = obs[48:51]
    for name, got, lat in (("center", c1, -off), ("left", l1, 1.0 - off), ("right", r1, -1.0 - off)):
        exp = float(np.clip(lat / half_span, -1, 1))
        assert abs(got - exp) < 0.03, f"{off:.2f} m left of center: {name}={got:.3f}, expected {exp:.3f}"
    assert abs(c1 - 0.5 * (l1 + r1)) < 1e-5, "center must be the midpoint of the edges"

    # a 4 m wide plaza seen 2 m ahead: both edges are outside the 70-degree view
    obs = custom_scene(env, [straight(width=4.0)], (10, 10.0), 0.0, [(20, 10)])
    assert obs[49] == 1.0 and obs[50] == -1.0, f"edges past the image: left={obs[49]}, right={obs[50]}"

    obs = custom_scene(env, [straight(width=1.2)], (10, 10.0), np.pi / 2, [(20, 10)])
    assert obs[51] == 0.0 and np.all(obs[48:51] == 0.0), f"facing grass: {obs[48:52]}"
    print(f"[ok] sidewalk pixels: centered (L {l0:+.2f}, C {c0:+.2f}, R {r0:+.2f}); "
          f"{off:.2f} m left (L {l1:+.2f}, C {c1:+.2f}, R {r1:+.2f}); edges clip at +/-1; grass -> not visible")
    env.close()


def test_sidewalk_occlusion():
    """A person standing in the middle of a 2 m path 1 m ahead hides part of the
    camera row: the visible sidewalk is narrower and its center shifts to one side."""
    env = env_at()
    clear = custom_scene(env, [straight(width=2.0)], (10, 10.0), 0.0, [(20, 10)])
    blocked = custom_scene(env, [straight(width=2.0)], (10, 10.0), 0.0, [(20, 10)],
                           statics=[("person", 0, 9.0, 0.0, 0.0)])     # s=9 -> x=11, 1 m ahead
    w_clear, w_blocked = clear[49] - clear[50], blocked[49] - blocked[50]
    assert blocked[51] == 1.0, "sidewalk should still be partly visible"
    assert w_blocked < 0.6 * w_clear, f"visible width {w_blocked:.2f} vs {w_clear:.2f} unblocked"
    assert abs(blocked[48]) > 0.2, f"center should shift away from the person, got {blocked[48]:+.2f}"

    # a person standing on the grass beside the path, outside the camera's view, changes nothing
    beside = custom_scene(env, [straight(width=2.0)], (10, 10.0), 0.0, [(20, 10)],
                          statics=[("post", (10.0, 12.5), 0.2)])
    assert np.allclose(beside[48:52], clear[48:52]), "object outside the view shouldn't matter"
    print(f"[ok] occlusion: person 1 m ahead cuts the visible sidewalk from {w_clear:.2f} to "
          f"{w_blocked:.2f} (image units), center moves to {blocked[48]:+.2f}")
    env.close()


def test_off_path():
    """Driving straight across a 1.2 m path ends the episode as off-path."""
    env = env_at()
    custom_scene(env, [straight(width=1.2)], (10, 10), np.pi / 2, [(20, 10)])
    info, _ = run(env, 0, 30)
    assert info.get("off_path") == 1.0, f"expected off_path, got {info}"
    print(f"[ok] leaving the path ends the episode after {info['episode_steps']} steps")
    env.close()


def test_waypoints():
    """L-shaped path: reaching the corner waypoint switches the target and pays a bonus."""
    env = env_at()
    path = Path([(5, 10), (12, 10), (12, 20)], [1.5, 1.5])
    custom_scene(env, [path], (10.5, 10), 0.0, [(12, 10), (12, 18)])
    rewards = []
    for _ in range(10):
        _, r, term, trunc, _ = env.step(0)
        rewards.append(r)
        if env.wp_idx == 1:
            break
    assert env.wp_idx == 1, "corner waypoint was never reached"
    assert max(rewards) > 1.5, "no waypoint bonus"
    _, _, _, _, info = env.step(3)
    print(f"[ok] waypoint switch after {len(rewards)} steps, bonus reward {max(rewards):.2f}")
    env.close()


def test_static_collision():
    env = env_at()
    custom_scene(env, [straight(width=2.0)], (8, 10), 0.0, [(20, 10)],
                 statics=[("bike", 0, 10.0, 0.0, 0.0)])
    info, _ = run(env, 0, 40)
    assert info.get("hit_static") == 1.0, f"expected static collision, got {info}"
    print(f"[ok] parked-bike collision detected after {info['episode_steps']} steps")
    env.close()


def test_pedestrian_ignores_rover():
    """Default: people don't notice the rover. A pedestrian whose lane runs through
    the stopped rover walks straight into it."""
    env = env_at(mode="pivot")
    assert getattr(env, "movers_avoid_rover", True) is False, (
        "rover_bullet_env.py is out of date (movers still avoid the rover): "
        "replace it with the latest version")
    # 2 m path; a pedestrian walking toward -x keeps right, i.e. 0.5 m left of center (d=+0.5),
    # so park the rover on that line
    custom_scene(env, [straight(width=2.0)], (12, 10.5), 0.0, [(25, 10)],
                 movers=[("pedestrian", 0, 15.0, 0.5, -1, 1.2)])
    info, _ = run(env, 3, 40)               # rover just pivots in place
    assert info, "episode never ended: the pedestrian didn't walk into the rover within 8 s"
    assert info.get("hit_moving") == 1.0, f"pedestrian should walk into the rover, got {info}"
    print(f"[ok] by default pedestrians ignore the rover: walked into it after {info['episode_steps']} steps")
    env.close()


def test_pedestrian_yields_on_narrow_path():
    """movers_avoid_rover=True, 1 m path, rover stopped: no room to pass, so the pedestrian stops short."""
    env = env_at(mode="pivot", movers_avoid_rover=True)
    custom_scene(env, [straight(width=1.0)], (12, 10), 0.0, [(25, 10)],
                 movers=[("pedestrian", 0, 15.0, 0.0, -1, 1.2)])
    info, _ = run(env, 3, 25)               # 5 s of pivoting in place
    m = env.movers[0]
    gap = np.linalg.norm(m["pos"] - env._pose()[0]) - env.robot_r - m["hw"]
    assert not info.get("hit_moving"), "pedestrian walked into the stopped rover"
    assert m["speed"] < 0.05 and gap > 0.2, f"pedestrian speed {m['speed']:.2f}, gap {gap:.2f}"
    print(f"[ok] (avoid on) pedestrian stopped {gap:.2f} m from the rover on a 1 m path")
    env.close()


def test_pedestrian_passes_on_wide_path():
    """movers_avoid_rover=True, 2 m path: the pedestrian steps around the stopped rover."""
    env = env_at(mode="pivot", movers_avoid_rover=True)
    custom_scene(env, [straight(width=2.0)], (12, 10), 0.0, [(25, 10)],
                 movers=[("pedestrian", 0, 15.0, 0.0, -1, 1.2)])
    info, _ = run(env, 3, 40)
    m = env.movers[0]
    assert not info.get("hit_moving"), "pedestrian walked into the rover"
    assert m["pos"][0] < env._pose()[0][0] - 0.5, "pedestrian never got past the rover"
    print(f"[ok] (avoid on) pedestrian walked around the rover on a 2 m path")
    env.close()


def test_moving_collision():
    """Rover and a pedestrian head toward each other on a 1 m path: counted as a moving-object hit."""
    env = env_at()
    custom_scene(env, [straight(width=1.0)], (12, 10), 0.0, [(25, 10)],
                 movers=[("pedestrian", 0, 15.0, 0.0, -1, 1.2)])
    info, _ = run(env, 0, 40)
    assert info.get("hit_moving") == 1.0, f"expected moving collision, got {info}"
    print(f"[ok] moving-object collision detected after {info['episode_steps']} steps")
    env.close()


def test_sticks_drive_over():
    """Sticks lying across the path: the wheels climb over them, no collision, lidar can't see them."""
    env = env_at()
    # yaw 0 -> stick axis along y, i.e. across a path that runs along x
    sticks = [((10.0, 10.0), 0.0, 0.7, 0.01), ((11.5, 10.1), 0.3, 0.6, 0.0125)]  # 2 and 2.5 cm thick
    obs0 = custom_scene(env, [straight(width=2.0)], (8.5, 10), 0.0, [(20, 10)], sticks=sticks)
    assert np.all(obs0[:24] > 0.99), "lidar should not see sticks lying on the ground"
    stick_ids = {s["body"] for s in env.sticks}
    touched, max_z = False, 0.0
    for _ in range(40):
        _, _, term, trunc, info = env.step(0)
        touched |= any(c[2] in stick_ids for c in env.bc.getContactPoints(bodyA=env.rover))
        max_z = max(max_z, env._pose()[2])
        if term or trunc:
            break
    pos, _, z0, _ = env._pose()
    assert touched, "rover never touched a stick"
    assert not info.get("collision") and not info.get("off_path"), f"stick caused failure: {info}"
    assert pos[0] > 12.0, f"rover only got to x={pos[0]:.2f}"
    print(f"[ok] drove over 2 sticks (lidar can't see them): chassis bumped up "
          f"{(max_z - z0) * 100:.1f} cm, reached x={pos[0]:.1f} m")
    env.close()


def test_movers_stay_on_paths(steps=300):
    env = RoverBulletEnv(level=3, noise=False)
    env.reset(seed=5)
    bad = 0
    for _ in range(steps):
        _, _, term, trunc, _ = env.step(3)
        for m in env.movers:
            if not env.on_path(m["pos"])[0]:
                bad += 1
        if term or trunc:
            env.reset()
    assert bad == 0, f"{bad} mover positions were off the path"
    print(f"[ok] moving objects stayed on the paths for {steps} steps")
    env.close()


def test_parked_objects_leave_room(maps=30):
    """Every parked object leaves at least min_passable of path width beside it."""
    env = RoverBulletEnv(level=3)
    worst = np.inf
    for seed in range(maps):
        env.reset(seed=seed)
        for o in env.statics:
            if o["path"] is None:
                continue
            _, _, half = env.paths[o["path"]].frame(o["s"])
            # width left on the wider side of the object
            free = max(half - (o["d"] + o["hw"]), (o["d"] - o["hw"]) + half)
            worst = min(worst, free)
    assert worst >= env.min_passable - 0.05, f"only {worst:.2f} m left beside a parked object"
    print(f"[ok] parked objects always leave >= {worst:.2f} m to pass ({maps} maps)")
    env.close()


def test_history():
    """history=4: 4 frames of 55 values, newest first; each step shifts the old ones back."""
    env = RoverBulletEnv(level=1, noise=False, history=4)
    obs, _ = env.reset(seed=3)
    assert obs.shape == (220,) and env.observation_space.shape == (220,)
    assert all(np.array_equal(obs[0:55], obs[55 * k:55 * (k + 1)]) for k in range(4)), \
        "at the start every frame should be the first frame"
    prev = obs.copy()
    obs, *_ = env.step(0)
    assert np.array_equal(obs[55:110], prev[0:55]) and np.array_equal(obs[110:165], prev[55:110]), \
        "frames should shift back by one each step"
    print("[ok] history=4: 220 values, newest frame first, older frames shift back each step")
    env.close()


def test_traffic_penalty():
    """A pedestrian walking at the stopped rover costs reward before it arrives; one walking away doesn't."""
    def rewards(direction, start_s):
        env = env_at(mode="pivot")
        custom_scene(env, [straight(width=2.0)], (12, 10.5), 0.0, [(12.2, 10.5)],
                     movers=[("pedestrian", 0, start_s, 0.5, direction, 1.2)])
        env.goal_r = env.waypoint_r = 0.01            # keep the episode going
        pens = []
        for _ in range(12):
            pos = env._pose()[0]
            env.step(3)
            pens.append(env._traffic_penalty(env._pose()[0], np.zeros(2)))
        env.close()
        return np.array(pens)

    toward = rewards(-1, 14.0)       # starts 4 m ahead, walking at the rover
    away = rewards(+1, 11.0)         # starts 1 m ahead, walking away
    assert toward.min() < -0.03, f"approaching pedestrian should cost reward, worst {toward.min():.3f}"
    assert np.all(away == 0.0), f"pedestrian walking away shouldn't cost anything: {away}"
    print(f"[ok] traffic penalty: approaching pedestrian down to {toward.min():.3f}/step, "
          f"walking away 0")


def test_random_agent(episodes=25):
    print("\nrandom agent (expect ~0 success):")
    keys = ["is_success", "hit_static", "hit_moving", "off_path", "timeout"]
    for level in LEVELS:
        env = RoverBulletEnv(level=level)
        res = []
        for ep in range(episodes):
            env.reset(seed=ep)
            done = False
            while not done:
                _, _, term, trunc, info = env.step(env.action_space.sample())
                done = term or trunc
            res.append([info[k] for k in keys])
        m = np.mean(res, axis=0)
        print(f"  level {level}: " + "  ".join(f"{k} {v:.2f}" for k, v in zip(keys, m)))
        env.close()


def test_speed(n=1000):
    print()
    for level in LEVELS:
        env = RoverBulletEnv(level=level)
        env.reset(seed=0)
        t0 = time.perf_counter()
        for _ in range(n):
            _, _, term, trunc, _ = env.step(env.action_space.sample())
            if term or trunc:
                env.reset()
        print(f"[speed] level {level}: {n / (time.perf_counter() - t0):,.0f} steps/s "
              f"(single env, resets included)")
        env.close()


def save_previews():
    import imageio
    frames = []
    for level in LEVELS:
        env = RoverBulletEnv(level=level, render_mode="rgb_array")
        env.reset(seed=level + 11)
        run(env, 3, 2)
        frames.append(env._render_topdown(view=16.0))
        env.close()
    imageio.imwrite("bullet_levels.png", np.concatenate(frames, axis=1))
    print("[ok] saved bullet_levels.png (levels 0-3, top-down around the rover)")


def save_videos(max_steps=150, seed_base=40):
    """A short clip of each level for both rovers, driven by the hand-written baseline.
    Saved to videos/ as MP4 (needs imageio-ffmpeg) or GIF otherwise."""
    import os
    import imageio
    from baselines import heuristic_policy
    try:
        import imageio_ffmpeg  # noqa: F401
        ext = "mp4"
    except ImportError:
        ext = "gif"
    os.makedirs("videos", exist_ok=True)
    print()
    for mode in ("pivot", "arc"):
        for level in LEVELS:
            env = RoverBulletEnv(mode=mode, level=level, render_mode="rgb_array")
            obs, _ = env.reset(seed=seed_base + level)
            frames, info = [env.render()], {}
            for _ in range(max_steps):
                obs, _, term, trunc, info = env.step(heuristic_policy(obs))
                frames.append(env.render())
                if term or trunc:
                    break
            frames += [frames[-1]] * 5                   # hold the last frame for 1 s
            path = f"videos/level{level}_{mode}.{ext}"
            if ext == "mp4":
                imageio.mimsave(path, frames, fps=5, macro_block_size=1)
            else:
                imageio.mimsave(path, frames[::2], duration=400, loop=0)
            outcome = ("reached goal" if info.get("is_success") else
                       "hit object" if info.get("collision") else
                       "left path" if info.get("off_path") else "still driving")
            print(f"[ok] saved {path} ({len(frames) - 5} steps, {outcome})")
            env.close()


if __name__ == "__main__":
    test_api()
    test_actions()
    test_object_lidar()
    test_lidar_backends_agree()
    test_sidewalk_center()
    test_sidewalk_occlusion()
    test_off_path()
    test_waypoints()
    test_static_collision()
    test_pedestrian_ignores_rover()
    test_pedestrian_yields_on_narrow_path()
    test_pedestrian_passes_on_wide_path()
    test_moving_collision()
    test_sticks_drive_over()
    test_movers_stay_on_paths()
    test_parked_objects_leave_room()
    test_history()
    test_traffic_penalty()
    test_random_agent()
    test_speed()
    save_previews()
    save_videos()
#!/usr/bin/env python3
"""G-5 render smoke test: 2 episodes of a G-3 policy at 480p to mp4.

Runs only on a policy that reaches (DM-E1's G-5 was skipped because its
pilot never approached the nut). One nut face carries an orange marker so
the object's orientation is legible, a cyan marker carries the
end-effector's yaw so alignment is legible, and a HUD line reports the
live distance and misalignment against their tolerances.

Three notes on method:
  * Both markers are injected into the render scene only (mjv_initGeom on
    MjvScene). The declared scene XML and the physics are untouched.
  * Frames are piped to /usr/bin/ffmpeg as rawvideo. imageio-ffmpeg is not
    installed and this avoids adding a dependency mid-series.
  * `state()`/`metrics()` read d.xpos, which mj_step leaves one 2 ms
    substep behind qpos (1/40 of a control period at frame-skip 40). That
    staleness is uniform across DM-E1/E1b/E1c, training and evaluation
    alike, so it is reported, not patched: patching it here would make the
    video disagree with every measured number in the series.
"""
import os, sys, json, subprocess
import numpy as np
import torch
import mujoco
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dme1_env as E

G0 = json.load(open(os.path.expanduser("~/Documents/rl/results_DME1b/gate_g0.json")))
E.FRAME_SKIP = G0["chosen_frame_skip"]
RES = os.path.expanduser("~/Documents/rl/results_DME1c")
E.RES = RES
import dme1 as M
M.RES = RES
W, H, FPS = 854, 480, 25
FFMPEG = "/usr/bin/ffmpeg"
MARK_R = 0.055            # marker radius from the nut centre, metres
EE_MARK_R, EE_MARK_DZ = 0.080, 0.06   # yaw arm and lift for the EE marker


def load_actor(path):
    ck = torch.load(path, map_location=M.DEV, weights_only=False)
    from stable_baselines3 import SAC
    model = SAC("MlpPolicy", M.PandaEnv(ck["enc"], ck["w"], seed=0), seed=0,
                gamma=E.GAMMA, device=M.DEV, verbose=0,
                policy_kwargs=dict(features_extractor_class=M.Enc,
                                   features_extractor_kwargs=dict(project=False),
                                   share_features_extractor=False))
    model.policy.actor.load_state_dict(ck["actor"])
    model.policy.set_training_mode(False)
    return model, ck["enc"]


def _sphere(scene, pos, rgba, r=0.012):
    """Decorative geom, render-side only."""
    if scene.ngeom >= scene.maxgeom:
        return False
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([r, 0, 0]), np.asarray(pos, np.float64),
                        np.eye(3).ravel(), np.asarray(rgba, np.float32))
    scene.ngeom += 1
    return True


def _hud(frames, lines):
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    out = []
    for fr, txt in zip(frames, lines):
        im = Image.fromarray(fr)
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, W, 28], fill=(0, 0, 0))
        dr.text((8, 5), txt, fill=(255, 255, 255), font=font)
        out.append(np.asarray(im))
    return out


def _encode(frames, out_mp4):
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
           "-crf", "23", out_mp4]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for fr in frames:
        p.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
    p.stdin.close()
    err = p.stderr.read().decode()[:400]
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {err}")
    return err


def render(actor_path, out_mp4, episodes=2, start_ids=(0, 1)):
    model, enc = load_actor(actor_path)
    ev = M.EvalSet()
    renderer = mujoco.Renderer(E.MODEL, height=H, width=W)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 140, -25, 1.6
    cam.lookat[:] = (0.45, 0.0, 0.25)
    frames, lines, per_ep = [], [], []
    for ep in start_ids[:episodes]:
        env = E.VecPanda(1, seed=0); env.reset()
        d = env.d[0]
        d.qpos[:] = ev.qpos[ep]; d.qvel[:] = ev.qvel[ep]
        d.ctrl[:E.NJ] = ev.qpos[ep][:E.NJ]; d.ctrl[E.NJ] = E.FINGER_CTRL
        env.nut[0] = ev.nut[ep]; env.phi[0] = ev.phi[ep]
        d.mocap_pos[E.NUT_MOCAP] = (ev.nut[ep][0], ev.nut[ep][1], E.NUT_Z)
        c, s = np.cos(ev.phi[ep]/2), np.sin(ev.phi[ep]/2)
        d.mocap_quat[E.NUT_MOCAP] = (c, 0, 0, s)
        mujoco.mj_forward(env.m, d)
        hit = False
        for t in range(E.EP_LEN):
            st = env.state()
            a, _ = model.predict(E.obs(st, enc), deterministic=True)
            env.step(a)
            dd, mm = env.metrics()
            suc, reach = E.success(float(dd[0]), float(mm[0]))
            hit = hit or suc
            renderer.update_scene(d, cam)
            phi = float(env.phi[0])
            _sphere(renderer.scene,
                    (env.nut[0, 0] + MARK_R*np.cos(phi),
                     env.nut[0, 1] + MARK_R*np.sin(phi), E.NUT_Z),
                    (1.0, 0.45, 0.0, 1.0))
            p, yaw = E.ee_pose(d)
            # Lifted clear of the gripper mesh: measured, a marker at the EE
            # plane is fully occluded (0 cyan pixels at r<=0.016) until it is
            # raised. EE_MARK_DZ=0.06 gives 72 px at the home pose.
            _sphere(renderer.scene,
                    (p[0] + EE_MARK_R*np.cos(yaw), p[1] + EE_MARK_R*np.sin(yaw),
                     p[2] + EE_MARK_DZ),
                    (0.0, 0.85, 1.0, 1.0), r=0.015)
            frames.append(renderer.render())
            # Kept under 854 px: DejaVuSansMono-18 is ~11 px/char, so the
            # line must stay inside ~77 characters or the status word clips.
            lines.append(
                f"s{ep} t{t+1:3d}/{E.EP_LEN}  d {dd[0]:.3f}/{E.D_TOL:.3f} m"
                f"  mis {np.rad2deg(mm[0]):+6.1f}/{np.rad2deg(E.ANG_TOL):.1f} deg"
                f"  {'ALIGNED' if suc else ('REACHED' if reach else '-')}")
        per_ep.append(dict(start=int(ep), final_d=float(dd[0]),
                           final_mis_deg=float(np.rad2deg(mm[0])),
                           nut_yaw_deg=round(float(np.rad2deg(ev.phi[ep])), 1),
                           reached=bool(reach), aligned_any_step=bool(hit)))
    renderer.close()
    frames = _hud(frames, lines)
    _encode(frames, out_mp4)
    return dict(episodes=episodes, frames=len(frames), width=W, height=H,
                fps=FPS, path=os.path.basename(out_mp4),
                size_mb=round(os.path.getsize(out_mp4)/1e6, 2),
                markers="orange = marked nut face (object yaw); "
                        "cyan = end-effector yaw",
                per_episode=per_ep)


if __name__ == "__main__":
    ap = sys.argv[1]
    rec = render(ap, os.path.join(RES, "g5_smoke_480p.mp4"))
    rec["actor"] = os.path.basename(ap)
    json.dump(rec, open(os.path.join(RES, "gate_g5.json"), "w"), indent=1)
    print(json.dumps(rec, indent=1), flush=True)

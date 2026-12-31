"""contact sheet of a trajectory with MuJoCo's rasteriser: quickview.py traj.npz out.png t0 t1 n [azimuth]"""
import os; os.environ["MUJOCO_GL"] = "osmesa"
import sys, numpy as np, mujoco
from PIL import Image, ImageDraw
import physmodel as P
x = P.xml().replace("<worldbody>", '<visual><global offwidth="800" offheight="800"/></visual><asset><texture name="g" type="2d" builtin="checker" rgb1=".5 .5 .5" rgb2=".6 .6 .6" width="300" height="300"/><material name="g" texture="g" texrepeat="20 20"/></asset><worldbody><light pos="1 -2 4" dir="-.2 .4 -1"/>', 1).replace('name="floor"', 'name="floor" material="g"')
m = mujoco.MjModel.from_xml_string(x); d = mujoco.MjData(m)
for g in range(m.ngeom):
    b = m.body(m.geom_bodyid[g]).name
    if b != "world":
        m.geom_rgba[g] = [.9, .3, .25, 1] if b.endswith("R") else [.25, .45, .9, 1] if b.endswith("L") else [.85, .75, .6, 1]
z = np.load(sys.argv[1]); q = z["q"]; dt = float(z["dt"]); f = z["f"]
t0, t1, n = float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]); az = float(sys.argv[6]) if len(sys.argv) > 6 else 90
S = 300; r = mujoco.Renderer(m, S, S); cam = mujoco.MjvCamera(); cam.lookat[:] = [0, 0, .85]; cam.distance = 4.2; cam.elevation = -8; cam.azimuth = az
cols = 8; rows = -(-n // cols); W = Image.new("RGB", (cols * S, rows * S))
for i, t in enumerate(np.linspace(t0, t1, n)):
    k = min(int(round(t / dt)), len(q) - 1); d.qpos[:] = q[k]; mujoco.mj_forward(m, d)
    cam.lookat[:2] = d.subtree_com[0][:2]; r.update_scene(d, cam); im = Image.fromarray(r.render())
    fz = f[k].reshape(4, 6)[:, 2] * 100; ImageDraw.Draw(im).text((5, 5), f"t={k*dt:.2f} Fz L{fz[0]:.0f} R{fz[1]:.0f} feet {fz[2]:.0f} {fz[3]:.0f}", fill=(255, 255, 0))
    W.paste(im, (i % cols * S, i // cols * S))
W.save(sys.argv[2])

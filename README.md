# Five airflares

A photorealistic 3D render of a b-boy kicking into **five consecutive airflares**, landing on his feet and standing up.
Nothing is keyframed by hand or motion-captured: the motion is the solution of a physics problem, and the picture is path-traced.

Result: `output/airflares_1080p.mp4` (1920x1080, 30 fps, 8.4 s)

## How it works

| Step | Script | What happens |
|---|---|---|
| Athlete | `character.py` | MakeHuman base mesh morphed into an athletic 1.76 m man; clothes, eyes and skin weights fitted |
| Body model | `physmodel.py` | 51-DoF rigid-body model generated from the same skeleton, 68 kg, de Leva segment masses |
| Choreography | `choreo.py`, `solve_motion.py` | Contact schedule (which hand/foot is down when) and loose style targets (trunk lean, leg V, 360 deg per rep) |
| Physics | `trajopt.py` | Sparse Gauss-Newton solve for the whole body motion **and** all contact forces at once |
| Audit | `verify.py` | Independent checks and a full forward simulation in MuJoCo |
| Skinning | `skin.py` | Blend of dual-quaternion and linear skinning, twist distribution, palms flattening on the floor |
| Cloth | `cloth.py` | XPBD simulation of T-shirt and joggers: stretch, shear, bending, air drag, friction against the body |
| Render | `scene.py` | Blender Cycles: subsurface skin, 80k hair strands, woven fabric, sunlit loft, motion blur, depth of field |

### What "real physics" means here

At every instant `M(q) a + bias = joint torques + J' * contact forces`, with **zero** outside force on the pelvis. Contact forces
have to push (never pull), stay inside the friction cone and under the palm; joint torques stay within strong-athlete limits.
`verify.py` reports:

- five airborne phases of 0.30 s; the centre of mass falls at 9.79 m/s2 and angular momentum is constant in each
- peak load on a single hand 2.45x body weight; friction coefficient needed at most 0.81
- planted palms slip 5 mm at most
- MuJoCo integrates the full routine from the first frame with a free pelvis: the centre of mass stays within 0.4 cm and pelvis
  orientation within 5.6 deg of the solution, using a median balance correction of 2 N through the planted hands and feet

Limits: style targets come from written descriptions of the move, not from motion capture. Cloth does not collide with itself.
The torque limits are estimates, not measurements of a specific athlete.

## Run it

```bash
pip install -r requirements.txt
```

```bash
scripts/make.sh
```

Needs Python 3.13, `ffmpeg`, `dpkg-deb` and about 3 GB of disk. On 4 CPU cores the physics takes about 5-10 minutes, cloth about 7,
and the 253 frames about 3 hours (`SPP=8 scripts/render.sh` is faster). `scripts/render.sh` resumes where it stopped.

Character assets are downloaded from MakeHuman / MPFB and are not stored here.

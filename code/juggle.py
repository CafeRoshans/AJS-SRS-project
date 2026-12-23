"""Модель MuJoCo: два двухзвенных манипулятора с чашками и мячи (плоскость x-z или 3D); управление по расчётному моменту."""
import numpy as np, mujoco
from params import Params, G
from planner import fk, ik, build_schedule

CUP_HALF = 0.045
WALL_LEN = 0.035
WALL_ANG = np.radians(55)
AXIS = (0.0, -1.0, 0.0)


def _quat(angle):
    return [np.cos(angle / 2), 0.0, -np.sin(angle / 2), 0.0]


def joint_traj(P, S, name, dt_tab=2.5e-4, path=None, t_from=None):
    """Таблица желаемых углов/скоростей/ускорений суставов вдоль траектории схвата."""
    base = (P.xA_base, P.z_sh) if name == "A" else (P.xB_base, P.zB_base)
    t = np.arange(-P.T_hold if t_from is None else t_from, S["t_end"] + 0.05, dt_tab)
    p, _, a = (S[name] if path is None else path)(t)
    relative = p - P.offset(t)[0] if name == "B" and P.moving else p
    if P.use_3d:
        dh = P.dh_A if name == "A" and P.dh_A else (P.dh_B if name == "B" and P.dh_B else None)
        if dh is None or len(dh) <= 2:
            # 2R в 3D: аналитическая ИК в плоскости x-z (y=0)
            q = np.unwrap(ik(relative[:, [0, 2]], P.l1, P.l2, base, P.elbow_up), axis=0)
        else:
            from kinematics_dh import ik_dh, base_pose_3d
            bp = base_pose_3d((base[0], 0.0, base[1]))
            q = np.zeros((len(t), len(dh)))
            q0 = np.zeros(len(dh))
            for i in range(len(t)):
                T_tgt = np.eye(4)
                T_tgt[:3, 3] = relative[i]
                q[i] = ik_dh(T_tgt, dh, bp, q0, max_iter=50, check=False, use_2d=False)
                q0 = q[i]
            q = np.unwrap(q, axis=0)
    else:
        q = np.unwrap(ik(relative, P.l1, P.l2, base, P.elbow_up), axis=0)
        if P.wrist:
            phi = np.arctan2(a[:, 1] + G + P.wrist_eps * G, a[:, 0])
            phi = np.clip(phi, np.pi / 2 - P.wrist_max, np.pi / 2 + P.wrist_max)
            kn = (S[name] if path is None else path).knots; mask = np.zeros(len(t), bool)
            isg = [abs(k[3][0]) < 1e-9 and abs(k[3][-1] + G) < 1e-9 and np.linalg.norm(k[2]) > 1e-9 for k in kn]
            for i in range(len(kn) - 1):
                if isg[i] and isg[i + 1]:
                    mask |= (t >= kn[i][0]) & (t <= kn[i + 1][0])
            phi = np.where(mask, phi, np.pi / 2)
            w = max(1, int(P.wrist_smooth / dt_tab)); ker = np.ones(w) / w
            phi = np.convolve(np.pad(phi, (w, w), mode="edge"), ker, mode="same")[w:-w]
            q3 = phi - np.pi / 2 - (q[:, 0] + q[:, 1]); q3 = q3 - 2 * np.pi * np.round(q3[0] / (2 * np.pi))
            q = np.column_stack([q, np.unwrap(q3)])
    qd = np.gradient(q, dt_tab, axis=0); qdd = np.gradient(qd, dt_tab, axis=0)
    return dict(t=t, q=q, qd=qd, qdd=qdd, p=p, base=base)


def _add_ball(spec, P, suffix, color):
    ball = spec.worldbody.add_body(name="ball" + suffix)
    ball.add_joint(name="bx" + suffix, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0])
    if P.use_3d:
        ball.add_joint(name="by_slide" + suffix, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0])
    ball.add_joint(name="bz" + suffix, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
    ball.add_joint(name="bqy" + suffix, type=mujoco.mjtJoint.mjJNT_HINGE, axis=AXIS)
    if P.use_3d:
        ball.add_joint(name="bqx" + suffix, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[1, 0, 0])
        ball.add_joint(name="bqz" + suffix, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1])
    ball.add_geom(name="ballgeom" + suffix, type=mujoco.mjtGeom.mjGEOM_SPHERE,
                  size=[P.r_ball, 0, 0], mass=P.m_ball, rgba=color,
                  friction=[0.8, 0.002, 0.0001], solref=[0.006, 1])


def build_model(P: Params, alpha):
    spec = mujoco.MjSpec()
    spec.option.timestep = P.dt; spec.option.integrator = mujoco.mjtIntegrator.mjINT_RK4
    spec.option.gravity = [0, 0, -G]
    spec.add_material  # noqa
    for nm, xb in (("A", P.xA_base), ("B", P.xB_base)):
        b1 = spec.worldbody.add_body(name=f"link1{nm}", pos=[xb, 0, P.z_sh if nm == "A" else P.zB_base])
        if nm == "B" and P.moving:
            for coord, axis in (("x", [1, 0, 0]), ("z", [0, 0, 1])):
                b1.add_joint(name="base_" + coord, type=mujoco.mjtJoint.mjJNT_SLIDE,
                             axis=axis, armature=1e5)
        b1.add_joint(name=f"q1{nm}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=AXIS, damping=0.02)
        b1.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, P.l1, 0, 0], size=[0.02, 0, 0], mass=0.8,
                    rgba=[0.3, 0.45, 0.8, 1] if nm == "A" else [0.85, 0.5, 0.2, 1], contype=0, conaffinity=0)
        b2 = b1.add_body(name=f"link2{nm}", pos=[P.l1, 0, 0])
        b2.add_joint(name=f"q2{nm}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=AXIS, damping=0.02)
        b2.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, P.l2, 0, 0], size=[0.017, 0, 0], mass=0.5,
                    rgba=[0.3, 0.45, 0.8, 1] if nm == "A" else [0.85, 0.5, 0.2, 1], contype=0, conaffinity=0)
        cup = b2.add_body(name=f"cup{nm}", pos=[P.l2, 0, 0], quat=_quat(0.0 if P.wrist and not P.use_3d else alpha[nm]))
        if P.wrist and not P.use_3d:
            cup.add_joint(name=f"q3{nm}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=AXIS, damping=0.002)
        cup.add_site(name=f"hand{nm}", pos=[0, 0, 0], size=[0.006, 0, 0], rgba=[1, 0, 0, 1])
        kw = dict(friction=[0.8, 0.002, 0.0001], solref=[0.006, 1], rgba=[0.55, 0.55, 0.55, 1])
        cup.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, -0.005], size=[CUP_HALF, 0.04, 0.005], mass=0.08, **kw)
        for sgn in (+1, -1):
            c = np.array([sgn * (CUP_HALF + WALL_LEN * np.cos(WALL_ANG)), 0, WALL_LEN * np.sin(WALL_ANG)])
            cup.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(c), quat=_quat(sgn * WALL_ANG),
                         size=[WALL_LEN, 0.04, 0.003], mass=0.03, **kw)
        for jn in ([f"q1{nm}", f"q2{nm}"] + ([f"q3{nm}"] if P.wrist and not P.use_3d else [])):
            lim = 25 if jn.startswith("q3") else 120
            spec.add_actuator(name=f"m_{jn}", target=jn, trntype=mujoco.mjtTrn.mjTRN_JOINT, gear=[1, 0, 0, 0, 0, 0],
                              ctrlrange=[-lim, lim], ctrllimited=True)
    _add_ball(spec, P, "", [0.9, 0.15, 0.15, 1])
    if P.n_balls >= 2:
        _add_ball(spec, P, "2", [0.05, 0.7, 0.52, 1])
    if P.n_balls == 3:
        _add_ball(spec, P, "3", [0.62, 0.3, 0.9, 1])
    model = spec.compile()
    return model, mujoco.MjData(model)


class Controller:
    def __init__(self, model, tabs, kp=2500.0, kd=100.0, wrist=False, compensate_damping=False, n_per_arm=None):
        self.compensate_damping = compensate_damping
        self.m, self.tabs, self.kp, self.kd = model, tabs, kp, kd
        if n_per_arm is not None:
            n = n_per_arm
            self.names = [f"q{i+1}A" for i in range(n)] + [f"q{i+1}B" for i in range(n)]
        else:
            self.names = ["q1A", "q2A", "q3A", "q1B", "q2B", "q3B"] if wrist else ["q1A", "q2A", "q1B", "q2B"]
            n = 3 if wrist else 2
        self.n = n
        self.jid = [model.joint(nm).id for nm in self.names]
        self.qadr = np.array([model.jnt_qposadr[j] for j in self.jid])
        self.dadr = np.array([model.jnt_dofadr[j] for j in self.jid])
        self.arm = {"A": list(range(n)), "B": list(range(n, 2 * n))}
        self.M = np.zeros((model.nv, model.nv))

    def desired(self, t):
        nq = 2 * self.n; qd = np.zeros(nq); vd = np.zeros(nq); ad = np.zeros(nq)
        for nm, idx in self.arm.items():
            tb = self.tabs[nm]; k = np.clip(np.searchsorted(tb["t"], t) - 1, 0, len(tb["t"]) - 2)
            f = np.clip((t - tb["t"][k]) / (tb["t"][k + 1] - tb["t"][k]), 0, 1)
            for arr, key in ((qd, "q"), (vd, "qd"), (ad, "qdd")):
                arr[idx] = (1 - f) * tb[key][k] + f * tb[key][k + 1]
        return qd, vd, ad

    def torque(self, d, t):
        qd, vd, ad = self.desired(t)
        q = d.qpos[self.qadr]; v = d.qvel[self.dadr]
        mujoco.mj_fullM(self.m, d, self.M)
        acc = ad + self.kd * (vd - v) + self.kp * (qd - q)
        Maa = self.M[np.ix_(self.dadr, self.dadr)]
        tau = Maa @ acc + d.qfrc_bias[self.dadr]
        if self.compensate_damping:
            tau -= d.qfrc_passive[self.dadr]
        return tau, qd - q


def init_state(model, data, ctrl, P, t0, v_ball=(0.0, 0.0), v_ball2=None, airborne=None):
    qd, vd, ad = ctrl.desired(t0)
    data.qpos[ctrl.qadr] = qd; data.qvel[ctrl.dadr] = vd
    if P.moving:
        data.qvel[base_indices(model)[1]] = P.offset(t0)[1]
    mujoco.mj_forward(model, data)

    def place(suffix, center, velocity):
        if P.use_3d:
            for axis, pos, vel in zip("xyz", center, velocity):
                jname = "by_slide" + suffix if axis == "y" else "b" + axis + suffix
                joint = data.joint(jname)
                joint.qpos[0] = pos; joint.qvel[0] = vel
        else:
            for axis, pos, vel in zip("xz", center, velocity):
                joint = data.joint("b" + axis + suffix)
                joint.qpos[0] = pos; joint.qvel[0] = vel

    for hand, suffix, velocity in (("A", "", v_ball), ("B", "2", v_ball2)):
        if velocity is not None:
            site = data.site("hand" + hand)
            center = site.xpos + site.xmat.reshape(3, 3)[:, 2] * P.cup_d
            if P.use_3d:
                place(suffix, center, velocity)
            else:
                place(suffix, center[[0, 2]], velocity)
    if airborne is not None:
        place("3", *airborne)
    mujoco.mj_forward(model, data)


def base_indices(model):
    ids = [model.joint("base_" + axis).id for axis in "xz"]
    return model.jnt_qposadr[ids], model.jnt_dofadr[ids]
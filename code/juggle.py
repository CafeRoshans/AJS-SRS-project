"""Модель MuJoCo: пространственные манипуляторы (yaw + pitch из DH + запястье), чашки, мячи."""
import numpy as np, mujoco
from params import Params, G
from planner import ik
from kinematics_dh import ik_dh, dh_from_2r, base_pose_2d

CUP_HALF = 0.045
WALL_LEN = 0.035
WALL_ANG = np.radians(55)
AXIS = (0.0, -1.0, 0.0)
ZAXIS = (0.0, 0.0, 1.0)


def _quat(angle):
    return [np.cos(angle / 2), 0.0, -np.sin(angle / 2), 0.0]


def _arm_dh(P, name):
    if name == "A" and P.dh_A:
        return P.dh_A
    if name == "B" and P.dh_B:
        return P.dh_B
    return dh_from_2r(P.l1, P.l2)


def _plan_dh(P, name):
    """DH-схема, по которой планировщик решает обратную задачу (оценка длин звеньев); по умолчанию истинная."""
    est = P.plan_dh_A if name == "A" else P.plan_dh_B
    return est if est else _arm_dh(P, name)


def joint_traj(P, S, name, dt_tab=2.5e-4, path=None, t_from=None):
    base = (P.xA_base, P.z_sh) if name == "A" else (P.xB_base, P.zB_base)
    dh = _plan_dh(P, name)
    t = np.arange(-P.T_hold if t_from is None else t_from, S["t_end"] + 0.05, dt_tab)
    p, _, a = (S[name] if path is None else path)(t)
    relative = p - P.offset(t)[0] if name == "B" and P.moving else p

    if P.use_3d:
        bx = P.xA_base if name == "A" else P.xB_base
        bz = P.z_sh if name == "A" else P.zB_base
        dx = relative[:, 0] - bx
        dy = relative[:, 1]
        dz = relative[:, 2] - bz

        # Знаковая дальность: для dx < 0 (рука B бросает назад) рыскание берётся в (-π/2, π/2),
        # а радиальная координата отрицательна. Так угол рыскания непрерывен при любом y.
        sgn = np.where(dx >= 0, 1.0, -1.0)
        yaw = np.arctan2(sgn * dy, sgn * dx)
        x_ik = sgn * np.hypot(dx, dy)

        if len(dh) <= 2:
            qp = np.unwrap(ik(np.stack([x_ik, dz], axis=-1),
                              dh[0][0], dh[1][0], (0.0, 0.0), P.elbow_up), axis=0)
        else:
            # Избыточная схема (N > 2 звеньев) в плоской задаче: лишние суставы удерживаются на заданном изгибе
            # P.posture, остальная часть эквивалентна 2R со вторым звеном w = a2 + a3·e^{i b} + a4·e^{2i b} + ...
            lens = [d[0] for d in dh]
            w_c = lens[1] + sum(lens[k] * np.exp(1j * (k - 1) * P.posture) for k in range(2, len(lens)))
            L2, delta = abs(w_c), np.angle(w_c)
            q2 = ik(np.stack([x_ik, dz], axis=-1), lens[0], L2, (0.0, 0.0), P.elbow_up)
            q2[:, 1] -= delta
            qp = np.unwrap(np.column_stack([q2, np.full((len(t), len(dh) - 2), P.posture)]), axis=0)

        if P.wrist:
            a_r = a[:, 0] * np.cos(yaw) + a[:, 1] * np.sin(yaw)
            a_t = -a[:, 0] * np.sin(yaw) + a[:, 1] * np.cos(yaw)
            f_z = a[:, 2] + G + P.wrist_eps * G
            phi = np.arctan2(f_z, a_r)
            beta = -np.arctan2(a_t, np.hypot(a_r, f_z))
            phi = np.clip(phi, np.pi / 2 - P.wrist_max, np.pi / 2 + P.wrist_max)
            kn = (S[name] if path is None else path).knots
            mask = np.zeros(len(t), bool)
            isg = [abs(k[3][0]) < 1e-9 and abs(k[3][-1] + G) < 1e-9 and np.linalg.norm(k[2]) > 1e-9 for k in kn]
            for i in range(len(kn) - 1):
                if isg[i] and isg[i + 1]:
                    mask |= (t >= kn[i][0]) & (t <= kn[i + 1][0])
            phi = np.where(mask, phi, np.pi / 2)
            w = max(1, int(P.wrist_smooth / dt_tab)); ker = np.ones(w) / w
            phi = np.convolve(np.pad(phi, (w, w), mode="edge"), ker, mode="same")[w:-w]
            qW = phi - np.pi / 2 - np.sum(qp, axis=1)
            qW = qW - 2 * np.pi * np.round(qW[0] / (2 * np.pi))
            cols = [yaw, qp, np.unwrap(qW)]
            if P.wrist_roll:
                beta = np.clip(np.where(mask, beta, 0.0), -P.wrist_max, P.wrist_max)
                beta = np.convolve(np.pad(beta, (w, w), mode="edge"), ker, mode="same")[w:-w]
                cols.append(beta)
            q = np.column_stack(cols)
        else:
            q = np.column_stack([yaw, qp])
    else:
        q = np.unwrap(ik(relative, dh[0][0], dh[1][0], base, P.elbow_up), axis=0)
        if P.wrist:
            phi = np.arctan2(a[:, 1] + G + P.wrist_eps * G, a[:, 0])
            phi = np.clip(phi, np.pi / 2 - P.wrist_max, np.pi / 2 + P.wrist_max)
            kn = (S[name] if path is None else path).knots
            mask = np.zeros(len(t), bool)
            isg = [abs(k[3][0]) < 1e-9 and abs(k[3][-1] + G) < 1e-9 and np.linalg.norm(k[2]) > 1e-9 for k in kn]
            for i in range(len(kn) - 1):
                if isg[i] and isg[i + 1]:
                    mask |= (t >= kn[i][0]) & (t <= kn[i + 1][0])
            phi = np.where(mask, phi, np.pi / 2)
            w = max(1, int(P.wrist_smooth / dt_tab)); ker = np.ones(w) / w
            phi = np.convolve(np.pad(phi, (w, w), mode="edge"), ker, mode="same")[w:-w]
            q3 = phi - np.pi / 2 - (q[:, 0] + q[:, 1])
            q3 = q3 - 2 * np.pi * np.round(q3[0] / (2 * np.pi))
            q = np.column_stack([q, np.unwrap(q3)])

    qd = np.gradient(q, dt_tab, axis=0)
    qdd = np.gradient(qd, dt_tab, axis=0)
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
    spec.option.timestep = P.dt
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_RK4
    spec.option.gravity = [0, 0, -G]

    for nm, xb in (("A", P.xA_base), ("B", P.xB_base)):
        dh = _arm_dh(P, nm)
        base_pos = [xb, 0.0, P.z_sh if nm == "A" else P.zB_base]

        if P.use_3d:
            b = spec.worldbody.add_body(name=f"yaw{nm}", pos=base_pos)
            if nm == "B" and P.moving:
                for coord, axis in (("x", [1, 0, 0]), ("y", [0, 1, 0]), ("z", [0, 0, 1])):
                    b.add_joint(name="base_" + coord, type=mujoco.mjtJoint.mjJNT_SLIDE,
                                axis=axis, armature=1e5)
            b.add_joint(name=f"q1{nm}", type=mujoco.mjtJoint.mjJNT_HINGE,
                        axis=ZAXIS, damping=0.02)
        else:
            b = spec.worldbody.add_body(name=f"link1{nm}", pos=base_pos)
            if nm == "B" and P.moving:
                for coord, axis in (("x", [1, 0, 0]), ("z", [0, 0, 1])):
                    b.add_joint(name="base_" + coord, type=mujoco.mjtJoint.mjJNT_SLIDE,
                                axis=axis, armature=1e5)

        prev_a = dh[0][0]
        last_body = b
        for i, (a_i, d_i, al_i, _) in enumerate(dh):
            jn = f"q{i+2 if P.use_3d else i+1}{nm}"
            if i > 0:
                b = b.add_body(name=f"link{i+1}{nm}", pos=[prev_a, 0, 0])
            b.add_joint(name=jn, type=mujoco.mjtJoint.mjJNT_HINGE, axis=AXIS, damping=0.02)
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, a_i, 0, 0],
                       size=[0.02 if i == 0 else 0.017, 0, 0], mass=0.8 if i == 0 else 0.5,
                       rgba=[0.3, 0.45, 0.8, 1] if nm == "A" else [0.85, 0.5, 0.2, 1],
                       contype=0, conaffinity=0)
            prev_a = a_i
            last_body = b

        cup = last_body.add_body(name=f"cup{nm}", pos=[prev_a, 0, 0],
                                 quat=_quat(0.0 if P.wrist else alpha[nm]))
        if P.wrist:
            w_idx = len(dh) + (2 if P.use_3d else 1)
            cup.add_joint(name=f"q{w_idx}{nm}", type=mujoco.mjtJoint.mjJNT_HINGE,
                          axis=AXIS, damping=0.002)
            if P.use_3d and P.wrist_roll:
                cup.add_joint(name=f"q{w_idx + 1}{nm}", type=mujoco.mjtJoint.mjJNT_HINGE,
                              axis=(1.0, 0.0, 0.0), damping=0.002)
        cup.add_site(name=f"hand{nm}", pos=[0, 0, 0], size=[0.006, 0, 0], rgba=[1, 0, 0, 1])

        kw = dict(friction=[0.8, 0.002, 0.0001], solref=[0.006, 1], rgba=[0.55, 0.55, 0.55, 1])
        cup.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, -0.005],
                     size=[CUP_HALF, 0.04, 0.005], mass=0.08, **kw)
        if P.use_3d and P.wrist_roll:
            for sgn in (+1, -1):
                c = [0, sgn * (0.04 + WALL_LEN * np.cos(WALL_ANG)), WALL_LEN * np.sin(WALL_ANG)]
                cup.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=c,
                             quat=[np.cos(sgn * WALL_ANG / 2), np.sin(sgn * WALL_ANG / 2), 0, 0],
                             size=[CUP_HALF + 0.08, WALL_LEN, 0.003], mass=0.03, **kw)
        for sgn in (+1, -1):
            c = np.array([sgn * (CUP_HALF + WALL_LEN * np.cos(WALL_ANG)), 0, WALL_LEN * np.sin(WALL_ANG)])
            cup.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(c), quat=_quat(sgn * WALL_ANG),
                         size=[WALL_LEN, 0.04, 0.003], mass=0.03, **kw)

        n_wrist = (1 if P.wrist else 0) + (1 if (P.wrist and P.use_3d and P.wrist_roll) else 0)
        total_joints = (1 if P.use_3d else 0) + len(dh) + n_wrist
        for i in range(total_joints):
            jn = f"q{i+1}{nm}"
            lim = 25 if (i >= total_joints - n_wrist and n_wrist) else 120
            spec.add_actuator(name=f"m_{jn}", target=jn, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                              gear=[1, 0, 0, 0, 0, 0], ctrlrange=[-lim, lim], ctrllimited=True)

    _add_ball(spec, P, "", [0.9, 0.15, 0.15, 1])
    if P.n_balls >= 2:
        _add_ball(spec, P, "2", [0.05, 0.7, 0.52, 1])
    if P.n_balls == 3:
        _add_ball(spec, P, "3", [0.62, 0.3, 0.9, 1])

    model = spec.compile()
    return model, mujoco.MjData(model)


class Controller:
    def __init__(self, model, tabs, kp=2500.0, kd=100.0, wrist=False, compensate_damping=False):
        self.compensate_damping = compensate_damping
        self.m, self.tabs, self.kp, self.kd = model, tabs, kp, kd
        nA = tabs["A"]["q"].shape[1]
        nB = tabs["B"]["q"].shape[1]
        self.namesA = [f"q{i+1}A" for i in range(nA)]
        self.namesB = [f"q{i+1}B" for i in range(nB)]
        self.names = self.namesA + self.namesB
        self.jid = [model.joint(nm).id for nm in self.names]
        self.qadr = np.array([model.jnt_qposadr[j] for j in self.jid])
        self.dadr = np.array([model.jnt_dofadr[j] for j in self.jid])
        self.arm = {"A": list(range(nA)), "B": list(range(nA, nA + nB))}
        self.M = np.zeros((model.nv, model.nv))

    def desired(self, t):
        nq = len(self.names)
        qd = np.zeros(nq); vd = np.zeros(nq); ad = np.zeros(nq)
        for nm, idx in self.arm.items():
            tb = self.tabs[nm]
            k = np.clip(np.searchsorted(tb["t"], t) - 1, 0, len(tb["t"]) - 2)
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
    data.qpos[ctrl.qadr] = qd
    data.qvel[ctrl.dadr] = vd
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
    ids = []
    for axis in ("x", "y", "z"):
        try:
            ids.append(model.joint("base_" + axis).id)
        except Exception:
            pass
    return model.jnt_qposadr[ids], model.jnt_dofadr[ids]
 
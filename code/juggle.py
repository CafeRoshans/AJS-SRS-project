"""Модель MuJoCo: два двухзвенных манипулятора с чашками и один мяч (плоскость x-z); управление по расчётному моменту."""
import numpy as np, mujoco
from params import Params, G
from planner import fk, ik, build_schedule

CUP_HALF = 0.045          # полуширина плоского дна чашки, м
WALL_LEN = 0.035          # полудлина боковой стенки, м
WALL_ANG = np.radians(55)
AXIS = (0.0, -1.0, 0.0)   # ось шарниров: положительный угол = поворот против часовой стрелки в плоскости x-z


def _quat(angle):
    return [np.cos(angle / 2), 0.0, -np.sin(angle / 2), 0.0]     # поворот вокруг оси -y на angle


def joint_traj(P, S, name, dt_tab=2.5e-4, path=None, t_from=None):
    """Таблица желаемых углов/скоростей/ускорений суставов вдоль траектории схвата (IK + дифференцирование)."""
    base = (P.xA_base, P.z_sh) if name == "A" else (P.xB_base, P.z_sh)
    t = np.arange(-P.T_hold if t_from is None else t_from, S["t_end"] + 0.05, dt_tab)
    p, _, _ = (S[name] if path is None else path)(t)
    q = np.unwrap(ik(p, P.l1, P.l2, base, P.elbow_up), axis=0)
    qd = np.gradient(q, dt_tab, axis=0); qdd = np.gradient(qd, dt_tab, axis=0)
    return dict(t=t, q=q, qd=qd, qdd=qdd, p=p, base=base)


def build_model(P: Params, alpha):
    """alpha = {'A': ..., 'B': ...} — поворот чашки относительно второго звена, рад (нормаль чашки ≈ вертикаль)."""
    spec = mujoco.MjSpec()
    spec.option.timestep = P.dt; spec.option.integrator = mujoco.mjtIntegrator.mjINT_RK4
    spec.option.gravity = [0, 0, -G]
    spec.add_material  # noqa
    for nm, xb in (("A", P.xA_base), ("B", P.xB_base)):
        b1 = spec.worldbody.add_body(name=f"link1{nm}", pos=[xb, 0, P.z_sh])
        b1.add_joint(name=f"q1{nm}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=AXIS, damping=0.02)
        b1.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, P.l1, 0, 0], size=[0.02, 0, 0], mass=0.8,
                    rgba=[0.3, 0.45, 0.8, 1] if nm == "A" else [0.85, 0.5, 0.2, 1], contype=0, conaffinity=0)
        b2 = b1.add_body(name=f"link2{nm}", pos=[P.l1, 0, 0])
        b2.add_joint(name=f"q2{nm}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=AXIS, damping=0.02)
        b2.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, P.l2, 0, 0], size=[0.017, 0, 0], mass=0.5,
                    rgba=[0.3, 0.45, 0.8, 1] if nm == "A" else [0.85, 0.5, 0.2, 1], contype=0, conaffinity=0)
        cup = b2.add_body(name=f"cup{nm}", pos=[P.l2, 0, 0], quat=_quat(alpha[nm]))
        cup.add_site(name=f"hand{nm}", pos=[0, 0, 0], size=[0.006, 0, 0], rgba=[1, 0, 0, 1])
        kw = dict(friction=[0.8, 0.002, 0.0001], solref=[0.006, 1], rgba=[0.55, 0.55, 0.55, 1])
        cup.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, -0.005], size=[CUP_HALF, 0.04, 0.005], mass=0.08, **kw)
        for sgn in (+1, -1):
            c = np.array([sgn * (CUP_HALF + WALL_LEN * np.cos(WALL_ANG)), 0, WALL_LEN * np.sin(WALL_ANG)])
            cup.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(c), quat=_quat(sgn * WALL_ANG),
                         size=[WALL_LEN, 0.04, 0.003], mass=0.03, **kw)
        for j in (f"q1{nm}", f"q2{nm}"):
            spec.add_actuator(name=f"m_{j}", target=j, trntype=mujoco.mjtTrn.mjTRN_JOINT, gear=[1, 0, 0, 0, 0, 0],
                              ctrlrange=[-120, 120], ctrllimited=True)
    ball = spec.worldbody.add_body(name="ball", pos=[0, 0, 0])
    ball.add_joint(name="bx", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0])
    ball.add_joint(name="bz", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
    ball.add_joint(name="by", type=mujoco.mjtJoint.mjJNT_HINGE, axis=AXIS)
    ball.add_geom(name="ballgeom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[P.r_ball, 0, 0], mass=P.m_ball,
                  friction=[0.8, 0.002, 0.0001], solref=[0.006, 1], rgba=[0.9, 0.15, 0.15, 1])
    model = spec.compile()
    return model, mujoco.MjData(model)


class Controller:
    """Управление по расчётному моменту: τ = M (q̈_d + Kd ė + Kp e) + h(q, q̇)."""
    def __init__(self, model, tabs, kp=2500.0, kd=100.0):
        self.m, self.tabs, self.kp, self.kd = model, tabs, kp, kd
        self.names = ["q1A", "q2A", "q1B", "q2B"]
        self.jid = [model.joint(n).id for n in self.names]
        self.qadr = np.array([model.jnt_qposadr[j] for j in self.jid]); self.dadr = np.array([model.jnt_dofadr[j] for j in self.jid])
        self.arm = {"A": [0, 1], "B": [2, 3]}
        self.M = np.zeros((model.nv, model.nv))

    def desired(self, t):
        qd = np.zeros(4); vd = np.zeros(4); ad = np.zeros(4)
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
        return tau, qd - q


def init_state(model, data, ctrl, P, t0, v_ball=(0.0, 0.0)):
    qd, vd, ad = ctrl.desired(t0)
    data.qpos[ctrl.qadr] = qd; data.qvel[ctrl.dadr] = vd
    mujoco.mj_forward(model, data)
    sid = model.site("handA").id
    pos = data.site_xpos[sid]; n = data.site_xmat[sid].reshape(3, 3)[:, 2]
    c = pos + n * (P.r_ball + 0.002)
    data.qpos[model.jnt_qposadr[model.joint("bx").id]] = c[0]
    data.qpos[model.jnt_qposadr[model.joint("bz").id]] = c[2]
    data.qvel[model.jnt_dofadr[model.joint("bx").id]] = v_ball[0]; data.qvel[model.jnt_dofadr[model.joint("bz").id]] = v_ball[1]
    mujoco.mj_forward(model, data)

"""Запуск жонглирования в MuJoCo: симуляция, события (бросок/ловля), сравнение с параболами, адаптация кинематики."""
import numpy as np, mujoco
from params import Params, G
from planner import build_schedule, Path, refine_holds
from collections import deque
from juggle import base_indices, build_model, joint_traj, Controller, init_state, _arm_dh
from adaptive_controller import OnlineKinematicsEstimator


def choose_alpha(P, S, tabs):
    """Поворот чашки: нормаль вертикальна в середине фазы удержания."""
    al = {}
    for n in "AB":
        tb = tabs[n]
        tc = P.T_ab + P.T_hold + P.T_ba if n == "A" else P.T_ab
        k = np.argmin(abs(tb["t"] - (tc + P.T_hold / 2)))
        q = tb["q"][k]
        al[n] = -(q[0] + q[1]) if len(q) >= 2 else 0.0
    return al


def contact_forces(model, data, balls, cups):
    """Строка на каждый мяч, столбцы A и B. Фиксируем столкновения мячей отдельно."""
    forces = np.zeros((len(balls), 2))
    collision = False
    f6 = np.zeros(6)
    for i, contact in enumerate(data.contact):
        a, b = contact.geom1, contact.geom2
        if b in balls:
            a, b = b, a
        if a not in balls:
            continue
        if b in balls:
            collision = True
        elif b in cups:
            mujoco.mj_contactForce(model, data, i, f6)
            forces[balls[a], cups[b]] += abs(f6[0])
    return forces, collision


def predict(sample, age, P, rng):
    """Экстраполяция за время задержки датчика при свободном полёте."""
    if not (age or P.noise or P.velocity_noise):
        return sample
    if P.use_3d:
        sigma = [P.noise, P.noise, P.noise, P.velocity_noise, P.velocity_noise, P.velocity_noise]
        x, y, z, vx, vy, vz = sample
        if P.noise or P.velocity_noise:
            x, y, z, vx, vy, vz = np.asarray(sample) + rng.normal(0, sigma)
        return x + age * vx, y + age * vy, z + age * vz - G * age**2 / 2, vx, vy, vz - G * age
    sigma = [P.noise, P.noise, P.velocity_noise, P.velocity_noise]
    x, z, vx, vz = sample
    if P.noise or P.velocity_noise:
        x, z, vx, vz = np.asarray(sample) + rng.normal(0, sigma)
    return x + age * vx, z + age * vz - G * age**2 / 2, vx, vz - G * age


def replan_catch(P, S, ctrl, name, tc_plan, t, observation):
    """Обратная связь: по наблюдаемому состоянию мяча предсказываем точку/время/скорость ловли и перепланируем руку."""
    target = P.cA if name == "A" else P.cB
    if P.use_3d:
        x, y, z, vx, vy, vz = observation
        zc = target[2]
        if z < 0.1 or vz**2 - 2 * G * (zc - z) < 0:
            return dict(name=name, t=t, skipped=True)
        tau = (vz + np.sqrt(vz**2 - 2 * G * (zc - z))) / G
        xc, yc, tc = x + vx * tau, y + vy * tau, t + tau
        if tau <= 0 or abs(tc - tc_plan) > 0.12 or abs(xc - target[0]) > 0.12:
            return dict(name=name, t=t, skipped=True)
        g = np.array([0.0, 0.0, -G]); off = np.array([0.0, 0.0, -P.cup_d])
        kn = S[name + "_knots"]; path = S[name]
        p, v, a = [u[0] for u in path(np.array([t]))]
        new = [k for k in kn if k[0] < t - 1e-9] + [
            (t, p, v, a),
            (tc, np.array([xc, yc, zc]) + off, np.array([vx, vy, vz - G * tau]), g)]
        thr = [k for k in kn if k[0] > tc_plan + 1e-9 and abs(k[3][-1] + G) < 1e-9 and np.linalg.norm(k[2]) > 1e-9][0]
        new += [k for k in kn if k[0] >= thr[0] - 1e-9]
        if P.refine_hold:
            new = refine_holds(new)
        newpath = Path(new, shape_hold=P.n_balls == 3, dim=3)
        S[name] = newpath; S[name + "_knots"] = new
        ctrl.tabs[name] = joint_traj(P, S, name, path=newpath, t_from=t - 1e-3)
        return dict(name=name, t=t, tc_plan=tc_plan, tc_new=tc, x_new=xc, y_new=yc, x_plan=target[0])
    # 2D
    x, z, vx, vz = observation
    zc = target[1]
    if z < 0.1 or vz**2 - 2 * G * (zc - z) < 0:
        return dict(name=name, t=t, skipped=True)
    tau = (vz + np.sqrt(vz**2 - 2 * G * (zc - z))) / G
    xc, tc = x + vx * tau, t + tau
    if tau <= 0 or abs(xc - target[0]) > 0.12 or abs(tc - tc_plan) > 0.12:
        return dict(name=name, t=t, skipped=True)
    g = np.array([0.0, -G]); off = np.array([0.0, -P.cup_d])
    kn = S[name + "_knots"]; path = S[name]
    p, v, a = [u[0] for u in path(np.array([t]))]
    new = [k for k in kn if k[0] < t - 1e-9] + [
        (t, p, v, a),
        (tc, np.array([xc, zc]) + off, np.array([vx, vz - G * tau]), g)]
    thr = [k for k in kn if k[0] > tc_plan + 1e-9 and abs(k[3][1] + G) < 1e-9 and np.linalg.norm(k[2]) > 1e-9][0]
    new += [k for k in kn if k[0] >= thr[0] - 1e-9]
    if P.refine_hold:
        new = refine_holds(new)
    newpath = Path(new, shape_hold=P.n_balls == 3, dim=2)
    S[name] = newpath; S[name + "_knots"] = new
    ctrl.tabs[name] = joint_traj(P, S, name, path=newpath, t_from=t - 1e-3)
    return dict(name=name, t=t, tc_plan=tc_plan, tc_new=tc, x_new=xc, x_plan=target[0])


def simulate(P: Params, view=None, log_dt=1e-3, interactive=False):
    S = build_schedule(P)
    tabs = {n: joint_traj(P, S, n) for n in "AB"}
    alpha = choose_alpha(P, S, tabs)
    model, data = build_model(P, alpha)
    gains = dict(kp=10000., kd=200., compensate_damping=True) if P.T_switch is not None else {}
    ctrl = Controller(model, tabs, wrist=P.wrist and not P.use_3d, **gains)
    estA = OnlineKinematicsEstimator(_arm_dh(P, "A"), gain=P.adapt_gain, use_2d=not P.use_3d) if getattr(P, "adaptive", False) else None
    estB = OnlineKinematicsEstimator(_arm_dh(P, "B"), gain=P.adapt_gain, use_2d=not P.use_3d) if getattr(P, "adaptive", False) else None
    t0 = -P.T_hold
    airborne = None
    if P.n_balls == 3:
        age = P.T_switch + t0
        airborne = S["par_ab"].pos(age), S["par_ab"].vel(age)
    init_state(model, data, ctrl, P, t0, v_ball=S["par_ba"].v1,
               v_ball2=S["par_ab"].v1 if P.n_balls >= 2 else None, airborne=airborne)
    if interactive:
        from mujoco import viewer
        with viewer.launch_passive(model, data) as window:
            window.cam.azimuth, window.cam.elevation, window.cam.distance = 90, 0, 3.2
            if P.use_3d:
                apex = max(S["par_ab"].apex_pos[2], S["par_ba"].apex_pos[2])
            else:
                apex = max(S["par_ab"].H, S["par_ba"].H)
            window.cam.distance = max(3.2, 1.45 * (apex + .6))
            window.cam.lookat[:] = (P.xB_base / 2, 0, max(.6, (apex - .3) / 2))
            return _integrate(P, S, alpha, model, data, ctrl, t0, window, log_dt, estA=estA, estB=estB)
    return _integrate(P, S, alpha, model, data, ctrl, t0, view, log_dt, estA=estA, estB=estB)


def _integrate(P, S, alpha, model, data, ctrl, t0, view, log_dt, estA=None, estB=None):
    import time
    start = time.monotonic()
    suffixes = ("", "2", "3")[:P.n_balls]
    if P.use_3d:
        joints = [[model.joint(("by_slide" if axis == "y" else "b" + axis) + s).id for axis in "xyz"] for s in suffixes]
    else:
        joints = [[model.joint("b" + axis + s).id for axis in "xz"] for s in suffixes]
    pos, vel = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    balls = {model.geom("ballgeom" + s).id: i for i, s in enumerate(suffixes)}
    cups = {i: hand for hand, n in enumerate("AB") for i, body in enumerate(model.geom_bodyid)
            if body == model.body("cup" + n).id}
    sA, sB = model.site("handA").id, model.site("handB").id
    n_log = max(1, round(log_dt / P.dt))
    rec = {k: [] for k in ("t", "handA", "handB", "err", "tau", "nA", "nB", "q")}
    logs = [dict(ball=[], vball=[], fA=[], fB=[]) for _ in suffixes]
    collision_time = None
    n_steps = int(round((S["t_end"] - t0) / P.dt))
    todo = deque(S.get("catches", []))
    replans = []
    steps_late = round(P.delay / P.dt)
    history = deque(maxlen=steps_late + 1)
    rng = np.random.default_rng(P.seed)
    if P.moving:
        pos_idx, vel_idx = base_indices(model)
        positions, velocities = P.offset(t0 + np.arange(n_steps) * P.dt)
    rec["baseB"] = []
    for step in range(n_steps):
        t = t0 + data.time
        if P.moving:
            data.qpos[pos_idx] = positions[step]
            data.qvel[vel_idx] = velocities[step]
        history.append((data.qpos[pos], data.qvel[vel]))
        while P.replan and todo and t >= todo[0][0] - P.t_replan:
            tc, n, target = todo.popleft()
            if len(history) <= steps_late:
                event = dict(name=n, t=t, skipped=True)
            else:
                xy, v = history[0]
                obs = predict((*xy[target], *v[target]), steps_late * P.dt, P, rng)
                event = replan_catch(P, S, ctrl, n, tc, t, obs)
            replans.append(dict(event, ball=target + 1))
        tau, e = ctrl.torque(data, t)
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)
        if step % n_log == 0 or len(balls) > 1:
            forces, collision = contact_forces(model, data, balls, cups)
            if collision and collision_time is None:
                collision_time = t0 + data.time
        if step % n_log == 0:
            if estA is not None:
                q_A = data.qpos[ctrl.qadr[ctrl.arm["A"]]]
                base_A = (P.xA_base, 0.0, P.z_sh) if P.use_3d else (P.xA_base, P.z_sh)
                estA.update(q_A, data.site_xpos[sA], base_A)
            if estB is not None:
                q_B = data.qpos[ctrl.qadr[ctrl.arm["B"]]]
                if P.moving:
                    base_B = data.body("link1B").xpos if P.use_3d else data.body("link1B").xpos[[0, 2]]
                else:
                    base_B = (P.xB_base, 0.0, P.zB_base) if P.use_3d else (P.xB_base, P.zB_base)
                estB.update(q_B, data.site_xpos[sB], base_B)
            if P.use_3d:
                rec["baseB"].append(data.body("link1B").xpos.copy())
            else:
                rec["baseB"].append(data.body("link1B").xpos[[0, 2]].copy())
            rec["t"].append(t0 + data.time)
            for i, log in enumerate(logs):
                log["ball"].append(data.qpos[pos[i]])
                log["vball"].append(data.qvel[vel[i]])
                log["fA"].append(forces[i, 0])
                log["fB"].append(forces[i, 1])
            if P.use_3d:
                rec["handA"].append(data.site_xpos[sA].copy()); rec["handB"].append(data.site_xpos[sB].copy())
                rec["nA"].append(data.site_xmat[sA].reshape(3, 3)[:, 2].copy())
                rec["nB"].append(data.site_xmat[sB].reshape(3, 3)[:, 2].copy())
            else:
                rec["handA"].append(data.site_xpos[sA][[0, 2]].copy()); rec["handB"].append(data.site_xpos[sB][[0, 2]].copy())
                rec["nA"].append(data.site_xmat[sA].reshape(3, 3)[[0, 2], 2].copy())
                rec["nB"].append(data.site_xmat[sB].reshape(3, 3)[[0, 2], 2].copy())
            rec["err"].append(e.copy()); rec["tau"].append(tau.copy())
            rec["q"].append(data.qpos[ctrl.qadr].copy())
        if view is not None and step % 20 == 0:
            if not view.is_running():
                break
            view.sync()
            time.sleep(max(0., start + data.time - time.monotonic()))
    R = {k: np.array(v) for k, v in rec.items()}
    R["balls"] = [{k: np.array(v) for k, v in log.items()} for log in logs]
    R.update(R["balls"][0])
    R.update(collision_time=collision_time, replans=replans, S=S, P=P, alpha=alpha, model=model)
    if estA is not None:
        R["dh_hat_A"] = np.array(estA.dh_hat, dtype=float)
        R["adapt_err_A"] = np.array(estA.history, dtype=float)
    if estB is not None:
        R["dh_hat_B"] = np.array(estB.dh_hat, dtype=float)
        R["adapt_err_B"] = np.array(estB.history, dtype=float)
    return R


def analyse(R, tol_contact=1e-3, ball_index=0):
    """События: уход мяча из чашки (бросок) и новый контакт с чашкой партнёра (ловля)."""
    P, S = R["P"], R["S"]; t = R["t"]
    if ball_index:
        R = {**R, **R["balls"][ball_index]}
    inA, inB = R["fA"] > tol_contact, R["fB"] > tol_contact
    contact = inA | inB
    ev = []; i = 0; n = len(t)
    while i < n - 1:
        if contact[i] and not contact[i + 1]:
            who = "A" if inA[i] else "B"
            j = i + 1
            while j < n and not contact[j]: j += 1
            if j >= n: break
            catcher = "A" if inA[j] else "B"
            ev.append(dict(thrower=who, catcher=catcher, i_rel=i + 1, i_catch=j, t_rel=t[i + 1], t_catch=t[j]))
            i = j
        else:
            i += 1
    out = []
    g_vec = np.array([0.0, 0.0, -G]) if P.use_3d else np.array([0.0, -G])
    for e in ev:
        par = S["par_ab"] if e["thrower"] == "A" else S["par_ba"]
        tn = np.arange(e["i_rel"], e["i_catch"] + 1)
        tau_f = t[tn] - e["t_rel"]
        v_rel = R["vball"][e["i_rel"]]; p_rel = R["ball"][e["i_rel"]]
        dev_nom = np.linalg.norm(
            R["ball"][tn] - (np.array(par.p0) + (par.v0 * tau_f[:, None]) + 0.5 * g_vec * tau_f[:, None] ** 2),
            axis=1)
        e.update(T_fl=e["t_catch"] - e["t_rel"], T_plan=par.T, v_rel=v_rel, v_plan=par.v0,
                 dv=np.linalg.norm(v_rel - par.v0), v_catch=R["vball"][e["i_catch"]],
                 v1_plan=par.v1, dev_max=dev_nom.max(),
                 dp_catch=np.linalg.norm(R["ball"][e["i_catch"]] - np.array(par.p1)))
        out.append(e)
    return out


if __name__ == "__main__":
    P = Params(); R = simulate(P)
    ev = analyse(R)
    print("бросков/ловель:", len(ev))
    for k, e in enumerate(ev):
        print(f"{k}: {e['thrower']}→{e['catcher']} уход t={e['t_rel']:.3f}  полёт {e['T_fl']:.3f} (план {e['T_plan']:.3f})  "
              f"|Δv_броска|={e['dv']:.3f} м/с  макс.откл. от параболы {1e3*e['dev_max']:.1f} мм  |Δp_ловли|={1e3*e['dp_catch']:.1f} мм")
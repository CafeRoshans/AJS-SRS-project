"""Запуск жонглирования в MuJoCo: симуляция, события (бросок/ловля), сравнение с параболами. Результат — словарь."""
import numpy as np, mujoco
from params import Params, G
from planner import build_schedule, Path, refine_holds
from parabola import Parabola
from collections import deque
from juggle import base_indices, build_model, joint_traj, Controller, init_state


def choose_alpha(P, S, tabs):
    """Поворот чашки: нормаль вертикальна в середине фазы удержания."""
    al = {}
    for n in "AB":
        tb = tabs[n]; tc = P.T_ab + P.T_hold + P.T_ba if n == "A" else P.T_ab
        k = np.argmin(abs(tb["t"] - (tc + P.T_hold / 2))); al[n] = -(tb["q"][k, 0] + tb["q"][k, 1])
    return al


def ball_cup_contacts(model, data):
    """Силы и признак контакта мяча с каждой чашкой."""
    bg = model.geom("ballgeom").id; out = {"A": 0.0, "B": 0.0}
    cupA = {g for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name == "cupA"}
    f6 = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]; g1, g2 = c.geom1, c.geom2
        if bg not in (g1, g2): continue
        other = g2 if g1 == bg else g1
        mujoco.mj_contactForce(model, data, i, f6)
        out["A" if other in cupA else "B"] += abs(f6[0])
    return out


def predict(sample, age, P, rng):
    """Экстраполяция за время задержки датчика при свободном полёте."""
    if not (age or P.noise or P.velocity_noise):
        return sample
    sigma = [P.noise, P.noise, P.velocity_noise, P.velocity_noise]
    x, z, vx, vz = sample
    if P.noise or P.velocity_noise:
        x, z, vx, vz = np.asarray(sample) + rng.normal(0, sigma)
    return x+age*vx, z+age*vz-G*age**2/2, vx, vz-G*age


def replan_catch(P, S, ctrl, name, tc_plan, t, observation):
    """Обратная связь: по наблюдаемому состоянию мяча предсказываем точку/время/скорость ловли и перепланируем руку."""
    x, z, vx, vz = observation
    zc = (P.cA if name == "A" else P.cB)[1]
    if z < 0.1 or vz**2 - 2 * G * (zc - z) < 0: return dict(name=name, t=t, skipped=True)
    tau = (vz + np.sqrt(vz**2 - 2 * G * (zc - z))) / G          # мяч на нисходящей ветви
    xc, tc = x + vx * tau, t + tau
    if tau <= 0 or abs(xc - (P.cA if name == 'A' else P.cB)[0]) > 0.12 or abs(tc - tc_plan) > 0.12: return dict(name=name, t=t, skipped=True)
    g = np.array([0.0, -G]); off = np.array([0.0, -P.cup_d])
    kn = S[name + "_knots"]; path = S[name]
    p, v, a = [u[0] for u in path(np.array([t]))]
    new = [k for k in kn if k[0] < t - 1e-9] + [(t, p, v, a), (tc, np.array([xc, zc]) + off, np.array([vx, vz - G * tau]), g)]
    thr = [k for k in kn if k[0] > tc_plan + 1e-9 and abs(k[3][1] + G) < 1e-9 and np.linalg.norm(k[2]) > 1e-9][0]   # узел броска
    new += [k for k in kn if k[0] >= thr[0] - 1e-9]
    if P.refine_hold: new = refine_holds(new)
    newpath = Path(new); S[name] = newpath; S[name + "_knots"] = new
    ctrl.tabs[name] = joint_traj(P, S, name, path=newpath, t_from=t - 1e-3)
    return dict(name=name, t=t, tc_plan=tc_plan, tc_new=tc, x_new=xc, x_plan=(P.cA if name == "A" else P.cB)[0])


def simulate(P: Params, view=None, log_dt=1e-3, interactive=False):
    S = build_schedule(P)
    tabs = {n: joint_traj(P, S, n) for n in "AB"}
    alpha = choose_alpha(P, S, tabs)
    model, data = build_model(P, alpha)
    ctrl = Controller(model, tabs, wrist=P.wrist)
    t0 = -P.T_hold
    init_state(model, data, ctrl, P, t0, v_ball=S["par_ba"].v1)
    if interactive:
        from mujoco import viewer
        with viewer.launch_passive(model, data) as window:
            window.cam.azimuth, window.cam.elevation, window.cam.distance = 90, 0, 3.2
            window.cam.lookat[:] = (P.xB_base/2, 0, .6)
            return _integrate(P, S, alpha, model, data, ctrl, t0, window, log_dt)
    return _integrate(P, S, alpha, model, data, ctrl, t0, view, log_dt)


def _integrate(P, S, alpha, model, data, ctrl, t0, view, log_dt):
    import time
    start = time.monotonic()
    bx, bz = model.joint("bx").id, model.joint("bz").id
    ax_, az_ = model.jnt_qposadr[bx], model.jnt_qposadr[bz]
    vx_, vz_ = model.jnt_dofadr[bx], model.jnt_dofadr[bz]
    sA, sB = model.site("handA").id, model.site("handB").id
    n_log = int(round(log_dt / P.dt)); step = 0
    rec = {k: [] for k in ("t", "ball", "vball", "handA", "handB", "fA", "fB", "err", "tau", "nA", "nB", "q")}
    n_steps = int(round((S["t_end"] - t0) / P.dt))
    # ловли, для которых нужен пересчёт: (ловящая рука, плановое время ловли, парабола)
    todo = []
    for n, par in (("A", S["par_ba"]), ("B", S["par_ab"])):
        for k in S[n + "_knots"]:
            if np.allclose(k[2], par.v1) and k[3][1] < 0 and k[0] > t0 + 1e-6: todo.append([n, k[0], par, False])
    replans = []
    steps_late = round(P.delay/P.dt)
    history = deque(maxlen=steps_late+1)
    rng = np.random.default_rng(P.seed)
    if P.moving:
        pos_idx, vel_idx = base_indices(model)
        positions, velocities = P.offset(t0 + np.arange(n_steps)*P.dt)
    rec["baseB"] = []
    for step in range(n_steps):
        t = t0 + data.time
        if P.moving:
            data.qpos[pos_idx] = positions[step]
            data.qvel[vel_idx] = velocities[step]
        history.append((data.qpos[ax_], data.qpos[az_], data.qvel[vx_], data.qvel[vz_]))
        for item in todo:
            n, tc, par, done = item
            if P.replan and not done and t >= tc - P.t_replan:
                item[3] = True
                if len(history) <= steps_late:
                    replans.append(dict(name=n, t=t, skipped=True))
                    continue
                obs = predict(history[0], steps_late*P.dt, P, rng)
                replans.append(replan_catch(P, S, ctrl, n, tc, t, obs))
        tau, e = ctrl.torque(data, t)
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)
        if step % n_log == 0:
            rec["baseB"].append(data.body("link1B").xpos[[0, 2]].copy())
            f = ball_cup_contacts(model, data)
            rec["t"].append(t0 + data.time); rec["ball"].append([data.qpos[ax_], data.qpos[az_]])
            rec["vball"].append([data.qvel[vx_], data.qvel[vz_]])
            rec["handA"].append(data.site_xpos[sA][[0, 2]].copy()); rec["handB"].append(data.site_xpos[sB][[0, 2]].copy())
            rec["nA"].append(data.site_xmat[sA].reshape(3, 3)[[0, 2], 2].copy()); rec["nB"].append(data.site_xmat[sB].reshape(3, 3)[[0, 2], 2].copy())
            rec["fA"].append(f["A"]); rec["fB"].append(f["B"]); rec["err"].append(e.copy()); rec["tau"].append(tau.copy())
            rec["q"].append(data.qpos[ctrl.qadr].copy())
        if view is not None and step % 20 == 0:
            if not view.is_running():
                break
            view.sync()
            time.sleep(max(0., start + data.time - time.monotonic()))
    R = {k: np.array(v) for k, v in rec.items()}
    R.update(replans=replans, S=S, P=P, alpha=alpha, model=model)
    return R


def analyse(R, tol_contact=1e-3):
    """События: уход мяча из чашки (бросок) и новый контакт с чашкой партнёра (ловля)."""
    P, S = R["P"], R["S"]; t = R["t"]
    inA, inB = R["fA"] > tol_contact, R["fB"] > tol_contact
    contact = inA | inB
    ev = []; i = 0; n = len(t)
    while i < n - 1:
        if contact[i] and not contact[i + 1]:                               # мяч покинул чашку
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
    for e in ev:
        par = S["par_ab"] if e["thrower"] == "A" else S["par_ba"]
        tn = np.arange(e["i_rel"], e["i_catch"] + 1)
        tau_f = t[tn] - e["t_rel"]
        # ошибки скорости броска и траектории (мяч относительно параболы, заданной от момента ухода)
        v_rel = R["vball"][e["i_rel"]]; p_rel = R["ball"][e["i_rel"]]
        pp = Parabola.make(p_rel, p_rel + 1e-9, 1.0)
        dev_nom = np.linalg.norm(R["ball"][tn] - (np.array(par.p0) + (par.v0 * tau_f[:, None]) + 0.5 * np.array([0, -G]) * tau_f[:, None]**2), axis=1)
        e.update(T_fl=e["t_catch"] - e["t_rel"], T_plan=par.T, v_rel=v_rel, v_plan=par.v0, dv=np.linalg.norm(v_rel - par.v0),
                 v_catch=R["vball"][e["i_catch"]], v1_plan=par.v1, dev_max=dev_nom.max(),
                 dp_catch=np.linalg.norm(R["ball"][e["i_catch"]] - np.array(par.p1)))
        out.append(e)
    return out


if __name__ == "__main__":
    P = Params(); R = simulate(P)
    ev = analyse(R)
    print("бросков/ловель:", len(ev))
    for k, e in enumerate(ev):
        print(f"{k}: {e['thrower']}→{e['catcher']} уход t={e['t_rel']:.3f}  полёт {e['T_fl']:.3f} (план {e['T_plan']:.3f})  "
              f"|Δv_броска|={e['dv']:.3f} м/с  макс.откл. от параболы {1e3*e['dev_max']:.1f} мм  |Δp_ловли|={1e3*e['dp_catch']:.1f} мм  "
              f"v_ловли={np.round(e['v_catch'],2)} (план {np.round(e['v1_plan'],2)})")
    print("мяч z мин/макс:", R["ball"][:, 1].min().round(3), R["ball"][:, 1].max().round(3), " |ошибка слежения| макс, град:", np.degrees(np.abs(R["err"]).max()).round(3))

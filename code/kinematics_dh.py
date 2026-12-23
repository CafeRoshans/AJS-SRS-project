"""Обобщённая кинематика: DH-параметры, прямая/обратная задачи в 3D.

Совместимость с 2D: dh_from_2r(l1, l2) даёт DH-параметры, для которых
fk_dh(q, dh, base_pose) при y=0 совпадает с fk(q, l1, l2, base) из planner.py.
"""
import numpy as np


def dh_transform(a, d, alpha, theta):
    """Матрица DH 4x4 для плоскости x-z (вращение вокруг оси -Y, как в planner.py)."""
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([
        [ct, 0.0, -st, a * ct],
        [0.0, 1.0, 0.0, 0.0],
        [st, 0.0, ct, a * st],
        [0.0, 0.0, 0.0, 1.0],
    ])


def fk_dh(q, dh_params, base_pose):
    """Прямая кинематика для произвольной схемы.

    q: (N,) углы суставов
    dh_params: список (a, d, alpha, theta_offset) для каждого звена
    base_pose: 4x4 матрица положения основания
    Возвращает 4x4 матрицу позы схвата.
    """
    T = np.array(base_pose, float).copy()
    for i, (a, d, alpha, theta_off) in enumerate(dh_params):
        T = T @ dh_transform(a, d, alpha, q[i] + theta_off)
    return T


def pose_error(T_current, T_target):
    """Ошибка в рабочем пространстве: [dx, dy, dz, droll, dpitch, dyaw]."""
    dp = T_target[:3, 3] - T_current[:3, 3]
    R_err = T_target[:3, :3] @ T_current[:3, :3].T
    angle = np.arccos(np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0))
    if angle < 1e-9:
        dR = np.zeros(3)
    else:
        axis = np.array([
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ]) / (2.0 * np.sin(angle))
        dR = axis * angle
    return np.concatenate([dp, dR])


def numerical_jacobian(q, dh_params, base_pose, eps=1e-6):
    """Численный Якобиан 6xN."""
    T0 = fk_dh(q, dh_params, base_pose)
    J = np.zeros((6, len(q)))
    for i in range(len(q)):
        q_plus = np.array(q, float).copy()
        q_plus[i] += eps
        T_plus = fk_dh(q_plus, dh_params, base_pose)
        J[:, i] = pose_error(T0, T_plus) / eps
    return J


def ik_dh(target_pose, dh_params, base_pose, q0, max_iter=100, tol=1e-6, damping=1e-4):
    """Обратная кинематика: численное решение (damped least squares)."""
    q = np.array(q0, float).copy()
    for _ in range(max_iter):
        T = fk_dh(q, dh_params, base_pose)
        err = pose_error(T, target_pose)
        if np.linalg.norm(err) < tol:
            break
        J = numerical_jacobian(q, dh_params, base_pose)
        dq = np.linalg.solve(J.T @ J + damping * np.eye(len(q)), J.T @ err)
        q += dq
    return q


def dh_from_2r(l1, l2):
    return [(l1, 0.0, 0.0, 0.0), (l2, 0.0, 0.0, 0.0)]


def dh_from_3r_3d(l1, l2, l3):
    """Пример 3R в 3D: два звена в x-z, третье — поворот вокруг Z."""
    return [
        (l1, 0.0, 0.0, 0.0),
        (l2, 0.0, 0.0, 0.0),
        (l3, 0.0, np.pi / 2, 0.0),
    ]


def base_pose_2d(base):
    """4x4 матрица основания для 2D-случая (плоскость x-z, y=0)."""
    T = np.eye(4)
    T[0, 3] = base[0]
    T[2, 3] = base[1]
    return T


def base_pose_3d(base):
    """4x4 матрица основания для 3D-случая."""
    T = np.eye(4)
    T[0, 3] = base[0]
    T[1, 3] = base[1]
    T[2, 3] = base[2]
    return T
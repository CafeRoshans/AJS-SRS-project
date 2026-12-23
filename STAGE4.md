# Этап 4. Трёхмерное жонглирование, обобщённая DH-кинематика и адаптация

## Идея
- Кинематика переведена на DH-параметры: прямая задача `fk_dh`, обратная `ik_dh` (численная, с проверкой сходимости).
- Парабола мяча обобщена на 3D: вектор гравитации `g_vec = (0, 0, -G)`.
- В MuJoCo рука в 3D состоит из yaw + 2 pitch-звена + запястье (4 управляемых DOF на руку); мяч получает 3 поступательные и 3 вращательные степени свободы (`use_3d=True`).
- Добавлена онлайн-оценка длин звеньев DH (`OnlineKinematicsEstimator`).
- 2D-режим полностью сохранён: при `use_3d=False` этапы 1–3 работают как раньше.

## Файлы
| Файл | Назначение |
|---|---|
| `code/kinematics_dh.py` | DH-матрицы (2D и полная 3D), `fk_dh`, `ik_dh`, `dh_from_2r`, `dh_from_3r_3d` |
| `code/parabola_3d.py` | `Parabola3D` с вектором гравитации, `two_parabolas_3d` |
| `code/adaptive_controller.py` | `OnlineKinematicsEstimator` — онлайн-оценка длин звеньев DH |
| `code/params.py` | 3D-поля и поля адаптации (`use_3d`, `y_throw`, `y_catch`, `motion_z`, `dh_A`, `dh_B`, `adaptive`, `adapt_gain`) |
| `code/planner.py` | `Path` с произвольной размерностью, 3D-ветка в `build_schedule` / `exchange_schedule` |
| `code/juggle.py` | 3D-рука (`yaw + pitch + wrist`), 3D-мяч, `joint_traj`, произвольное число звеньев из DH |
| `code/simulate.py` | 3D `predict`, `replan_catch`, `analyse`, логирование адаптации |
| `code/test_stage4_iter1.py` | Тесты DH-кинематики и 3D-параболы |
| `code/test_stage4_iter2b.py` | Тест сходимости онлайн-оценки длин и 3D-параболы с ненулевым Y |

## Запуск
```bash
cd code
python -m unittest -v
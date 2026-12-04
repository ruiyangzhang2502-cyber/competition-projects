"""unified_full.py -- 分层精度统一仿真：中段 -> 着陆完整物理模型。

三层，按飞行段切换精度，段间统一口径交接：

    层1 中段点质量   70->16 km   球面2-D [theta,h,vt,vr,m]（动压/热/质量主导）
    层2 低空 6-DOF   16 km->触地前 14维 [x,y,z,vx,vy,vz,q,w,m]（栅格翼+空气刹车+
                          条带Mach气动+RCS/TVC 控姿+姿态摆动+地面效应）
    层3 触地 6-DOF    触地前->0    四腿弹簧阻尼+库仑摩擦+移动甲板

统一口径（与 unified_70_0 一致）：m0=258 t、T_max=6.9 MN、Isp=300 s、
Cd(M)+ΔCd_grid。6-DOF 段用条带 Mach 气动 + 钝底横流 + 栅格翼 + 空气刹车。

诚实边界（本模型是降阶/工程类比，不是无简化真解，论文必须标注）：
    * 气动是准定常条带 + 工程曲线（Cd(M)/CNα(M)/CN_BASE），无风洞/3-D CFD；
    * 地面效应是 Cheeseman-Bennett 经验公式（轴对称无黏 Euler CFD 另作参考）；
    * 空气刹车 ΔCd 是团队假设（需文献支撑）；
    * 起落架 F0/k/c、栅格翼 CL/CD、CN_BASE 均为类比/假设；
    * 气动弹性（40 单元梁）不并入主链路（数值刚性强，独立验证）。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    import atmosphere as ussa  # noqa: E402  (自包含交付包)
except ImportError:
    sys.path.insert(0, str(HERE.parent / "model"))
    import atmosphere as ussa  # noqa: E402  (原仓库)

OUT = Path("results") / "unified_full"
G0 = 9.80665

# ---------------------------------------------------------------------------
# 统一口径常量（LOCK）
# ---------------------------------------------------------------------------
M_DRY = 130000.0
M_PROP = 128000.0
M0 = 258000.0
D_BODY = 7.0
A_BODY = math.pi * D_BODY ** 2 / 4.0
H0 = 70000.0
V0 = 6000.0 / 3.6
GAMMA0 = 0.0
T_MAX = 6.9e6
ISP = 300.0
TAU_IG = 15.0
DT_BURN = 30.0
MU = 3.986004418e14
R_EARTH = 6371000.0
Q_LIM = 150000.0
N_LIM = 5.0
RESERVE = 10000.0
VZ_T = 3.05
VX_T = 1.22
COAST_ALT = 3000.0

# Mach 气动（与 mach_aero.py 一致）
CD_SUB, CD_PEAK, CD_SUP = 0.80, 1.22, 0.78
M_PEAK, M_SUP = 1.05, 3.5
CD_GRID = 0.03
CN_BASE = 2.0
BASE_DRAG_FRACTION = 0.35

# 栅格翼（与 rigid_6dof 一致）
N_FIN = 4
A_FIN = 3.2
L_FIN = 30.0
CL_FIN = 1.5
CD_FIN = 0.02
DELTA_MAX = math.radians(20.0)
RCS_BASE = 1.9e6
RCS_UP = 5.0e6
TAU_FIN = 0.08
KP_ATT = 4.0
KD_ATT = 3.2
GIMBAL_MAX = math.radians(10.0)
L_ENG = 30.0

# 空气刹车（新增，团队假设）
BRAKE_ALT = 8000.0          # 低于该高度展开
DC_BRAKE_DEFAULT = 0.2      # 展开后轴向 ΔCd

# 条带（与 aeroelastic/rigid 一致）
L_BEAM = 65.0
S_STRIP = np.linspace(2.5, 62.5, 13)
DS_STRIP = 5.0

# 惯量基准（140 t 参考，按实际质量缩放）
I_REF = np.diag([6.05e7, 6.05e7, 1.2e7])
M_REF = 140000.0

# 起落架（与 leg_contact_6dof 一致）
X_LEG, Y_LEG, H_CG = 7.0, 7.0, 25.0
F0, K_LEG, C_LEG = 343000.0, 140000.0, 100000.0
STROKE, K_BOTTOM, MU_LEG, V_EPS = 1.5, 5.0e6, 0.3, 0.01
HEAVE_VEL, DECK_PERIOD = 0.526, 7.5
HEAVE_W = 2 * math.pi / DECK_PERIOD
HEAVE_AMP = HEAVE_VEL / HEAVE_W
ROLL_AMP, PITCH_AMP = math.radians(6.0), math.radians(2.0)

# 地面效应（Cheeseman-Bennett）
R_JET = 3.5


# ---------------------------------------------------------------------------
# 四元数
# ---------------------------------------------------------------------------
def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw])


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_to_rot(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quat_from_euler(roll, pitch, yaw):
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.array([cy * cp * cr + sy * sp * sr,
                     cy * cp * sr - sy * sp * cr,
                     cy * sp * cr + sy * cp * sr,
                     sy * cp * cr - cy * sp * sr])


def quat_from_ez_to(u):
    u = u / np.linalg.norm(u)
    ez = np.array([0.0, 0.0, 1.0])
    c = float(np.clip(ez @ u, -1.0, 1.0))
    if c > 1.0 - 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    if c < -1.0 + 1e-12:
        return np.array([0.0, 1.0, 0.0, 0.0])
    axis = np.cross(ez, u)
    axis /= np.linalg.norm(axis)
    ang = np.arccos(c)
    return np.array([np.cos(ang / 2), *(axis * np.sin(ang / 2))])


def euler_from_rot(R):
    pitch = np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return float(roll), float(pitch), float(yaw)


# ---------------------------------------------------------------------------
# Mach 气动
# ---------------------------------------------------------------------------
def cd_mach(M):
    if M <= 0.8:
        return CD_SUB
    if M <= M_PEAK:
        return CD_SUB + (CD_PEAK - CD_SUB) * (M - 0.8) / (M_PEAK - 0.8)
    if M <= M_SUP:
        return CD_PEAK + (CD_SUP - CD_PEAK) * (M - M_PEAK) / (M_SUP - M_PEAK)
    return CD_SUP


def cn_alpha_mach(M):
    # 与 mach_aero.py CN_ALPHA_TABLE 一致的分段线性
    tbl = [(0.0, 2.20), (0.6, 2.30), (0.8, 2.50), (0.90, 2.80), (0.95, 3.20),
           (1.00, 3.50), (1.05, 3.60), (1.10, 3.40), (1.20, 3.00), (1.50, 2.50),
           (2.00, 2.00), (2.50, 1.75), (3.00, 1.55), (3.50, 1.40), (4.00, 1.30),
           (5.00, 1.15)]
    m = np.clip(M, 0.0, 5.0)
    for (m0, c0), (m1, c1) in zip(tbl[:-1], tbl[1:]):
        if m0 <= m <= m1:
            return c0 + (c1 - c0) * (m - m0) / (m1 - m0)
    return tbl[-1][1]


# ---------------------------------------------------------------------------
# 层1：球面 2-D 点质量（复用 unified_70_0 物理，积分到 16 km）
# ---------------------------------------------------------------------------
def _cd_mach_eff(M, cd_const=False):
    if cd_const:
        return CD_SUB
    return cd_mach(M) + CD_GRID


def _env1(y, cd_const=False):
    _, h, vt, vr, _ = [float(v) for v in y]
    hh = max(h, 0.0)
    r = R_EARTH + hh
    s = ussa.state(hh)
    rho, a_snd = float(s.rho_kg_m3), float(s.a_m_s)
    U = math.hypot(vt, vr)
    M = U / a_snd if a_snd > 0 else 0.0
    cd = _cd_mach_eff(M, cd_const)
    q = 0.5 * rho * U * U
    D = q * cd * A_BODY
    Dt = -D * vt / U if U > 1e-9 else 0.0
    Dr = -D * vr / U if U > 1e-9 else 0.0
    g = MU / (r * r)
    return dict(rho=rho, a_snd=a_snd, U=U, M=M, cd=cd, q=q, D=D, Dt=Dt, Dr=Dr, g=g, r=r)


def _deriv1(y, u, e, isp=ISP):
    _, _, vt, vr, m = [float(v) for v in y]
    r, U = e["r"], e["U"]
    T = u * T_MAX
    if T > 0 and m > M_DRY + 1e-9 and U > 1e-9:
        Tt, Tr = -T * vt / U, -T * vr / U
        mdot = -T / (isp * G0)
    else:
        Tt = Tr = 0.0
        mdot = 0.0
    Dt, Dr, g = e["Dt"], e["Dr"], e["g"]
    dtheta = vt / r
    dh = vr
    dvt = (Tt + Dt) / m - vr * vt / r
    dvr = (Tr + Dr) / m - g + vt * vt / r
    return np.array([dtheta, dh, dvt, dvr, mdot])


def _rk4_1(y, u, dt, cd_const=False):
    k1 = _deriv1(y, u, _env1(y, cd_const))
    k2 = _deriv1(y + 0.5 * dt * k1, u, _env1(y + 0.5 * dt * k1, cd_const))
    k3 = _deriv1(y + 0.5 * dt * k2, u, _env1(y + 0.5 * dt * k2, cd_const))
    k4 = _deriv1(y + dt * k3, u, _env1(y + dt * k3, cd_const))
    return y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def midcourse_to_16km(dt=0.01):
    """层1：70 km -> 16 km，返回 16 km 断面（球面 + 笛卡尔）。"""
    gamma = math.radians(GAMMA0)
    y = np.array([0.0, H0, V0 * math.cos(gamma), V0 * math.sin(gamma), M0])
    t = 0.0
    t50 = None
    stations = {}
    stations["70km"] = (t, y.copy())
    while True:
        # 油门：P0 自由落体，P1 50km+15s 点火 30s，P2 关机到 16km
        if t50 is None:
            u = 0.0
        else:
            t_ign = t50 + TAU_IG
            t_off = t_ign + DT_BURN
            u = 0.0 if t < t_ign else (1.0 if t < t_off else 0.0)
        y_prev = y.copy()
        y = _rk4_1(y, u, dt)
        t += dt
        if t50 is None and y_prev[1] > 50000.0 >= y[1]:
            frac = (y_prev[1] - 50000.0) / (y_prev[1] - y[1])
            t50 = t - dt + frac * dt
            yy = y_prev + frac * (y - y_prev)
            stations["50km"] = (t50, yy)
        if y_prev[1] > 16000.0 >= y[1]:
            frac = (y_prev[1] - 16000.0) / (y_prev[1] - y[1])
            tt = t - dt + frac * dt
            yy = y_prev + frac * (y - y_prev)
            stations["16km"] = (tt, yy)
            break
        if t > 400.0:
            raise RuntimeError("midcourse timeout")
    t16, y16 = stations["16km"]
    theta, h, vt, vr, m = [float(v) for v in y16]
    e = _env1(y16)
    return {
        "t_s": float(t16),
        "theta_rad": theta,
        "h_m": h,
        "vt_m_s": vt, "vr_m_s": vr,
        "V_m_s": e["U"], "mach": e["M"], "q_Pa": e["q"],
        "m_kg": m, "prop_kg": m - M_DRY,
        "x_downrange_m": R_EARTH * theta,   # 球面 -> 笛卡尔
        "z_m": h,
        "vx_m_s": vt, "vz_m_s": vr,
        "stations": {k: {"t_s": float(v[0]), "h_m": float(v[1][1]),
                         "V_m_s": float(math.hypot(v[1][2], v[1][3])),
                         "m_kg": float(v[1][4])} for k, v in stations.items()},
    }


# ---------------------------------------------------------------------------
# 层2：低空 6-DOF（16 km -> 触地前）
# ---------------------------------------------------------------------------
def _aero_forces(q, R, v, w_body, rho, sound, m, cd_brake, brake_on):
    """13 条带准定常 Mach 气动 + 钝底横流 + 空气刹车。返回 (F_aero_body, tau_aero)。"""
    ww = R @ w_body
    r_body = np.column_stack([np.zeros_like(S_STRIP), np.zeros_like(S_STRIP),
                              S_STRIP - L_ENG])
    r_rel = (R @ r_body.T).T
    v_strip = v[None, :] + np.cross(np.broadcast_to(ww, r_rel.shape), r_rel)
    V_body = (R.T @ (-v_strip).T).T
    speed = np.linalg.norm(V_body, axis=1)
    mach = speed / sound if sound > 0 else 0.0
    cd = np.array([cd_mach(m) for m in np.atleast_1d(mach)])
    cna = np.array([cn_alpha_mach(m) for m in np.atleast_1d(mach)])
    if brake_on:
        cd = cd + cd_brake
    # 每米力（除以 L_BEAM），再乘 DS_STRIP 求和；CNα 参考底面积 A_BODY
    fn = (-(0.5 * rho * speed * (A_BODY / L_BEAM) * cna)[:, None]
          * V_body[:, :2])
    fd = (+(0.5 * rho * speed * A_BODY * cd * (1 - BASE_DRAG_FRACTION) / L_BEAM
            )[:, None] * V_body)
    fs = fd.copy()
    fs[:, :2] += fn
    F_aero = np.sum(fs * DS_STRIP, axis=0)
    tau_aero = np.sum(np.cross(r_body, fs * DS_STRIP), axis=0)
    # 底部横流 + 底部轴向阻力（作用在发动机站）
    V_base = R.T @ (-v)
    spb = float(np.linalg.norm(V_base))
    F_bn = -(0.5 * rho * spb * A_BODY * CN_BASE) * V_base[:2]
    cd0 = cd_mach(spb / sound if sound > 0 else 0.0)
    if brake_on:
        cd0 += cd_brake
    F_base_axial = (0.5 * rho * spb * A_BODY * cd0 * BASE_DRAG_FRACTION * V_base)
    F_base = np.array([F_bn[0] + F_base_axial[0], F_bn[1] + F_base_axial[1],
                       F_base_axial[2]])
    tau_aero = tau_aero + np.cross(np.array([0.0, 0.0, -L_ENG]), F_base)
    return F_aero + F_base, tau_aero


def _k_cb(z):
    if z <= 1e-6:
        return 1.5
    den = 1.0 - (R_JET / (4.0 * z)) ** 2
    if den <= 0.0:
        return 1.5
    return min(1.0 / den, 1.5)


def lowalt_6dof(s16, *, cd_brake=DC_BRAKE_DEFAULT, att_err_deg=3.0,
                dt=0.01, z_handoff=H_CG, t_max=200.0):
    """层2：16 km -> 触地前（z_handoff）。返回交接状态 + 姿态摆动指标。"""
    m_total = s16["m_kg"]
    I = I_REF * (m_total / M_REF)
    v0 = np.array([s16["vx_m_s"], 0.0, s16["vz_m_s"]])
    r0 = np.array([s16["x_downrange_m"], 0.0, s16["z_m"]])
    u_ref0 = -v0 / np.linalg.norm(v0)
    q0 = quat_from_ez_to(u_ref0)
    if att_err_deg:
        q0 = quat_mul(q0, quat_from_euler(0.0, math.radians(att_err_deg), 0.0))
    y0 = np.zeros(14)
    y0[0:3] = r0
    y0[3:6] = v0
    y0[6:10] = q0
    y0[13] = m_total
    ignited = False
    brake_on = s16["z_m"] < BRAKE_ALT

    max_q, max_alpha, max_pitch_rate = 0.0, 0.0, 0.0
    max_gimbal, max_att_err = 0.0, 0.0
    rcs_impulse = 0.0
    settle_t = None
    n_ign = 0

    def rhs(t, y):
        nonlocal ignited, max_q, max_alpha, max_pitch_rate
        nonlocal max_gimbal, max_att_err, rcs_impulse, settle_t, n_ign, brake_on
        r = y[0:3]
        v = y[3:6]
        q = y[6:10] / np.linalg.norm(y[6:10])
        w = y[10:13]
        m = float(y[13])   # 状态第14维是质量
        R = quat_to_rot(q)
        s = ussa.state(max(float(r[2]), 0.0))
        rho, sound = float(s.rho_kg_m3), float(s.a_m_s)
        V = float(np.linalg.norm(v))
        mach = V / sound if sound > 0 else 0.0
        qdyn = 0.5 * rho * V * V
        max_q = max(max_q, qdyn)

        # 空气刹车展开调度（低空展开，一旦展开不收起）
        if r[2] < BRAKE_ALT:
            brake_on = True

        # 姿态目标：高速段逆速度（body +z 对准 -v），极低速段竖直朝上（避免 -v 方向数值噪声）
        vhat = v / max(V, 1e-9)
        if V < 20.0:
            u_ref = np.array([0.0, 0.0, 1.0])
        else:
            u_ref = -vhat
        q_d = quat_from_ez_to(u_ref)
        qe = quat_mul(quat_conj(q_d), q)
        if qe[0] < 0:
            qe = -qe
        e_att = -2.0 * qe[1:4]
        att_err = math.degrees(2.0 * math.acos(min(1.0, abs(float(qe[0])))))
        max_att_err = max(max_att_err, att_err)
        if settle_t is None and att_err < 2.0 and t > 1.0:
            settle_t = t

        # governor（竖直 hoverslam + U/vz 修正，含地面效应）
        vz = -v[2]
        g_local = float(MU / (R_EARTH + max(r[2], 0.0)) ** 2)
        F_aero, tau_aero = _aero_forces(q, R, v, w, rho, sound, m,
                                        cd_brake, brake_on)
        D = float(np.linalg.norm(F_aero))
        Dr = float((R @ F_aero)[2])   # 阻力竖直向上分量（世界系）
        U_ = max(V, 1e-9)
        # 目标：CG 降到 z_t=H_CG（脚接触甲板）时 vz=VZ_T
        a_req = max(0.0, (vz * vz - VZ_T ** 2) / (2.0 * max(r[2] - H_CG, 1e-9)))
        T_req_v = m * (a_req + g_local) - Dr
        u_ign = T_req_v / T_MAX
        scale = U_ / vz if vz > 1e-9 else 1.0
        u_raw = T_req_v * scale / T_MAX
        u_n = max(0.40, (N_LIM * m * G0 - D) / T_MAX)
        u_land = min(max(u_raw, 0.40), 1.00)
        u_land = min(u_land, u_n)
        if r[2] <= COAST_ALT:
            ignited = True
        if not ignited:
            if u_ign >= 0.40:
                ignited = True
                n_ign += 1
        if ignited:
            if u_ign < 0.40 and r[2] > COAST_ALT:
                u = 0.0
            else:
                u = u_land * _k_cb(r[2])
        else:
            u = 0.0

        tau_cmd = I @ (KP_ATT * e_att - KD_ATT * w) + np.cross(w, I @ w)
        if u > 0.0:
            # 动力段：TVC + RCS
            T = u * T_MAX
            tvc_max = T * math.sin(GIMBAL_MAX) * L_ENG
            tau_tvc = np.array([np.clip(tau_cmd[0], -tvc_max, tvc_max),
                                np.clip(tau_cmd[1], -tvc_max, tvc_max), 0.0])
            tau_rcs = np.clip(tau_cmd - tau_tvc, -RCS_BASE, RCS_BASE)
            dg_x = np.clip(-tau_tvc[1] / (T * L_ENG),
                           -math.sin(GIMBAL_MAX), math.sin(GIMBAL_MAX))
            dg_y = np.clip(tau_tvc[0] / (T * L_ENG),
                           -math.sin(GIMBAL_MAX), math.sin(GIMBAL_MAX))
            max_gimbal = max(max_gimbal, math.degrees(max(abs(dg_x), abs(dg_y))))
            F_thrust = T * np.array([dg_x, dg_y,
                                     math.sqrt(max(1 - dg_x ** 2 - dg_y ** 2, 0.0))])
            r_eng = np.array([0.0, 0.0, -L_ENG])
            tau_thrust = np.cross(r_eng, F_thrust)
            mdot = -T / (ISP * G0)
        else:
            # 无动力段：栅格翼 + RCS
            fin_max = qdyn * N_FIN * A_FIN * L_FIN * CL_FIN * DELTA_MAX
            tau_fin_des = np.array([0.0, np.clip(tau_cmd[1], -fin_max, fin_max), 0.0])
            delta_cmd = float(np.clip(tau_fin_des[1] / max(fin_max, 1e-9), -1.0, 1.0))
            # 简化：执行器一阶动态
            delta = delta_cmd  # 瞬时（去掉 ddelta 状态，简化）
            tau_fin = np.array([0.0, delta * fin_max, 0.0])
            tau_rcs = np.clip(tau_cmd - tau_fin, -RCS_UP, RCS_UP)
            F_thrust = np.zeros(3)
            tau_thrust = np.zeros(3)
            # 栅格翼法向力 + 阻力
            fin_force = np.array([tau_fin[1] / L_FIN, 0.0, 0.0])
            fin_drag = -0.5 * rho * V * V * N_FIN * A_FIN * CD_FIN \
                * abs(delta) * vhat
            F_thrust = fin_force + fin_drag
            r_fin = np.array([0.0, 0.0, 60.0 - L_ENG])
            tau_thrust = np.cross(r_fin, fin_force + fin_drag)
            mdot = 0.0
        rcs_impulse += np.linalg.norm(tau_rcs) / L_FIN * dt

        F_total = R @ (F_thrust + F_aero) + np.array([0.0, 0.0, -m * g_local])
        dv = F_total / m
        tau_body = tau_thrust + tau_aero + tau_rcs
        dw = np.linalg.solve(I, tau_body - np.cross(w, I @ w))
        qdot = 0.5 * quat_mul(q, np.array([0.0, *w]))
        max_pitch_rate = max(max_pitch_rate, abs(math.degrees(w[1])))
        # 攻角只在高速段（姿态目标=逆速度）有意义；低速段 -vhat 方向噪声大，不记
        if V >= 20.0:
            alpha = math.degrees(math.acos(np.clip(
                float((R @ np.array([0, 0, 1.0])) @ (-vhat)), -1, 1)))
            max_alpha = max(max_alpha, alpha)
        return np.concatenate([v, dv, qdot, dw, [mdot]])

    def ev_ground(t, y):
        return y[2] - z_handoff
    ev_ground.terminal = True
    ev_ground.direction = -1

    sol = solve_ivp(rhs, (0.0, t_max), y0, method="RK45", rtol=2e-7,
                    atol=2e-7, max_step=dt, events=[ev_ground], dense_output=True)
    if sol.status not in (0, 1):
        raise RuntimeError(sol.message)
    yf = sol.sol(sol.t[-1])
    r = yf[0:3]
    v = yf[3:6]
    q = yf[6:10] / np.linalg.norm(yf[6:10])
    w = yf[10:13]
    R = quat_to_rot(q)
    roll, pitch, yaw = euler_from_rot(R)
    return {
        "t_s": float(sol.t[-1]),
        "z_handoff_m": z_handoff,
        "x_m": float(r[0]), "y_m": float(r[1]), "z_m": float(r[2]),
        "vx_m_s": float(v[0]), "vy_m_s": float(v[1]), "vz_m_s": float(v[2]),
        "speed_m_s": float(np.linalg.norm(v)),
        "roll_deg": math.degrees(roll), "pitch_deg": math.degrees(pitch),
        "yaw_deg": math.degrees(yaw),
        "wx_deg_s": math.degrees(w[0]), "wy_deg_s": math.degrees(w[1]),
        "wz_deg_s": math.degrees(w[2]),
        "m_kg": float(yf[13]),
        "prop_kg": float(yf[13] - M_DRY),
        "ignited": ignited, "n_ignitions": n_ign,
        "brake_on": brake_on,
        "attitude": {
            "max_alpha_deg": round(max_alpha, 3),
            "max_pitch_rate_deg_s": round(max_pitch_rate, 3),
            "max_att_err_deg": round(max_att_err, 3),
            "max_gimbal_deg": round(max_gimbal, 3),
            "settle_time_s": None if settle_t is None else round(settle_t, 3),
            "rcs_impulse_MNs": round(rcs_impulse / 1e6, 4),
        },
        "peak_q_Pa": round(max_q, 1),
        "solver": {"status": int(sol.status), "nfev": int(sol.nfev)},
    }


# ---------------------------------------------------------------------------
# 层3：起落架 6-DOF 触地
# ---------------------------------------------------------------------------
def _leg_geometry(q):
    R = quat_to_rot(q)
    legs = np.array([[sx * X_LEG, sy * Y_LEG, -H_CG]
                     for sx in (-1, 1) for sy in (-1, 1)], dtype=float)
    return R, legs


def _deck_state(t):
    zd = HEAVE_AMP * math.sin(HEAVE_W * t)
    vd = HEAVE_AMP * HEAVE_W * math.cos(HEAVE_W * t)
    roll = ROLL_AMP * math.sin(HEAVE_W * t)
    roll_d = ROLL_AMP * HEAVE_W * math.cos(HEAVE_W * t)
    pitch = PITCH_AMP * math.sin(HEAVE_W * t)
    pitch_d = PITCH_AMP * HEAVE_W * math.cos(HEAVE_W * t)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    R = np.array([[cp, 0.0, sp], [sr * sp, cr, -sr * cp], [-cr * sp, sr, cr * cp]])
    n = R @ np.array([0.0, 0.0, 1.0])
    omega = np.array([roll_d, pitch_d, 0.0])
    return zd, vd, R, n, omega


def landing_legs(handoff, *, deck_on=True, t_end=8.0, clearance=0.02):
    """层3：从层2 交接状态起，四腿弹簧阻尼 + 库仑摩擦 + 移动甲板触地。

    保留层2 的速度/姿态/角速度，但按 leg_contact 约定重新设置 CG 高度，
    使四腿最低点离甲板 clearance（避免层2 姿态倾斜导致脚已穿透）。
    """
    v0 = np.array([handoff["vx_m_s"], handoff["vy_m_s"], handoff["vz_m_s"]])
    q0 = quat_from_euler(math.radians(handoff["roll_deg"]),
                         math.radians(handoff["pitch_deg"]),
                         math.radians(handoff["yaw_deg"]))
    w0 = np.array([math.radians(handoff["wx_deg_s"]),
                   math.radians(handoff["wy_deg_s"]),
                   math.radians(handoff["wz_deg_s"])])
    m = handoff["m_kg"]
    I = I_REF * (m / M_REF)
    R0, legs_b = _leg_geometry(q0)
    zd0, _, _, n0, _ = _deck_state(0.0) if deck_on else (
        0.0, 0.0, np.eye(3), np.array([0.0, 0.0, 1.0]), np.zeros(3))
    p0 = np.array([0.0, 0.0, zd0])
    offs = (legs_b @ R0.T - p0) @ n0
    z_cg = (clearance - float(np.min(offs))) / n0[2]
    # 触地仿真以交接点为局部原点（绝对下靶程 x/y 归零，避免甲板微小法向分量
    # 与 ~185 km 下靶程相乘产生虚假的巨大穿透）
    r0 = np.array([0.0, 0.0, z_cg])
    y0 = np.concatenate([r0, v0, q0, w0])

    def f(t, y):
        r_cg = y[0:3]
        v_cg = y[3:6]
        q = y[6:10] / np.linalg.norm(y[6:10])
        w_body = y[10:13]
        R = quat_to_rot(q)
        w_world = R @ w_body
        zd, vd, _, n, omega_d = (_deck_state(t) if deck_on
                                 else (0.0, 0.0, np.eye(3),
                                       np.array([0.0, 0.0, 1.0]), np.zeros(3)))
        p0 = np.array([0.0, 0.0, zd])
        F = np.array([0.0, 0.0, -m * G0])
        tau_world = np.zeros(3)
        for leg_b in legs_b:
            r_rel = R @ leg_b
            p_foot = r_cg + r_rel
            v_foot = v_cg + np.cross(w_world, r_rel)
            s = float((p_foot - p0) @ n)
            pen = max(0.0, -s)
            v_deck = np.array([0.0, 0.0, vd]) + np.cross(omega_d, p_foot - p0)
            v_rel = v_foot - v_deck
            v_n = float(v_rel @ n)
            v_t = v_rel - v_n * n
            if pen > 0.0:
                comp = min(pen, STROKE)
                Fn = F0 + K_LEG * comp + C_LEG * (-v_n)
                if pen > STROKE:
                    Fn += K_BOTTOM * (pen - STROKE)
                Fn = max(0.0, Fn)
                spd = float(np.linalg.norm(v_t))
                Ft = -MU_LEG * Fn * math.tanh(spd / V_EPS) * v_t / (spd + 1e-12)
                Fleg = Fn * n + Ft
                F += Fleg
                tau_world += np.cross(p_foot - r_cg, Fleg)
        tau_body = R.T @ tau_world
        w_dot = np.linalg.solve(I, tau_body - np.cross(w_body, I @ w_body))
        q_dot = 0.5 * quat_mul(q, np.array([0.0, *w_body]))
        return np.concatenate([v_cg, F / m, q_dot, w_dot])

    sol = solve_ivp(f, (0.0, t_end), y0, method="RK45", rtol=1e-8,
                    atol=1e-8, max_step=0.001, dense_output=True)
    tt = np.linspace(0.0, t_end, int(t_end / 0.0025) + 1)
    yy = sol.sol(tt)
    r_cg = yy[0:3].T
    q = yy[6:10].T
    pen = np.zeros((len(tt), 4))
    Fleg = np.zeros((len(tt), 4))
    for k in range(len(tt)):
        R = quat_to_rot(q[k])
        zd, vd, _, n, omega_d = (_deck_state(tt[k]) if deck_on
                                 else (0.0, 0.0, np.eye(3),
                                       np.array([0.0, 0.0, 1.0]), np.zeros(3)))
        p0 = np.array([0.0, 0.0, zd])
        w_world = R @ yy[10:13, k]
        for j, leg_b in enumerate(legs_b):
            r_rel = R @ leg_b
            p_foot = r_cg[k] + r_rel
            v_foot = yy[3:6, k] + np.cross(w_world, r_rel)
            s = float((p_foot - p0) @ n)
            pen[k, j] = max(0.0, -s)
            if pen[k, j] > 0.0:
                v_deck = np.array([0.0, 0.0, vd]) + np.cross(omega_d, p_foot - p0)
                v_rel = v_foot - v_deck
                v_n = float(v_rel @ n)
                comp = min(pen[k, j], STROKE)
                Fn = F0 + K_LEG * comp + C_LEG * (-v_n)
                if pen[k, j] > STROKE:
                    Fn += K_BOTTOM * (pen[k, j] - STROKE)
                Fleg[k, j] = max(0.0, Fn)
    contact = Fleg > 1.0
    first_contact = [float(tt[np.flatnonzero(contact[:, j])[0]]) if contact[:, j].any()
                     else None for j in range(4)]
    up = np.array([0.0, 0.0, 1.0])
    cos_tilt = np.array([quat_to_rot(q[k])[:, 2] for k in range(len(tt))]) @ up
    roll, pitch, yaw = np.zeros(len(tt)), np.zeros(len(tt)), np.zeros(len(tt))
    for k in range(len(tt)):
        roll[k], pitch[k], yaw[k] = euler_from_rot(quat_to_rot(q[k]))
    return {
        "deck": "moving" if deck_on else "static",
        "first_contact_s": [round(v, 4) if v is not None else None for v in first_contact],
        "peak_leg_force_MN": round(float(Fleg.max() / 1e6), 3),
        "peak_total_force_MN": round(float(Fleg.sum(axis=1).max() / 1e6), 3),
        "max_penetration_m": round(float(pen.max()), 4),
        "stroke_m": STROKE,
        "bottom_out": bool(pen.max() > STROKE),
        "stroke_margin_m": round(float(STROKE - pen.max()), 4),
        "max_pitch_deg": round(float(np.rad2deg(np.abs(pitch)).max()), 3),
        "max_roll_deg": round(float(np.rad2deg(np.abs(roll)).max()), 3),
        "max_tilt_deg": round(float(np.degrees(np.arccos(np.clip(cos_tilt.min(), -1, 1)))), 3),
        "lateral_drift_m": round(float(np.hypot(r_cg[-1, 0], r_cg[-1, 1])), 3),
        "final_vz_m_s": round(float(yy[5, -1]), 3),
        "tip_over": bool(np.min(cos_tilt) < math.cos(math.radians(30.0))),
    }


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def run_full(dt_mid=0.01, cd_brake=DC_BRAKE_DEFAULT, att_err_deg=3.0,
             z_handoff=H_CG):
    s16 = midcourse_to_16km(dt=dt_mid)
    s2 = lowalt_6dof(s16, cd_brake=cd_brake, att_err_deg=att_err_deg,
                     dt=0.01 if dt_mid >= 0.01 else 0.02, z_handoff=z_handoff)
    s3 = landing_legs(s2, deck_on=True)
    return {"midcourse": s16, "lowalt_6dof": s2, "landing": s3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--airbrake-sweep", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        r = run_full(dt_mid=0.05)
        print("[smoke] OK")
        print("  层1 16km: V=%.1f m/s  m=%.2f t" % (
            r["midcourse"]["V_m_s"], r["midcourse"]["m_kg"] / 1e3))
        print("  层2 交接: V=%.1f m/s  alpha_max=%.1f deg  pitch_rate_max=%.1f deg/s"
              % (r["lowalt_6dof"]["speed_m_s"],
                 r["lowalt_6dof"]["attitude"]["max_alpha_deg"],
                 r["lowalt_6dof"]["attitude"]["max_pitch_rate_deg_s"]))
        print("  层3 触地: 峰值腿力=%.2f MN  行程余量=%.2f m  倾覆=%s"
              % (r["landing"]["peak_leg_force_MN"],
                 r["landing"]["stroke_margin_m"], r["landing"]["tip_over"]))
        return

    full = run_full()
    out = {"model": "分层精度统一仿真 中段->着陆",
           "unified_caliber": {"m0_t": 258, "T_max_MN": 6.9, "Isp_s": 300,
                               "Cd": "Cd(M)+grid", "aero": "准定常条带+钝底横流",
                               "grid_fin": True, "air_brake": True,
                               "ground_effect": "Cheeseman-Bennett",
                               "landing_gear": "四腿弹簧阻尼+库仑摩擦+移动甲板"},
           "assumptions": [
               "气动为准定常条带+工程曲线(Cd(M)/CNα(M)/CN_BASE)，无风洞/3-D CFD",
               "地面效应为 Cheeseman-Bennett 经验公式(轴对称无黏Euler另作参考)",
               "空气刹车 ΔCd 为团队假设(需文献支撑)",
               "起落架 F0/k/c、栅格翼 CL/CD、CN_BASE 为类比/假设",
               "气动弹性(40单元梁)不并入主链路，独立验证",
           ],
           "midcourse": full["midcourse"],
           "lowalt_6dof": full["lowalt_6dof"],
           "landing": full["landing"],
           "airbrake_sweep": None}

    if args.airbrake_sweep:
        out["airbrake_sweep"] = {}
        for cd_brk in (0.0, 0.2, 0.3):
            r2 = lowalt_6dof(full["midcourse"], cd_brake=cd_brk, dt=0.02,
                             z_handoff=H_CG)
            out["airbrake_sweep"][str(cd_brk)] = {
                "cd_brake": cd_brk,
                "V_handoff_m_s": r2["speed_m_s"],
                "max_alpha_deg": r2["attitude"]["max_alpha_deg"],
                "max_pitch_rate_deg_s": r2["attitude"]["max_pitch_rate_deg_s"],
                "max_att_err_deg": r2["attitude"]["max_att_err_deg"],
                "settle_time_s": r2["attitude"]["settle_time_s"],
                "peak_q_Pa": r2["peak_q_Pa"],
            }

    (OUT / "unified_full_run.json").write_text(
        json.dumps(_pyify(out), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md = _tables(out)
    (OUT / "unified_full_tables.md").write_text(md + "\n", encoding="utf-8")

    print("=" * 78)
    print("unified_full 分层精度统一仿真")
    print("  层1 中段: 16km V=%.1f m/s  m=%.2f t  q=%.1f kPa" % (
        full["midcourse"]["V_m_s"], full["midcourse"]["m_kg"] / 1e3,
        full["midcourse"]["q_Pa"] / 1e3))
    s2 = full["lowalt_6dof"]
    print("  层2 6-DOF: 交接 V=%.1f m/s  alpha_max=%.1f deg  "
          "pitch_rate_max=%.1f deg/s  gimbal_max=%.1f deg" % (
              s2["speed_m_s"], s2["attitude"]["max_alpha_deg"],
              s2["attitude"]["max_pitch_rate_deg_s"],
              s2["attitude"]["max_gimbal_deg"]))
    print("     姿态摆动: 峰值姿态误差=%.1f deg  稳定时间=%s s" % (
        s2["attitude"]["max_att_err_deg"], s2["attitude"]["settle_time_s"]))
    s3 = full["landing"]
    print("  层3 起落架: 峰值腿力=%.2f MN  峰值总力=%.2f MN  行程余量=%.2f m  "
          "倾覆=%s" % (s3["peak_leg_force_MN"], s3["peak_total_force_MN"],
                       s3["stroke_margin_m"], s3["tip_over"]))
    print("  输出:", OUT / "unified_full_run.json", OUT / "unified_full_tables.md")


def _pyify(o):
    if isinstance(o, dict):
        return {k: _pyify(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_pyify(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


def _tables(out):
    L = []
    L.append("# unified_full 分层精度统一仿真结果\n")
    L.append("\n## 层1 中段点质量（70->16 km）\n")
    m = out["midcourse"]
    L.append("| 断面 | t/s | h/m | V/(m/s) | m/t |")
    L.append("|---|---|---|---|---|")
    for k, v in m["stations"].items():
        L.append(f"| {k} | {v['t_s']:.2f} | {v['h_m']:.0f} | {v['V_m_s']:.1f} | "
                 f"{v['m_kg']/1e3:.2f} |")
    L.append("")
    L.append("\n## 层2 低空 6-DOF（16 km -> 触地前）\n")
    s2 = out["lowalt_6dof"]
    L.append("| 项 | 值 |")
    L.append("|---|---|")
    L.append(f"| 交接高度 | {s2['z_handoff_m']:.0f} m |")
    L.append(f"| 交接速度 | {s2['speed_m_s']:.1f} m/s |")
    L.append(f"| 质量 | {s2['m_kg']/1e3:.2f} t |")
    L.append(f"| 峰值攻角 | {s2['attitude']['max_alpha_deg']:.1f} deg |")
    L.append(f"| 峰值俯仰角速率 | {s2['attitude']['max_pitch_rate_deg_s']:.1f} deg/s |")
    L.append(f"| 峰值姿态误差 | {s2['attitude']['max_att_err_deg']:.1f} deg |")
    L.append(f"| 峰值摆角 | {s2['attitude']['max_gimbal_deg']:.1f} deg |")
    L.append(f"| 姿态稳定时间 | {s2['attitude']['settle_time_s']} s |")
    L.append(f"| 峰值动压 | {s2['peak_q_Pa']/1e3:.1f} kPa |")
    L.append(f"| 空气刹车 | {'展开' if s2['brake_on'] else '未展开'} |")
    L.append("")
    L.append("\n## 层3 起落架触地\n")
    s3 = out["landing"]
    L.append("| 项 | 值 |")
    L.append("|---|---|")
    L.append(f"| 首触时间 | {s3['first_contact_s']} s |")
    L.append(f"| 峰值腿力 | {s3['peak_leg_force_MN']:.2f} MN |")
    L.append(f"| 峰值总力 | {s3['peak_total_force_MN']:.2f} MN |")
    L.append(f"| 最大行程 | {s3['max_penetration_m']:.3f} m (行程 {s3['stroke_m']} m) |")
    L.append(f"| 触底 | {s3['bottom_out']} |")
    L.append(f"| 最大倾角 | {s3['max_tilt_deg']:.1f} deg |")
    L.append(f"| 倾覆 | {s3['tip_over']} |")
    L.append(f"| 横向漂移 | {s3['lateral_drift_m']:.2f} m |")
    if out.get("airbrake_sweep"):
        L.append("\n## 空气刹车 ΔCd 扫描\n")
        L.append("| ΔCd | 交接速度/(m/s) | 峰值攻角/deg | 峰值角速率/(deg/s) | "
                 "峰值姿态误差/deg | 稳定时间/s | 峰值动压/kPa |")
        L.append("|---|---|---|---|---|---|---|")
        for k, v in out["airbrake_sweep"].items():
            L.append(f"| {v['cd_brake']:g} | {v['V_handoff_m_s']:.1f} | "
                     f"{v['max_alpha_deg']:.1f} | {v['max_pitch_rate_deg_s']:.1f} | "
                     f"{v['max_att_err_deg']:.1f} | {v['settle_time_s']} | "
                     f"{v['peak_q_Pa']/1e3:.1f} |")
    return "\n".join(L)


if __name__ == "__main__":
    main()

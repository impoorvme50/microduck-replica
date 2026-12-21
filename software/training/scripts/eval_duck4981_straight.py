#!/usr/bin/env python3
"""在 duck-4981（807.1g）真实物理仿真下定量对比多个 ONNX 行走策略的直行、对称与抗偏差性能。"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg


def _quat_to_yaw(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """将 [B, 4] 的 wxyz 四元数转为世界航向角 yaw（弧度）。"""
    w, x, y, z = quat_wxyz[:, 0], quat_wxyz[:, 1], quat_wxyz[:, 2], quat_wxyz[:, 3]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return torch.atan2(siny_cosp, cosy_cosp)


def _wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _make_eval_env(num_envs: int, ood_stress: bool) -> ManagerBasedRlEnv:
    """构造统一裁判环境：duck-4981 807.1g 分体质量 + HD1910 BAM M6 执行器。"""
    cfg = load_env_cfg("Mjlab-VelocityStraight-Flat-MicroDuck-HD1910-Duck4981", play=True)
    cfg.scene.num_envs = num_envs
    cfg.episode_length_s = 15.0

    # 锁定指令不随机重采样，由评测脚本精确下发
    twist = cfg.commands["twist"]
    twist.resampling_time_range = (1e9, 1e9)
    twist.rel_standing_envs = 0.0
    twist.rel_turn_in_place_envs = 0.0
    twist.rel_straight_envs = 0.0

    for cmd_name, dim in (("head_pose", 4), ("body_pose", 6)):
        cfg.commands[cmd_name].resampling_time_range = (1e9, 1e9)
        cfg.commands[cmd_name].ranges = ((0.0, 0.0),) * dim

    if not ood_stress:
        # 标准工况：精确 807.1g duck-4981，关闭随机扰动以纯测策略自身对称与直行精度
        for ev in (
            "push_robot",
            "randomize_com",
            "randomize_head_com",
            "randomize_mass_inertia",
            "randomize_joint_friction",
            "randomize_armature",
            "encoder_bias",
        ):
            cfg.events.pop(ev, None)
        cfg.events["foot_friction"].params["ranges"] = (1.0, 1.0)
        cfg.observations["actor"].terms["joint_pos"].params["biased"] = False
        cfg.observations["actor"].terms["base_ang_vel"].params["max_angle_deg"] = 0.0
        cfg.observations["actor"].terms["projected_gravity"].params["max_angle_deg"] = 0.0
        for term in cfg.observations["actor"].terms.values():
            term.noise = None
        # 固定初始姿态朝向 0，消除重置随机初速带来的干扰
        cfg.events["reset_base"].params["pose_range"] = {
            "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.125, 0.125), "yaw": (0.0, 0.0)
        }
        cfg.events["reset_base"].params["velocity_range"] = {}
    else:
        # OOD 恶意魔改压测：在 807.1g 基础上再增重 +5%~+10%、偏滑地面 0.50、重心偏 ±12mm、零位 ±1.15° + 随机推搡
        cfg.events["randomize_mass_inertia"].params["alpha_range"] = (
            math.log(1.05) / 2.0,
            math.log(1.10) / 2.0,
        )
        cfg.events["foot_friction"].params["ranges"] = (0.50, 0.55)
        cfg.events["randomize_com"].params["ranges"] = (-0.012, 0.012)
        cfg.events["encoder_bias"].params["bias_range"] = (-0.020, 0.020)
        cfg.events["push_robot"].interval_range_s = (3.0, 5.0)

    return ManagerBasedRlEnv(cfg, device="cpu")


def _run_onnx(sess: ort.InferenceSession, obs_np: np.ndarray) -> np.ndarray:
    """兼容静态 batch=1 ONNX 模型，批量执行推理并返回 [B, 14] 动作。"""
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    obs_f32 = obs_np.astype(np.float32, copy=False)
    actions = np.empty((obs_f32.shape[0], 14), dtype=np.float32)
    for i in range(obs_f32.shape[0]):
        actions[i] = sess.run([out_name], {in_name: obs_f32[i : i + 1]})[0][0]
    return actions


def _set_cmd(env: ManagerBasedRlEnv, vx: float, vy: float, wz: float) -> None:
    twist = env.command_manager.get_term("twist")
    twist.vel_command_b[:, 0] = vx
    twist.vel_command_b[:, 1] = vy
    twist.vel_command_b[:, 2] = wz
    twist.vel_command_w[:] = twist.vel_command_b
    twist.is_standing_env[:] = False
    for name in ("head_pose", "body_pose"):
        term = env.command_manager.get_term(name)
        term.command[:] = 0.0


def eval_straight(
    env: ManagerBasedRlEnv,
    sess: ort.InferenceSession,
    vx: float,
    duration_s: float = 10.0,
    seed: int = 100,
) -> dict[str, float]:
    """评估固定直行指令下的存活率、前进距离、最大/最终横向偏移和航向漂移。"""
    n = env.num_envs
    steps = int(round(duration_s / 0.02))
    obs, _ = env.reset(seed=seed)
    _set_cmd(env, vx, 0.0, 0.0)
    obs = env.observation_manager.compute()

    robot = env.scene["robot"]
    pos0 = robot.data.root_link_pos_w[:, :2].clone()
    yaw0 = _quat_to_yaw(robot.data.root_link_quat_w).clone()
    cos0, sin0 = torch.cos(yaw0), torch.sin(yaw0)

    alive = torch.ones(n, dtype=torch.bool)
    max_abs_lat = torch.zeros(n)
    end_fwd = torch.zeros(n)
    end_lat = torch.zeros(n)
    end_yaw_deg = torch.zeros(n)

    for _ in range(steps):
        _set_cmd(env, vx, 0.0, 0.0)
        act_np = _run_onnx(sess, obs["actor"].cpu().numpy())
        obs, _, terminated, truncated, _ = env.step(torch.from_numpy(act_np))
        newly_dead = (terminated | truncated) & alive
        if newly_dead.any():
            alive[newly_dead] = False

        pos = robot.data.root_link_pos_w[:, :2]
        yaw = _quat_to_yaw(robot.data.root_link_quat_w)
        dx = pos[:, 0] - pos0[:, 0]
        dy = pos[:, 1] - pos0[:, 1]
        fwd = dx * cos0 + dy * sin0
        lat = -dx * sin0 + dy * cos0
        yaw_deg = torch.rad2deg(_wrap_to_pi(yaw - yaw0))

        max_abs_lat = torch.where(alive, torch.maximum(max_abs_lat, lat.abs()), max_abs_lat)
        end_fwd = torch.where(alive, fwd, end_fwd)
        end_lat = torch.where(alive, lat, end_lat)
        end_yaw_deg = torch.where(alive, yaw_deg, end_yaw_deg)

    surv_mask = alive
    surv_rate = surv_mask.float().mean().item() * 100.0
    if surv_mask.any():
        return {
            "surv_pct": surv_rate,
            "fwd_m": end_fwd[surv_mask].mean().item(),
            "max_lat_cm": max_abs_lat[surv_mask].mean().item() * 100.0,
            "end_lat_cm": end_lat[surv_mask].abs().mean().item() * 100.0,
            "yaw_deg": end_yaw_deg[surv_mask].abs().mean().item(),
            "signed_yaw_deg": end_yaw_deg[surv_mask].mean().item(),
        }
    return {
        "surv_pct": 0.0,
        "fwd_m": 0.0,
        "max_lat_cm": float("nan"),
        "end_lat_cm": float("nan"),
        "yaw_deg": float("nan"),
        "signed_yaw_deg": float("nan"),
    }


def eval_turn(
    env: ManagerBasedRlEnv,
    sess: ort.InferenceSession,
    wz: float,
    duration_s: float = 6.0,
    seed: int = 200,
) -> dict[str, float]:
    """评估原地转向的存活率与 2–6s 稳态实际角速度（rad/s）。"""
    n = env.num_envs
    steps = int(round(duration_s / 0.02))
    warmup_steps = int(round(2.0 / 0.02))
    obs, _ = env.reset(seed=seed)
    _set_cmd(env, 0.0, 0.0, wz)
    obs = env.observation_manager.compute()

    robot = env.scene["robot"]
    alive = torch.ones(n, dtype=torch.bool)
    wz_sum = torch.zeros(n)
    wz_cnt = torch.zeros(n)

    for step in range(steps):
        _set_cmd(env, 0.0, 0.0, wz)
        act_np = _run_onnx(sess, obs["actor"].cpu().numpy())
        obs, _, terminated, truncated, _ = env.step(torch.from_numpy(act_np))
        alive &= ~(terminated | truncated)
        if step >= warmup_steps:
            actual_wz = robot.data.root_link_ang_vel_b[:, 2]
            wz_sum = torch.where(alive, wz_sum + actual_wz, wz_sum)
            wz_cnt = torch.where(alive, wz_cnt + 1.0, wz_cnt)

    surv_rate = alive.float().mean().item() * 100.0
    if alive.any():
        mean_wz = (wz_sum[alive] / wz_cnt[alive].clamp(min=1.0)).mean().item()
    else:
        mean_wz = float("nan")
    return {"surv_pct": surv_rate, "mean_wz": mean_wz}


def main() -> None:
    parser = argparse.ArgumentParser(description="duck-4981 (807.1g) 直行与抗偏差物理 PK 评测")
    parser.add_argument("--models", nargs="+", required=True, help="格式：标签=ONNX路径")
    parser.add_argument("--num-envs", type=int, default=8)
    args = parser.parse_args()

    models: list[tuple[str, ort.InferenceSession]] = []
    for spec in args.models:
        label, path = spec.split("=", 1)
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"找不到模型: {p}")
        models.append((label, ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])))

    print("=== [A] 标准 duck-4981 (807.1g) 物理仿真直行与左右转对称评测 ===")
    std_env = _make_eval_env(num_envs=args.num_envs, ood_stress=False)
    try:
        for label, sess in models:
            print(f"\n--- 选手: {label} ---")
            for vx in (0.20, 0.30, -0.20):
                r = eval_straight(std_env, sess, vx=vx, duration_s=10.0, seed=100)
                print(
                    f"  直行 vx={vx:+.2f} m/s (10s) | 存活={r['surv_pct']:5.1f}% | "
                    f"位移={r['fwd_m']:+.2f}m | 最大横偏={r['max_lat_cm']:5.1f}cm | "
                    f"终点横偏={r['end_lat_cm']:5.1f}cm | 航向漂移={r['yaw_deg']:5.1f}° (有向 {r['signed_yaw_deg']:+.1f}°)"
                )
            tl = eval_turn(std_env, sess, wz=+0.50, duration_s=6.0, seed=200)
            tr = eval_turn(std_env, sess, wz=-0.50, duration_s=6.0, seed=200)
            sym_diff = abs(abs(tl["mean_wz"]) - abs(tr["mean_wz"]))
            print(
                f"  原地转 ±0.50 rad/s (6s) | 左转={tl['mean_wz']:+.3f} (存活{tl['surv_pct']:.0f}%) | "
                f"右转={tr['mean_wz']:+.3f} (存活{tr['surv_pct']:.0f}%) | 左右不对称差={sym_diff:.3f} rad/s"
            )
    finally:
        std_env.close()

    print("\n=== [B] OOD 恶意魔改参数抗偏差压测 (+5~10%增重/~870g + 摩擦0.50 + 重心±12mm + 零位±1.15° + 推搡) ===")
    ood_env = _make_eval_env(num_envs=max(args.num_envs, 12), ood_stress=True)
    try:
        for label, sess in models:
            r = eval_straight(ood_env, sess, vx=0.25, duration_s=10.0, seed=300)
            print(
                f"  选手 {label:22s} | 存活={r['surv_pct']:5.1f}% | "
                f"前进={r['fwd_m']:+.2f}m | 最大横偏={r['max_lat_cm']:5.1f}cm | 航向漂移={r['yaw_deg']:5.1f}°"
            )
    finally:
        ood_env.close()


if __name__ == "__main__":
    main()

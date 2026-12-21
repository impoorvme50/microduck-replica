"""Microduck geometry with LuwuDynamics' public 1910 M6 actuator baseline.

Parameters and provenance: robot/hd1910/. This does not replace the robot's
measured mass/inertia, calibration, or runtime gain/IMU integration.
"""

from copy import deepcopy
from dataclasses import replace
import math
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.actuator.feetech_bam import FeetechBamActuatorCfg
from mjlab_microduck.robot.hd1910.duck_profile import (
    DUCK4981_PROFILE_JSON,
    make_profile_spec_fn,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.symmetry import SYMMETRY_CFG
from .microduck_velocity_env_cfg import MicroduckRlCfg, make_microduck_velocity_env_cfg


HD1910_M6_JSON = Path(__file__).resolve().parents[1] / "robot" / "hd1910" / "1910_m6.json"


def make_microduck_hd1910_velocity_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)
    # The base factory uses a module-level EntityCfg shared by other tasks.
    # Copy before replacing actuators, including nested home-pose dictionaries.
    robot = deepcopy(cfg.scene.entities["robot"])
    assert robot.articulation is not None
    robot.articulation.actuators = (
        FeetechBamActuatorCfg(
            json_path=str(HD1910_M6_JSON),
            target_names_expr=(r"^(?!passive_).*",),
            kp_fw=5.0,
            vin_range=(7.4, 8.0),
            vin_drop_gain_range=(0.0, 0.2),
            vin_min=7.0,
            delay_min_lag=3,
            delay_max_lag=6,
        ),
    )
    cfg.scene.entities["robot"] = robot
    return cfg


def make_microduck_hd1910_velocity_straight_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    """HD1910 通用全向行走 + 直行防跑偏增强配置（保持 61→14 部署合同不变）。

    在基础 HD1910 全向速度任务上叠加三项直行改进：
    1. 25% 互斥纯直行采样桶（vy=0, wz=0, 前进 80% / 后退 20%）；
    2. 直行条件精细偏航正向奖励（std=0.15 rad/s, 权重 +1.0）；
    3. 直行条件侧滑惩罚（vy², 权重 -0.5）；
    搭配 MicroduckHD1910StraightRlCfg 中的左右镜像对称损失（mirror_loss）消除左右不对称。
    """
    cfg = deepcopy(make_microduck_hd1910_velocity_env_cfg(play=play, rough=rough))
    cfg.commands["twist"].rel_straight_envs = 0.25
    cfg.commands["twist"].straight_forward_prob = 0.8
    cfg.commands["twist"].straight_min_speed = 0.10
    cfg.rewards["straight_yaw_fine"] = RewardTermCfg(
        func=microduck_mdp.straight_yaw_fine_reward,
        weight=1.0,
        params={"command_name": "twist", "std": 0.15},
    )
    cfg.rewards["straight_lat_vel_l2"] = RewardTermCfg(
        func=microduck_mdp.straight_lat_vel_l2_cost,
        weight=-0.5,
        params={"command_name": "twist"},
    )
    return cfg


MicroduckHD1910RlCfg = replace(
    deepcopy(MicroduckRlCfg),
    experiment_name="microduck_hd1910_velocity",
    run_name="hd1910_m6_luwu",
    logger="tensorboard",
)

MicroduckHD1910StraightRlCfg = replace(
    deepcopy(MicroduckHD1910RlCfg),
    algorithm=replace(
        deepcopy(MicroduckHD1910RlCfg.algorithm),
        symmetry_cfg=deepcopy(SYMMETRY_CFG),
    ),
    experiment_name="microduck_hd1910_velocity_straight",
    run_name="hd1910_straight_sym",
)


def make_microduck_hd1910_duck4981_straight_env_cfg(
    play: bool = False,
    rough: bool = False,
    profile_path: str | Path = DUCK4981_PROFILE_JSON,
) -> ManagerBasedRlEnvCfg:
    """duck-4981 实测分体质量（807.1g）+ 宽健壮性域随机化直行全向微调配置。

    专为从 Stage 1（3000 轮 737g 对称直行基座）热启动微调设计：
    1. 注入 duck-4981 实测分体质量与惯量（躯干 331.7g / 头部 224.0g / 左腿 127.3g / 右腿 124.1g）；
    2. 宽健壮性随机化：躯干/头部/左右大腿独立 ±10% 质量惯量、零位偏置 ±1.15°、脚底摩擦 0.55~1.35；
    3. 直接锁定满难度课程档位（action_rate=-1.0、standing=25%、com=±15mm、head_pose 满幅），
       防止从 3000 轮热启动时课程倒退回第 0 档引起步态回退。
    """
    cfg = deepcopy(make_microduck_hd1910_velocity_straight_env_cfg(play=play, rough=rough))
    robot = cfg.scene.entities["robot"]
    robot.spec_fn = make_profile_spec_fn(robot.spec_fn, profile_path)

    # 宽健壮性域随机化：对躯干、头部和左右大腿独立施加 ±10% 质量/惯量扰动
    cfg.events["randomize_mass_inertia"].params["asset_cfg"] = SceneEntityCfg(
        "robot",
        body_names=("trunk_base", "jaw_soft", "upper_leg_left", "upper_leg_right"),
    )
    cfg.events["randomize_mass_inertia"].params["alpha_range"] = (
        math.log(0.90) / 2.0,
        math.log(1.10) / 2.0,
    )
    cfg.events["encoder_bias"].params["bias_range"] = (-0.020, 0.020)  # ±1.15°
    cfg.events["foot_friction"].params["ranges"] = (0.55, 1.35)

    # 热启动微调直接从满难度课程起步，保持平滑与鲁棒性不倒退
    cfg.rewards["action_rate_l2"].weight = -1.0
    cfg.rewards["head_pose_bias"].weight = 3.0
    cfg.commands["twist"].rel_standing_envs = 0.25
    cfg.commands["head_pose"].ranges = (
        (-1.10, 1.10),
        (-1.10, 1.10),
        (-1.40, 1.40),
        (-0.31, 0.31),
    )
    cfg.events["randomize_com"].params["ranges"] = (-0.015, 0.015)
    cfg.events["randomize_head_com"].params["ranges"] = (-0.010, 0.010)
    for key in (
        "action_rate_weight",
        "standing_envs",
        "head_pose_range",
        "com_range",
        "head_com_range",
        "head_pose_bias_weight",
    ):
        cfg.curriculum.pop(key, None)
    return cfg


# 与 Stage 1 共用 experiment_name，可直接 --agent.resume 加载 Stage 1 的 model_3000.pt
MicroduckHD1910Duck4981StraightRlCfg = replace(
    deepcopy(MicroduckHD1910StraightRlCfg),
    experiment_name="microduck_hd1910_velocity_straight",
    run_name="duck4981_807g_straight_ft",
)

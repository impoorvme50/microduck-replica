"""HD1910 通用全向 + 直行防跑偏任务的契约、采样桶与奖励测试。"""

import math
from types import SimpleNamespace

import pytest
import torch
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

from mjlab_microduck.tasks import mdp as microduck_mdp


BASE_HD1910 = "Mjlab-Velocity-Flat-MicroDuck-HD1910"
STRAIGHT_FLAT = "Mjlab-VelocityStraight-Flat-MicroDuck-HD1910"
STRAIGHT_ROUGH = "Mjlab-VelocityStraight-Rough-MicroDuck-HD1910"
DUCK4981_FLAT = "Mjlab-VelocityStraight-Flat-MicroDuck-HD1910-Duck4981"
DUCK4981_ROUGH = "Mjlab-VelocityStraight-Rough-MicroDuck-HD1910-Duck4981"


@pytest.mark.parametrize("task", [STRAIGHT_FLAT, STRAIGHT_ROUGH, DUCK4981_FLAT, DUCK4981_ROUGH])
def test_straight_tasks_registered(task):
    assert task in list_tasks()


@pytest.mark.parametrize("play", [False, True])
def test_straight_preserves_61_to_14_deployment_contract(play):
    cfg = load_env_cfg(STRAIGHT_FLAT, play=play)
    base = load_env_cfg(BASE_HD1910, play=play)
    assert list(cfg.observations["actor"].terms) == list(base.observations["actor"].terms)
    assert cfg.actions == base.actions
    assert cfg.commands["twist"].rel_straight_envs == pytest.approx(0.25)
    assert base.commands["twist"].rel_straight_envs == 0.0
    assert "straight_yaw_fine" in cfg.rewards
    assert "straight_lat_vel_l2" in cfg.rewards
    assert "straight_yaw_fine" not in base.rewards


def test_straight_enables_symmetry_without_mutating_base():
    straight_rl = load_rl_cfg(STRAIGHT_FLAT)
    base_rl = load_rl_cfg(BASE_HD1910)
    assert straight_rl.algorithm.symmetry_cfg is not None
    assert straight_rl.algorithm.symmetry_cfg["use_mirror_loss"] is True
    assert base_rl.algorithm.symmetry_cfg is None
    assert straight_rl.experiment_name != base_rl.experiment_name


def test_straight_reward_terms_activate_only_on_straight_commands():
    # 构造 4 个并行环境：0=直行稳态, 1=直行偏航+侧滑, 2=转弯, 3=站立
    cmds = torch.tensor(
        [
            [0.30, 0.00, 0.00],
            [0.30, 0.00, 0.00],
            [0.25, 0.00, 0.50],
            [0.00, 0.00, 0.00],
        ],
        dtype=torch.float32,
    )
    ang_vel_b = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.15],
            [0.0, 0.0, 0.50],
            [0.0, 0.0, 0.20],
        ],
        dtype=torch.float32,
    )
    lin_vel_b = torch.tensor(
        [
            [0.30, 0.00, 0.0],
            [0.30, 0.20, 0.0],
            [0.25, 0.10, 0.0],
            [0.00, 0.10, 0.0],
        ],
        dtype=torch.float32,
    )
    fake_env = SimpleNamespace(
        command_manager=SimpleNamespace(get_command=lambda _: cmds),
        scene={"robot": SimpleNamespace(data=SimpleNamespace(root_link_ang_vel_b=ang_vel_b, root_link_lin_vel_b=lin_vel_b))},
    )

    yaw_r = microduck_mdp.straight_yaw_fine_reward(fake_env, std=0.15)
    assert yaw_r[0].item() == pytest.approx(1.0)
    assert yaw_r[1].item() == pytest.approx(math.exp(-1.0), rel=1e-5)
    assert yaw_r[2].item() == 0.0
    assert yaw_r[3].item() == 0.0

    lat_c = microduck_mdp.straight_lat_vel_l2_cost(fake_env)
    assert lat_c[0].item() == pytest.approx(0.0)
    assert lat_c[1].item() == pytest.approx(0.04, rel=1e-5)
    assert lat_c[2].item() == 0.0
    assert lat_c[3].item() == 0.0


def test_command_sampler_straight_bucket_and_standing_isolation(monkeypatch):
    # 直接测试互斥分桶逻辑：不覆盖站立环境，且纯直行桶 vy=0、wz=0、|vx|>=0.10
    n = 4000
    cmd = object.__new__(microduck_mdp.VelocityCommandCommandOnly)
    cmd._env = SimpleNamespace(device=torch.device("cpu"))
    cmd.cfg = SimpleNamespace(
        rel_turn_in_place_envs=0.15,
        rel_straight_envs=0.25,
        straight_forward_prob=0.8,
        straight_min_speed=0.10,
        ranges=SimpleNamespace(lin_vel_x=(-0.4, 0.4), ang_vel_z=(-1.0, 1.0)),
    )
    cmd.vel_command_b = torch.zeros((n, 3))
    cmd.vel_command_w = torch.zeros((n, 3))
    cmd.is_standing_env = torch.zeros(n, dtype=torch.bool)

    def _fake_super_resample(self, env_ids):
        self.vel_command_b[env_ids, 0] = 0.2
        self.vel_command_b[env_ids, 1] = 0.15
        self.vel_command_b[env_ids, 2] = 0.35
        # 前 20% 设为站立环境
        self.is_standing_env[env_ids[: n // 5]] = True
        self.vel_command_b[env_ids[: n // 5]] = 0.0

    monkeypatch.setattr(
        microduck_mdp.UniformVelocityCommand, "_resample_command", _fake_super_resample
    )
    torch.manual_seed(42)
    cmd._resample_command(torch.arange(n))

    straight = (cmd.vel_command_b[:, 0].abs() >= 0.10) & (cmd.vel_command_b[:, 1] == 0.0) & (cmd.vel_command_b[:, 2] == 0.0)
    turn = (cmd.vel_command_b[:, 0] == 0.0) & (cmd.vel_command_b[:, 1] == 0.0) & (cmd.vel_command_b[:, 2].abs() >= 0.4)
    # 站立占比 20% 排除后，纯直行比例应接近 0.8 * 0.25 = 0.20
    assert 0.17 < straight.float().mean().item() < 0.23
    assert 0.12 < turn.float().mean().item() < 0.18
    # 纯直行桶内前向占比应接近 0.8
    fwd_ratio = (cmd.vel_command_b[straight, 0] > 0).float().mean().item()
    assert 0.75 < fwd_ratio < 0.85


def test_duck4981_profile_mass_and_robust_finetune_cfg():
    from mjlab_microduck.robot.hd1910.duck_profile import BODY_MASS_GROUPS

    cfg = load_env_cfg(DUCK4981_FLAT)
    base = load_env_cfg(STRAIGHT_FLAT)
    m = cfg.scene.entities["robot"].spec_fn().compile()
    base_m = base.scene.entities["robot"].spec_fn().compile()

    # 校验分体质量与总重精确匹配 duck-profile-4981.json，且不污染 Stage 1 基线（737.24g）
    assert m.body_mass.sum() * 1000.0 == pytest.approx(807.1, abs=1e-3)
    assert base_m.body_mass.sum() * 1000.0 == pytest.approx(737.243, abs=1e-2)
    expected_groups = {
        "trunk_g": 331.7,
        "head_g": 224.0,
        "leg_left_g": 127.3,
        "leg_right_g": 124.1,
    }
    for key, target_g in expected_groups.items():
        actual_g = sum(float(m.body(name).mass[0]) for name in BODY_MASS_GROUPS[key]) * 1000.0
        assert actual_g == pytest.approx(target_g, abs=1e-3)

    # 校验宽健壮性随机化与满难度微调课程
    assert cfg.rewards["action_rate_l2"].weight == pytest.approx(-1.0)
    assert cfg.commands["twist"].rel_standing_envs == pytest.approx(0.25)
    assert "action_rate_weight" not in cfg.curriculum
    assert len(cfg.events["randomize_mass_inertia"].params["asset_cfg"].body_names) == 4
    assert cfg.events["foot_friction"].params["ranges"] == (0.55, 1.35)

    # 校验与 Stage 1 共用 experiment_name，可直接 --agent.resume 热启动
    assert load_rl_cfg(DUCK4981_FLAT).experiment_name == load_rl_cfg(STRAIGHT_FLAT).experiment_name
    assert list(cfg.observations["actor"].terms) == list(base.observations["actor"].terms)


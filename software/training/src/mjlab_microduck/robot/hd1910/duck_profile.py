"""从 Microduck Studio 导出的 duck-profile/v1 档案向 MJCF 注入实测分体质量与惯量。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable

import mujoco

# 与 robot_walk.xml / robot_allcollisions.xml 刚体树严格对应的 4 个称重部位分组
BODY_MASS_GROUPS: dict[str, tuple[str, ...]] = {
    "trunk_g": ("trunk_base",),
    "head_g": ("neck", "neck_pitch", "yaw_roll_motion", "jaw_soft"),
    "leg_left_g": ("yaw2roll", "hip_l", "upper_leg_left", "leg", "ankle_left"),
    "leg_right_g": ("bearing_roll", "hip_l_2", "upper_leg_right", "leg_2", "ankle_right"),
}

DUCK4981_PROFILE_JSON = Path(__file__).resolve().parent / "duck-profile-4981.json"


def load_duck_profile(profile_path: str | Path) -> dict:
    """读取并校验 Microduck Studio 导出的鸭子实机档案 JSON。"""
    data = json.loads(Path(profile_path).read_text(encoding="utf-8"))
    if data.get("schema") != "microduck-studio-duck-profile/v1":
        raise ValueError(f"不支持的档案 schema: {data.get('schema')!r}")
    body = data.get("body")
    if not isinstance(body, dict):
        raise ValueError("档案缺少 body 称重字段")
    return data


def apply_duck_profile_mass(spec: mujoco.MjSpec, profile_path: str | Path) -> mujoco.MjSpec:
    """按档案中的分体称重数据同步缩放 MJCF 各刚体质量与转动惯量。

    - 若四个分体重量（trunk_g / head_g / leg_left_g / leg_right_g）齐全，
      按每个分组内原质量占比等比缩放各刚体 mass 与主轴 inertia，保留原 ipos 与 iquat；
    - 若仅提供 total_g，则按整机比例统一缩放全部刚体质量与惯量。
    """
    profile = load_duck_profile(profile_path)
    body_cfg = profile["body"]
    compiled = spec.compile()

    has_parts = all(
        isinstance(body_cfg.get(k), (int, float)) and body_cfg[k] > 0
        for k in BODY_MASS_GROUPS
    )
    if has_parts:
        for group_key, body_names in BODY_MASS_GROUPS.items():
            target_kg = float(body_cfg[group_key]) / 1000.0
            orig_total = sum(float(compiled.body(name).mass[0]) for name in body_names)
            if orig_total <= 0.0:
                raise ValueError(f"分组 {group_key} 在 MJCF 中原始总质量无效: {orig_total}")
            scale = target_kg / orig_total
            for name in body_names:
                body = spec.body(name)
                idx = compiled.body(name).id
                orig_mass = float(compiled.body_mass[idx])
                body.mass = orig_mass * scale
                body.fullinertia = [math.nan, 0.0, 0.0, 0.0, 0.0, 0.0]
                body.iquat = compiled.body_iquat[idx]
                body.ipos = compiled.body_ipos[idx]
                body.inertia = compiled.body_inertia[idx] * scale
        expected_total_kg = sum(float(body_cfg[k]) for k in BODY_MASS_GROUPS) / 1000.0
    else:
        total_g = body_cfg.get("total_g")
        if not isinstance(total_g, (int, float)) or total_g <= 0:
            raise ValueError("档案中未找到有效的分体重量或 total_g")
        expected_total_kg = float(total_g) / 1000.0
        orig_total = float(compiled.body_mass.sum())
        scale = expected_total_kg / orig_total
        for group_names in BODY_MASS_GROUPS.values():
            for name in group_names:
                body = spec.body(name)
                idx = compiled.body(name).id
                body.mass = float(compiled.body_mass[idx]) * scale
                body.fullinertia = [math.nan, 0.0, 0.0, 0.0, 0.0, 0.0]
                body.iquat = compiled.body_iquat[idx]
                body.ipos = compiled.body_ipos[idx]
                body.inertia = compiled.body_inertia[idx] * scale

    actual_total_kg = float(spec.compile().body_mass.sum())
    if abs(actual_total_kg - expected_total_kg) > 1e-6:
        raise AssertionError(
            f"注入后整机质量校验失败: actual={actual_total_kg*1000:.3f}g, "
            f"expected={expected_total_kg*1000:.3f}g"
        )
    return spec


def make_profile_spec_fn(
    base_spec_fn: Callable[[], mujoco.MjSpec],
    profile_path: str | Path,
) -> Callable[[], mujoco.MjSpec]:
    """包装现有 spec_fn，使其每次编译前自动注入指定实机档案的分体质量与惯量。"""
    resolved = str(Path(profile_path).resolve())

    def _spec_fn() -> mujoco.MjSpec:
        return apply_duck_profile_mass(base_spec_fn(), resolved)

    return _spec_fn

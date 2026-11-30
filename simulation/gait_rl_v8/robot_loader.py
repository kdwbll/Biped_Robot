"""仓库内自包含的模型加载与脚底真碰撞网格净空工具（不依赖外部目录或绝对路径）。"""
import hashlib
import os
import sys
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import numpy as np

SIM_DIR = Path(__file__).resolve().parent.parent
MODEL_XML = "diagnostic_post_shaft_fix_gear_phase_25.xml"
FOOT_MODELS = {
    "r20": MODEL_XML,
    "r10": "diagnostic_post_shaft_fix_gear_phase_25_r10.xml",
}

# Windows 下 MuJoCo 通过 load() 切到 simulation/ 后用相对路径加载。
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

import mujoco  # noqa: E402
from theoretical_servo import ServoSpec  # noqa: E402
from candidate_standing_servo import CandidateStandingServo  # noqa: E402

SERVO_NAMES = [
    "左腿上舵机 L0_upper",
    "左腿下舵机 L0_knee",
    "右腿上舵机 L1_upper",
    "右腿下舵机 L1_knee",
    "中央转向舵机 hip",
]
FOOT_BODIES = ["L0_part6", "L1_part6"]
FOOT_MESH_GEOMS = ("L0_visual6", "L1_visual6")
TORSO_BODY = "robot_free"
CENTER_US = 1500.0


def foot_mesh_hull_verts(model):
    """提取 L0_visual6 / L1_visual6 实际地面碰撞网格的凸包顶点（最低点 z 与全网格数学严格一致）。"""
    gids = [model.geom(name).id for name in FOOT_MESH_GEOMS]
    hull_verts = []
    for gid in gids:
        mid = int(model.geom_dataid[gid])
        adr = int(model.mesh_vertadr[mid])
        num = int(model.mesh_vertnum[mid])
        all_v = model.mesh_vert[adr : adr + num]
        gadr = int(model.mesh_graphadr[mid])
        if gadr >= 0:
            n_hull = int(model.mesh_graph[gadr])
            # MuJoCo mesh_graph 格式: [numvert, numface, vert_edgeadr(numvert), vert_globalid(numvert), ...]
            hull_idx = model.mesh_graph[gadr + 2 + n_hull : gadr + 2 + 2 * n_hull]
            hull_verts.append(np.ascontiguousarray(all_v[hull_idx], dtype=np.float32))
        else:
            hull_verts.append(np.ascontiguousarray(all_v, dtype=np.float32))
    return gids, hull_verts


def foot_raw_z_min_m(data, mesh_gids, hull_verts):
    """计算左右脚实际碰撞网格最低顶点当前有符号高度（米，负值表示穿地）。"""
    out = np.empty(2, dtype=np.float64)
    for leg, (gid, verts) in enumerate(zip(mesh_gids, hull_verts)):
        pos_z = float(data.geom_xpos[gid, 2])
        rot_z = data.geom_xmat[gid].reshape(3, 3)[2, :]
        out[leg] = pos_z + float(np.min(verts @ rot_z))
    return out


def foot_true_clearance_m(data, mesh_gids, hull_verts):
    """计算左右脚实际碰撞网格最低顶点当前离地高度（米，>= 0）。"""
    return np.maximum(0.0, foot_raw_z_min_m(data, mesh_gids, hull_verts))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def foot_model_metadata(model, data, foot_model="r20"):
    """从实际编译后的 MuJoCo 模型中核对 XML、鞋底碰撞网格与初始未裁剪最低点。"""
    xml_name = FOOT_MODELS[foot_model]
    xml_path = SIM_DIR / xml_name
    mesh_files = {}
    try:
        root = ET.parse(xml_path).getroot()
        for m in root.findall(".//asset/mesh"):
            name = m.get("name")
            file_attr = m.get("file")
            if name and file_attr:
                mesh_files[name] = file_attr
    except Exception:
        pass

    gids, hull_verts = foot_mesh_hull_verts(model)
    raw_z_mm = foot_raw_z_min_m(data, gids, hull_verts) * 1000.0
    feet_info = {}
    for leg, (gname, gid, hv) in enumerate(zip(FOOT_MESH_GEOMS, gids, hull_verts)):
        mid = int(model.geom_dataid[gid])
        mname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mid) or f"mesh_{mid}"
        rel_file = mesh_files.get(mname, "")
        abs_file = (SIM_DIR / rel_file) if rel_file else None
        feet_info[gname] = {
            "geom_id": int(gid),
            "mesh_id": mid,
            "mesh_name": mname,
            "mesh_file": rel_file,
            "mesh_sha256": _sha256_file(abs_file) if (abs_file and abs_file.is_file()) else "",
            "all_verts": int(model.mesh_vertnum[mid]),
            "hull_verts": int(len(hv)),
            "initial_unclipped_z_min_mm": round(float(raw_z_mm[leg]), 4),
        }

    return {
        "foot_model": foot_model,
        "xml_name": xml_name,
        "xml_path": str(xml_path),
        "xml_sha256": _sha256_file(xml_path) if xml_path.is_file() else "",
        "feet": feet_info,
    }


def load(hang=False, hang_height=0.10, foot_model="r20"):
    """加载完整闭链 3D 双足模型并重置到关键帧 0（初始站姿）。"""
    os.chdir(SIM_DIR)
    model_xml = FOOT_MODELS[foot_model]
    if not hang:
        model = mujoco.MjModel.from_xml_path(model_xml)
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
    else:
        key_qpos = mujoco.MjModel.from_xml_path(model_xml).key_qpos[0].copy()
        spec = mujoco.MjSpec.from_file(model_xml)
        torso = spec.body(TORSO_BODY)
        spec.delete(torso.joints[0])
        torso.pos = [key_qpos[0], key_qpos[1], key_qpos[2] + hang_height]
        torso.quat = key_qpos[3:7]
        for key in list(spec.keys):
            spec.delete(key)
        model = spec.compile()
        data = mujoco.MjData(model)
        data.qpos[:] = key_qpos[7:]
    mujoco.mj_forward(model, data)
    return model, data


def make_servo(model, data):
    """创建仿真假设舵机控制器（与仓库站姿/抬脚实验同款 CandidateStandingServo，非实物标定增益）。"""
    return CandidateStandingServo(model, data, replace(ServoSpec(), kp_nm_per_rad=4.0), ki=1.5)


def torso_tilt_deg(data):
    """机身相对世界竖直方向的倾角（度，0° = 完全直立）。"""
    z_axis_z = data.body(TORSO_BODY).xmat[8]
    return float(np.degrees(np.arccos(np.clip(z_axis_z, -1.0, 1.0))))


def foot_forces(model, data):
    """返回 [左脚 L0, 右脚 L1] 受到的地面总法向接触力（牛顿）。"""
    foot_ids = [model.body(name).id for name in FOOT_BODIES]
    forces = [0.0, 0.0]
    f6 = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
        if 0 not in (b1, b2):
            continue
        other = b2 if b1 == 0 else b1
        if other in foot_ids:
            mujoco.mj_contactForce(model, data, i, f6)
            forces[foot_ids.index(other)] += f6[0]
    return forces

# Biped Robot：双足机器人复刻与仿真实验

[R10 紧凑电控板 Rev D](hardware/R10/RevD/) 集成 3S 电池输入、降压和五组三针舵机接口。用嘉立创 EDA 专业版打开完整工程目录中的 `.eprj3`，按原尺寸打印[试装图](hardware/R10/RevD/R10_RevD_Fit.pdf)。裸板约 50 × 80 mm，ESP32 天线端伸出板边。已完成 PCB 设计检查，实物配合和五路带载能力待验证。

## R10 当前实机版本

| 入口 | 用途 |
| --- | --- |
| [ESP32 固件](firmware/rl_gait_inference/) | 用 PlatformIO 打开该目录，选择 `esp32dev`。在仓库根目录运行 `pio run -d firmware/rl_gait_inference -e esp32dev` 只编译，不烧录。 |
| [安卓 1.1](firmware/rl_gait_inference/android/) · [USB 面板](firmware/rl_gait_inference/panel/) | 手机用 BLE，电脑面板用 Web Serial。操作前只保留一个控制端。 |
| [Rev D 电控板](hardware/R10/RevD/) · [R10 装配](cad/foot_r10/) | 嘉立创工程、BOM、试装图、Gerber 以及 SolidWorks 装配。 |
| [MuJoCo 与策略](simulation/gait_rl_v8/) · [RUA 工具](tools/) | 复现 R10 仿真或读取台架遥测。下文有离线仿真示例。 |
| [技术文档](docs/R10/R10双足机器人技术文档.pdf) · [可编辑稿](docs/R10/R10双足机器人技术文档.docx) · [嵌入式赛答辩卡](docs/R10/R10双足机器人_嵌入式赛答辩卡.pdf) | 技术文档记录外置电源原型。后续集成板以 Rev D 工程为准。 |

本次整合沿用固件源码 `0fa7ad1`、安卓界面修订 `0352d0c` 和电控板 `7f1c957`。2026-12-13 复编时，主控和 BLE 两个目标文件与 12 月 9 日留存构建一致，安卓代码、清单及资源也与留存 APK 一致。未读回设备闪存。程序占默认应用分区约 95.8%，新增功能时注意余量。签名密钥和设备配对码仅保存在本地或设备端。

安卓手机可经 ESP32 的 BLE 操作 R10 架空步态、调整倾角保护、查看姿态并撤销 PWM。[安装、配对和构建说明](firmware/rl_gait_inference/android/README.md)

安卓 App 1.1 可选择适配 R10 舵机的 XRobots 原版步态，并用两条滑块调节前后步幅和转向。[原版步态映射和架空测试](firmware/rl_gait_inference/README.md#xrobots-原版步态)

R10 有一组可选的架空抬脚参数，将腿部策略幅度从 155 提到 170 µs，并将完整步态周期从 1.40 缩短到 1.32 秒。[蓝牙台架测试方法和 MuJoCo 对照](firmware/rl_gait_inference/README.md#r10-抬脚与步频架空对照)

R10 台架支持五路手动脉宽和 BNO08x 实时姿态显示。已核对五路的实机方向，悬空策略短测在逐路接入后移到实机预弯站姿，再运行原策略 3 秒。Edge 面板支持持续运行悬空步态、手动结束并保持当前姿势，以及单独保持预弯。持续运行用于架空观察，面板倾角保护可在 15°–60° 间设定，默认 15°。落地行走仍需验证。原版 ESP32 的步态 PWM 输出避开了驱动等待上一笔更新的阻塞。新版面板连接后读取板端限位，四路腿部为 1200–1800 µs，中央转向为 1420–1580 µs。使用 Edge 打开[本地控制面板](firmware/rl_gait_inference/panel/index.html)，连接方式、引脚、限幅和失联行为见[固件说明](firmware/rl_gait_inference/README.md)。页面显示固件下发的脉宽和机身 IMU，关节角需实测。

本项目基于 [XRobots / YouCanBuildBiPed](https://github.com/XRobots/YouCanBuildBiPed)，保存 SolidWorks 装配、打印资料、ESP32 工程、MuJoCo 模型、实验脚本和历史结果。原项目快照及其许可证保留在 [`upstream/`](upstream/)。

**项目仍在核验阶段：没有经过实物标定，也没有验证可靠行走。** 本仓库中的站立结果、模型权重、材料和齿轮参数是实验或假设，不能直接作为实物控制参数。当前不自动启动训练。

R10 实机联调前，电控和算法组可填写 [实机标定与训练交接](firmware/rl_gait_inference/R10_实机标定与训练交接.md)。接线候选源自原作者代码，舵机中位、方向和限位、IMU 轴向、带电池整机重量与脚底材质均待实测回传。固件操作见 [ESP32 RL 推理工程说明](firmware/rl_gait_inference/README.md)。

## Codex RUA 仿真与台架联调

`tools/r10_rua_sim.py` 通过标准输入接收逐行 JSON 指令。Codex 可先用 `status` 查询姿态，再用 `walk` 运行一段步态，根据位移、倾角和抬脚数据决定下一步。脚本使用 R10 足底和已保存的 PPO 权重。每条动作结束后暂停仿真，`stop` 返回当前状态。

从仓库根目录使用已安装仿真依赖的 Python 环境运行：

```powershell
'{"action":"status"}','{"action":"walk","seconds":2}','{"action":"stop"}' | python -u tools/r10_rua_sim.py
```

`walk` 单次允许 0.2–3 秒仿真时间。可发送 `reset` 或 `snapshot`，后者接收绝对 PNG 路径作为 `path`。

`tools/r10_rua.py` 用于 USB 实物联调，使用 pyserial 和现有板端协议。用 `ports` 枚举端口，用 `status --port COM5` 查询状态（将 COM5 换成实测端口）。架空确认后，`stance` 或 `step` 需带 `--suspended`，动作结束撤销 PWM。`stop` 请求撤销输出。本轮验证使用 MuJoCo。

电脑也可通过 BLE 读取实物状态。Windows 首次配对使用 ESP32 的六位码，可在板端 USB 串口发送 `ble-pin` 查看。电脑与安卓 App 轮流连接。安装 Python 依赖 `bleak` 后，从仓库根目录运行 `python tools/r10_rua_ble.py scan` 和 `python tools/r10_rua_ble.py status`。状态包括舵机 PWM 输出掩码、三轴角速度和机身姿态。

### 让本机 Codex 在运行时选择动作

`tools/r10_rua_chat.py` 使用本机已通过 ChatGPT 登录的 Codex CLI。先用 `codex login status` 确认登录方式。个人电脑联调复用已有会话，需要联网并计入 Codex 用量。

在装有仿真依赖的 Python 环境中，从仓库根目录运行：

```powershell
python -u tools/r10_rua_chat.py "检查姿态，若初始倾角小于 5 度，向前走 2 秒后停止。"
```

Codex 根据当前状态返回动作及时间，本地程序验证后推进 MuJoCo。运行中会输出每次决策、实际位移、姿态和终止状态。

完成 Windows 蓝牙配对并安装 `bleak` 后，也能让 Codex 读取和解释实物状态：

```powershell
python -u tools/r10_rua_chat.py --ble-status "报告实物倾角和舵机输出"
```

带 `--ble-status` 时读取 BLE 遥测。实物固定在支架上、双脚离地且手机 App 已断开后，可以用以下命令进行一次架空步态测试：

```powershell
python -u tools/r10_rua_chat.py --ble-walk --suspended "如果实物待机且姿态正常，执行一次 1 秒架空步态，然后停止输出。"
```

电脑读取实物姿态并让 Codex 选择动作。执行前再次检查五路 PWM 处于关闭状态、IMU 数据有效且初始倾角不超过 10°。ESP32 先让舵机进入预弯姿势，再运行步态。板端倾角阈值为 15°，测试允许 0.2–1.0 秒步态时间。结束后撤销 PWM，并通过 BLE 核对输出掩码。日志记录机身遥测和控制状态，地面位移和关节角需另行测量。

## 目录与文件说明

| 路径 | 内容及用途 |
| --- | --- |
| [`cad/`](cad/) | 用户当前的 SolidWorks 装配和零件；主装配为 `SimpleBiped2a_new.SLDASM`。 |
| [`printing/`](printing/) | STEP 和 3MF 打印相关文件；打印前应核对尺寸、数量和材料。 |
| [`firmware/`](firmware/) | PlatformIO 主工程、ESP32 和传感器测试工程、调试说明。 |
| [`simulation/`](simulation/) | 模型、网格、脚本、结果、可视化入口和已展开的历史模型检查点。 |
| [`upstream/`](upstream/) | 原作者公开项目快照，包括原始设计、代码和许可证。 |
| [`tools/`](tools/) | 文件索引生成及本地恢复模型检查点的工具。 |
| [`项目交接记录.md`](项目交接记录.md) | 项目背景、过去的硬件选择与未决事项；部分信息是历史记录。 |
| [`整理记录.json`](整理记录.json) | 本次整理来源、排除的缓存及各检查点原路径和展开目录。 |
| [`文件清单.md`](文件清单.md) | **逐个文件的用途和使用方法**；文件很多，可在页面内搜索文件名。 |

所有文件的逐项说明见 [完整文件清单](文件清单.md)。仓库的后续更新要求见 [AGENTS.md](AGENTS.md)。

**2026-11-02 左脚更新：** 用户确认 SolidWorks 中已压缩左脚外侧浮空板。只读检查当前打开的装配，两脚均各有两个可见实体；旧仿真左脚网格多出的一块约 125 × 2 × 10 mm 薄条对应旧质量清单中的额外实体。独立候选 `diagnostic_foot_suppressed_plate_trial.xml` 移除了该薄条和约 2.94 g 的估算质量；原模型保留。脚部网格参与地面碰撞，相关历史结果应在新模型上重测。

## 当前模型进度

- 用户已将一侧上部舵机轴缩短约 1 mm；当前 CAD 复核的装配干涉从 7 处降至 6 处，剩余干涉出现在齿轮啮合处。
- CAD 网格周期和有限角度的实体干涉采样更支持小齿轮 **25 齿**、大齿轮 **50 齿**；早期 23:50 是旧假设。该结论尚需原设计或实物核实。
- 两侧大齿轮分别与对应腿架一起转动，小齿轮跟随中央舵机轴。隔离运动学测试中，小齿轮约转 1.35°，两侧腿架绕共同轴分别约转 -0.675° 和 +0.675°。
- 最新实验模型是 [`diagnostic_post_shaft_fix_gear_phase_25.xml`](simulation/diagnostic_post_shaft_fix_gear_phase_25.xml)。其中 ±5° 髋部范围、舵机控制增益、质量与齿轮相位仍是假设；齿轮使用理想耦合，没有完整的齿面接触。还存在尚未逐一核对的碰撞对，带地面转向时仍有目标误差。
- 已做不启动训练的 20 秒中立站姿、有限幅度推力和步长对照；这只说明所测数值场景的表现。完整证据、旧结果及限制见 [`核验进展_2026-11-01.md`](simulation/核验进展_2026-11-01.md)。
- 对中央舵机采用更强的假设仿真控制时，落地小幅转向响应有所改善，但仍未达到目标；更激进增益出现较高内部接触力。具体对照记录在 `simulation/hip_servo_gains_diagnostic.json`，参数不能直接用于实机。
- 进一步使用 SolidWorks 2025 检查保存姿态和假设髋部 ±5° 内的 11 个离散姿态，所选机身/腿架 CAD 实体未发现体积交叠；假设齿轮活动范围的 41 个离散采样点也未发现齿轮实体交叠。两项都不是完整行程或制造公差验证。
- 新增 [`diagnostic_selective_collision_trial.xml`](simulation/diagnostic_selective_collision_trial.xml)，使用更细的凸代理尝试恢复机身局部碰撞关系，仍刻意排除 79 对初始间距不足的代理对。中立和双向小幅转向短测未出现自动重置；这只验证有限测试，**碰撞覆盖不完整，不能用于训练或实机**。另几个带 `trial`、`ablation` 的模型是碰撞对照实验，其中部分会产生严重虚假接触力，不是修复版本。所有结果见 [`核验进展_2026-11-01.md`](simulation/核验进展_2026-11-01.md)。
- 后续新增 [`diagnostic_range_collision_trial.xml`](simulation/diagnostic_range_collision_trial.xml)：对假设髋部 ±5° 内 21 个姿态筛选机身局部凸代理，恢复 10 对、排除另 4 对，未覆盖对数由 79 变为 73。两种步长的中立站姿、小幅双向转向及 1 N 短时侧推测试均未发生仿真自动重置。筛选阈值和活动范围仅为假设，仍有 73 对及其他区域尚未完成碰撞核验，**不能用于训练或实机**。
- 脚底复核发现上述模型实际由脚部视觉网格与地面接触，原脚底盒子没有启用，且其初始最低点比原网格低约 0.39–0.52 mm。独立试验 [`diagnostic_aligned_foot_proxy_trial.xml`](simulation/diagnostic_aligned_foot_proxy_trial.xml) 将盒子最低点对齐网格并替换地面接触，但站姿时左右受力与原模型不同；盒子形状及接触区域未被实测验证，不作为当前推荐模型。详见 `simulation/foot_collision_alignment_audit.json`、`simulation/aligned_foot_ground_contact_audit.json`。
- 机身局部使用未合并的 387 块凸代理后，髋部 201 个假设姿态采样的最大代理重叠约 0.395 mm，比先前约 1.25 mm 更小，但仍有 95 对需排除，数量无法与旧代理直接比较覆盖比例。新增全配对和按假设 ±5° 行程裁剪的试验模型：6 秒双向小命令对照在记录精度下与全配对结果一致，实际测试的髋部最大变化约 0.266°。**裁剪模型 XML 本身没有内置运行时行程保护，不能用于训练或实机**。见 `simulation/nomerge_proxy_range_audit.json`、`simulation/pruned_nomerge_selection_verification.json` 和 `simulation/pruned_nomerge_motion_audit.json`。
- 可选的 [`guarded_pruned_servo.py`](simulation/guarded_pruned_servo.py) 为 Python 仿真诊断提供 ±4.5° 停止检查，测试 `python audit_pruned_range_guard.py`。**保护只在该控制器运行时生效**；直接打开 XML、使用其他控制器、单步跨越阈值、未建碰撞和实际硬件均不受其保护。它不能作为训练许可或实机安全控制。
- 更细代理试验 [`diagnostic_finer_collision_trial.xml`](simulation/diagnostic_finer_collision_trial.xml) 使用 822 块机身代理和两侧 315 / 348 块腿架代理，在 201 个假设姿态中最大代理重叠约 0.178 mm，仍有 89 对近距离代理被排除。与旧模型的 95 对来自不同分解，不能直接比较物理覆盖比例。6 秒小幅双向转向和有限站姿、侧推对照未自动重置；仍不用于训练或实机。测试该模型的可选控制器检查可运行 `python audit_pruned_range_guard.py --finer`。
- 另一机身部件的独立试验 [`diagnostic_chassis0_collision_trial.xml`](simulation/diagnostic_chassis0_collision_trial.xml) 将该部件分解为 544 块代理，假设髋部行程内最大代理重叠约 0.080 mm；其 820 对近距离代理仍被排除。较高增益的小幅正向转动对照中，采样最大单点内部接触力从约 59.77 N 降到 17.03 N，不能据此推断实机力或完整碰撞。该模型只用于诊断，不用于训练或实机；可选角度检查使用 `python audit_pruned_range_guard.py --chassis0`。
- 原始 STL 源网格在 21 个髋部采样姿态的 FCL 对照中，机身部件 0 的三角面与两侧腿架网格均有相交，而 SolidWorks 实体的离散检查未检测到体积重叠；这两种检查不等价。机身部件 5 的 STL 三角面没有检出相交，采样最小表面距离约 0.178 mm。见 `simulation/source_mesh_clearance_range_audit.json`；不能将 STL 表面距离当作 CAD 精确间隙或完整行程证明。
- SolidWorks 当前装配姿态的实体最短距离检查显示，机身部件 0 与两侧塔架均约 0 mm，最近点附近可找到方向相反的平面；机身部件 5 与两侧塔架均约 0.25 mm。初始姿态的 STL 平面投影重叠面积两侧分别约 2892 / 2891 mm²。这只是表面几何证据，并非实际有效承压面积，相关平面尚未形成可靠的仿真碰撞模型；见 `simulation/solidworks_closest_distance_audit.json` 和 `simulation/contact_plane_overlap_audit.json`。
- 平面三角片的独立试验 [`diagnostic_cad_plane_contact_trial.xml`](simulation/diagnostic_cad_plane_contact_trial.xml) 在 1 秒站姿中没有采样到平面接触力；加入检测余量的 [`diagnostic_planar_detection_only.xml`](simulation/diagnostic_planar_detection_only.xml) 则生成约 11200 个平面接触并出现异常数值力，**动力学无效，不可训练或实机使用**。两侧各 100 个样本的法向相对运动雅可比接近零，说明相应方向已被现有理想铰链约束；真实表面摩擦、预紧及受力尚未建模。详见 `simulation/planar_detection_only_audit.json`。
- 对髋关节假设每侧 0–0.1 N·m 的阻力上限做小幅双向灵敏度测试，结果在本组动作中变化很小；这不是实测摩擦参数。MuJoCo 的 [`frictionloss`](https://mujoco.readthedocs.io/en/stable/computation.html#friction-loss) 是不随接触法向力变化的简化约束，不能直接代表接触面的摩擦或预紧。见 `simulation/hip_frictionloss_sensitivity_audit.json`。

### 复现本轮碰撞检查

在 `simulation/` 目录中，先安装上面的仿真和可选诊断依赖。运行 `python audit_highres_proxy_gap.py` 比较细分代理在中立姿态的间距；运行 `python build_selective_collision_trial.py` 重新生成部分碰撞试验并执行半秒对照，再运行 `python audit_selective_collision_motion.py` 做双向转向对照。生成脚本会覆盖同名实验 XML/JSON，请先备份需要保留的结果。

如需复现行程筛选，依次运行 `python audit_proxy_candidate_range.py`、`python build_range_collision_trial.py`、`python verify_range_collision_trial.py`，然后用 `python audit_selective_collision_motion.py --range` 和 `python audit_refined_tower_scenarios.py --range-trial` 复查有限动力学工况。这些命令会覆盖同名实验结果；它们不启动训练。

如需复现脚底对照，在 `simulation/` 依次运行 `python audit_foot_collision_alignment.py`、`python audit_ground_contact_geometry.py`、`python build_foot_proxy_trial.py` 和 `python audit_ground_contact_geometry.py --aligned-box`；这些脚本会覆盖同名诊断模型和数据，不接入真实硬件，也不训练。对齐最低点不代表整个支撑面正确。

机身未合并凸代理已保存在 `simulation/collision_nomerge/`。如需复现，运行 `python audit_nomerge_proxy_gap.py`，再运行 `python audit_nomerge_proxy_range.py` 和 `python audit_nomerge_proxy_range.py --pruned`，随后依次运行 `python build_nomerge_collision_trial.py`、`python verify_nomerge_collision_trial.py`、`python build_pruned_nomerge_trial.py`、`python verify_pruned_nomerge_trial.py`。`python audit_selective_collision_motion.py --pruned` 比较有限转向，`python audit_refined_tower_scenarios.py --pruned-trial` 检查站姿和短时侧推；`python benchmark_nomerge_collision.py` 做短时本机测速。这些命令会覆盖同名实验输出。要从原始网格重新生成代理，`refine_collision_nomerge.py` 还需要 CoACD，且可能耗时数分钟。CoACD 的块数上限及合并设置可能影响逼近误差，参见 [CoACD 原项目说明](https://github.com/SarahWeiii/CoACD)。

复现更细候选：在 `simulation/` 依次运行 `python audit_nomerge_proxy_gap.py --legs --finer`、`python audit_finer_proxy_range.py`、`python build_finer_collision_trial.py`、`python verify_finer_collision_trial.py`；然后运行 `python audit_selective_collision_motion.py --finer` 和 `python audit_refined_tower_scenarios.py --finer-trial` 做有限动态测试。脚本覆盖对应实验文件，不启动训练；`simulation/collision_finer/` 和 `simulation/collision_nomerge/L0`、`L1` 保存本次生成的代理，重新分解需要 CoACD。

复现另一机身部件的试验：在 `simulation/` 先运行 `python audit_chassis0_proxy_gap.py --finer`、`python audit_finer_proxy_range.py --chassis0`，再运行 `python build_chassis0_collision_trial.py` 和 `python verify_chassis0_collision_trial.py`。动态对照可运行 `python audit_hip_integral_trial.py --chassis0 --positive-ki10`、`python audit_selective_collision_motion.py --chassis0`、`python audit_refined_tower_scenarios.py --chassis0-trial`。这些命令覆盖相应实验输出，不训练；范围裁剪和缺失碰撞对的限制仍然适用。

如需比较原始 STL 表面，可在安装可选诊断依赖后运行 `python audit_source_mesh_clearance_range.py`；会覆盖对应 JSON，不能替代 SolidWorks 实体与实物的间隙核验。

复现当前装配接触测量：在 SolidWorks 2025 中打开原路径 `C:\Practice_project\fangzhen\SimpleBiped2a_new.SLDASM`，使用装有 `pywin32` 的 Python 在 `simulation/` 依次运行 `audit_solidworks_closest_distance.py` 和 `audit_solidworks_contact_faces.py`；脚本只读测量，不保存或关闭装配。再用带 MuJoCo、Trimesh 等诊断依赖的 Python 依次运行 `audit_cad_contact_mapping.py`、`audit_cad_contact_planes.py`、`audit_contact_plane_overlap.py` 对照仿真源网格。脚本会覆盖同名 JSON；不同姿态不能直接比较。

独立平面试验可运行 `python build_planar_contact_trial.py`、`python audit_planar_contact_trial.py` 和 `python audit_planar_contact_margin.py` 复现；会覆盖同名试验模型、网格与数据。后一个检测只作初始状态诊断，已知产生异常数值力，不能作为运行或训练模型。

在 `simulation/` 运行 `python audit_hip_frictionloss.py` 可重新计算髋部阻力的八组假设对照（约需数分钟）；`python audit_hip_frictionloss.py --smoke` 只运行一组并检查两个阻力约束。命令会覆盖相应 JSON，只在内存中修改参数，不启动训练。

`audit_cad_contact_body_map.py` 和 `audit_cad_collision_sources.py` 仅限 Windows、已打开相应装配的 SolidWorks 2025 与安装了 `pywin32` 的 Python，且目前写死了 `C:\Practice_project\fangzhen\SimpleBiped2a_new.SLDASM`；它们读取已打开装配、在临时实体副本上计算，不保存或关闭装配。`verify_cad_gear_phase.py --attach --25-tooth --hypothetical-range` 可在同一条件下复查假设齿轮行程。`refine_collision_highres.py` 额外需要 CoACD；仓库已保存本次生成的代理，不必为查看结果重新生成。

### 站姿训练环境与轴向接触诊断

`sector_standing_env.py` 是基于分段候选的实验性 Gymnasium 站姿环境，不包含训练启动程序。五个动作映射到有限的假设舵机 PWM 偏移；每个物理子步检查非有限状态、仿真重置、髋轴相对初始姿态超过 ±4.5° 和接触容量，触发时结束回合。回合信息记录采样内部接触力及齿轮约束误差；力每 10 个物理子步采样一次，可能漏掉尖峰，未设置实测安全阈值。保护只在该环境的 Python 步进中生效，可能在一个物理子步内越过边界，不能保护 XML 直接运行或实物。可选参数 `max_sampled_self_contact_n` 可设置仿真内部接触力采样截断，例如 `SectorStandingEnv(max_sampled_self_contact_n=20.0)`；默认不启用。20 N 只是用于测试的假设数值，不是实体安全限值。`python audit_sector_sampled_force_guard.py` 验证双向高力回合会结束和较高阈值对照；实际采样可在超过阈值之后才检测到，间隔内尖峰可能漏检。`python audit_sector_mixed_action_smoke.py` 验证三个低幅度组合动作轨迹，均仅 2 秒。观测假设可获得机身重力方向、角速度和控制命令，奖励只针对站姿，尚不是走路奖励；尚未验证真实传感器延迟或舵机反馈。

`python audit_sector_standing_env.py` 检查确定性复位、无效动作、结束后再步进、髋轴越界和非有限状态；`python audit_sector_standing_env_sustained.py` 检查两个持续中央动作，`python audit_sector_standing_env_single_axis.py` 单独检查五轴双向动作。它们不启动训练，覆盖同名 JSON。Gymnasium 和 Stable-Baselines3 接口检查通过；Gymnasium 对观测空间使用无穷界发出提示。十个单轴双向 2 秒测试均正常结束，1 秒随机动作也已测试；组合动作和更长场景仍需检验。`audit_sector_training_readiness.py` 汇总当前保守判断，输出 `sector_training_readiness_audit.json`；它不是训练启动器，也不是实物安全认证。

`audit_cad_peak_force_pair.py` 在打开的 SolidWorks 2025 原装配中，以临时实体副本检查高接触力涉及的机身侧板与左腿架；11 个假设角度未发现体积干涉。`audit_sector_peak_contact_direction.py` 在一组 -20 µs 指令下记录该代理采样峰值约 35 N，法向与理想髋轴接近平行；`audit_peak_pair_axial_bounds.py` 检查两代理轴向边界及刚性父子关系。该数值力是仿真中的采样值，不等于实物力。

`diagnostic_sector_axial_contact_trial.xml` 仅在独立候选中移除此对显式接触。`audit_sector_motion_stress.py --axial` 的双向短测显示采样内部接触峰值消失，但控制响应发生明显变化、一个方向出现较大超调；`audit_axial_contact_gear_response.py` 还记录齿轮约束误差。删除该对同时会删除接触摩擦，理想铰链不模拟真实预紧和摩擦，因此该候选未被选作训练模型。`audit_sector_axial_damped_motion.py` 和 `audit_sector_axial_low_integral_motion.py` 是不同假设控制参数的对照，不代表实测或推荐参数。

`build_sector_gear_stiff_trial.py` 和 `audit_sector_gear_stiff_motion.py` 构建并测试仅修改两条齿轮等式数值刚度的独立候选；`audit_sector_gear_stiff_halfstep.py` 做较小时间步长对照。较硬候选负向 6 秒测试的最大齿轮约束误差约 0.046°，原候选约 0.106°；步长减半后结果接近，但高接触力仍然存在且正向跟踪误差没有改善。更硬的等式约束不等同真实齿轮刚度，也不会自动解决高接触力。相关脚本覆盖同名 XML/JSON；实际舵机参数、碰撞覆盖及训练策略仍未验证，不能用于实机。

### CAD 加密碰撞检查和简化阻力试验

`cad_collision_source_range_dense.json` 保存 SolidWorks 2025 对两个机身实体与两侧腿架在假设髋部 ±5° 的 101 个离散角度检查（共 404 次），无体积重叠；`verify_cad_collision_dense_coverage.py` 可验证角度覆盖和结果。原始测量由 `audit_cad_collision_sources.py --range --dense` 在打开的原装配上使用临时实体副本完成，不保存或关闭装配。离散零重叠不是连续运动或所有零件碰撞证明。

`audit_sector_axial_joint_friction_motion.py` 在内存中给去掉疑似重复接触的独立候选添加每侧假设 0.1 N·m 的关节阻力，对比 ±20 µs 指令；`sector_axial_joint_friction_motion_audit.json` 保存结果。负向末端仍超调约 1.29°，不能据此替换原接触或认定真实摩擦；无训练和硬件操作。

### 髋部孔边凸代理分段候选

对上轮 58 个距 CAD 面超过 0.1 mm 的机身代理见证点，用对应封闭 STL 做近似点内外检查：58 个都在 STL 外，其中 57 个靠近孔边。这支持这些代理有外扩的可能，但 STL 检查不能代替准确 CAD 实体布尔判断。SolidWorks 只读测量确认相应机身实体有两个半径 20 mm、轴向范围 136–146 mm 的孔。

独立候选 `diagnostic_sector_collision_trial.xml` 将所涉及的 18 个凸代理按最大 3° 扇区裁剪，得到 154 个封闭凸块。相对于理想圆孔，分段裁剪多移除的最大径向范围数学上约 0.0069 mm；该界只对所用圆柱假设成立，不代表 CAD 全形状精度。154 个导出网格均通过圆孔半径与闭合检查。原模型和其他区域不变；154 块的接缝可能产生重复接触，必须继续核验。

对先前抽查的 57 对碰撞，假设髋轴 ±5° 范围的 201 点采样及相邻采样间运动上界表明其中 56 对有正间距下界；候选只恢复这 56 对，另 1 对继续排除。原 120 对已启用的代理组合被映射到分段块，其他碰撞关系保留。五组 4 秒对照（中立、步长减半、双向短推及小幅指令）完成，站姿、倾角和采样内部接触力与原候选在记录精度下相同，未检出接触容量异常。该机身部件仍有约 734 对近距离原始代理组合未恢复，其他部件也有排除。XML 无行程保护，旧 `GuardedPrunedServo` 不支持该候选；仅下方情景脚本逐步检查假设 ±4.5° 边界。模型不用于正式训练或实物。

复现（先按前文生成 CAD 分类结果，并安装仿真依赖和 `python -m pip install pywin32 rtree`）：打开 SolidWorks 2025 中已保存的原装配，在 `simulation/` 依次运行：

```powershell
python audit_cad_chassis0_holes.py
python audit_chassis_witness_stl_containment.py
python audit_tangent_clip_feasibility.py
python audit_sector_clip_prototype.py
python verify_sector_mesh_holes.py
python build_sector_gap_only.py
python audit_sector_gap_only_witness.py
python audit_sector_gap_only_sweep.py
python build_sector_collision_trial.py
python verify_sector_collision_selection.py
python audit_refined_tower_scenarios.py --sector-collision
```

命令覆盖相应的实验 STL、XML 和 JSON。`collision_sector_trial/chassis0/` 保存分段凸块；各 `*_audit.json` 记录 CAD 圆孔、STL 包含关系、裁剪几何及有限采样距离；`sector_collision_trial_build.json` 记录碰撞组合，`sector_collision_selection_verification.json` 校验组合与参数，`sector_collision_scenarios_audit.json` 保存站姿、轻推和小指令对照。采样不覆盖实际制造偏差、所有关节动作或全部接触。

### 剩余近距离代理的 CAD 面分类

在机身部件仍被排除的 790 对代理中，选出初始姿态代理间距在 0.0001–0.1 mm、既有行程采样最小间距不超过 0.05 mm 的 141 对，与当前打开的 SolidWorks 2025 装配做最近面比对；其余 649 对不在本次样本内。64 对的两侧代理最近点距离各自最近 CAD 平面均小于 0.01 mm，且两面法向相反；在假设髋角 -5°、0°、+5° 的局部速度雅可比中，模型里这些对沿平面法向的相对运动分量为零（记录精度内）。这说明该方向已经由理想铰链约束，是继续排除重复代理接触的模型依据，不说明实物预紧、接触力、摩擦、全部角度或全部排除对正确。另有 58 对的机身代理最近点到最近 CAD 面超过 0.1 mm，提示局部代理近似与 CAD 可能存在偏差；这不是两实体的实际间隙或干涉量。

在 Windows 启动 SolidWorks 2025 并打开 `C:\Practice_project\fangzhen\SimpleBiped2a_new.SLDASM`；在装有 MuJoCo、NumPy 和 `pywin32` 的 Python 环境进入 `simulation/`，依次运行：

```powershell
python -m pip install pywin32
python audit_remaining_collision_cad_witness.py
python audit_coplanar_witness_hinge_jacobian.py
```

两脚本只读已打开装配和临时实体副本，不保存或关闭装配，覆盖对应 JSON。`remaining_collision_cad_witness_audit.json` 记录所选代理及最近 CAD 面；`coplanar_witness_hinge_jacobian_audit.json` 记录 64 对在三个角度的法向雅可比。CAD 与仿真坐标对应仍是近似；距离是代理见证点到单个 CAD 面，并非实体间准确间距。碰撞仍不完整，候选不能用于正式训练或实机。

### 机身与腿架近距离碰撞对恢复试验

`diagnostic_restored_near_pairs_trial.xml` 在脚部拆分候选上恢复 30 对机身—腿架凸代理碰撞。它们原先因采样最小间距不超过 0.1 mm 被排除；对假设髋部 ±5° 做 2001 个离散采样，并按各刚体代理到转轴的最大半径计算相邻采样点之间可能的最大移动量后，这 30 对的估算最小间隙下界均高于 0.049 mm。这是理想刚体代理和数学采样下界，并非 CAD 实际间隙或生产公差保证；在此假设行程内这些对本来就不应接触，恢复它们不等于解决了真实接触或显著增加了有效碰撞覆盖。

该机身部件仍有 790 对近距离代理未启用，其他部件还有额外排除；不适合正式训练或实机。XML 本身没有范围保护，不能直接使用旧 `GuardedPrunedServo`（它尚未适配此模型）；下列情景脚本为本候选逐步检查 ±4.5° 的假设边界及接触容量，检查只在该脚本运行时有效。

在 `simulation/` 安装仿真和诊断依赖后运行：

```powershell
python audit_near_collision_gap_refinement.py
python build_restored_near_pairs_trial.py
python audit_restored_near_pairs_difference.py
python audit_refined_tower_scenarios.py --restored-near
```

命令会覆盖对应 XML 和 JSON。`near_collision_gap_refinement_audit.json` 保存每对采样最小距离及运动界，`restored_near_pairs_build.json` 记录恢复数量，`restored_near_pairs_difference_audit.json` 验证其余配置未变，`restored_near_pairs_scenarios_audit.json` 记录站姿、轻推和小幅指令测试。中立、步长减半、双向 1 N 短推和小幅指令的 4 秒对照均完成，结果与原候选接近。`audit_remaining_collision_axis.py` 和 `remaining_collision_axis_classification.json` 给剩余 790 对记录采样最小间距时最近点的柱轴半径及轴向位置，供后续对照 CAD；最近点和半径不能证明表面身份，重叠时最近点尤其不可靠。该试验不解决被排除的真实近接触问题。

### 脚部拆分碰撞候选

`diagnostic_separate_sole_contact_trial.xml` 基于左脚薄板压缩候选，把每只脚的脚底和脚体拆成独立地面碰撞几何：脚底和脚体分别可与地面接触，视觉、质量惯量、腿部自碰撞及控制不变。网格来自现有 STL 中的两个封闭连通体，各自仍采用凸包，其他部位的碰撞排除仍然存在，不用于正式训练或实机。

`audit_foot_convex_surface.py` 在初始及绕世界 X/Y 单独倾斜 ±5°、±15° 的几何姿态取网格样本；离最低点 1 mm 内采样点没有发现超过 0.5 mm 的原始表面与整体凸包高度差，不能替代完整运动和实际接触验证。`audit_separate_sole_ground_distance.py` 在同样的单轴姿态比较新旧地面最小距离，最大差小于 0.000001 mm；最小距离不代表接触力、摩擦和完整接触区域相同。

在 `simulation/` 安装仿真和诊断依赖后可运行：

```powershell
python audit_foot_convex_surface.py
python build_separate_sole_contact_trial.py
python audit_separate_sole_model_difference.py
python audit_separate_sole_ground_distance.py
python audit_pruned_range_guard.py --separate-sole
python audit_refined_tower_scenarios.py --separate-sole
```

独立候选完成 4 秒中立、步长减半、双向 1 N 短时推力及小幅指令对照，结果与原脚部候选接近；这些只是有限场景。

生成脚本覆盖相应 STL、XML 和 JSON。`meshes_foot_soles/` 中四个文件是拆出的左右脚底和脚体；`separate_sole_contact_build.json` 记录构建结果；`separate_sole_model_difference_audit.json` 核验预期 XML 差异；`separate_sole_ground_distance_audit.json` 记录平面距离；`separate_sole_range_guard_audit.json` 记录 Python 控制器限位验证；`separate_sole_contact_scenarios_audit.json` 保存站姿与短时侧推结果。范围保护仅在使用 `GuardedPrunedServo` 时生效，普通 XML、其他控制器、单步越界和真实设备不受保护。

### 脚部网格和中央舵机响应复核

运行 `python audit_foot_visual_components.py` 可以输出两侧脚部网格的连通分量及初始世界坐标包围盒，结果为 `foot_visual_components_audit.json`。旧模型一侧有一个 628 面、约 125 × 2 × 10 mm 的额外薄条，初始离地约 15 mm；独立网格检查本身不能证明实体身份；已结合用户说明、当前 CAD 可见实体及旧质量清单比对。

运行 `python audit_hip_ground_load.py` 可对 ±10 微秒阶跃比较落地和抬起无重力的 8 秒响应，覆盖 `hip_ground_load_diagnostic.json`。落地时正负指令末端误差分别约 -0.094° 和 -0.018°，说明较短测试的误差会随时间变化；两个无重力测试的末端误差约 ±0.285°，不能仅归因于地面负载，因为比较同时改变了重力和位置，且碰撞未完整。此诊断不启动训练，结果受旧脚部网格、假设舵机参数和接触影响。


左脚修正候选的 `build_foot_suppressed_plate_trial.py` 在旧网格中按连通分量识别并移除对应薄条，同时从左脚刚体的原质量及包围盒惯量估算中扣除该实体；运行会覆盖新 STL、XML 与 `foot_suppressed_plate_trial_build.json`，保留源模型。`audit_cad_foot_visible_bodies.py` 使用 SolidWorks 2025 和 pywin32 对当前打开的装配进行只读复核，输出 `cad_foot_visible_bodies_audit.json`。`python audit_refined_tower_scenarios.py --foot-suppressed-plate` 可重测站姿和轻推；`view_foot_suppressed_plate.py` 或双击 `查看左脚修正站姿.bat` 可查看该候选。五组 4 秒对照（中立、步长减半、双向短时轻推和小幅指令）均完成，数值与旧模型接近；不代表完整接触已验证。旧网格而非重新导出的 CAD 网格构成其他部分，接地网格可能被凸化，质量、惯量和碰撞仍为估算，不用于训练或实机。

### 柱面支承和理想润滑诊断

用户确认柱子、大齿轮与腿架刚性连接，柱面相对机身转动并计划润滑。SolidWorks 2025 名义孔半径为 20 mm，柱半径为 19.75 mm，名义径向间隙为 0.25 mm；两侧 CAD 轴线与仿真髋轴对齐。理想铰链没有模拟间隙、轴承径向碰撞或真实润滑摩擦。

`diagnostic_smooth_hip_trial.xml` 是独立试验模型：两侧髋关节阻尼和摩擦损失取零，其他碰撞及舵机假设保持不变。这是理想化假设，不能说明实物无摩擦。±10 微秒小幅脉宽测试中，新旧模型 4 秒末的轴角差小于 0.00002°；现有碰撞排除和传动、舵机参数不确定性仍然存在，不应用于训练或实机控制。

4 秒无虚拟辅助的中立站姿测试中，假设控制器作用下机身质心高度下降约 0.887 mm、最大倾角约 1.20°；步长减半结果接近。两侧 1 N、0.2 秒短时推力测试最大倾角分别约 2.09° 和 2.53°，不能据此保证真实站立。`view_smooth_hip_standing.py` 或双击 `查看柱面支承站姿.bat` 可查看实时站姿，需先按下文安装仿真依赖；关闭窗口即停止。该查看器采用带髋轴范围检查的控制器，参数与情景测试的第五轴略有不同。

在 `simulation/` 使用安装 MuJoCo 和 NumPy 的 Python 依次执行：

```powershell
python build_smooth_hip_trial.py
python audit_smooth_model_difference.py
python audit_hip_cylinder_alignment.py
python audit_gear_leg_rigidity.py --smooth-hip
python audit_smooth_hip_trial.py
python audit_refined_tower_scenarios.py --smooth-hip
```

这些命令会覆盖对应 XML 或 JSON 诊断结果；最后两项运行数分钟。要重新测量柱孔，需先在 SolidWorks 2025 打开原装配，再用带 `pywin32` 的 Python 运行 `audit_cad_hip_cylinders.py`。脚本只读取装配并使用临时实体副本，不保存或关闭原装配；`cad_hip_cylinders_audit.json` 和 `hip_cylinder_alignment_audit.json` 保存测量和轴线对照结果。`smooth_hip_model_difference_audit.json` 记录 XML 差异；`smooth_hip_gear_leg_rigidity_audit.json` 记录腿架与小齿轮的运动学层级；`smooth_hip_trial_audit.json` 保存小幅指令对照，`smooth_hip_scenarios_audit.json` 保存站姿和推力情景。具体限制及每个文件用途见核验进展和文件索引。

## SolidWorks 装配

1. 将 `cad/` 下的文件放在同一个文件夹，用 SolidWorks 2025 打开 `SimpleBiped2a_new.SLDASM`。如果软件提示定位引用，优先选择同目录的零件和子装配。
2. 模型中有多实体零件。轴线同心不单独证明舵盘和连杆刚接；更改齿轮角度前应同时检查腿架、四孔连接与舵机安装。
3. 当前 CAD 本身未写入试验得到的齿轮相位；相位仅存在于独立的仿真候选中。不要把一次齿面零干涉采样当成完整转动周期或制造公差验证。

## 在 Windows 查看 MuJoCo 演示

需要 Python 3.14，以及支持 OpenGL 的桌面。Windows 上请将仓库放在全英文路径，例如 `C:\Practice_project\Biped_Robot`：当前 MuJoCo 在这台电脑上无法从包含中文的完整目录路径加载模型。打开 PowerShell，进入本仓库：

```powershell
cd .\simulation
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-simulation.txt
# 仅在需要执行 STL 网格相交诊断时安装：
.\.venv\Scripts\python.exe -m pip install -r requirements-diagnostics.txt
```

然后在资源管理器中双击：

- [`查看齿轮腿部联动演示.bat`](simulation/查看齿轮腿部联动演示.bat)：只播放运动学动画，让小齿轮和与大齿轮相连的两侧腿架反向摆动；**不计算重力、力矩或碰撞，也不训练**。已验证窗口可以打开。
- [`查看站姿控制候选.bat`](simulation/查看站姿控制候选.bat)：使用实验舵机控制器和地面接触运行站姿候选；不训练。该窗口在本次整理时仅通过脚本语法检查，若无法打开，请检查依赖和终端报错。

两者均可直接关闭窗口结束。普通 MuJoCo Viewer 直接打开 XML 不会自动运行 Python 舵机控制器，默认姿态也未必是 `centered_start` 关键帧。旧实验 XML 和训练脚本均保留供追溯，不能默认当作当前推荐模型。

部分旧脚本仍引用创建者电脑上的绝对路径，如 `C:\Practice_project\biped_sim`、`C:\Practice_project\fangzhen` 或 `E:\anaconda3`；这些脚本在其他位置运行前需要先检查并修改路径，少量 SolidWorks 脚本要求 Windows、SolidWorks 2025 和 `pywin32`。脚本可能生成或覆盖它写明的输出文件，请先查看源代码。GPU/Warp 本地依赖缓存未提交，相关实验需要另行配置；不能仅凭本仓库宣称 GPU 环境已验证。

## ESP32 和硬件

用 VS Code 打开 `firmware/`，它包含 `platformio.ini`，配置 `esp32dev`、Arduino 和项目依赖。Windows 安装、编译、串口及烧录步骤见 [VS Code 烧录操作说明](firmware/VSCode烧录操作说明.md)。硬件实际型号、舵机零位、负载响应、电源和连接均需先核实。主程序此前通过编译，但尚未在实物上完整验证；单项测试顺序见 [`到货后调试说明.md`](firmware/到货后调试说明.md)。不要把仿真假设直接用于实物动作。

## 历史检查点：不上传压缩包

旧 Stable-Baselines3 检查点原先是 `.zip`；仓库没有提交这些 ZIP，而将其中的 `data`、`policy.pth`、`policy.optimizer.pth`、`pytorch_variables.pth`、版本及环境信息逐个保存于 `simulation/模型检查点/`。`整理记录.json` 记录每个展开目录对应的原 ZIP 路径。

如确实需要供原有 `PPO.load()` 使用，可在本地重建某个检查点，例如：

```powershell
python .\tools\恢复模型检查点.py .\simulation\模型检查点\continued_gpu_98304 --output "$env:TEMP\continued_gpu_98304.zip"
```

输出只用于本地，不应提交到仓库；脚本不会覆盖已有输出，也不会启动训练。旧模型依赖当时的软件版本及环境，不代表可靠行走策略。

不提交 `.venv`、`.pio`、下载的 GPU 依赖目录和缓存，也不提交 ZIP、7z、RAR、tar 等通用压缩包。`.3mf` 是打印工程格式，`.npz` 是 NumPy 数据，`.pth` 是模型数据，它们作为项目资料保留。后续添加或修改文件时运行 `python .\tools\生成文件索引.py` 并核对更新后的文档。


## 实验：隐式阻尼与 GPU 并行站姿环境

本节是仿真诊断原型，不是行走策略，也没有启动训练。`diagnostic_sector_implicit_damping_trial.xml` 与 `diagnostic_sector_implicit_stiff_trial.xml` 是从候选模型生成的实验版本：移除了一个轴向法向接触，并假设每侧髋轴摩擦 0.1 N·m、阻尼 0.301 N·m·s/rad；这些量尚未实测，不能视为真实舵机参数。原显式控制微分项产生约 14 rad/s 的启动速度峰值，改成被动物理阻尼后该测试约为 0.9 rad/s 以下，但控制误差和步长敏感性仍未解决。减小步长或限制 PWM 变化速率的实验并未证明结果收敛。

`sector_standing_env.py` 支持实验模型、假设的摩擦范围、齿轮误差与采样接触力阈值、PWM 变化速率限制；这些阈值是诊断值，不是安全认证。`sector_warp_standing_vec_env.py` 使用 CUDA 上的 MuJoCo Warp 并行物理，当前 GPU 版本使用固定假设摩擦；`sector_warp_guard.py` 和 `sector_warp_servo_kernels.py` 分别负责状态与接触检查、实验舵机控制。默认异常时终止整个批次，`on_guard="terminate"` 可试验单环境重置，其隔离性目前只做了短时验证。接触力每 2.5 ms 采样一次，可能漏掉尖峰；溢出或异常需要中止。

本机 16 个环境、4 秒混合小动作测试约 131 环境步/秒，数字包含该次测试的同步开销，不保证其他电脑相同。GPU 用于物理计算，本机当前 PyTorch 为 CPU 版；每个物理子步的主机同步会限制利用率。4 环境、8 秒的部分 CPU/GPU 轨迹对照和 1 秒重置隔离检查不等于完整一致性验证。SB3 只检查了创建、预测和单步接口，没有调用学习。旧训练准备检查不自动覆盖此 GPU 原型。

使用前在 Python 环境中安装项目所需依赖和匹配版本的 Warp，例如 `python -m pip install warp-lang==1.18.0 mujoco-warp==3.17.0`，并确认 NVIDIA 驱动与 CUDA 设备可用；依赖缓存不纳入仓库。在 `simulation` 目录运行：

```powershell
python .\audit_sector_warp_vec_smoke.py
python .\audit_sector_warp_per_world_guard.py
python .\audit_sector_warp_vec_16_4s.py
```

这些脚本运行短时仿真并覆盖对应的 JSON 结果，不会训练；其他 `audit_sector_*`、`build_sector_*` 文件的用途及运行方式见文件清单。碰撞代理、齿轮约束的数值收敛、实际舵机与负载参数和行走奖励仍需核实，不能据此把仿真动作下发到实体机器人。


### 初始倾斜与地面接触检查

零动作 16 环境、10 秒检查未见倒地或保护触发；八个单轴 ±1°、±2° 初始倾斜在修正脚底初始穿地后完成 4 秒。直接绕自由关节旋转会使脚底深入地面，最多约 3.25 mm；碰撞冲击曾使一对机身/塔架代理出现约 107 N 的采样力，因此初始化必须检查地面距离，不能靠关闭碰撞解决。

`sector_reset_pose.py` 提供初始倾斜和地面抬升计算，`SectorWarpStandingVecEnv(reset_tilt_deg=2.0)` 可选对横滚和俯仰分别随机采样 ±2°，默认仍关闭随机倾斜；`env.seed(314)` 后 `env.reset()` 可重现采样。随机重置时只更改选中环境的初始位置，开始前以碰撞代理的地面接触距离修正高度。坐标和倾角是仿真假设，不能作为真实倾倒安全范围。环境还记录每帧采样峰值的接触代理名称。

`audit_sector_initial_tilt_geometry.py` 测初始穿地；`audit_sector_warp_neutral_long.py`、`audit_sector_warp_tilt_response.py`、`audit_sector_random_tilt_reset.py` 和 `audit_sector_random_tilt_episode.py` 检查零动作与随机重置，后者可指定 1 或 2 度：`python audit_sector_random_tilt_episode.py 1`。一次较早候选测试中四个随机环境有一个超过 20 N 保护阈值，后续加入碰撞对记录后的两次同种子检查均未触发；它们使用不同版本的诊断代码，不能当成严格的可重复性结论。即使通过短测试，也没有验证复杂动作、步长收敛、未覆盖的碰撞和真实舵机参数。


### 站姿奖励候选

`sector_standing_reward.py` 是仅供仿真的站姿奖励：直立得分，机身下降、角速度、动作幅度及动作变化扣分，终止额外扣分。权重是待验证的实验假设，奖励使用仿真器中的高度，仅说明训练时可以取得该信号；它并不意味着实物能直接测到机身高度。奖励不包含向前速度、迈步或左右脚交替，因此**不能单靠它训练行走**。

CPU 和 GPU 环境均可使用 `reward_mode="shaped"` 选择候选，默认仍是 `legacy`，以保留旧试验结果的含义。GPU 可另用 `reset_tilt_deg=1.0`、`on_guard="terminate"` 进行诊断。`audit_sector_shaped_reward.py` 核对静态奖励偏好及 CPU/GPU 短序列，`audit_sector_shaped_policy_interface.py` 只验证未训练 PPO 模型的一次预测与环境步进，`audit_sector_shaped_random_actions.py` 测小幅随机动作；它们不调用学习，也不保存策略。短时间对照无法证明奖励避免投机、能够收敛或可用于实物。


### 零动作时间步长对照

`audit_sector_neutral_timestep.py` 将相同的隐式阻尼候选和假设舵机控制器分别以 0.25、0.125、0.0625 ms 的物理步长运行 1 秒；不训练。该次零动作检查中，相邻步长的一秒末机身自由关节位置相差约 0.0088 mm 和 0.0042 mm，最终舵机力矩最大差分别约 0.000092 N·m 和 0.000015 N·m。比较的是数值一致性，不是位置精度或实物验证。此前髋轴舵机阶跃和缓慢指令的时间步长对照仍有较大差异，因此尚不能据此认为动态响应已经收敛。


`audit_sector_timestep_friction.py` 再对比髋轴摩擦设为 0 和 0.05 N·m、步长设为 0.25 和 0.125 ms 的四种假设：在 0.5 秒施加 -20 μs 指令，到 2 秒时四种情况下目标与舵机轴位置仍差约 -2°。这是控制器和模型在该时刻的跟踪偏差，不应直接解释为实物误差；也不能仅凭这个测试断定偏差来源。仿真关节摩擦、齿轮约束、控制器和舵机负载响应仍需更完整的动作对照。


`audit_sector_servo_gain_sweep.py` 对假设的中央舵机比例与积分增益做三组 3 秒阶跃检查：同一 -20 μs 指令在仿真结束时，三组轴角度约为 -3.83°、-1.03°、-1.44°，目标约为 -2.7°。实验显示假设控制器会显著影响结果；这三组并非实测增益，且未做完整碰撞、双向动作或多时间步长验证，不能选择一组作为真实舵机配置。


### 前进奖励候选（尚未验证步态）

`reward_mode="walking"` 是在站姿奖励基础上加入的实验目标：按此前项目约定将世界坐标 +X 当作前方，目标速度固定为 0.05 m/s，并对横向滑移扣分。CPU 和 GPU 环境的 `info["velocity_xy_mps"]` 记录机身在一个控制周期内的水平平均速度；异常中止的 GPU 环境该值为 `None`。`audit_sector_walking_reward.py` 对前进、静止、倒退的静态评分和十帧 CPU/GPU 一致性做检查，不启动训练。

这个奖励现在包含实验性接触点滑移惩罚，但尚未验证能否产生交替迈步；目标速度、方向、舵机行程和力矩也未经过真实硬件标定。它只是接口候选，不代表能够学会走路；训练前仍需脚部接触与滑移评估、更广动作测试和仿真模型动态一致性检查。默认奖励模式仍是 `legacy`。


### 双脚接触诊断

CPU 和 GPU 环境在 `info` 中提供 `sampled_sole_peak_normal_n`（左右脚底碰撞代理在一个控制周期内、按 2.5 ms 采样获得的单个接触点最大法向力）及 `foot_body_delta_xy_m`（左右脚刚体坐标原点在整个控制周期内的水平位移）。采样值不是脚底总力，可能漏掉短暂接触；刚体原点位移包含腾空运动和转动影响，不能直接等同于接触点滑移。GPU 异常中止环境的位移记录为 `None`。`audit_sector_foot_telemetry.py` 检查 1 秒零动作中 CPU 与四个 GPU 环境能记录双脚接触，不启动训练。下一步需要结合接触状态、接触点速度和足部高度评估步态。


### 接触点滑动惩罚（实验）

参考 [Isaac Lab 的足部滑动惩罚](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_tasks/isaaclab_tasks/contrib/velocity/config/spot/mdp/rewards.py)，只在脚底受力时惩罚其水平滑动。本项目的 `sector_foot_slip.py` 使用 MuJoCo 的接触点位置与脚部空间速度计算接触点平面速度，并按同一脚的各接触点法向力加权；接触点绕地面纯转动时不因脚部原点位移而误判滑动。假设地面固定且水平。

每 2.5 ms 对接触采样一次，单脚合计法向力达到假设的 0.5 N 阈值时才计入；每个 20 ms 控制周期取平均，在 `reward_mode="walking"` 中按 `0.02 × slip_weight × 左右脚速度之和` 扣分，默认 `slip_weight=0.1`，设为零可关闭惩罚。其他奖励模式不扣分。`info["sampled_contact_slip_mps"]` 为左右脚该周期采样的平均值，异常中止时 GPU 环境返回 `None`。

`audit_sector_foot_slip_math.py` 与 MuJoCo 接触点雅可比对照，并验证纯滚动；`audit_sector_slip_penalty.py` 核查滑动扣分和无负载不扣分；`audit_sector_walking_reward.py` 做十帧 CPU/GPU 对照。阈值、权重、地面摩擦和采样间隔均需后续验证，短暂接触可能被漏掉，滑动惩罚不能保证产生交替步态；这些检查均未启动训练。


## 首次 GPU 并行站姿训练（2026-11-02）

本次运行 `train_guarded_standing.py`：16 个 MuJoCo Warp CUDA 物理环境，PPO 策略网络使用 CPU，训练 4096 个环境步、4 次采样迭代；每个回合最长 3 秒，初始横滚和俯仰各在 ±1° 内随机，使用 `shaped` 站姿奖励。训练种子 2026，舵机和摩擦仍是假设，保护阈值是仿真诊断值。**这是站姿训练，不包含行走奖励，也未验证实物。**

训练期间记录 0 次倒地、0 次保护终止；评估种子 9026 的 16 个环境中，训练策略和零动作均完成 3 秒，最大倾角约 1.54° 与 1.72°，平均奖励约 2.99635 与 2.99645。种子 9040 下 8 个环境均完成；种子 9060 下训练策略的 8 个环境均完成，零动作有 1 个触发采样接触力保护。单次随机接触及有限样本不能证明训练策略优于零动作。完整配置、进度、基线和额外验证见 `simulation/训练记录/standing_20261102_first/`。

`simulation/train_guarded_standing.py` 用于显式启动训练；输出目录必须不存在，例：

```powershell
python .\simulation\train_guarded_standing.py --output-dir C:\Practice_project\biped_sim\training_runs\new_standing_run --timesteps 4096
```

运行该命令会实际训练并在指定输出目录保存本地 SB3 ZIP 检查点、配置和评估记录；`latest_before_update.zip` 在每次采样后、参数更新前保存，`standing_final.zip` 才是末次更新后的最终模型。只运行评估可使用 `evaluate_guarded_standing.py --model <本地ZIP> --output <JSON路径>`。训练及评估需要安装对应的 MuJoCo Warp、Stable-Baselines3 和 NVIDIA CUDA 环境；策略网络当前使用 CPU，GPU 用于物理仿真。

仓库按要求不存通用压缩包：最终检查点拆分保存于 `simulation/模型检查点/standing_20261102_first/`。可用 `tools/恢复模型检查点.py` 在本地重建 ZIP；已验证重建前后的模型对同一批输入给出完全相同的预测。该检查点是实验数据，不可直接控制实体机器人。


## 阶段式卸载与承重转移实验（2026-11-02）

`audit_gait_contact_reachability.py` 测试开环动作是否能使足底接触力下降；`audit_leg_displacement_sweep.py` 记录脚部刚体原点运动；`audit_foot_clearance_probe.py` 对一个动作计算足底网格最低点。脚部原点大幅升高并不等于脚底离地：所测动作的足底最低点仍接近地面。

`sector_warp_standing_vec_env.py` 提供可选 `action_amplitude_us`，默认仍为旧范围；实验把四个腿部舵机的最大指令偏移设为 150 μs（仿真假设，不是实物允许范围）。`sector_gait_curriculum.py` 在观测中加入周期相位，并提供两种实验目标：按相位卸载一只脚（`unload`）或改变左右脚底法向负载比例（`load_shift`）。负载由已有脚底接触代理每 2.5 ms 采样得到，漏采、非脚底地面接触和代理误差都可能影响判断。

`train_gait_curriculum.py --output-dir <新目录> --timesteps 16384 --objective unload` 或 `--objective load_shift` 会实际启动 GPU 仿真与 PPO 训练；不得用于实物。两轮均为 16 环境、16384 环境步、4 秒回合，最终模型已展开保存于 `simulation/模型检查点/gait_curriculum_20261102_a/` 和 `simulation/模型检查点/gait_load_20261102_b/`，配置、曲线及基线对照位于同名 `simulation/训练记录/` 目录。卸载目标训练后，相位匹配的采样卸载比例约 0.19%，基线约 0.06%；承重转移目标的同种子评估未优于零动作。两者均未证明脚底离地、重心有效转移或机器人迈步。


## 并行扩展与接触风险实验

`benchmark_gait_world_scaling.py 32` 在本机进行 1 秒无学习短测，约 175 环境步/秒；64 环境尝试时 CUDA 显存不足，本次已采用 32 环境，不能将短测速度当作所有训练任务的性能保证。

`gait_load_20261102_c` 使用 32 环境训练 65536 环境步，采用相位条件脚底承重比例奖励（`--objective load_shift --load-weight 1`）。同种子 4 秒评估中零动作没有触发保护，训练策略累计触发 49 次；16 环境复测中 22 次保护均由同一机身与塔架碰撞代理接触力超过 20 N 触发。该阈值、接触代理和采样均为仿真假设，结果不能直接解释为实物碰撞力，但不能把该策略视为安全或有效行走。模型和记录分别展开保存于 `simulation/模型检查点/gait_load_20261102_c/` 与 `simulation/训练记录/gait_load_20261102_c/`。

`audit_gait_policy_guards.py` 可对本地训练 ZIP 检查保护代码、采样峰值和接触对。`train_gait_curriculum.py` 支持 `--worlds`、`--load-weight` 和 `--resume`；`--risk-weight` 可以加入接近保护阈值时的连续惩罚（8 N 开始增加、20 N 达到上限，均为实验值），并保留原有终止保护。该惩罚是训练假设，效果必须通过独立评估验证。


`gait_load_20261102_d` 从较稳定的前一检查点继续训练 32768 环境步，使用 32 环境、150 μs 腿部动作幅度和接触风险权重 1；种子 9901、32 环境 4 秒复测累计触发 66 次保护，平均相位负载对齐约 -0.013，未优于零动作。训练参数和结果保存在同名训练记录，模型按文件拆分保存；该策略不应视为有效步态。`train_gait_curriculum.py` 的 `--leg-amplitude` 可设置假设的腿部动作幅度；它是仿真实验参数而非硬件允许范围。`evaluate_gait_generalization.py` 可对本地检查点做多随机种子零动作对照并采样足底网格最低点，具体假设与限制见脚本。


## 足底间隙与单脚支撑搜索（2026-11-02）

`gait_load_20261102_e` 用 100 μs 腿部动作幅度、风险权重 4 继续训练；32 环境同种子复测无保护终止，但负载转移很弱。3 个未训练种子、每种 8 环境的检查中，没有观测到脚底网格在 0.1 秒采样点超过 1 mm 的离地高度；结果在 `simulation/训练记录/gait_load_20261102_e/`，模型拆分存于同名检查点目录。

`audit_exploration_clearance.py` 搜索随机开环动作并直接计算足底网格最低点；`audit_replay_clearance_candidate.py` 用单环境复现候选；`audit_candidate_robustness.py` 在独立随机姿态中检查保护和落地；`audit_candidate_scaling.py`、`audit_refine_openloop.py`、`audit_robust_action_search.py` 探索不同幅度及动作扰动。一个未筛选动作虽有约 50 mm 间隙，但机身倾角接近 35°，不能视为稳定抬脚。

`optimize_supported_lift.py --output-dir <新目录> --iterations 4` 实际执行仿真动作搜索，并非 PPO 训练；在四个共享初始姿态下以脚底间隙、另一脚接触、保护和结束倾角为条件筛选。记录 `simulation/训练记录/lift_search_20261102_a/` 中最佳开环动作在筛选姿态中为 4/4；在未参与筛选的 16 个初始姿态中，16 个曾有单脚支撑下 >1 mm 离地，13 个同时满足 1.8 秒内无保护且结束倾角小于 10°，另 3 个触发保护。该动作只产生短暂单侧抬脚，不是策略、持续站稳或走路；碰撞阈值、舵机与动力学仍为假设，不能用于实体机器人。


## 双腿抬脚不对称诊断（2026-11-03）

在保留原脚底形状、假设舵机模型和既有碰撞保护的条件下，增加了以下可复现的仿真检查，均不连接实物、不执行策略训练：

- `simulation/audit_mirrored_lift.py`：将已有单侧抬脚序列交换左右腿舵机，并尝试四个腿舵机各自正反方向。默认测试中央舵机保持零或同向的 32 组组合；附加 `minus1` 参数可重测中央舵机反向的 16 组。一次共同初始姿态的结果分别记录在 `mirrored_lift_additional_audit.json` 和 `mirrored_lift_audit.json`；这 48 组均未满足另一侧抬脚、支撑和结束姿态条件，不能排除其他映射或其他初始状态。
- `simulation/audit_leg0_clearance_search.py <种子>`：对另一侧进行 32 环境随机开环搜索，搜索结果为 `exploration_leg0_seed_<种子>_audit.json`。种子 4012、9101、9121、9301 的有限搜索中，未发现同时满足支撑、倾角、脚底净空及全程保护条件的候选；这不是不可实现的证明。
- `simulation/audit_fixed_body_leg_motion.py`：建立临时固定机身、无重力和无地面模型，逐个改变四个腿部舵机，记录于 `fixed_body_leg_motion_audit.json`。两条腿的足底网格最低点均可上升 20 mm 以上；这是隔离运动学检查，不能证明承重下能够抬脚，也不能验证碰撞安全或实物。
- `simulation/audit_leaned_leg0_lift.py 0` 或 `25`：分别在初始姿态后立即或等待 25 个 20 ms 控制周期再发出动作，结果保存在 `leaned_leg0_lift_start_<帧数>_audit.json`。五种人为设定的初始侧倾和四种腿部动作组合均未观察到满足该脚最低点较起始和地面均高于 1 mm、另一脚有采样接触且倾角小于 10° 的有效帧；保护触发后不计入。`leaned_leg0_lift_waited_legacy_audit.json` 保留先前等待版结果。人为倾斜是诊断假设，不能证明机器人能自行到达该姿态。

以上检查使用假设的 0.5 N 单点采样支撑条件和 20 N 碰撞保护阈值，采样可能遗漏瞬时事件；无训练结果、连续迈步或硬件验证。完整运行需要项目的 MuJoCo Warp、CUDA 及相关 Python 依赖；例如安装依赖后在仓库根目录执行：

```powershell
python .\simulation\audit_mirrored_lift.py
python .\simulation\audit_leg0_clearance_search.py 9121
python .\simulation\audit_fixed_body_leg_motion.py
python .\simulation\audit_leaned_leg0_lift.py 0
```


## 另一侧抬脚优化与连续动作检查（2026-11-03）

`simulation/optimize_opposite_supported_lift.py --output-dir <不存在的新目录> --iterations 8` 从单侧候选的镜像序列出发，以每轮 8 组动作、每组 4 个相同的随机初始姿态进行 GPU 开环搜索。动作限制和碰撞保护不变；这不是强化学习或实物控制。运行记录存放在 `simulation/训练记录/opposite_lift_20261103_a/`，包括每一轮 `iteration_*.json` 和最佳动作 `best.json`。最佳候选在筛选的 4 个姿态中均满足条件，目标脚底采样峰值间隙约 7.1–9.2 mm。

`simulation/audit_opposite_lift_robustness.py <best.json> <输出.json>` 使用 16 个未参与筛选的小幅随机初始姿态检查另一侧动作，记录为 `heldout_16.json`：16 个姿态都出现过另一脚采样接触、机身倾角小于 10° 且脚底最低点高于地面 1 mm 的时刻；其中 13 个在整个 1.8 秒内无保护终止、结束倾角小于 10°，其余 3 个触发保护。这是一次短暂抬脚，不代表完成一步。

`simulation/audit_back_to_back_lifts.py` 直接衔接先前两侧开环序列，不重置状态；`alternating_probe.json` 记录两种动作顺序各 8 个初始姿态，先执行本次另一侧序列的顺序有 4/8 同时满足两次抬脚及结束检查，反向顺序为 0/8，共 6 个环境触发保护。`simulation/audit_repeated_lifts.py` 将序列重复两轮，记录在 `alternating_two_cycles_probe.json`：16 个环境均未在无保护和结束倾角条件下完成四个有效抬脚阶段，8 个触发保护。脚离地、单点采样接触和机身位移不等于有效前进，现阶段不能称为稳定步行。

这些结果均依赖当前模型和采样，不含实测硬件参数；脚底接触阈值及保护阈值仍是假设。示例命令：

```powershell
python .\simulation\audit_opposite_lift_robustness.py .\simulation\训练记录\opposite_lift_20261103_a\best.json .\simulation\训练记录\opposite_lift_20261103_a\heldout_16.json
python .\simulation\audit_back_to_back_lifts.py
python .\simulation\audit_repeated_lifts.py
```


## 连续动作状态与采样限制（2026-11-03）

**对以上抬脚统计的修正：** 先前脚底网格最低高度取控制周期结束时刻，另一只脚的接触力取同一 20 ms 周期内每 2.5 ms 采样得到的峰值，两者并不一定在同一时刻发生。因而此前“有支撑的抬脚”应理解为周期内的候选事件，不能严格证明同步单脚支撑。每个阶段只需出现一个符合条件的采样帧，并未验证起落全过程或持续承重，更不应直接计为迈步。

`simulation/audit_lift_neutral_recovery.py` 在连续两轮候选动作之间插入 0、0.5、1、2 秒零偏移目标，每组 4 个相同的随机初始姿态。记录 `simulation/训练记录/opposite_lift_recovery_20261103_a.json` 显示各组均为 0/4 完成四个候选阶段，保护分别触发 3、3、4、4 次。零偏移目标不等于舵机断电；该有限搜索不排除其他过渡方式。

`simulation/audit_lift_phase_states.py` 使用 8 个初始姿态连续运行另一侧、原侧、另一侧三段动作，在每段边界为未终止的环境记录机身位置、姿态、速度、舵机位置与目标、PWM、足底接触采样；数据位于 `simulation/训练记录/lift_phase_state_diagnostic_20261103.json`。其中 4 个环境运行到第 2 段结束，其机身 X 坐标相对起点约减少 58–61 mm，四个腿部舵机位置与起点相差约 8–16°；这是仿真坐标，不代表实物位移或完成走路。该状态差异支持进一步研究过渡控制，但尚不能确定重复失败的唯一原因。

该次运行 4 个环境触发保护，终止记录包括时间、标志、采样接触峰值对应零件和有限的终止观测；保护触发后环境会自动重置，因此脚本不会把重置后的完整状态当成终止前状态，峰值接触对也不一定是所有保护类型的原因。下一步需要同步采样接触和净空，并评估过渡控制与独立随机姿态；所有结果仍限于假设模型。

```powershell
python .\simulation\audit_lift_neutral_recovery.py
python .\simulation\audit_lift_phase_states.py
```


## 脚底净空与接触同步诊断（2026-11-03）

`simulation/audit_synchronized_lift_contact.py` 为 MuJoCo Warp 环境安装仅供诊断的采样回调，在同一个物理接触采样步骤读取脚底网格位置和另一只脚的单点法向接触力；采样周期 2.5 ms。`sector_warp_standing_vec_env.py` 的回调默认为未设置，不改变默认奖励或保护逻辑。

在两条腿的已有开环候选动作上各使用 8 个相同的随机初始姿态：针对另一侧和原侧分别有 6/8 和 7/8 同时满足至少一个采样点的脚底净空 >1 mm、另一脚单点法向力 >0.5 N、当时倾角 <10°，并在 1.8 秒检查期间无保护终止且结束倾角 <10°。完整数据在 `simulation/训练记录/synchronized_lift_contact_20261103.json`。单个同步采样点不证明持续支撑、抬脚落地或走路；脚底接触代理、0.5 N 与 20 N 阈值、模型和舵机参数仍是假设，不能用于实物控制。

```powershell
python .\simulation\audit_synchronized_lift_contact.py
```


## 完整闭链 3D 步态强化学习进展（2026-11-26，Round 8 里程碑）

在完整闭链模型 [`diagnostic_post_shaft_fix_gear_phase_25.xml`](simulation/diagnostic_post_shaft_fix_gear_phase_25.xml) 上基于 MuJoCo Warp（256 并行世界）完成了 8 轮步态强化学习迭代与严格真碰撞网格（`L0_visual6 / L1_visual6` 最低顶点）验收，完整交接报告、观测/动作协议、实验复盘及自包含代码位于 [`simulation/gait_rl_v8/`](simulation/gait_rl_v8/README.md)，已按仓库规范解包的检查点保存在 [`simulation/模型检查点/biped_walk_round8_20261126/`](simulation/模型检查点/biped_walk_round8_20261126/)（以及热启动源 [`biped_walk_round4_20261125/`](simulation/模型检查点/biped_walk_round4_20261125/)，无 `.zip` 压缩包）。

- **本机无头验收结果（Round 8，19 维含 `yaw` 观测 → 5 维舵机动作，50 Hz）**：
  - 8 秒训练窗内实现双脚交替真离地（`>= 2.0 mm` 且对侧承重 `> 5 N` 连续保持 `>= 60 ms`）：有效抬脚 `[4, 3]` 次（左右交替 6 步，同脚连抬仅 1 次），真碰撞网格净空峰值 `[22.22, 13.04] mm`。
  - 30 秒连续无头耐久测试：存活 `30.00 s`（0 摔倒），净前进 `+1782.6 mm`（均速 `59.4 mm/s`），最终偏航 `+7.93°`，机身倾角均值 `11.53°` / 95% 分位 `19.92°` / 最大 `23.99°`，最大前后劈叉 `63.7 mm`，拖地滑动占比 `31.0%`（腾空前移 `[1395.7, 1034.7] mm`）。
- **局限与安全边界**：
  - 30 秒测试中前 9 秒左右交替均匀（`[5, 3]`），9 秒后随着偏航累至 `+3.5°~+7.9°`，右脚净空略低于 `2.0 mm` 验收线（30 秒总计 `[19, 3]`）；后续需拉长单局时长并补充初始姿态/摩擦/延迟域随机化。
  - **本策略仍基于假设舵机增益、理想齿轮耦合和固定摩擦参数训练，未经实物硬件标定与完整碰撞核验，严禁直接下发到实体机器人运行。**

复现回放与严格无头验收（不启动训练，不向仓库写入临时压缩包）：

```powershell
python .\simulation\gait_rl_v8\replay_gait_v8.py --headless
python .\simulation\gait_rl_v8\replay_gait_v8.py
```



## R10 足底对照（2026-11-29）

R10 总装配入口为 [Biped_R10.SLDASM](cad/foot_r10/Biped_R10.SLDASM)，用 SolidWorks 2025 打开。同目录包含装配依赖，两只脚共用 [R10_sole.SLDPRT](cad/foot_r10/R10_sole.SLDPRT)。逐个实例读取圆柱面半径，确认每脚两个 R10，合计四个。整组文件复制到另一目录后重新打开，已核对所有未压缩组件从副本目录加载。基线 CAD 入口为 `cad/SimpleBiped2a_new.SLDASM`。

[R10 MuJoCo 模型](simulation/diagnostic_post_shaft_fix_gear_phase_25_r10.xml) 源于 Round 8 R20 模型。构建脚本以 [毫米制 SolidWorks 足底网格](simulation/meshes_foot_r10/solidworks_sole_mm.stl) 替换两侧原始足底实体，保留脚部上方的网格，按原安装坐标和外包尺寸对齐。两侧外观和地面、双脚之间的显式接触对共用更新后的网格。静态平底宽度从约 9 mm 增至约 29 mm。对照沿用 R20 的质量、惯量、摩擦、舵机设置及初始关节状态，以比较接触几何。原关键帧略有侧倾，R10 网格最低点因此比地面低约 0.14 mm，两个模型沿用同一初始姿态。

在仓库根目录运行下列命令切换足底。两种回放读取同一份已保存的 Round 8 策略权重，可添加 `--headless --seconds 30` 查看数值指标。默认模型为 R20。

```powershell
python simulation/gait_rl_v8/replay_gait_v8.py --foot-model r20
python simulation/gait_rl_v8/replay_gait_v8.py --foot-model r10
```

安装 NumPy 和 trimesh 后，运行 `python simulation/build_foot_r10_variant.py` 可按现有足底导出重建变体 XML 和两侧网格。对照结果衡量 R20 上训练的当前控制策略对两种几何的表现，实物表现还受材料、摩擦、间隙及足底质量影响。


## R10 足底步态 RL 适配与独立 ESP32 推理框架（2026-11-30）

在 R10 宽平底模型（[`diagnostic_post_shaft_fix_gear_phase_25_r10.xml`](simulation/diagnostic_post_shaft_fix_gear_phase_25_r10.xml)）上接通 GPU 并行续训（`--foot-model r10`）与严格交替门控，已将解包后的 R10 最佳检查点保存至 [`simulation/模型检查点/biped_walk_r10_strict_alt_20261130/`](simulation/模型检查点/biped_walk_r10_strict_alt_20261130/)，同时新增**与原遥控固件完全独立**的 ESP32 推理与台架标定工程 [`firmware/rl_gait_inference/`](firmware/rl_gait_inference/README.md)：

- **R10 仿真无头验收（`biped_walk_r10_strict_alt_20261130`，严格真鞋底网格净空口径）**：
  - 8 秒：`+416.0 mm`（均速 `52.0 mm/s`），偏航 `-0.83°`，有效抬脚 `[5, 5]`（9 次交替换边、10/10 落脚），峰值净空 `[19.08, 12.83] mm`，滑动占比 `19.1%`。
  - 40 秒连续耐久：存活 `40.00 s`（0 摔倒），净前进 **`+2173.1 mm`**（均速 `54.3 mm/s`），偏航 `+8.33°`，有效抬脚 **`[28, 26]`（51 次交替换边）**，4 个 10 秒窗口均保持 `[7,6]~[7,7]` 无衰减，峰值净空 `[20.38, 20.01] mm`，滑动占比压至 **`19.8%`**。
- **独立 ESP32 推理工程与电控标定清单（[`firmware/rl_gait_inference/`](firmware/rl_gait_inference/README.md)）**：
  - 不修改原有 `firmware/src/main.cpp`，直接用 VS Code PlatformIO 打开 `firmware/rl_gait_inference/` 即可编译烧录。
  - 由 [`simulation/gait_rl_v8/export_esp32_policy.py`](simulation/gait_rl_v8/export_esp32_policy.py) 导出 `19 → 128 → 128 → 5` Tanh MLP（`19,717` float32 / `77.0 KiB` Flash，0 字节动态堆内存）；128 组随机观测与 `SB3 PPO.predict` 误差 `4.77e-7`，400 步闭环观测重建误差 `3.87e-7`。
  - 内置双编译期安全锁（默认 `CALIBRATION_VERIFIED = 0`、`ALLOW_GROUND_WALK = 0`）、串口台架命令（`s` 急停回中位、`x` 卸力、`imu` 轴向核查、`bench <ch> <delta>` 单路微调、`hang` 悬空 RL、`walk` 拴绳下地）及独立安全壳（倾角 `> 28°` 对齐仿真终止线、IMU 超时 `> 100 ms`、NaN 守卫、斜率限速与硬限幅）。
  - 串口可用 `crouch 5` 小幅验证双腿同步动作。正偏移减小四路腿部舵机的脉宽，右腿方向依据架空测试调整。中央舵机（GPIO26）全程脱开 PWM；四路腿部舵机短暂停留后自动回中并脱开。在 `OFF` 状态下发送 `s` 让五路一起回中。可用 `crouch 10 2` 和 `crouch 10 3` 分别点动右上腿（GPIO13）和右膝（GPIO12）。常规单路允许 ±30 µs，约 5.5 秒后回中并脱开；单路 `observe` 允许 ±60 µs，先保持中位 3 秒，再缓慢切换到目标，约 7.5 秒后直接脱开。双膝实际角度需要分别测量。
  - 实机 BNO08x 联调使用 400 kHz I²C 轮询和硬件复位等待，收到两种新报告才宣告就绪。默认上电和 `imu` 遥测均保持舵机 PWM 脱开。R10 实机的 IMU 安装轴向已按直立、前倾和左倾静态采样设置。动态角速度和偏航方向、舵机标定仍待实测。
- **重要局限与安全边界**：
  - 当前导出权重来自理想 MuJoCo 仿真，正常步态倾角峰值已达 `26.19°`（距 `28°` 停机线仅剩 `1.8°` 裕度），且尚未核实实物舵机 180°/270° 行程、引脚映射、齿隙与供电跌落。**严禁跳过 [`firmware/rl_gait_inference/README.md`](firmware/rl_gait_inference/README.md) 中的悬空标定表直接下地行走**；后续仿真端需先压低工作倾角留出抗扰余量，再结合电控回传的实测参数补一轮微调并重新导出 `policy_weights.h`。

常用命令（仓库根目录执行，均不启动训练或烧录）：

```powershell
# 无头复现 R10 最佳策略 40 秒验收
python simulation/gait_rl_v8/replay_gait_v8.py --foot-model r10 --checkpoint-dir simulation/模型检查点/biped_walk_r10_strict_alt_20261130 --headless --seconds 40

# 从仓库内解包检查点重新导出 ESP32 权重头文件并校验精度
python simulation/gait_rl_v8/export_esp32_policy.py --checkpoint-dir simulation/模型检查点/biped_walk_r10_strict_alt_20261130
```

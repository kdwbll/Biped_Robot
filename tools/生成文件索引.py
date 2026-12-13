"""Generate a per-file Chinese inventory without third-party dependencies."""
from pathlib import Path
from urllib.parse import quote
import ast
import json
import re

ROOT=Path(__file__).resolve().parent.parent
INDEX=ROOT/'文件清单.md'
SKIP={'.git','.venv','.pio','__pycache__','warp_cache','gpu_packages','warp_test_packages'}
ARCHIVES={'.zip','.7z','.rar','.tar','.gz','.tgz','.bz2','.xz'}
WORDS={'gear':'齿轮','gears':'齿轮','servo':'舵机','shaft':'轴','pinion':'小齿轮','hip':'髋部',
       'knee':'膝部','leg':'腿部','legs':'双腿','tower':'塔架','chassis':'机身','body':'刚体',
       'standing':'站姿','stand':'站立','pose':'姿态','neutral':'中立姿态','collision':'碰撞',
       'contact':'接触','contacts':'接触','forces':'力','force':'力','mass':'质量','inertia':'惯量',
       'phase':'相位','teeth':'齿数','tooth':'齿数','ratio':'传动比','drive':'驱动','drives':'驱动',
       'kinematic':'运动学','kinematics':'运动学','rigidity':'刚性连接','visual':'视觉网格',
       'mesh':'网格','meshes':'网格','refined':'精细代理','candidate':'候选','diagnostic':'诊断',
       'constraints':'约束','constraint':'约束','joints':'关节','limit':'限位','limits':'限位',
       'floor':'地面','ground':'地面','friction':'摩擦','support':'辅助支撑','supported':'辅助支撑',
       'weight':'重量','stability':'稳定性','sensitivity':'敏感性','timestep':'步长','symmetric':'对称',
       'symmetry':'对称性','mirrored':'镜像','preview':'预览','viewer':'查看器','original':'原始',
       'current':'当前','after':'修改后','before':'修改前','fix':'修复','post':'修改后',
       'cad':'CAD','sw':'SolidWorks','mujoco':'MuJoCo','warp':'Warp','gpu':'GPU','cpu':'CPU',
       'output':'输出','output':'输出','data':'数据','record':'记录','state':'状态','progress':'进度',
       'training':'训练','train':'训练','checkpoint':'检查点','policy':'策略','ppo':'PPO',
       'walking':'行走','gait':'步态','step':'步进','stepping':'踏步','action':'动作',
       'test':'测试','estimated':'估算','theoretical':'理论','interference':'干涉','interferences':'干涉',
       'bounds':'边界','boxes':'包围盒','axes':'轴线','axis':'轴线','geometry':'几何',
       'robot':'机器人','model':'模型','models':'模型','baseline':'基线','motion':'运动',
       'interference':'干涉','numerical':'数值','solver':'求解器','fidelity':'精度'}

def topic(name):
 parts=[w for w in re.split(r'[_\-.]+',name) if w]
 return '、'.join(WORDS.get(w.lower(),w) for w in parts[:12])

def text_title(path):
 try:
  for line in path.read_text(encoding='utf-8-sig').splitlines():
   if line.startswith('# '):return line[2:].strip()[:80]
 except (OSError,UnicodeError):pass
 return path.stem

def python_info(path):
 name=path.stem;low=name.lower()
 custom={
 'candidate_standing_servo':('假设的带积分舵机站姿控制器','由站姿诊断或预览脚本导入；增益是仿真假设。'),
 'theoretical_servo':('按商品参数假设的舵机模型与限矩','由仿真脚本导入；不能作为实物驱动。'),
 'stabilized_servo':('第五轴阻尼调整的旧模拟舵机候选','由旧站姿诊断脚本导入对照。'),
 'view_gear_kinematic_preview':('25:50 齿轮带动腿架的纯运动学动画','运行同目录“查看齿轮腿部联动演示.bat”；不计算动力学或训练。'),
 'view_standing_candidate':('假设舵机控制下的站姿可视化','运行同目录“查看站姿控制候选.bat”；不是实物控制。'),
 'restore_checkpoint':('从展开文件恢复模型检查点','按 README 的检查点恢复步骤使用。'),
 '恢复模型检查点':('从展开文件恢复本地 SB3 检查点','运行 `python tools/恢复模型检查点.py --help` 查看参数；不启动训练。'),
 '生成文件索引':('按仓库实际文件生成本清单','在仓库根目录运行 `python tools/生成文件索引.py`。'),
 'r10_rua_sim':('使用既有 R10 策略执行仿真指令','运行脚本，用逐行 JSON 读取状态、执行短时步态或保存快照。'),
 'r10_rua_chat':('用本机 ChatGPT 登录的 Codex CLI 选择仿真或架空测试动作','输入自然语言目标在 MuJoCo 中验证，用 --ble-status 读取实物状态，或用 --ble-walk --suspended 做一次架空测试。'),
 'r10_rua':('使用 R10 面板协议执行有时限的架空动作','通过 pyserial 枚举或连接已确认的 ESP32 端口，移动前确认支架和脚部净空。'),
 'r10_rua_ble':('通过电脑 BLE 读取 R10 姿态，或进行有时限的架空步态对照','安装 bleak 并完成 Windows 配对后运行 status；架空试验使用 walk --lift-trial --suspended --seconds 2.8。'),
 'build_foot_r10_variant':('从 SolidWorks R10 足底导出生成两侧网格和 MuJoCo 模型','安装 NumPy 和 trimesh 后，在仓库根目录运行 `python simulation/build_foot_r10_variant.py`。'),
 'export_esp32_policy':('将解包版 SB3 PPO 策略导出为 ESP32 C++ 权重头文件并做浮点/IMU 数学对齐校验','在仓库根目录运行 `python simulation/gait_rl_v8/export_esp32_policy.py --checkpoint-dir <检查点目录>`；不启动训练或烧录。'),
 }
 if name in custom:return custom[name]
 try:
  tree=ast.parse(path.read_text(encoding='utf-8-sig'))
  doc=ast.get_docstring(tree)
  executable=any(isinstance(n,(ast.For,ast.While,ast.With,ast.Try,ast.If)) or
                 isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) or
                 isinstance(n,ast.Assign) and isinstance(n.value,ast.Call) for n in tree.body)
 except (SyntaxError,UnicodeError,OSError):doc=None;executable=True
 if low.startswith('train'):
  return (f'历史训练或课程训练脚本 `{name}`','仅在用户明确要求并检查环境后运行；可能产生模型、日志或长时间占用算力。')
 if low.startswith(('view','render','show')):
  category='可视化或渲染'
 elif low.startswith(('audit','verify','check','test','probe','diagnose','validate')):
  category='检查或诊断'
 elif low.startswith(('build','make','save','apply','attach','correct','filter','split','decompose','refine','solve')):
  category='构建或修改实验候选'
 elif low.startswith(('compare','summarize','analyze','benchmark','evaluate','eval','extract','export','list','match')):
  category='比较、提取或分析'
 else:category='仿真或项目辅助'
 subject=re.sub(r'^(audit|verify|check|test|probe|diagnose|validate|build|make|save|apply|attach|correct|filter|split|decompose|refine|solve|compare|summarize|analyze|benchmark|evaluate|eval|extract|export|list|match|view|render|show)_?','',name,flags=re.I)
 purpose=f'{topic(subject or name)}：{category}脚本'
 if doc:
  summary=' '.join(doc.split())[:140].replace('|','/')
  purpose+=f'；脚本自述：{summary}'
 if not executable:return purpose,'供其他 Python 程序导入；先阅读类和函数的参数。'
 return purpose,'在该文件所在目录用 `python "'+path.name+'"` 启动前，先检查依赖、参数、绝对路径和写入输出；部分旧脚本只适用于原电脑。'

def describe(path,rel):
 name=path.name;ext=path.suffix.lower();parts=rel.parts
 if parts[:2]==('docs','R10'):
  r10_docs={
   'R10双足机器人技术文档.docx':('R10 原型技术文档源稿', '用 Word 编辑。原型使用外置电源模块。'),
   'R10双足机器人技术文档.pdf':('R10 原型设计、仿真和架空试验记录', '查阅原型阶段的结构与测试结果。'),
   'R10双足机器人_嵌入式赛答辩卡.pdf':('嵌入式控制架构与答辩要点', '对照代码复习实时控制、传感器与供电设计。'),
   'R10_仿真初始站姿.png':('R10 初始站姿轴心图', '对照仿真中左右腿初始位置。'),
   'R10_RUA_MuJoCo.png':('R10 RUA 仿真快照', '查看机器人模型外观，步态表现另查回放数据。'),
  }
  if name in r10_docs:return r10_docs[name]
 if parts[:3]==('hardware','R10','RevD'):
  board_files={
   'BOM.csv':('Rev D 元件清单', '核对器件型号、数量和封装。'),
   'Board.png':('Rev D 双层布线预览', '检查布局与五组舵机插头方向。'),
   'Control.png':('ESP32 控制原理图预览', '对照 P1 查看 IMU 与舵机接口。'),
   'Drill_NPTH_Through.DRL':('非金属化安装孔复核数据', '用 CAM 查看器与板框和其他层叠加检查。'),
   'Drill_PTH_Through.DRL':('金属化通孔和槽孔复核数据', '用 CAM 查看器与板框和其他层叠加检查。'),
   'Drill_PTH_Through_Via.DRL':('金属化过孔复核数据', '用 CAM 查看器与板框和其他层叠加检查。'),
   'FlyingProbeTesting.json':('飞针测试焊盘与网络', '核对焊盘分组和网表。'),
   'Gerber_BoardOutlineLayer.GKO':('板框复核数据', '用 CAM 查看器与板框和其他层叠加检查。'),
   'Gerber_BottomLayer.GBL':('底层铜箔复核数据', '用 CAM 查看器与板框和其他层叠加检查。'),
   'Gerber_BottomSilkscreenLayer.GBO':('底层丝印复核数据', '用 CAM 查看器与板框和其他层叠加检查。'),
   'Gerber_BottomSolderMaskLayer.GBS':('底层阻焊复核数据', '用 CAM 查看器与板框和其他层叠加检查。'),
   'Gerber_DocumentLayer.GDL':('文档层复核数据', '用 CAM 查看器与板框和其他层叠加检查。'),
   'Gerber_DrillDrawingLayer.GDD':('钻孔图复核数据', '用 CAM 查看器与板框和其他层叠加检查。'),
   'Gerber_TopLayer.GTL':('顶层铜箔复核数据', '用 CAM 查看器与板框和其他层叠加检查。'),
   'Gerber_TopPasteMaskLayer.GTP':('顶层钢网复核数据', '用 CAM 查看器与板框和其他层叠加检查。'),
   'Gerber_TopSilkscreenLayer.GTO':('顶层丝印复核数据', '用 CAM 查看器与板框和其他层叠加检查。'),
   'Gerber_TopSolderMaskLayer.GTS':('顶层阻焊复核数据', '用 CAM 查看器与板框和其他层叠加检查。'),
   'P1.esch2':('控制原理图源文件', '在工程中检查 ESP32、舵机和 IMU 接线。'),
   'P2.esch2':('电源原理图源文件', '在工程中检查 DC 输入和两路稳压。'),
   'PCB1.epcb2':('Rev D PCB 设计源文件', '在工程中查看封装、走线及覆铜。'),
   'PCB下单必读.txt':('嘉立创下单文档入口', '查阅厂商文件说明。'),
   'Panel1.epan2':('拼板文档', '由嘉立创工程加载，当前按单板复核。'),
   'Power.png':('3S 输入和降压原理图预览', '对照 P2 核对电源网络。'),
   'R10 Compact RevD.eprj3':('嘉立创专业版工程入口', '保留同目录全部子文件夹，用专业版打开。'),
   'R10_RevD.net':('Rev D Protel2 网表', '与 PCB 和飞针测试网络对照。'),
   'R10_RevD_Fit.pdf':('安装孔及插座实尺寸校样', '按 100% 打印并核对 50 mm 标尺。'),
   'README.md':('Rev D 原理、安装与上电检查', '先核对模块几何、电源及保护条件。'),
   'Schematic1.ecfg':('原理图配置', '与两张图页一起保留。'),
   'eprj3-intro.md':('嘉立创文件夹工程格式说明', '修改原生文件前阅读。'),
  }
  if name in board_files:return board_files[name]
 if parts[:3]==('firmware','rl_gait_inference','android'):
  android_files={
   'README.md':('手机端供电、安装、配对和构建说明','首次手机联调前阅读。'),
   'AndroidManifest.xml':('安卓应用入口、版本和附近设备权限声明','由 build.ps1 打包。'),
   'build.ps1':('编译、打包及验证 R10 本地调试 APK','按照安卓 README 传入 JDK、SDK 和输出目录。'),
   'MainActivity.java':('机器人控制按钮、原版步态方向滑块、倾角设置和姿态视图','随手机应用编译，蓝牙连接后启用控制并选择原版或 RL 步态。'),
   'BipedLink.java':('BLE 扫描、配对、GATT 指令、心跳与遥测解码','由 MainActivity 调用，离开控制页时结束连接。'),
  }
  if name in android_files:return android_files[name]
 if parts[:2]==('firmware','rl_gait_inference') and name=='phone_ble.h':
  return ('手机 BLE 传输接口和命令定义','由 RL 固件主循环和 phone_ble.cpp 引用。')
 if parts[:2]==('firmware','rl_gait_inference') and name=='phone_ble.cpp':
  return ('ESP32 BLE 配对、GATT 控制队列和遥测发送实现','随 PlatformIO 固件编译。在 USB 串口用 ble-pin 查看本板配对码。')
 if parts[:3]==('firmware','rl_gait_inference','panel'):
  panel_files={
   'index.html':('R10 五路脉宽和机身姿态联调台','在桌面 Edge 或 Chrome 中打开，选择 ESP32 串口。'),
   'panel.js':('串口握手、目标脉宽、遥测解码、装配连线与姿态显示','由同目录 index.html 自动加载。'),
   'panel.css':('舵机滑块布局与人工地平仪样式','与 index.html 同目录保存，浏览器自动加载。'),
   'r10.png':('由 R10 MuJoCo 装配生成的舵机位置底图','供面板连线定位，与 panel.js 中的投影坐标配套。')}
  if name in panel_files:return panel_files[name]
 if 'foot_r10' in parts and ext in ('.sldasm','.sldprt'):
  if name=='Biped_R10.SLDASM':
   return 'R10 双足总装配，包含两只 R10 足底','从 SolidWorks 2025 打开此文件，保留同目录引用文件。'
  if name=='R10_sole.SLDPRT':
   return '两脚共用的 R10 足底，每个实例有两个 10 mm 圆角','在 SolidWorks 中打开查看草图和圆角，装配由两只脚引用。'
  return f'R10 总装配引用的 SolidWorks {"子装配" if ext==".sldasm" else "零件"}：{path.stem}','保留在总装配目录，随 Biped_R10.SLDASM 加载。'
 if 'meshes_foot_r10' in parts and ext=='.stl':
  if name=='solidworks_sole_mm.stl':
   return '从 R10 足底实体提取的毫米制三角网格','作为 build_foot_r10_variant.py 的输入，坐标沿用 SolidWorks 零件坐标。'
  return f'{path.stem[:2]} 的 R10 完整足部网格，含原装配上部','由 R10 XML 同时用于可视化与地面和双脚接触。'
 if name=='diagnostic_post_shaft_fix_gear_phase_25_r10.xml':
  return 'Round 8 完整闭链的双足 R10 仿真模型','用 replay_gait_v8.py --foot-model r10 加载，或直接在 MuJoCo Viewer 查看。'
 if 'rl_gait_inference' in parts:
  rl_fw={
   'platformio.ini':('独立 ESP32 强化学习步态推理工程 PlatformIO 配置（esp32dev）','在 VS Code PlatformIO 中单独打开 `firmware/rl_gait_inference/` 构建；不覆盖原遥控固件。'),
   'robot_calibration.h':('ESP32 RL 固件的 5 路舵机引脚/中位/极性/限幅、BNO08x 安装矩阵与双安全锁配置','实测台架后填入真实参数；未核验前保持 `CALIBRATION_VERIFIED=0` 与 `ALLOW_GROUND_WALK=0`。'),
   'original_gait.h':('改自 XRobots Robot003 的交替步态状态机与 R10 足端逆运动学','由 ESP32 固件的原版步态模式调用，将足端轨迹转换为五路物理 PWM 目标。'),
   'policy_weights.h':('由 export_esp32_policy.py 自动导出的 19→128→128→5 float32 策略权重与启动自检向量','由 `mlp_policy.h` 包含；请勿手改，重训后重新运行导出脚本覆盖。'),
   'mlp_policy.h':('零动态分配纯 C++17 MLP 推理与 NaN/自检守卫','由 `src/main.cpp` 包含，执行 50 Hz 确定性策略前向计算。'),
   'main.cpp':('ESP32 50 Hz RL 步态推理与串口台架调试固件（含 STOP/OFF/IMU/BENCH/HANG/WALK 状态机与硬安全壳）','烧录后打开 115200 串口，按 `README.md` 标定清单依次做单路测试、IMU 核查与悬空闭环测试。'),
   'README.md':('ESP32 RL 推理固件操作说明与 1 页电控实测标定清单','电控上机前先按本文档逐项填写舵机引脚/极性、180°/270°行程与 BNO08x 轴向表。'),
  }
  if name in rl_fw:return rl_fw[name]
 if '模型检查点' in parts:
  data={'data':('SB3 检查点元数据和算法配置','由恢复后的 SB3 模型读取；不要手工编辑。'),
        'policy.pth':('神经网络策略参数','由 SB3 加载；不能证明该策略可控制实物。'),
        'policy.optimizer.pth':('策略优化器状态','用于恢复对应训练检查点；不要单独当策略运行。'),
        'pytorch_variables.pth':('额外 PyTorch 模型变量','由对应检查点加载流程读取。'),
        '_stable_baselines3_version':('保存检查点时的 SB3 版本','文本查看并用于排查版本兼容。'),
        'system_info.txt':('保存检查点的运行环境信息','文本查看并用于排查环境兼容。')}
  if name in data:
   purpose,use=data[name];return purpose,use+' 该目录可用 README 中的恢复工具重建本地检查点。'
 if ext=='.py':return python_info(path)
 if ext=='.md':return '文档：'+text_title(path),'用 Markdown 阅读器打开；历史文档需与 README 的最新状态对照。'
 if name=='.gitignore':return 'Git 忽略规则，排除缓存和通用压缩包','Git 自动读取；新增类型时维护规则。'
 if name=='.gitattributes':return 'Git 中文件换行和二进制处理规则','Git 自动读取，修改前检查 CAD 和模型文件完整性。'
 if ext in ('.sldasm','.sldprt'):
  return ('SolidWorks '+('装配体' if ext=='.sldasm' else '零件')+'：'+path.stem,
          '用 SolidWorks 打开；装配引用缺失时选择同目录的对应零件。')
 if ext in ('.step','.stp'):
  return 'CAD STEP 交换文件：'+path.stem,'用 CAD 软件或切片软件导入，打印前核对比例和结构。'
 if ext=='.3mf':return '3MF 打印工程：'+path.stem,'用兼容的切片软件打开，核对设备、材料和打印参数。'
 if ext=='.stl':
  folder=path.parent.name
  meaning=('精细塔架凸碰撞代理' if 'refined' in folder else '碰撞代理网格' if any(x in folder for x in ('collision','decomposed')) else
           '齿轮相位预览网格' if folder=='gear_phase_visuals' else '轴长修改后的 CAD 视觉导出' if folder=='meshes_after_shaft_fix' else 'CAD 或模型视觉网格')
  return meaning+'：'+path.stem,'由引用该文件的 MuJoCo XML 使用；可用网格查看器单独检查，单位和坐标系需按模型确认。'
 if ext=='.xml':
  try:
   import xml.etree.ElementTree as ET
   root=ET.parse(path).getroot();model=root.get('model') or path.stem
  except Exception:model=path.stem
  return 'MuJoCo 模型或诊断配置：'+model,'由同目录 Python 脚本加载；直接打开 XML 不会自动运行舵机控制器。'
 if ext=='.json':
  try:
   obj=json.loads(path.read_text(encoding='utf-8-sig'));keys=list(obj)[:4] if isinstance(obj,dict) else []
  except Exception:keys=[]
  return '结构化记录或诊断结果：'+topic(path.stem)+('；字段示例：'+', '.join(map(str,keys)) if keys else ''),'用文本编辑器查看；其数值需结合对应同名脚本和核验报告理解。'
 if ext=='.jsonl':return '逐行 JSON 实验记录：'+path.stem,'每行是一个记录，用文本工具分析；不表示已验证策略。'
 if ext=='.log':return '历史运行日志：'+path.stem,'用文本编辑器查看对应实验的输出或错误。'
 if ext=='.npz':return 'NumPy 数值数组或初始姿态数据：'+path.stem,'供相关 Python 脚本使用；用 `numpy.load` 查看数组名称。'
 if ext=='.pth':return 'PyTorch 参数或检查点数据：'+path.stem,'由对应 PyTorch/SB3 程序加载；与所属模型版本一起使用。'
 if ext in ('.png','.jpg','.jpeg'):return '模型或实验预览图：'+path.stem,'用图片查看器打开；静态图片不能验证动力学。'
 if ext=='.bat':return 'Windows 启动入口：'+path.stem,'确认依赖和脚本用途后双击；训练入口可能长时间占用资源。'
 if ext=='.ino':return 'Arduino 源码：'+path.stem,'在对应 Arduino/PlatformIO 工程中阅读和构建；硬件参数需实测。'
 if ext in ('.cpp','.h','.hpp'):return 'C/C++ 源代码或头文件：'+path.stem,'由所属 PlatformIO 工程构建，或供其他源文件包含。'
 if ext=='.ini':return '项目或依赖配置：'+path.stem,'用文本编辑器查看，供所属工具或工程读取。'
 if ext=='.txt':return '说明、依赖列表或文本结果：'+path.stem,'用文本编辑器查看；依赖列表可按 README 安装。'
 if name.lower()=='license':return '原开源项目许可证','阅读许可证及其中的使用和再分发条件。'
 return '项目文件：'+name,'按照所属目录与同目录文档使用；不确定时先查看文件内容。'

files=sorted((f for f in ROOT.rglob('*') if f.is_file() and not any(s in SKIP for s in f.relative_to(ROOT).parts)
              and f.suffix.lower() not in ARCHIVES),key=lambda x:x.relative_to(ROOT).as_posix().casefold())
if INDEX not in files:files.append(INDEX);files.sort(key=lambda x:x.relative_to(ROOT).as_posix().casefold())
lines=['# 项目完整文件清单','','本清单逐项说明仓库文件的用途与使用方法。历史实验结果不代表实物验证。',
       '路径可点击；Windows 路径或生成脚本输出请先检查。','',f'共 {len(files)} 个文件。','',
       '| 文件 | 用途 | 如何使用 |','| --- | --- | --- |']
for path in files:
 rel=path.relative_to(ROOT);label=rel.as_posix().replace('|','\\|');url=quote(rel.as_posix(),safe='/')
 if path==INDEX:purpose,use='本逐文件索引','查阅每个仓库文件的用途和使用方式；由索引生成脚本更新。'
 else:purpose,use=describe(path,rel)
 lines.append(f'| [{label}]({url}) | {purpose.replace(chr(124), "/")} | {use.replace(chr(124), "/")} |')
INDEX.write_text('\n'.join(lines)+'\n',encoding='utf8')
print(f'已为 {len(files)} 个文件生成 {INDEX}')

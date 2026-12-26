# 双 Piper X 真机实验

从仓库根目录执行下列命令。**工作站负责推理，设备端负责相机、机械臂和现场操作。** 可以是同一台 Linux 机器上的两个 Python 环境。只在工作站看模型输出时，不需要接机械臂或安装 LeRobot。

## 1. 工作站：拉取代码，检查本地权重

~~~bash
cd ~/southeast-university-project/ssd-vla
git pull --ff-only
./deploy.sh real list
~~~

已跑通仿真的工作站沿用 .venv-ssd、Dream-VL-7B 和 third_party/Dream-VLX-SSD。新机器先按[安装说明](../deployment/README.md)准备策略环境。真机推理不需要 RoboTwin。单卡先退出占用显存的仿真和旧策略服务，每次只启动一个模型。

**Git 只分发代码。** 将内部交接的真机推理包放到下列路径。若设置了环境变量 `SSD_VLA_ROOT`，它替代下方的 data。不要把仿真 Comb 权重、旧的 T3 20 条版本或关节空间模型放进这些目录。

~~~text
data/
├── Dream-VL-7B/
└── SSD-VLA-Real/
    ├── t1/checkpoint-1000/
    ├── t2/checkpoint-1000/
    ├── t2/checkpoint-4000/
    └── t3/checkpoint-1000/
~~~

只需拷贝要使用的任务。上面是已核对过的目录示例。T4 已登记训练配方，尚未用实际权重验证。list 仅发现目录，check 才会核对必要文件、任务、训练划分、步数、法兰动作定义、统计信息及基座配置。

~~~bash
./deploy.sh real check 1
./deploy.sh real serve 1
~~~

默认 step 1000、推理 2 轮，监听 127.0.0.1:18052。看到 READY 后保持此终端运行；Ctrl+C 退出。换模型先退出原服务，再启动一个新服务。例如：

~~~bash
./deploy.sh real check 2 -s 4000
./deploy.sh real serve 2 -s 4000 -c 2
~~~

- `-s / --step` 指定 checkpoint 步数，`-c / --inference-steps` 可选 1、2、10。设备端的 `--horizon` 是每轮实际使用的动作点数，两者独立。
- 如已在其他位置保存权重，可给 check、serve 或 export 加 `--checkpoint /实际目录/checkpoint-1000`。路径应直接包含 soft_feedback.json 和 lora_adapter/。
- 源机器已装好同一基座及代码时，可以执行以下命令导出推理所需文件。它逐文件校验，生成 SHA256SUMS，不覆盖已有目标，不打包优化器。包中含训练划分和设备元数据，仅用于内部交接；在接收端进入对应 checkpoint 目录执行 `sha256sum -c SHA256SUMS`。

~~~bash
./deploy.sh real export 1 --checkpoint /实际目录/checkpoint-1000 --output data/SSD-VLA-Real
~~~

## 2. 确认任务和指令

| 任务 | 训练指令（大小写按采集记录） | 训练条数 |
| --- | --- | ---: |
| T1 抓瓶 | Pick Bottle | 40 |
| T2 放置餐具 | Place Bowl on the Shelf / Place Plate in the Tray / Place Plate on the Shelf | 各 16，共 48 |
| T3 持物插入 | Place the knife into the holder / Place the spoon into the holder | 刀 10、勺 40 |
| T4 叠盘 | Stack Plate | 38 |

设备端 T2、T3 需用 `-p` 指定一句指令；T1、T4 默认使用表中的指令。可用自定义指令做 OOD，例如 T2 的 `-p "Place Bowl in the Tray"`。任务编号决定加载哪套权重，指令不会自动切换权重。现场结果由操作员记录。

## 3. 不接机械臂，先回放一帧

在有录制数据和 FFmpeg（需支持录制视频编码）的机器上，从完整回合提取一帧。将生成的 npz 单独带到工作站。第二个终端从仓库根目录运行 replay，任务、step 和端口要与服务相同。

~~~bash
python real_robot/export_sample.py /实际目录/episodes/episode_000001 data/sample.npz --frame 0
./deploy.sh real replay 1 data/sample.npz --horizon 5
~~~

默认读取该帧录制指令，也可用 `-p` 覆盖。replay 只验证三路 RGB、关节反馈、一次 25×14 预测及动作解码；指定 --horizon 后额外预览前 N 步逆解和限速后的位移。它不连接设备，不重放关节命令，也不代表任务成功。

## 4. 设备端：现场预检与执行

仅在连接双 Piper X 的设备机上操作。原采集环境可以直接复用；新机器单独建立 Python 3.10 环境，切勿在工作站策略环境内安装硬件依赖。已安装 LeRobot 的设备机可跳过前三行。内网安装可在同架构的联网机器预备 wheelhouse，使用 pip 的 --no-index --find-links 指向本地目录。

~~~bash
python3.10 -m venv .venv-piper
source .venv-piper/bin/activate
python -m pip install -r real_robot/requirements.txt
cp -n real_robot/config.example.json real_robot/config.json
~~~

从现场已有配置填写相机序列号，或在本机复用原采集配置、主臂标定和 state/ 下的恢复状态。不要用示例覆盖现场配置。若设备上留有高跟随恢复标记，先按现场规程恢复，不能删除标记绕过检查。确保当前从臂已就绪、处于 MOVE_J，采集、其他控制程序已退出。代码不会自动配置 CAN、使能、回零或卸力。

| 现场设备 | 用途 |
| --- | --- |
| can_follower1、can_follower2 | 右臂、左臂。模型输入输出为左臂在前，客户端负责转换。 |
| cam3、cam2、cam1 | 全景、左腕、右腕。三路 RGB 均为 640×480，15 Hz。 |
| 机械臂 | 每臂 6 个关节及 1 个夹爪。夹爪采集量程 100000。 |

若两端分机器，在**设备端**开一个终端，把本地 18052 转发至工作站的回环端口（将 USER 和 WORKSTATION 换成工作站用户名和主机地址）。同机跳过此步。服务只接受本机连接。

~~~bash
ssh -N -o ExitOnForwardFailure=yes -L 18052:127.0.0.1:18052 USER@WORKSTATION
~~~

在设备端另开终端，进入仓库并激活原采集环境或 .venv-piper。按当前服务任选一行：

~~~bash
python real_robot/client/onsite.py 1
python real_robot/client/onsite.py 2 -s 4000 -p "Place Plate on the Shelf"
python real_robot/client/onsite.py 3 -p "Place the spoon into the holder"
~~~

默认连续三次实时只读预检，检查设备反馈、模型与相机身份、运动学、采样时序和路径，打印两臂计划位移；预检通过时提示 acceptance_passed，尝试下发的控制周期数应为 0。更换相机或设备后若元数据不匹配，应先重新核对相机映射、设备量程与标定。两臂各用自己的基座坐标系，程序没有桌面、障碍物和双臂间的几何避碰模型。

现场人员确认道具和空间、保持急停可用后，按同一组参数追加 --execute。以下为两种独立用法，首次建议只做一个短窗口。T3 仅使用无刃、无尖端的轻质道具。

~~~bash
python real_robot/client/onsite.py 1 --execute --horizon 5
python real_robot/client/onsite.py 1 --execute --horizon 5 --seconds 20
~~~

- 必须在现场交互终端手动输入 EXECUTE。其他输入取消。确认后会重新核对服务和双臂；只使用新拍摄的观测，不执行历史报告。
- 不传 --seconds 只执行一个窗口。限时模式最长 120 秒（含推理），每次重新观察并预测。--horizon 取 1–25，默认 5；动作轨迹 15 Hz，下发循环 27 Hz。
- q 加回车停止、s 成功、f 失败；Ctrl+C 中止。退出时停止后续下发，设备仍可能保持力矩，现场按设备规程停机。单窗口结束或超时不自动判为任务成功。报告写入 real_robot/checks/。

## 5. 双臂示教采集

采集另需 can_leader1、can_leader2 及两只主臂夹爪的现场标定。以下只预览配额，不接设备：

~~~bash
python real_robot/collect.py --experiment-name T1_preview --prompt-json '[{"name":"bottle","task":"Pick Bottle","count":40}]' --dry-run
~~~

正式采集使用 `python real_robot/collect.py` 交互指定实验名和配额；续采填写原批次，沿用原计划、设置及标定。`--calibrate-grippers` 进入主臂夹爪标定；`--help` 查看跟随模式、目标处理、时长等参数。采集入口默认 high_follow 和 direct，首次对齐后生效。可选的 GUI 预览另需带桌面显示支持的 OpenCV。录制默认写入 real_robot/datasets/，配置、标定、录制、日志、预检与回放样本均保留在本地。

## 协议和来源

- [任务登记](tasks.json)和[动作协议](contract.json)来自真机训练记录。每步每臂预测本臂基座系下的相邻位移、局部旋转向量和绝对开合度；首步相对实测法兰。夹爪 1 表示张开。
- 服务只提供 GET /metadata 和 POST /shadow。策略端不持有 CAN 设备，设备端负责反馈校验、IK、限速、夹爪及 MOVE_J 发送。
- 双臂采集与驱动源自项目使用的 lerobot-piper 实验代码，保留其 [Apache 2.0 许可文本](LICENSE)及源文件声明。此处整理了独立入口、本地配置、设备互斥和不初始化机械臂的观测连接。未包含先前的远程管理与网页控制台。

# SSD-VLA 工作站安装

**已跑过 Comb10 的工作站**可直接使用[单卡操作手册](WORKSTATION.md)。先在旧策略终端按 Ctrl+C，更新代码后用一个终端运行。以下示例选择 Comb10 的柜门场景，等提示出现后输入自己的指令。

~~~bash
git pull --ff-only
./deploy.sh run -t 10 --ood open -p
~~~

自定义指令默认只录制行为。要给同义改写打分或在相同初态上做对照，请看[评分说明](WORKSTATION.md#什么时候开启评分)和[多指令示例](WORKSTATION.md#对比多条指令)。仅使用单终端入口时，无需提前启动下面的双终端服务。

## 首次安装

工作站仿真包需要 Linux x86-64、**Python 3.10** 和支持 Vulkan 光追的 NVIDIA 驱动。仅安装策略时可用 Python 3.10–3.12。以下命令均在已有的 `ssd-vla` 仓库根目录执行（这里能看到 `README.md` 和 `deploy.sh`）。旧版仓库先执行一次 `git pull --ff-only`。

~~~bash
bash install.sh
~~~

默认安装 **Comb10、step10000 的独立策略环境**，并验证基座、权重和配套场景。安装器会查找可用的 Python，在项目内创建或复用 `.venv-ssd`，保留原来的 `.venv` 和 Conda 环境。无需 sudo、手动安装 torch、再次克隆已有目录或手动应用补丁。中断后重复同一条命令。首次安装需要下载数 GB 的 Python 软件包；如果没有本地模型，还需要约 20 GB 下载空间。建议准备至少 40 GB 可用磁盘空间。

- **预检**：出现 `SSD-VLA 预检通过` 表示 CUDA 矩阵运算、选定文件的 SHA-256、推理模块、三路图像预处理、动作编码和场景索引检查通过。记录见 `deployment/last_check.json`。`--no-gpu` 仅用于无卡检查，跳过 CUDA 运算，不能用于启动服务。
- **启动**：如需安装后直接启动，使用 `bash install.sh --serve`。已通过预检的机器也可以用 `bash deploy.sh --offline --policy-only --serve`。出现 `READY ssd_vla_10000 8988` 才表示模型加载完成，服务监听 `127.0.0.1:8988`。在前台按 Ctrl+C 停止。
- **仿真**：Comb10 的独立闭环使用 SAPIEN 和 RoboTwin 的资产子集，无需单独安装 XPolicyLab。其他任务的集成要求见[仿真说明](../simulation/README.md)。

## 准备单终端仿真

若已按上文完成策略安装，且尚未下载共用仿真包，可在能访问 GitHub 的工作站执行以下命令。第二行会使用本地文件启动一次固定 ID 演示，结束后自动关闭本次服务。

~~~bash
bash sim.sh --git --download-only
./deploy.sh run -t 10
~~~

需要其他模型时，先准备对应权重。全部十个模型可用 `bash install.sh --task all` 安装和检查。离线文件布局见[内网部署](#已有模型或公司内网)。完成后按[工作站操作手册](WORKSTATION.md)选择模型、场景和指令。

## 在第二个终端运行 Comb10

单张 24 GB 卡同时跑策略和仿真时，先用 Ctrl+C 停掉旧版策略服务，再在仓库根目录执行 `git pull --ff-only` 和 `bash deploy.sh --offline --policy-only --serve`。新版服务只加载使用中的视觉编码器到 GPU，并按推理精度存放视觉投影层。仅更新后重开仿真，旧服务占用的显存不会释放。已下载的权重和仿真包可以复用。

保持显示 `READY ssd_vla_10000 8988` 的第一终端运行。在同一工作站的第二终端进入仓库根目录，执行：

~~~bash
bash sim.sh
~~~

首次默认从 GitHub Release 获取[仿真离线包](https://github.com/Liu-Qi-SEU/ssd-vla/releases/download/comb10-sim-v1/comb10-linux-py310-v1.tar.gz)并核验 SHA-256。**如果公司网络只能用 Git，改用这条命令：**

~~~bash
bash sim.sh --git
~~~

脚本从[单独的 Git 仓库](https://github.com/Liu-Qi-SEU/ssd-vla-sim)下载 6 个分片，合并为仓库根目录的 `comb10-linux-py310-v1.tar.gz`（约 232 MiB），校验后自动安装并运行。不需要 Git LFS。中断后重复原命令，已完成的分片会复用。

若只下载，不安装或启动仿真，可在另一台能访问 GitHub 的机器上进入更新后的项目目录，执行 `bash sim.sh --git --download-only`。将打印出的压缩包原名复制到工作站的项目根目录，执行 `bash sim.sh --offline`，无需手动解压。

包适用于 Linux x86-64、Python 3.10 的 .venv-ssd，需要支持 Vulkan 光追的 NVIDIA 驱动。脚本创建独立的 .venv-sim，安装包内依赖，使用 third_party/comb10-v1/RoboTwin。原有 ROBOTWIN_ROOT 环境变量优先。默认使用 FFmpeg/libx264，缺失时使用 OpenCV 的 MPEG-4 编码。

默认跑 ID 的 Stack cup.，step10000、soft2、pair 0。成功执行完一场会打印视频路径；同目录 receipt.json 的 success 表示任务是否成功。结果默认在 outputs/comb10/step10000/id/stack/calls2/pair000/。已有结果不会覆盖。下一场可用 `bash sim.sh --target open`；加 `--condition paraphrase` 选择 OOD，推理与执行参数加在第二个终端的仿真命令上。

```bash
bash sim.sh --offline --target open --condition paraphrase --pair 0 -c 10 -e 8 -m 150
```

以上命令使用 Comb10 的开柜 OOD 指令，每次预测推理 10 轮、执行前 8 步，最多 150 步。成功会提前结束。可选范围和默认值见[参数表](WORKSTATION.md#调整推理和执行步数)。自定义执行长度或上限会使用独立的输出目录，例如 `calls10-exec8-max150`。

## 已有模型或公司内网

默认复用以下目录（仅前三个数据目录用于本次安装，训练轨迹可选）：

~~~text
ssd-vla/
  data/Dream-VL-7B/
  data/SSD-VLA-Comb/
  data/SSD-VLA-RoboTwin/
  data/SSD-VLA-Trajectories/
  third_party/Dream-VLX-SSD/
~~~

数据根目录可用 `SSD_VLA_ROOT` 指定，后端目录可用 `DREAM_VLX_ROOT` 指定。安装器会把干净的 Git 工作树切换到锁定的历史版本；有本地改动且需要换版本时停止，不强制覆盖。已打补丁的后端可以直接复用。已有文件逐项验证；遇到 Git LFS 指针会尝试只取对应文件。普通文件缺失时联网模式会使用 ModelScope SDK；已有文件完整时无需调用 SDK。不要把访问令牌写进命令或 Git URL。

安装器优先使用 PyTorch cu128 源，失败时尝试已配置的 pip 源。可通过 `SSD_VLA_TORCH_INDEX` 和 `PIP_INDEX_URL` 指定可访问的镜像。默认使用 torch 2.7.1 和 torchvision 0.22.1；在 Turing GPU（例如 Quadro RTX 6000）上选择 FP16，在 Ampere 或更新的 GPU 上选择 BF16。FP16 是兼容路径，需在目标卡验证显存和输出；不要将预检结果作为评测成绩。

若 pip 源不可达，已有配套的 Python 3.10 离线包时，把 `ssd-vla-linux-py310-cu128.tar` 原样放在仓库根目录，再运行 `bash install.sh` 即可。脚本会先按仓库内的校验值核对文件，再解包安装。原始离线包单独交付，不包含模型。

也可在同架构、相同 Python 小版本的联网 Linux 机器上自行准备离线目录：

~~~bash
python -m pip download -d wheelhouse --only-binary=:all: --extra-index-url https://download.pytorch.org/whl/cu128 -r deployment/requirements-policy.txt pip==25.3 torch==2.7.1+cu128 torchvision==0.22.1+cu128
~~~

将整个 `wheelhouse/` 放到目标仓库根目录，脚本会自动使用本地包。完全离线时还需提前复制完整的 `data/` 以及带 Git 元数据的固定版本 Dream-VLX，执行 `bash install.sh --offline`。如目录仅有指针文件，需先在联网机器补齐 LFS 实体。离线模式不从网络补文件。

## 其他检查

~~~bash
bash install.sh --task all
bash install.sh --task comb10 --step 5000
~~~

第一条核对十套 step10000 权重和场景，第二条只核对指定的补充权重。step5000 仅适用于 Comb08、Comb10。若已有独立部署环境，`SSD_VLA_PYTHON` 可直接指定 `deploy.sh` 使用的解释器。

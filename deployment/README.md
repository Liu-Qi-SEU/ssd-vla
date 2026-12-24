# SSD-VLA 公司工作站部署

发布仓库由 GitHub 代码、ModelScope 模型、场景和轨迹三个仓库组成。公司工作站没有 Agent 时，仍可用一条命令完成自检、下载和策略服务启动；脚本会逐文件核对 SHA-256，不会把半截权重当成可用模型。

## 联网部署

Ubuntu + NVIDIA 驱动已经安装好后，在仓库根目录执行：

```bash
./deploy.sh --task comb10 --step 10000 --download --serve
```

第一次运行会创建 .venv，安装轻量运行依赖，锁定并补丁化 Dream-VLX，然后从 ModelScope 下载 Dream-VL-7B、Comb10 权重和仿真场景。PyTorch 不会被脚本强制替换；请预先安装与工作站 CUDA/驱动匹配的 CUDA 版 PyTorch。服务启动后监听 `127.0.0.1:8988`。

只准备全部十个模型和场景，不启动服务：

```bash
./deploy.sh --task all --step 10000 --download --check
```

Comb08、Comb10 的 step5000 补充权重：

```bash
./deploy.sh --task comb10 --step 5000 --download --check
```

## 公司内网或离线部署

先在能联网的机器把本仓库和 `data/` 目录完整下载，再连同固定版本的 Dream-VLX checkout 一起复制到工作站。目录可放在任意位置：

```bash
export SSD_VLA_ROOT=/opt/ssd-vla/data
export DREAM_VLX_ROOT=/opt/ssd-vla/third_party/Dream-VLX-SSD
export ROBOTWIN_ROOT=/opt/ssd-vla/RoboTwin
./deploy.sh --task comb10 --step 10000 --offline --check
```

策略服务只要求 Dream-VLX、已发布模型和 PyTorch；仿真闭环还需要 `ROBOTWIN_ROOT/XPolicyLab`、SAPIEN、Vulkan、transforms3d 和 ffmpeg。离线检查会把缺失项逐条列出。

## 部署前提

- Linux、Python 3.10 或更高版本；
- NVIDIA 驱动和可用 CUDA GPU；服务启动时 `torch.cuda.is_available()` 必须为真；
- 与驱动匹配的 PyTorch；
- 仿真闭环使用 RoboTwin/XPolicyLab 的固定 checkout，外部代码不在本仓库中重复分发；
- Comb03 的刀模型仍按 `SSD-VLA-RoboTwin/sources.json` 的许可和校验值准备。

脚本会生成 `deployment/last_check.json`，记录任务、checkpoint、Python、GPU、外部 commit 和数据根目录。任何一项哈希不匹配或路径缺失都会在启动前停止。

## 当前边界

公开发布内容已经完成本地 39 项测试、10 个训练配置 dry-run、仿真 48 个索引文件校验和全部轨迹仓校验。公司工作站的外部 RoboTwin/XPolicyLab、CUDA、Vulkan 组合尚未在本机做完整 GPU 闭环验收，因此第一次部署仍需执行 `--check`；检查通过后才允许启动服务。Comb10 已提供直接可运行的策略服务入口，Comb01–09 使用对应的 RoboTwin 评测脚本和配置。

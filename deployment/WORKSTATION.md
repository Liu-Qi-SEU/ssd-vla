# 在一张显卡上逐个测试 SSD-VLA

如果工作站已经跑通过 Comb10，先在显示 `READY` 的策略终端按 **Ctrl+C**，等命令行提示符回来。以后只使用一个终端。

```bash
cd ~/southeast-university-project/ssd-vla
git pull --ff-only
./deploy.sh list
./deploy.sh run --task comb05
```

上面的命令列出任务，然后运行 Comb05。也可以只输入 `./deploy.sh run`，在菜单中输入 1–10 或 `all` 后回车。每场结束后会显示视频路径，同一模型的全部场次完成后释放显存。只在更新代码时需要 `git pull`，已有环境、权重和仿真包可以直接复用。

## 批量测试 OOD

用 `--ood` 测试所选模型的全部 OOD 条件。`-n 25` 表示**每个条件各测 25 场**。十个模型一共有 20 个条件，完整运行会生成 500 份视频和逐场记录。

### 首次运行前准备 Comb03 餐刀

只有 `exclude_blue` 使用外部餐刀模型。它也包含在 `-t 3 --ood` 和 `--all --ood` 中。将单独取得的 `comb03-knife.tar.gz` 放在工作站仓库根目录，与 `deploy.sh` 同级，保留文件名，无需手动解压。也可在 `data/SSD-VLA-RoboTwin/assets/custom_tasks/task3_held_cutlery_bowl_holder/assets/` 提供 `sources.json` 所列的九个已处理文件。详见[资产说明](../simulation/workstation/README.md)。

程序在加载第一个模型前按发布清单检查场景和所需的餐刀文件。缺失时会直接指出原因，避免漏掉某个条件。单独运行其他任务或 `-t 3 --ood fork` 不需要餐刀。

### 运行命令

以下命令按需选用。首次建议先用 `-n 1` 确认所有条件能启动，再运行 25 场版本。

```bash
./deploy.sh run --all --ood -n 1 -c 2    # 十个模型，每条件 1 场，共 20 场
./deploy.sh run --all --ood -n 25 -c 2   # 十个模型，每条件 25 场，共 500 场
./deploy.sh run -t 6 --ood -n 25         # Comb06 的七种条件，共 175 场
./deploy.sh run -t 6 --ood left_shelf -n 25  # 只测左侧架子，共 25 场
```

`--ood all` 与 `--ood` 等效。省略 `--ood` 仍然只演示固定 ID 场景。`-n` 或 `--episodes` 默认 1，Comb01–09 支持 1–25，单独选择 Comb10 时支持 1–100。每个条件按发布文件的顺序取前 N 条。不同指令可能共用种子，保留配对关系。每次启动都新建结果目录，从索引 0 开始。

| 模型 | `--ood` 后可单独指定的条件 | 测试内容 | `-n 25` 全条件场数 |
| --- | --- | --- | ---: |
| Comb01 | `cup_bowl`、`cup_plate`、`bowl_plate` | 在杯碗中放碗，在杯盘或碗盘中放盘 | 75 |
| Comb02 | `drinking` | 根据用途拿起饮用容器 | 25 |
| Comb03 | `exclude_blue`、`fork` | 排除蓝碗，将餐刀放入宽筒，或将叉子放入原收纳筒 | 50 |
| Comb04 | `on_plate` | 两只瓶子中只拿起盘上的瓶子 | 25 |
| Comb05 | `right_plate` | 将手中的盘子叠到右盘上 | 25 |
| Comb06 | `bowl_tray`、`plate_tray`、`cup_rack`、`bowl_rack`、`left_shelf`、`right_shelf`、`ivory_rack` | 碗或盘放托盘、杯或碗放架子、盘放左架或右架上层、盘放象牙色架 | 175 |
| Comb07 | `position` | 按左右方位开抽屉 | 25 |
| Comb08 | `disposal` | 根据丢弃用途打开垃圾桶 | 25 |
| Comb09 | `mug_handle` | 从杯和瓶中选取带把杯，用同侧手臂拿起 | 25 |
| Comb10 | `stack`、`open` | 同一初态分别测试叠杯和开柜 | 50 |

Comb10 保留 `--ood both`。例如 `./deploy.sh run -t 10 --ood both -n 25 --step 5000 -c 10` 使用补充权重，各测 25 场。

工作站一次只加载一个模型。它在该模型下按场景编号逐个运行各条件，结束后释放显存并加载下一个模型。终端和本次输出目录的 `README.md` 分条件统计成功率，列出视频和记录。Comb05 将严格叠放成功和选对右盘分开统计。按 Ctrl+C 或遇到仿真错误时停止，只将已完成且校验通过的场次计入分母。

## 调整推理和执行步数

下面两行效果相同，任选一行执行。

```bash
./deploy.sh run --task comb05 --inference-steps 10 --exec-steps 8 --max-steps 150
./deploy.sh run -t 5 -c 10 -e 8 -m 150
```

每次读取三路图像和双臂状态后，模型做 10 轮推理，给出未来 25 步动作。仿真器最多执行前 8 步，丢弃剩余动作，重新观测后再预测。任务成功时立即停止。如果跑满 150 步，共预测 19 次，最后一次只执行 6 步。

| 参数 | 作用 | 可选值 | 默认值 |
| --- | --- | --- | --- |
| `-t` / `--task` | 选择任务和对应权重 | `1`–`10` 或 `comb01`–`comb10` | 打开菜单 |
| `-c` / `--inference-steps` / `--calls` | 每次预测时模型前向计算的轮数 | 1–250，常用 1、2、10 | 2 |
| `-e` / `--exec-steps` / `--exec` | 每次预测后执行多少步再重新观测 | 1–25 | 25 |
| `-m` / `--max-steps` | 每场累计控制步数上限 | 正整数 | Comb01、02、04 为 1000，Comb03 OOD 为 800，其余为 600 |
| `--step` | 选择训练到哪一步的权重 | 10000，Comb08 和 Comb10 另有 5000 | 10000 |
| `--port` | 本机策略服务端口 | 1–65535 | 8988 |

增大 `-c` 会增加每次预测的计算量。减小 `-e` 会更频繁地重新观测和预测。仿真控制频率为 25 Hz，150 个控制步对应约 6 秒仿真时间，实际等待时间还包括模型加载、推理和渲染。

```bash
./deploy.sh run --help                     # 查看参数
./deploy.sh run -c 1 -e 10                 # 先设参数，再从菜单选任务
./deploy.sh run -t 8 --step 5000           # 切换到已下载的 Comb08 补充权重
./deploy.sh run --all -c 2 -e 10 -m 200    # 顺序运行十个任务，每个最多 200 步
```

## 十个任务

| 编号 | 直接运行 | 默认场景 |
| --- | --- | --- |
| 1 | `./deploy.sh run --task comb01` | 双手分别持杯和碗，把杯子放上架子 |
| 2 | `./deploy.sh run --task comb02` | 在可乐瓶和盘子之间选择可乐瓶并拿起 |
| 3 | `./deploy.sh run --task comb03` | 手持勺子，把勺子放入收纳筒 |
| 4 | `./deploy.sh run --task comb04` | 拿起盘上的瓶子 |
| 5 | `./deploy.sh run --task comb05` | 手持碗，叠到左侧的碗上 |
| 6 | `./deploy.sh run --task comb06` | 手持碗，放到架子上 |
| 7 | `./deploy.sh run --task comb07` | 打开红色抽屉 |
| 8 | `./deploy.sh run --task comb08` | 打开垃圾桶 |
| 9 | `./deploy.sh run --task comb09` | 拿起带把杯子 |
| 10 | `./deploy.sh run --task comb10` | 把手中的杯子叠进另一个杯子 |

**全部依次运行**用 `./deploy.sh run --all`。默认每个模型选上表的一个 ID 条件，取场景索引 0、step10000、soft2。程序先离线校验所选权重、基座与场景。随后依次启动模型、运行仿真、校验 MP4、停止本次服务。每次只加载一套模型。可按 Ctrl+C 中止。原先的 `bash deploy.sh 5`、`menu` 和 `all` 入口仍可使用。

## 查看结果

十个任务默认都在达标后停止，无需增加参数。更新后可用下面的命令依次跑十个模型。

```bash
./deploy.sh run --all --inference-steps 2
```

终端和本次目录的 `README.md` 会分别显示“任务成功”“达到步数上限，未成功”或“未完成”。“未完成”表示程序或环境异常，需要查看日志。每场的 `receipt.json` 中，`success` 表示该场任务是否成功。

Comb01–09 在 ID 模式记录 `mode: workstation_fixed_id_v2`，OOD 模式记录 `mode: workstation_ood_v1`。查看 `stop_reason` 可区分达标停止（`success`）和步数耗尽（`step_limit`）。`outcome` 保存判定依据，`simulation_seconds` 是实际仿真时长。成功后录像重复最后一帧 3 次，约 0.6 秒，期间不会再下发动作。旧版 `scored: false` 的录像需重新运行才能取得判定。

- 输出在 `outputs/workstation/日期-时间-微秒/`。打开该目录的 `README.md` 查看视频和记录，也可直接打开 `comb01.mp4` 等。顶层 MP4 是链接，单独拷贝可用 `cp -L`。每次使用新目录，保留已有结果。
- 每场的 `receipt.json` 记录推理轮数 `calls`、预测长度 `prediction_horizon`、每次执行上限 `execution_horizon`、全场上限 `max_steps`、实际步数 `steps` 和预测次数 `chunks`。原始动作日志保留每次预测的完整 25 步，实际执行以轨迹和记录为准。
- 如果出现异常，查看本次目录的 `preflight.log`、`combNN-policy.log` 和 `combNN-sim.log`。修复后只重跑该编号即可。遇到端口占用，先检查之前手动启动的服务。

## 测试范围

每个动作块使用当前头部和两路手腕 RGB、双臂状态及指令。策略预测 25 步，物理仿真执行后重新观测。每场保留原始预测、解码动作、观测哈希、执行轨迹和视频。仿真入口不使用专家后续动作。已有 Comb10 离线包和本地权重、场景可复用。此入口不需要训练轨迹。首次部署见[安装说明](README.md)。

Comb01–09 使用发布场景和本地 Pinocchio 控制器。持物场景按评测交接位姿恢复初态，经过 125 个物理步的自由夹持检查再开始。随后每个物理步检查一次[各任务的成功条件](../simulation/workstation/success.py)。例如 Comb01 要求杯子与架子接触、直立且连续稳定 125 个物理步，同时满足另一只手臂和碗的限制。Comb08 在桶盖开口首次达到 3 厘米时停止。Comb10 复用原来的配对场景及判据。其他 Comb10 指令仍可用[双终端入口](README.md)。

默认每个模型只运行一个固定 ID 场景。十个模型均可另选上文的 OOD 批量测试。完整基准还涉及多场景、不同指令和原始控制器，详见[评测范围](../docs/evaluation_scope.md)。

“已生成 10/10 个视频”表示十场都跑完并通过视频校验。请勿将它当作 100% 任务成功率。

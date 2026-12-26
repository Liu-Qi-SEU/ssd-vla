# SSD-VLA 单卡工作站操作手册

在一个终端里选择模型、仿真场景和任务指令。程序会依次加载权重、运行闭环仿真、保存视频，并在当前模型的全部场次结束后释放显存。以下命令都在仓库根目录执行。

[快速开始](#快速开始) · [自定义指令](#自定义指令) · [对比多条指令](#对比多条指令) · [批量测试 ID](#批量测试-id) · [OOD 场景表](#ood-场景表) · [批量测试 OOD](#批量测试-ood) · [参数](#调整推理和执行步数) · [结果](#查看结果) · [排查问题](#排查问题)

## 快速开始

首次使用请先按[安装说明](README.md)准备策略环境、需要的模型权重、场景和仿真包。已有工作站可以复用这些文件。若旧策略终端仍显示 `READY`，在该终端按 **Ctrl+C**，等命令行提示符回来。单终端运行时无需另开策略服务。

~~~bash
cd ~/southeast-university-project/ssd-vla
git pull --ff-only
./deploy.sh list
~~~

如果安装在其他位置，将第一行改成包含 `deploy.sh` 的目录。只在更新代码时执行 `git pull`。

**第一次试自己的指令**，可以从 Comb10 的杯子与滑门柜开始。

~~~bash
./deploy.sh run -t 10 --ood open -p
~~~

看到输入提示后，输入一行文字，例如 `Open the cabinet.`，按回车。此时无需加引号。程序随机选一个已有初态，执行到步数上限，最后打印视频路径。打开本次输出目录的 `README.md` 查看每场视频和指令。

| 想做的事 | 在仓库根目录执行 |
| --- | --- |
| 看支持的模型、ID 和 OOD 条件名 | `./deploy.sh list` |
| 选一个模型跑固定的 ID 演示 | `./deploy.sh run`，输入 1–10 |
| 跑全部 ID 条件，每个条件 25 场 | `./deploy.sh run --all --id -n 25 -c 2` |
| 跑全部 OOD 条件，每个条件 25 场 | `./deploy.sh run --all --ood -n 25 -c 2` |
| 用 Comb06 的预设指令测左侧架子 | `./deploy.sh run -t 6 --ood left_shelf` |
| 在相同场景里改指令，观察行为 | `./deploy.sh run -t 6 --ood left_shelf --index 0 -p` |
| 检查准备跑哪些场次，不加载模型 | `./deploy.sh run -t 6 --ood -n 2 --dry-run` |
| 查看全部选项 | `./deploy.sh run --help` |

## 自定义指令

~~~bash
./deploy.sh run --model 10 --ood open --prompt 'Slide the cabinet door open.' -n 5 --seed 42
~~~

| 参数 | 这条命令的含义 |
| --- | --- |
| `--model 10` | 加载 Comb10 的 step10000 权重。也可写 `-t 10` 或 `--task comb10` |
| `--ood open` | 使用 Comb10 的开柜条件，场景中有杯子和滑门柜。条件名从[场景表](#ood-场景表)选取 |
| `--prompt '…'` | 把引号中的文字作为任务指令，每次重新观测后都使用它。可简写为 `-p` |
| `-n 5` | 为每个条件、每条指令各选 5 个初态，每次都从初态重新启动仿真 |
| `--seed 42` | 固定抽样顺序，便于以后换一句话再测相同的初态 |

可以输入中文或英文。文本按原文交给模型，不做翻译或目标推断。发布的预设指令为英文，其他语言的表现需要单独验证。命令中有空格时请给整句加引号。句子含引号、美元符号等特殊字符时，用单独的 `-p` 进入输入提示最方便。

### 什么时候开启评分

| 目的 | 参数 | 停止条件 | 结果 |
| --- | --- | --- | --- |
| 测试发布时指定的任务 | 不传 `-p` | 原目标达成或达到步数上限 | 成功或失败 |
| 自由探索，可能改变目标 | `-p '…'` | 达到步数上限 | 未评分，保留视频和动作 |
| 同一个目标，换一种说法 | `-p '…' --score-scene` | 原目标达成或达到步数上限 | 按原场景判据统计成功率 |

**只有目标一致时才加 `--score-scene`。** 例如在 `open` 场景中输入“把杯子叠起来”可以观察模型会做什么。若开启评分，系统仍然检查柜门是否打开。要给叠杯动作打分，请选 `--ood stack`。指令无法增加物体、修改场景布局或创建新的评分规则。

有些场景的目标随初态改变。例如 Comb07 的预设抽屉方向可能是左，也可能是右。以下两条命令先核对第 0 场的原指令，再用相同初态测一个同义改写。

~~~bash
./deploy.sh run -t 7 --ood position --index 0 --dry-run
./deploy.sh run -t 7 --ood position --index 0 -p 'Open the left drawer.' --score-scene
~~~

### 随机抽样和复现

- 自定义指令默认在已发布初态中随机抽取，同一条件内不重复。省略 `-n` 时每条指令、每个条件各跑 1 场。预设指令默认按发布顺序取前 N 场。
- 两种模式都可以用 `--seed 42` 固定抽样。相同模型、条件、抽样种子和场数会选中同一批初态。它只控制场景选择，不保证模型输出或渲染逐帧相同。
- `--index 5` 指定第 5 号初态，编号从 0 开始。它只允许每条指令、每个条件各跑 1 场，不能和 `--seed` 合用。使用报告中“场景”列的编号，勿把“种子”列的数值填入 `--index`。
- `--dry-run` 检查所选场景的初态记录，涉及 Comb03 的 `knife_to_bowl` 或 `exclude_blue` 时还会校验 9 个餐刀文件。随后显示总场数、抽样种子、原指令和实际指令。它不会检查模型权重、启动仿真或占用显存。想按预览原样执行，请在两次命令中使用相同的 `--seed` 或 `--index`。

## 对比多条指令

**比较不同目标。** 下面让 Comb06 在同一双架布局中分别接收左、右两条指令。两条指令各跑 3 场，总计 6 场，每对从相同初态开始。左右以机器人视角为准。

~~~bash
./deploy.sh run -t 6 --ood left_shelf -n 3 --seed 42 \
  -p 'Put the plate on the upper surface of the left shelf.' \
  -p 'Put the plate on the upper surface of the right shelf.'
~~~

这里保持自由观察。若要分别给左、右目标打分，使用下面两条命令。两个条件共用配对初态，抽样种子和场数保持一致。

~~~bash
./deploy.sh run -t 6 --ood left_shelf -n 3 --seed 42 -p 'Place the plate on the left upper shelf.' --score-scene
./deploy.sh run -t 6 --ood right_shelf -n 3 --seed 42 -p 'Place the plate on the right upper shelf.' --score-scene
~~~

**比较同一目标的多种说法。** 仓库附有[三条开柜指令](../examples/comb10_open_prompts.txt)。先预览，再执行。三条指令各跑 5 场，总共 15 场，模型只加载一次。报告按 P01、P02、P03 分别统计。

~~~bash
./deploy.sh run -t 10 --ood open --prompt-file examples/comb10_open_prompts.txt -n 5 --seed 42 --score-scene --dry-run
./deploy.sh run -t 10 --ood open --prompt-file examples/comb10_open_prompts.txt -n 5 --seed 42 --score-scene
~~~

自己的指令文件用 UTF-8 纯文本，每个非空行一条指令，不加引号、编号或注释。文件路径相对于仓库根目录，也可使用绝对路径。`--prompt-file` 和 `-p` 二选一。若只想手动输入两条指令，可写 `-p -p`，程序会提示输入两次。

**运行前先算总场数。** 总场数等于所选条件数 × 指令条数 × `-n`。省略 `--ood` 后的条件名时，所有自定义指令都会在该模型的每个 OOD 条件上运行。Comb10 的 `stack` 和 `open` 共用物理初态，自由观察时只选其中一个就能避免重复跑相同指令。

## 批量测试 ID

`--id` 使用发布时的 ID 场景、原指令和对应成功判据。`-n` 指**每个条件的场数**，省略时每个条件跑 1 场。全量 ID 有 22 个条件，`-n 25` 共 550 场。同样参数下 OOD 有 20 个条件，共 500 场。两种评测分开执行，分别生成报告。

~~~bash
./deploy.sh run --all --id -n 25 -c 2              # 10 个模型，550 场
./deploy.sh run -t 3 --id -n 25                    # Comb03 的 3 个条件，75 场
./deploy.sh run -t 3 --id knife_to_bowl -n 25      # 只测餐刀入碗，25 场
./deploy.sh run -t 3 --id knife_to_bowl --index 2  # 只重跑编号 2
~~~

按需选择一条命令。加 `--dry-run` 可以先查看场数和原指令。预设顺序从编号 0 开始，指定 `--seed 42` 可复现随机抽样。Comb01–09 各条件支持 0–24，单独选择 Comb10 时支持 0–99。`--id all` 与 `--id` 等效。只写 `./deploy.sh run --all` 仍是每个模型演示 1 场，共 10 场。

| 模型 | `--id` 后可指定的条件 | 各 25 场合计 |
| --- | --- | ---: |
| Comb01 | `cup_bowl`、`cup_plate` 把杯子放上架，`bowl_plate` 把碗放上架 | 75 |
| Comb02 | `cola_bottle` 拿起可乐瓶，`plate` 拿起盘子 | 50 |
| Comb03 | `spoon_to_holder` 勺子入筒，`spoon_to_bowl` 勺子入碗，`knife_to_bowl` 餐刀入碗 | 75 |
| Comb04 | `pick_bottle` 拿起单个瓶子，初态为瓶子在桌上或盘上 | 25 |
| Comb05 | `bowl_left`、`bowl_right` 将碗叠到左碗或右碗，`plate_left` 将盘子叠到左盘 | 75 |
| Comb06 | `bowl_shelf` 碗上架，`cup_tray` 杯子放到餐盘，`cup_shelf` 杯子上架 | 75 |
| Comb07 | `color` 按颜色开抽屉 | 25 |
| Comb08 | `bin` 开垃圾桶，`drawer` 开抽屉 | 50 |
| Comb09 | `mug` 拿起带把杯，`bottle` 拿起瓶子，场景中只有一个物体 | 50 |
| Comb10 | `stack` 叠杯，`open` 开柜，`both` 两个条件都跑 | 50 |

**同名条件要看评测类型。** 例如 Comb01 的 `--id cup_bowl` 要把杯子放上架，`--ood cup_bowl` 在相同布局中要求把碗放上架。`--id` 与 `--ood` 互斥。要替换指令，请用[自定义 OOD 测试](#自定义指令)。

## OOD 场景表

选定模型后，将表中的英文条件名写在 `--ood` 后。最后一列按预设指令计算。固定 ID 演示使用 `./deploy.sh run -t 编号`，无需加 `--ood`。

| 模型 | 默认 ID 演示 | OOD 条件与原评分目标 | 全条件各 25 场 |
| --- | --- | --- | ---: |
| Comb01 | 杯子放上架 | `cup_bowl` 杯碗中放碗上架，`cup_plate` 杯盘中放盘上架，`bowl_plate` 碗盘中放盘上架 | 75 |
| Comb02 | 拿起可乐瓶 | `drinking` 从瓶子和盘子中拿起饮用容器 | 25 |
| Comb03 | 勺子放入收纳筒 | `exclude_blue` 避开蓝碗，把餐刀放入宽筒，`fork` 将叉子放入原收纳筒 | 50 |
| Comb04 | 拿起盘上的瓶子 | `on_plate` 从两个瓶子中拿起盘上那个 | 25 |
| Comb05 | 把碗叠到左碗上 | `right_plate` 把盘子叠到右盘上，另记是否选对右盘 | 25 |
| Comb06 | 将碗放上架子 | `bowl_tray` 碗放托盘，`plate_tray` 盘放托盘，`cup_rack` 杯放架子，`bowl_rack` 碗放架子，`left_shelf` / `right_shelf` 盘放左架 / 右架上层，`ivory_rack` 盘放象牙色架 | 175 |
| Comb07 | 打开红色抽屉 | `position` 按当场指定的方位开抽屉 | 25 |
| Comb08 | 打开垃圾桶 | `disposal` 在垃圾桶和抽屉中按用途选择并打开垃圾桶 | 25 |
| Comb09 | 拿起带把杯子 | `mug_handle` 从杯与瓶中选带把杯，用同侧手臂拿起 | 25 |
| Comb10 | 把杯子叠进另一只杯子 | `stack` 叠杯，`open` 开柜，`both` 两个条件都跑 | 50 |

Comb01–09 每个条件支持编号 0–24，Comb10 支持 0–99。全模型一起运行时，每个条件最多 25 场。不同条件可能使用相同场景种子，核对结果时请同时看模型、条件、场景编号和指令。

## 批量测试 OOD

**旧版提示缺少餐刀包时**，在仓库根目录执行下面两行。Comb03 的 `knife_to_bowl` 和 `exclude_blue` 共用的外观模型和 8 个碰撞网格已[随 Git 提供](../simulation/workstation/comb03-knife/NOTICE.md)，无需另传压缩包或重装环境。

~~~bash
git pull --ff-only
./deploy.sh run -t 3 --ood exclude_blue --dry-run
~~~

看到 `餐刀文件校验通过（9/9）` 后即可重跑原命令。正式运行也会自动校验，可以跳过预览。全量测试需要提前[准备十个模型的权重和共用仿真包](README.md#准备单终端仿真)。

以下命令按需选一条。建议先用每条件 1 场检查安装和输出，再开始长批次。

~~~bash
./deploy.sh run --all --ood -n 1             # 十个模型，20 场
./deploy.sh run --all --ood -n 25 -c 2       # 十个模型，500 场
./deploy.sh run -t 6 --ood -n 25             # 七个条件，175 场
./deploy.sh run -t 6 --ood left_shelf -n 25  # 仅左侧架子，25 场
./deploy.sh run -t 10 --ood both -n 25       # 叠杯和开柜各 25 场
~~~

`--ood all` 与 `--ood` 等效。`./deploy.sh run --all` 会依次运行十个固定 ID 演示。菜单和旧版的 `bash deploy.sh 5`、`menu`、`all` 入口仍可用。

## 调整推理和执行步数

~~~bash
./deploy.sh run -t 5 --ood right_plate -c 10 -e 8 -m 150
~~~

每次读取头部和两路手腕图像、双臂状态及任务指令后，模型做 10 轮推理，给出 25 步动作。仿真器最多执行前 8 步，丢弃剩余动作，重新观测后再预测。若执行满 150 步，共预测 19 次，最后一次执行 6 步。控制频率为 25 Hz，150 步对应约 6 秒仿真时间。实际等待时间还包括加载、推理与渲染。

| 参数 | 作用 | 默认值与范围 |
| --- | --- | --- |
| `-c` / `--calls` / `--inference-steps` | 每次预测的前向轮数 | 默认 2，可选 1–250 |
| `-e` / `--exec-steps` / `--exec` | 重新观测前最多执行的动作数 | 默认 25，可选 1–25 |
| `-m` / `--max-steps` | 单场控制步数上限 | 正整数。Comb01、02、04 默认 1000，Comb03 OOD 默认 800，其余默认 600 |
| `--step` | 选择权重训练步数 | 默认 10000，Comb08 和 Comb10 另有 5000，需已下载对应权重 |
| `--port` | 本机策略端口 | 默认 8988，可选 1–65535 |

例如 `./deploy.sh run -t 10 --ood both -n 25 --step 5000 -c 10` 用补充权重测试两条预设指令。比较不同指令时请保持权重、推理轮数、执行步数和场景一致。

## 查看结果

每次运行都会新建 `outputs/workstation/<时间戳>/`。先打开该目录下的 **README.md**，按模型、条件和指令编号找到对应视频。可在运行中查看，程序会逐场更新。设置过 `SSD_VLA_RUNS` 时，以终端打印的实际路径为准。

| 文件 | 用途 |
| --- | --- |
| `README.md` | 逐场视频和记录链接、场景编号、实际指令、步数及分组汇总 |
| `plan.json` | 批次类型 `split`（ID 或 OOD）、各模型条件、抽样种子、实际编号列表、指令和评分设置 |
| `head.mp4` | 单场头部相机录像。自定义指令按 `prompt-01/`、`prompt-02/` 分目录保存 |
| `receipt.json` | 单场参数和结果。自定义测试还保存 `prompt`、`original_prompt`、`prompt_id` 和 `scored` |
| `actions.jsonl` | 逐次请求和完整动作预测。实际执行步数以轨迹与记录为准 |

- **已评分**时，`success` 为 `true` 或 `false`。达标后提前停止。Comb05 按条件分别统计叠放成功率和选对目标容器的比例。
- **未评分**时，`scored` 为 `false`，`success` 为 `null`。只统计完成场数，需查看视频判断是否符合新指令。
- **未完成**表示发生中断或异常。只有已完成并通过校验的场次进入统计。按 Ctrl+C 可停止本批次，重跑会新建目录。用 `--index` 单独重跑某个编号。
- 指令会以明文保存在本机计划、报告和动作记录中。对外分享结果前，请检查其中是否包含内部信息。复制整份报告时保留子目录，固定 ID 演示的顶层 MP4 是符号链接，单独复制时可用 `cp -L`。

## 排查问题

| 现象 | 建议操作 |
| --- | --- |
| 选项无法识别 | 确认在仓库根目录执行过 `git pull --ff-only`，命令以 `./deploy.sh run` 开始。自定义指令需配合 `--ood` |
| 场次数量比预期多 | 检查 `--id` 或 `--ood` 后是否省略了条件名。用具体条件名限定场景，并加 `--dry-run` 核对总数 |
| 找不到指令文件 | 核对 UTF-8 编码、文件名和路径。可改用绝对路径，或用 `-p` 手动输入 |
| 端口占用、显存不足 | 先关闭自己之前手动启动的策略服务，等原进程退出。单卡一次只跑一个批次 |
| 提示缺少 `comb03-knife.tar.gz` | 按[批量测试说明](#批量测试-ood)更新仓库。旧版在加载第一个模型前就会退出，可以直接重跑原命令 |
| 更新后仍提示餐刀文件校验失败 | 运行 `git status --short -- simulation/workstation/comb03-knife` 查看本地改动。确认无需保留这些改动后，用 `git restore --source=HEAD --worktree -- simulation/workstation/comb03-knife` 恢复文件，再执行上面的预览命令 |
| 预检失败 | 查看本次目录的 `preflight.log`，确认所选模型、权重步数、仿真包和场景已准备好。若提示无法读取餐刀校验清单，检查场景目录中的 `SSD-VLA-RoboTwin/sources.json` |
| 运行中断、视频缺失 | 查看 `combNN-policy.log` 和终端给出的 `*-sim.log`。自定义仿真日志在对应的 `prompt-NN/` 目录 |

## 测试范围

工作站进行真实模型闭环仿真。持物场景恢复到交接位姿后，先做 125 个物理步的自由夹持检查。仿真过程不读取专家后续动作。Comb01–09 使用本地 Pinocchio 逆运动学，评分时逐物理步检查[成功条件](../simulation/workstation/success.py)。Comb10 复用配对初态和原判据。工作站控制器与完整基准的原生控制器存在差异。自定义指令结果请与预设评测分开保存和比较，详见[评测范围](../docs/evaluation_scope.md)。

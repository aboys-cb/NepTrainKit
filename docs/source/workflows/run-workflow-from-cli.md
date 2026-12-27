# 命令行与脚本自动化

如果不方便开图形界面（例如在 Linux 计算节点、Slurm 作业或批处理脚本里），可以直接用
`nepkit` 的子命令运行工作流、检查训练集和查询卡片参数；直接输入不带子命令的 `nepkit`
（或带一个已存在的路径参数）仍然照常打开桌面软件，运行 `nepkit --help` 可查看全部命令。

| 子命令 | 用来做什么 |
| --- | --- |
| `nepkit workflow` | 预览、校验、内存试跑并执行「构建数据集」导出的 JSON 工作流 |
| `nepkit audit` | 在终端运行训练集评估，输出面向人工阅读的摘要或脱敏 JSON，并支持门禁退出码 |
| `nepkit cards` | 按类别查看全部可用卡片，或查看指定卡片的参数默认值与约束 |
| `nepkit mcp` | 启动本地只读 MCP 服务（6 个只读工具），供 AI 客户端调用（详见 [用 Agent Skills 和本地 MCP 协作](ai-and-mcp.md)） |

## 校验和运行工作流（`nepkit workflow`）

在「构建数据集」页把工作流导出为 JSON 后，可以不开图形界面直接复现整条流程。适合批量重跑、
写进流水线、或者在服务器上生成训练集。

### 前提

工作流必须是当前版本导出的 JSON，也就是每张卡片带有 `params` 对象。旧版本导出的扁平格式
（参数直接写在卡片顶层）不支持命令行读取，需要先在界面里打开并重新导出一次。遇到这种文件时
命令行会明确报错，不会静默按默认值运行。

## 先看会做什么

执行前建议先 `preview`。它只解析 JSON，不产生任何结构，并以树形层级显示各阶段、预计产出规模
以及组合爆炸风险预警：

```bash
nepkit workflow preview flow.json
nepkit workflow preview flow.json -i input.xyz
nepkit workflow preview flow.json -i input.xyz --json
```

如果工作流是生成型的（例如原型构建卡），`input` 会显示 `not required`，此时 `run` 不需要 `-i`。

### 先做严格校验与内存试跑

如果是自己手改过 JSON，或者拿到了别人（包括 AI）生成的工作流，可以先跑一次 `validate`
检查 schema 版本、卡片类名、所有参数以及预估规模是否合理，再用 `--dry-run` 在首帧种子结构上
做有界内存试跑（不写磁盘，并检查最短原子间距）：

```bash
nepkit workflow validate flow.json
nepkit workflow validate flow.json --json
nepkit workflow run flow.json -i input.xyz --dry-run
```

校验通过返回 `0`，参数缺失或格式不对会逐项指出并按非零状态退出。

## 执行并导出

```bash
nepkit workflow run flow.json -i input.xyz -o output.xyz
nepkit workflow run flow.json -i input.xyz -o output.xyz --json
```

默认导出最终结果（`--scope final`）；需要导出所有中间阶段时传 `--scope all`，需要按分支分别
写出文件时对未合并的 `WorkflowFork` 使用 `--output-dir DIR`。

按需只导出某张卡片或某个阶段的结果，用 `--card` 或 `--stage` 指定，可以重复多次：

```bash
nepkit workflow run flow.json -i input.xyz -o only_supercell.xyz --card SuperCellCard
nepkit workflow run flow.json -i input.xyz -o two_stages.xyz \
    --card SuperCellCard --card PerturbCard
```

卡片类名就是 JSON 里的 `class` 字段，和界面中卡片对应的类一致。

输出格式为 extxyz，与界面导出保持一致。`-q` 只打印错误，`--json` 输出机器可读的执行摘要，
适合放进脚本。

## 输出分两路

结果摘要走标准输出，阶段进度和错误走标准错误，脚本可以直接分开读：

```text
Workflow Complete (0.09s)

  #  Card             In  Out   Time
  -  ---------------  --  ---  -----
  1  SuperCellCard     1    1  0.01s
  2  CellStrainCard    1   23  0.08s

Summary
  input   : 1 structure
  output  : 23 structures (scope: final)
  written : out.xyz (14.2 KB)
```

终端纯文本输出始终保持 ASCII 安全，在 Windows 中文终端（cp936）里不会乱码；需要脚本解析时
优先使用 `--json`。

默认情况下标准错误只打印阶段进度与错误信息，不会混入库内部的调试日志——即使界面里把日志级别
设成了「调试」也一样，因为命令行不以界面设置为准。

需要看库内部的诊断信息（例如某张卡的内部耗时）时加 `-v`：

```bash
nepkit workflow run flow.json -i input.xyz -o out.xyz -v
```

## 退出码

| 退出码 | 含义 |
| --- | --- |
| `0` | 成功 |
| `2` | JSON 无法读取、卡片类未知、输入文件不存在，或某张卡片执行失败 |

任何一张卡片失败都会立即中止整条流程，并在错误信息里指明是哪张卡，不会输出半成品结果。

## 在 Python 脚本里调用

界面和命令行的能力，脚本里都能用。三个入口按需要选一个：

| 用途 | 入口 |
| --- | --- |
| 一次跑完，拿到结果 | `run_workflow(payload, structures)` |
| 先看计划、再决定是否执行 | `load_workflow(payload)` 返回的 `WorkflowRun` |
| 同一份流程反复跑 | 复用一个 `WorkflowRun`，省去重复解析 |

`payload` 可以是 JSON 文件路径、JSON 文本，或已经解析好的 dict。

### 最小例子

```python
from ase.io import read
from NepTrainKit.core.workflow import run_workflow
from NepTrainKit.core.magnetism import prepare_magnetic_extxyz_export
from ase.io import write

# 读入结构，执行整条流程，取最后一级结果
structures = read("input.xyz", index=":")
result = run_workflow("flow.json", structures)
final = result.final()

print(len(final), "structures")
write("out.xyz", [prepare_magnetic_extxyz_export(a) for a in final], format="extxyz")
```

`run_workflow` 只负责计算，**不写文件**。要保存时自己写，这样结果可以直接交给后续处理，不必
先落盘再读回来。写 extxyz 时用 `prepare_magnetic_extxyz_export` 包装一下，磁矩信息才会正确
写成 extxyz 的标准字段，和界面导出的文件一致。

### 先看计划再执行

```python
from NepTrainKit.core.workflow import load_workflow

run = load_workflow("flow.json")

# 每一步：序号、卡片类名、显示名、类型（structure / dataset / generator / group / fork）
for stage in run.preview():
    print(stage.index, stage.card_class, stage.kind)

if run.requires_input():
    print("这条流程需要输入结构")
```

`preview()` 只解析 JSON，不执行任何卡片。生成型流程（例如原型构建卡）的 `requires_input()`
是 `False`，`run()` 时可以不传结构。

### 按卡片取结果

`WorkflowResult` 保留每一级的输出，不是只有最后一级：

未显式合并的永久分叉必须是流程的最后一个节点，其 `result.final()` 为空，因为它没有共同输出。各分支结果仍可按执行序号通过 `result.outputs(index=...)` 读取；需要连接共享下游时，先在分叉中启用 Merge。分叉内各分支接收同一输入，分支内部按卡片次序传递结果。

```python
result = run.run(read("input.xyz", index=":"))

result.all()                      # 全部卡片输出拼接在一起（等同命令行默认导出）
result.final()                     # 最后一级

result.outputs("SuperCellCard")    # 按卡片类名
result.outputs(index=2)            # 按执行序号，从 1 开始

# 遍历每一级，看清楚数据怎么扩增的
for output in result.card_outputs:
    print(output.index, output.card_class, output.input_count, "->", len(output))
```

指定了不存在的卡片或序号时抛 `WorkflowError`，错误信息里会列出所有可用的级别。

### 只导出某张卡

想复现 `--card` 的效果，取那一级的结果自己写：

```python
from ase.io import write

structures = read("input.xyz", index=":")
result = run_workflow("flow.json", structures)

write("only_supercell.xyz", result.outputs("SuperCellCard"), format="extxyz")
```

### 批量重跑

复用同一个 `run` 对象，避免每次都重新解析 JSON：

```python
run = load_workflow("flow.json")

for path in ("a.xyz", "b.xyz", "c.xyz"):
    structures = read(path, index=":")
    print(path, len(run.run(structures).final()))
```

`run.run()` 每次调用都是独立的，不会累积上一次的结果。

### 在自己的脚本里处理错误

`WorkflowError` 覆盖 JSON 格式、未知卡片、取不到结果这几类问题；某张卡执行失败时抛的是
`CardOperationError` 子类（例如模型文件不存在是 `FileNotFoundError`）。要一次抓住所有情况：

```python
from NepTrainKit.core.workflow import WorkflowError, load_workflow
from NepTrainKit.core.cards.errors import CardOperationError

try:
    result = load_workflow("flow.json").run(read("input.xyz", index=":"))
except (WorkflowError, CardOperationError) as exc:
    print("workflow failed:", exc)
```

## 与界面执行的差别

命令行复现的是同一套卡片逻辑，但以下几点不同：

- **不读取软件设置**。界面里的「排序原子」等全局开关不会影响命令行结果。
- **不写运行状态**。工作流库只保存配置，命令行同样不产生 `run_outcome` 之类的运行记录。
- **失败即中止**，与界面一致；不会跳过错过的卡片继续执行。

如果命令行结果和界面不一致，先确认两边用的是同一个导出的 JSON，并检查是否依赖了界面里的
全局设置。

## 换机器运行时的模型路径

模型路径分两种情况，行为不同。

**软件自带的模型（`nep89`）是可移植的。** 导出时不会写死某台机器上的绝对路径，而是写成标记
`bundled:nep89`：

```text
"params": { "nep_path": "bundled:nep89", ... }
```

运行时会解析成当前机器上真实的模型文件，所以在别的机器、别的安装位置或换了 Python 环境都能
直接跑。界面上显示的仍然是完整路径，标记只存在于数据里。

**你自己选的模型文件保留绝对路径。** 这类文件只存在于你指定的位置，软件无法替你在别的机器上
找到它，所以原样记录：

```text
"params": { "nep_path": "/opt/models/my_custom.nep", ... }
```

换机器运行这类工作流时，需要把 `nep_path` 改成目标机器上的真实路径。路径不存在时命令行会明确
报出找不到的文件：

```
error: NEP file does not exist: /opt/models/my_custom.nep
```

旧版本导出的 JSON 里 `nep_path` 是绝对路径，这类文件仍然可以正常加载；如果你希望它在其他机器
上也能用，把它改成 `bundled:nep89` 即可。

需要知道当前机器上自带模型的真实路径时：

```bash
python -c "from NepTrainKit.paths import get_bundled_nep89_path; print(get_bundled_nep89_path())"
```

## 命令行训练集评估（`nepkit audit`）

不用打开桌面界面，就可以直接对一份 EXTXYZ/XYZ 训练集跑健康体检、组分、结构相、化学短程序
和磁序检查：

```bash
nepkit audit train.xyz
nepkit audit train.xyz --model nep.txt --json -o audit_summary.json
nepkit audit train.xyz --fail-on blocker
```

默认文本输出优先展示总体结论（`READY` / `REVIEW RECOMMENDED` / `ACTION REQUIRED`）、标签覆盖率
以及各问题对应的样例帧编号；加 `-v` 可展开完整维度状态与详细说明。

默认输出会自动去掉本机文件路径，方便直接发给合作者或放进工单；如果需要保留原始路径，加上
`--include-paths`。只关心基础体检、不想跑相或磁分类时，可加 `--no-phase` 或
`--no-magnetism`。需要在脚本里按质量门禁中断流程时，传入 `--fail-on blocker` 或
`--fail-on review`（命中时返回退出码 `1`，输入/IO 错误返回 `2`）。

## 查询卡片与参数目录（`nepkit cards`）

写自动化脚本或手改工作流 JSON 时，可以用 `nepkit cards` 按类别浏览卡片，或查看指定卡片的参数
默认值与约束：

```bash
nepkit cards
nepkit cards --kind generator
nepkit cards --card SuperCellCard PerturbCard
nepkit cards --card SuperCellCard PerturbCard --json
```

# 用 Agent Skills 和本地 MCP 协作

NepTrainKit 不要求你购买或绑定某一家 AI 服务，也不在后台替你调用云端接口。如果你平时已经
在使用 AI 编程助手或支持 MCP 的客户端，可以通过下面两种方式和 NepTrainKit 配合：

- **Agent Skills + `nepkit` 无界面命令行**：使用仓库内置的 4 个研究者 Agent Skills（`skills/nepkit-*`）配合 `nepkit` 子命令，直接完成工作流起草校验、数据集审计、多模型验证和主动学习闭环。
- **本地只读 MCP 服务（`nepkit mcp`）**：通过 6 个严格只读的本地工具，让支持 MCP 的客户端直接查询种子结构、审计摘要、卡片目录、工作流校验、内存试跑结果和缓存验证成绩单。

```{contents} 本页目录
:local:
:depth: 2
```

## 方式一：Agent Skills + `nepkit` 无界面命令行

仓库的 `skills/` 目录下提供 4 个面向日常建模与科研流程的 Agent Skills（开发者新增或维护
内置卡片时，请继续参考独立的 `skills/make-dataset-card-dev` 及 [自定义卡片开发](../module/custom-card-development.md)）：

| Skill 路径 | 适用场景与核心能力 |
| --- | --- |
| `skills/nepkit-make-dataset` | 结合 `nepkit cards` 与 `nepkit workflow`，设计、校验、内存试跑并执行可直接导入的 `workflow_schema: 2` 构建数据集工作流 |
| `skills/nepkit-dataset-audit` | 运行 `nepkit audit` 诊断训练集完整性、晶相、磁序与分壳层短程序（SRO），生成适用于 `NEP 数据集查看` 的快速筛选表达式与补数据配方 |
| `skills/nepkit-model-validation` | 通过桌面端模型验证页、`ValidationService` 与只读 MCP `validation_scorecard` 对比多版 `nep.txt`，涵盖 E/F/V/MF 精度、EOS/mEOS、参考响应和四态交换诊断 |
| `skills/nepkit-active-learning` | 串联端到端主动学习闭环，整合训练集评估、多模型验证、定向候选结构生成（包含相对现有 `train.xyz` 的热启动 FPS）和训练前质量门禁 |

### 安装或软链接到你的 AI 编程助手

将仓库中的 `skills/nepkit-*` 软链接或复制到助手读取的全局技能目录即可启用。对于同时支持
通用 Agent Skills 目录的工具（如 Antigravity（`agy`）、Codex、Cursor 等），推荐链接到
`~/.agents/skills/`；如果客户端使用独立目录（如 Codex 的 `~/.codex/skills/` 或 Claude Code
的 `~/.claude/skills/`），把目标路径替换成对应目录即可：

```bash
# 通用 Agent Skills 目录（Antigravity / Codex / Cursor 等）
mkdir -p ~/.agents/skills
for skill_dir in /path/to/NepTrainKit/skills/nepkit-*; do
  ln -sfn "$skill_dir" ~/.agents/skills/"$(basename "$skill_dir")"
done

# 如使用工具专属目录，可按需链接到 ~/.codex/skills/ 或 ~/.claude/skills/
# mkdir -p ~/.claude/skills
# for skill_dir in /path/to/NepTrainKit/skills/nepkit-*; do
#   ln -sfn "$skill_dir" ~/.claude/skills/"$(basename "$skill_dir")"
# done
```

在 Windows 上或不希望依赖源码仓库路径时，也可以把上述 `ln -sfn` 替换为直接复制整个目录
（例如 `cp -R`）。配置好以后，只要当前环境里能运行 `nepkit` 命令，AI 助手就会按对应 Skill
的规范自动调用 `nepkit cards`、`nepkit workflow` 和 `nepkit audit`。

### 将校验通过的工作流 JSON 导入「构建数据集」

当 AI 助手生成 `workflow_schema: 2` 工作流 JSON 并通过 `nepkit workflow validate`（以及
单帧试跑检查）后，你可以直接用 `nepkit workflow run` 在命令行运行，也可以把同一份 JSON
导回桌面端「构建数据集」继续微调：

1. **打开工作流文件（整体替换工作区）**：在 `构建数据集` 页面点击顶部 `打开（Load）→ Import Card Config`，选择生成好的 `.json` 文件。软件会原子校验全部卡片和参数；若任何字段不合法，原有工作区卡片不会被破坏。
2. **粘贴工作流或卡片 JSON（追加到当前工作区）**：复制工作流 JSON、卡片数组或单张卡片 JSON，切换到 `构建数据集` 画布直接按 `Ctrl+V`（或点击 `Load → Paste Card JSON`），即可把卡片追加到工作区末尾。

## 方式二：连接本地只读 MCP 服务（`nepkit mcp`）

如果你希望支持 MCP 的客户端（如 Claude Desktop、Claude Code、Cursor、Codex、Antigravity 等）
通过标准协议直接查询本地种子结构、数据集统计、卡片参数目录、工作流试跑结果和模型验证成绩单，
可以在客户端配置里接入 `nepkit mcp`。

### 6 个本地只读工具

| 工具名 | 作用 |
| --- | --- |
| `audit_dataset` | 无界面运行训练集评估，返回脱敏后的质量、组分、结构相、磁序和分壳层短程序（SRO）摘要 |
| `list_cards` | 返回全部 44 张构建数据集卡片与容器的机器可读目录（支持精简 `detail="summary"` 以及完整的 `Literal` 枚举 `choices`、单位、上下界和前置条件） |
| `validate_workflow` | 严格校验 `workflow_schema: 2` 工作流 JSON 或 Markdown 回复，并给出组合扩增后的结构规模预估 |
| `inspect_seed_structures` | 只读检查 `--allow-root` 范围内的本地种子结构文件，返回化学式、原子数、晶格长度与夹角、周期性边界条件（PBC）、磁矩和分组标签等结构事实 |
| `dry_run_workflow` | 在单帧种子结构上执行有界内存试跑（零磁盘写入），提前捕获依赖具体结构的 `CardOperationError` 并检查最短原子间距 |
| `validation_scorecard` | 只读查询 `--allow-root` 范围内的验证套件、已登记模型和缓存的基准成绩单 |

可以在终端里先查看完整的工具清单与参数 schema：

```bash
nepkit mcp --list-tools
```

### 安全边界

`nepkit mcp` 默认做成**严格只读**：

- 所有工具都不会修改、覆盖或删除你的结构文件（`dry_run_workflow` 也仅在内存中试跑单帧种子结构，零磁盘写入），也不会改动验证数据库或触发耗时的模型重算；
- 只能读取 `--allow-root` 指定目录以内的本地文件（不传该参数时默认只允许当前工作目录），尝试越界访问其他目录会被直接拒绝；
- 返回的审计摘要默认剥离本机绝对路径，减少敏感路径外泄。

### 通用客户端配置示例

在支持 stdio MCP 的客户端配置文件中，把命令指向你的 `nepkit` 可执行文件，并用
`--allow-root` 指定允许读取的工作目录（可重复传多个目录）：

```json
{
  "mcpServers": {
    "neptrainkit": {
      "command": "nepkit",
      "args": [
        "mcp",
        "--allow-root",
        "/path/to/your/workspace"
      ]
    }
  }
}
```

如果客户端运行在独立的环境里、找不到 PATH 中的 `nepkit`，把 `"command"` 换成对应 Conda 或虚拟
环境里的完整路径即可（例如 `/Users/you/miniconda3/envs/nepkit/bin/nepkit`）。

## 使用时的两条提醒

- **先校验和试跑，再批量生成**：AI 建议的参数网格经常比预期更密。无论是导回界面还是执行
  `nepkit workflow run`，都应先查看 `validate_workflow` / `nepkit workflow validate` 给出的
  结构数预估，并用 `dry_run_workflow` 在单帧种子结构上检查最短原子间距和参数冲突，避免意外
  生成几万帧结构。
- **物理判断留给自己**：Agent Skills 和 MCP 可以帮你搭卡片、挑出审计摘要里最显眼的缺口、对
  照验证成绩单，但应变范围是否贴合目标温压条件、异常结构该删还是该留，仍需结合物理背景亲自
  核对。

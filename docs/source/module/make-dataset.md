# 构建数据集（Make Dataset）

`构建数据集` 是候选训练结构的生产台。它把“扩胞、应变、扰动、缺陷、表面、掺杂、磁性设置”
这些操作拆成卡片，让你把一批可信初始结构扩展成候选池。

```{toctree}
:maxdepth: 4
:hidden:

make-dataset-cards/index
make-dataset-cards/recipes
make-dataset-cards/categories/structure-cell
make-dataset-cards/categories/structure
make-dataset-cards/categories/surface
make-dataset-cards/categories/defect-surface
make-dataset-cards/categories/deformation-perturbation
make-dataset-cards/categories/composition-alloy
make-dataset-cards/categories/magnetism
make-dataset-cards/categories/molecule-solvation
make-dataset-cards/categories/filter-sampling
make-dataset-cards/categories/workflow-metadata
```

它的输出通常还不是最终训练集。更稳的路线是：

```text
导入初始结构
-> 用卡片生成候选结构
-> 导出候选池
-> 在 NEP 数据集查看里清洗异常结构
-> 采样后送去 DFT
```

```{image} ../_static/image/generated/make_data_empty.png
:alt: 构建数据集工作区
:class: docs-screenshot
```

## 基本操作顺序

1. 用顶部 `打开` 导入初始结构。
2. 点击 `添加新卡片` 添加生成或筛选卡片。
3. 展开卡片，只设置与当前物理目标直接相关的参数。
4. 勾选要运行的卡片。
5. 点击 `运行`。
6. 在卡片上检查输出数量并导出结果。

不要跳过第一步。多数卡片需要已有结构作为输入；如果你想从晶体原型从零生成结构，
应该使用对应的生成型卡片，并单独检查输出是否符合材料体系。

## 卡片怎么串

最常见的是线性链：

```text
扩胞 → 晶格应变 → 原子扰动
```

每张卡会处理上一张卡的输出。一般原则是：

- 先改晶胞，再改原子坐标。
- 先做确定性结构变换，再做随机扰动。
- 先生成候选池，再做清洗和采样。

如果同一个输入结构要走多条分支，例如一支做表面、一支做空位，可以用 `分支合并`（分支合并）。
组内卡片共享同一输入，输出再汇总。

## 什么时候导出

每张卡运行后都应该先看输出数量。数量符合预期，再导出为中间文件，例如：

```text
candidate_pool.xyz
candidate_pool_clean.xyz
candidate_pool_fps.xyz
```

这样后续发现问题时，可以追溯到底是生成阶段、清洗阶段还是采样阶段引入的。

## 使用工作流库和模板

左侧工作流库分为三类：

- `已保存`：已经命名并保存的工作流。
- `内置`：随软件提供的起始配方，只读。
- `我的模板`：你保存或导入的模板。

双击模板只会打开**未修改的预览**，不会立刻算作新建工作流，也不会触发离开前的未保存提示。首次修改参数、卡片或顺序后，状态才变为“基于该模板”的未保存工作流；需要保留时，点击 `另存为工作流` 另存自己的副本。模板始终不会被改写。

当前内置模板只保留“结构扰动”。它从扩胞开始，将晶格应变和晶格随机扰动放入分支合并，再接原子扰动，适合作为结构采样工作流的起点。鼠标停在模板上会显示输入要求。

工作流和用户模板以独立 JSON 文件保存在用户配置目录的 `workflows/saved` 和 `workflows/templates` 下；它们不存入 `config.sqlite`。内置模板则打包在软件中，不写入用户目录。两类 JSON 都只保存卡片顺序、参数和启停状态，不保存输入结构、运行结果或运行状态。

保存工作流不等于保存生成结构。结构结果仍需从卡片导出。

## 从文档 JSON 直接创建卡片

如果文档里给出的是单张卡片 JSON、卡片数组，或者完整的 `card_config.json`，可以先复制代码块，再回到 `构建数据集` 页面执行 `Load → Paste Card JSON`。

这个入口不会清空当前工作区，只会把剪贴板里的卡片追加到末尾。需要完整替换工作区时，仍然使用 `Load → Import Card Config` 导入保存好的 JSON 文件。

## 导入经命令行、Agent Skills 或 MCP 校验的工作流

如果不确定该组合哪几张卡片，可以先通过仓库自带的 Agent Skills（如 `skills/nepkit-make-dataset`）、`nepkit cards` / `nepkit workflow validate` 命令行，或本地只读 MCP 服务（`nepkit mcp`）起草、校验并试跑 `workflow_schema: 2` 工作流 JSON。确认参数和预估结构规模无误后，回到 `构建数据集` 页面通过 `Load → Import Card Config` 打开 JSON 文件整体载入，或复制 JSON 后直接按 `Ctrl+V`（`Load → Paste Card JSON`）粘贴到当前工作区。详细接入方式见 [用 Agent Skills 和本地 MCP 协作](../workflows/ai-and-mcp.md)。

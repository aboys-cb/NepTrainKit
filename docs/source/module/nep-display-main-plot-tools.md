# 主图区：看图、选择与处理数据

主图区上方的工具栏会随左侧面板宽度自动收放。点击 `⋯` 可以找到收起的工具。
导出描述符时，请使用窗口顶部 `保存` 旁的下拉菜单。

```{toctree}
:maxdepth: 1
:hidden:

nep-main-tool-basic
nep-main-tool-select-index
nep-main-tool-select-range
nep-main-tool-select-lattice
nep-main-tool-max-error
nep-main-tool-sparse-samples
nep-main-tool-nonphysical
nep-main-tool-net-force
nep-main-tool-edit-info
nep-main-tool-export-descriptor
nep-main-tool-energy-shift
nep-main-tool-dft-d3
nep-main-tool-training-audit
nep-main-tool-distributions
```

## 选择工具

| 界面按钮 | 什么时候用 | 参数入口 |
| --- | --- | --- |
| `重置视图` / `平移视图` / `鼠标选择` 等 | 调整主图、圈选、反选、撤销或删除 | [浏览与基础选择](nep-main-tool-basic.md) |
| `按索引选择` | 已知结构编号或切片 | [按索引选择](nep-main-tool-select-index.md) |
| `按范围选择` | 按当前图的 x/y 范围选点 | [按范围选择](nep-main-tool-select-range.md) |
| `按晶格选择` | 按晶格长度和角度筛选 | [按晶格选择](nep-main-tool-select-lattice.md) |
| `查找最大误差点` | 找当前指标误差最大的前 N 个结构 | [查找最大误差点](nep-main-tool-max-error.md) |
| `稀疏采样` | 用 FPS 选择代表结构 | [稀疏采样](nep-main-tool-sparse-samples.md) |
| `查找非物理结构` | 查找近邻距离异常结构 | [查找非物理结构](nep-main-tool-nonphysical.md) |
| `检查净力` | 按净力阈值检查标签 | [检查净力](nep-main-tool-net-force.md) |
| `编辑信息` | 批量增加、删除或重命名 metadata | [编辑信息](nep-main-tool-edit-info.md) |
| 顶部 `保存` → `导出所选结构描述符（N）…` | 将选中结构的描述符保存为文本 | [导出结构描述符](nep-main-tool-export-descriptor.md) |
| `能量基线平移` | 拟合并应用能量基线平移 | [能量基线平移](nep-main-tool-energy-shift.md) |
| `DFT D3` | 增加或移除 DFT-D3 修正 | [DFT-D3 修正](nep-main-tool-dft-d3.md) |
| `训练集评估` | 打开训练集整体质量评估 | [训练集评估](nep-main-tool-training-audit.md) |
| `训练集评估` →「数据分布」 | 查看数值字段分布并反向选结构 | [数据分布](nep-main-tool-distributions.md) |

按钮列与中文界面一致；目录标题采用“中文名称（英文界面按钮）”，切换到英文界面时也能对照。

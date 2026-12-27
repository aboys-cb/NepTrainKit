<div align="center">
<a href="https://github.com/aboys-cb/NepTrainKit">
  <img src="https://raw.githubusercontent.com/aboys-cb/NepTrainKit/master/src/NepTrainKit/src/images/logo.png" width="25%" alt="NepTrainKit 标志">
</a><br>
<a href="https://pypi.org/project/NepTrainKit"><img src="https://img.shields.io/pypi/dm/NepTrainKit?logo=pypi&logoColor=white&color=blue&label=PyPI" alt="PyPI 下载量"></a>
<a href="https://python.org/downloads"><img src="https://img.shields.io/badge/Python-3.10--3.13-blue.svg?logo=python&logoColor=white" alt="Python 版本"></a>
<a href="https://codecov.io/github/aboys-cb/NepTrainKit"><img src="https://codecov.io/github/aboys-cb/NepTrainKit/graph/badge.svg?token=HQ5FMLD91F" alt="Codecov"></a>
<a href="https://github.com/aboys-cb/NepTrainKit/blob/master/LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0--or--later-blue" alt="许可证"></a>
<br><br>
<a href="https://github.com/aboys-cb/NepTrainKit/blob/master/README.md">English</a> | <strong>简体中文</strong>
</div>

# NepTrainKit

NepTrainKit 是一套面向神经演化势（NEP）训练数据准备、评估和模型对比的桌面与命令行工具。DFT 计算和 GPUMD 训练仍在各自软件中完成；NepTrainKit 负责前后最花时间的手工环节——生成候选结构、在送算前挑出坏样本、筛出有代表性的子集、检查训练集覆盖情况，以及把多版训练好的势函数放在同一套基准上对照。

## 主要功能

- **构建数据集（Make Dataset）**：用 44 种可组合卡片生成应变、扰动、缺陷、表面、合金、磁性和溶剂化候选结构，并支持把工作流导出为 JSON 在服务器上无界面重跑。
- **数据集查看与清洗（NEP Dataset Display）**：同步查看能量、力、virial、描述符散点图与三维结构，叠加力/磁矩箭头、剔除异常结构、执行最远点采样（FPS）并导出干净数据。
- **训练集评估（Training Set Audit）**：在训练前先查出重叠原子、非法数值、冲突标签等硬伤，再看精确组分、常见晶体原型、磁序类型以及化学／磁短程序（Warren-Cowley SRO）分布，支持导出可发给合作者的 HTML 报告。
- **模型验证（Model Validation）**：把不同轮次的 `nep.txt` 放在同一批封存参考数据上并排比较 E/F/V/MF 精度、EOS 曲线与残差、参考响应、四态交换扫描等，预测结果按内容哈希缓存复用。
- **项目记录（Projects）**：按材料体系整理多轮迭代的模型版本、数据路径和备注，选中版本即可直接带入模型验证。
- **命令行与 AI 协作**：不用打开图形界面，就能在终端运行 `nepkit workflow`、`nepkit audit`、`nepkit validate` 和 `nepkit cards`；还可将仓库内置的 4 个 Agent Skills（`skills/nepkit-*`）接入 Codex、Claude Code、Antigravity、Cursor 等 AI 编程助手，或启动本地只读 MCP 服务（`nepkit mcp`，6 个只读工具）供支持 MCP 的客户端直接查询结构、审计摘要、卡片目录与验证成绩单，不绑定特定平台，也不会擅自改动你的本地文件。

## 安装

建议在独立的 Python 环境中安装 NepTrainKit。当前版本支持 Python 3.10 到 3.13。

```bash
conda create -n nepkit python=3.10
conda activate nepkit
pip install NepTrainKit
```

安装完成后，可以使用任一命令启动：

```bash
nepkit
# 或
NepTrainKit
```

从 Git 源码开发时，`python -m pip install -e .` 会生成 Qt 资源。如果使用 `PYTHONPATH=src` 直接运行，请先执行 `pyside6-rcc src/NepTrainKit/src.qrc -o src/NepTrainKit/src_rc.py`。

### NEP 计算后端

NepTrainKit 不再把 NEP 计算后端编译进应用程序。执行 `pip install NepTrainKit` 时，会安装独立的 `nep-adapters` 依赖：

| 平台 | 安装的后端 |
| --- | --- |
| macOS / Windows | CPU |
| Linux x86_64 | 同一个 wheel 包含 CPU 和 CUDA |

Linux CUDA 路径需要兼容的 NVIDIA 驱动，但安装 wheel 不要求本机安装 CUDA Toolkit 或 NVCC。源码构建和受支持的 CUDA 架构见 [NEPAdapters 仓库](https://github.com/MagTheoryLab/NEPAdapters)。

启动后，可以在 `Settings → NEP Backend` 中选择 `Auto`、`CPU` 或 `CUDA`。`Auto` 会在 wheel、驱动和模型都支持时使用 CUDA；否则 NepTrainKit 会说明原因并继续使用 CPU。明确选择 `CUDA` 时如果不可用会直接报错，不会静默切换后端。

`设置 → NEP 设置 → NEP 运行时更新` 可以单独检查并安装兼容的 `nep-adapters` 更新，无需更新 NepTrainKit。每次打开软件后还会在后台检查运行时：没有更新或网络检查失败时保持静默，发现新版本时弹出安装提示。pip 安装版把更新后的 wheel 解压到用户配置目录；Windows 独立版放在 `NepTrainKit.exe` 旁的 `runtime/nep-adapters/versions`。新版本通过 SHA256 和独立进程健康检查后才会激活，并在重启程序后生效。

可以用下面的命令确认当前运行时：

```bash
python -c "import nep_adapters as n; print(n.backend_status('cpu')); print(n.backend_status('cuda'))"
```

### Windows 可执行包

如果不想在本地编译，可以从 [GitHub Releases](https://github.com/aboys-cb/NepTrainKit/releases) 下载 `NepTrainKit.windows-x86_64.zip`。该包要求 x86_64 架构的 64 位 Windows。

## 文档与支持

- 用户文档：[neptrainkit.readthedocs.io](https://neptrainkit.readthedocs.io/zh-cn/latest/)
- 更新说明：[GitHub Releases](https://github.com/aboys-cb/NepTrainKit/releases)
- 问题反馈与功能建议：[GitHub Issues](https://github.com/aboys-cb/NepTrainKit/issues)
- 社区交流：[QQ 群链接](https://qm.qq.com/q/wPDQYHMhyg)

第一次使用时，建议先阅读用户文档中的“快速开始”和“候选结构清洗后再进入 DFT”。如果已经知道需要补充哪类结构，可以直接查阅 Make Dataset 卡片手册。

训练用 XYZ 使用 GPUMD 的 virial 约定，九分量按行排列
（`xx xy xz yx yy yz zx zy zz`）。DeePMD NPY 和 Mixed NPY 的写入顺序相同，
张量的两个指标相反。NepTrainKit 导入或导出这两种 DeePMD 数据时自动转置九分量 virial。

## 引用

如果 NepTrainKit 对你的研究有所帮助，请引用：

```bibtex
@article{CHEN2025109859,
title = {NepTrain and NepTrainKit: Automated active learning and visualization toolkit for neuroevolution potentials},
journal = {Computer Physics Communications},
volume = {317},
pages = {109859},
year = {2025},
issn = {0010-4655},
doi = {https://doi.org/10.1016/j.cpc.2025.109859},
url = {https://www.sciencedirect.com/science/article/pii/S0010465525003613},
author = {Chengbing Chen and Yutong Li and Rui Zhao and Zhoulin Liu and Zheyong Fan and Gang Tang and Zhiyong Wang},
}
```

## 许可证和第三方代码

本仓库使用 GNU General Public License v3.0 or later，详见 [LICENSE](./LICENSE)。

NEP 计算由独立依赖 [nep-adapters](https://github.com/MagTheoryLab/NEPAdapters) 提供。NepTrainKit 已不再内置 NEP_CPU 或 GPUMD 后端源码。

本仓库仍需保留的来源说明见 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)。`nep-adapters` 发行包会携带其后端源码对应的许可证和来源说明。

<div align="center">
<a href="https://github.com/aboys-cb/NepTrainKit">
  <img src="https://raw.githubusercontent.com/aboys-cb/NepTrainKit/master/src/NepTrainKit/src/images/logo.png" width="25%" alt="NepTrainKit logo">
</a><br>
<a href="https://pypi.org/project/NepTrainKit"><img src="https://img.shields.io/pypi/dm/NepTrainKit?logo=pypi&logoColor=white&color=blue&label=PyPI" alt="PyPI downloads"></a>
<a href="https://python.org/downloads"><img src="https://img.shields.io/badge/Python-3.10--3.13-blue.svg?logo=python&logoColor=white" alt="Python version"></a>
<a href="https://codecov.io/github/aboys-cb/NepTrainKit"><img src="https://codecov.io/github/aboys-cb/NepTrainKit/graph/badge.svg?token=HQ5FMLD91F" alt="Codecov"></a>
<a href="https://github.com/aboys-cb/NepTrainKit/blob/master/LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0--or--later-blue" alt="License"></a>
<br><br>
<strong>English</strong> | <a href="https://github.com/aboys-cb/NepTrainKit/blob/master/README.zh-CN.md">简体中文</a>
</div>

# NepTrainKit

NepTrainKit is a desktop and command-line toolkit for building, checking, and validating training datasets for neuroevolution potentials (NEPs). DFT calculations and GPUMD training still run in their own tools; NepTrainKit handles the repetitive work around them—creating candidate structures, catching bad samples before they waste compute, picking representative subsets, auditing dataset coverage, and comparing trained models side by side.

## What you can do

- **Make Dataset**: build strained, perturbed, defective, surface, alloy, magnetic, and solvated candidate structures with 44 composable cards, and save workflows as JSON to replay on a cluster.
- **NEP Dataset Display**: inspect energy, force, virial, and descriptor plots alongside 3D structures and vector arrows; filter outliers; run farthest point sampling (FPS); and export clean subsets.
- **Training Set Audit**: catch formatting or label problems before training, and inspect composition, crystal prototypes, magnetic orders, and shell-resolved chemical/magnetic short-range order (SRO), with shareable HTML reports.
- **Model Validation**: compare multiple `nep.txt` versions on the same sealed benchmarks—including E/F/V/MF accuracy, EOS curves and residuals, reference responses, and four-state exchange scans—with hash-verified prediction caching.
- **Projects**: keep track of models, datasets, and notes across active-learning rounds, and send any saved model straight into validation.
- **Headless CLI & AI workflows**: run workflows, dataset audits, card catalogs, and validation suites from the shell (`nepkit workflow`, `nepkit audit`, `nepkit validate`, `nepkit cards`). Pair them with the repository's four Agent Skills (`skills/nepkit-*`) in coding agents (Codex, Claude Code, Antigravity, Cursor, etc.), or attach the local read-only MCP server (`nepkit mcp`, 6 tools) to MCP-capable clients—no vendor lock-in and no silent file edits.

## Installation

We recommend installing NepTrainKit in a dedicated Python environment. Python 3.10 through 3.13 is supported.

```bash
conda create -n nepkit python=3.10
conda activate nepkit
pip install NepTrainKit
```

After installation, launch the application with either command:

```bash
nepkit
# or
NepTrainKit
```

For development from a Git checkout, `python -m pip install -e .` builds the Qt resources. If you run directly with `PYTHONPATH=src`, generate them first with `pyside6-rcc src/NepTrainKit/src.qrc -o src/NepTrainKit/src_rc.py`.

### NEP compute backend

NepTrainKit does not compile the NEP compute backend into the application. `pip` installs the separate `nep-adapters` dependency:

| Platform | Installed backend |
| --- | --- |
| macOS / Windows | CPU |
| Linux x86_64 | CPU and CUDA in one wheel |

The Linux CUDA path requires a compatible NVIDIA driver, but installing the wheel does not require a local CUDA toolkit or NVCC. Source builds and supported CUDA architectures are documented in the [NEPAdapters repository](https://github.com/MagTheoryLab/NEPAdapters).

After launching NepTrainKit, select `Auto`, `CPU`, or `CUDA` under `Settings → NEP Backend`. `Auto` uses CUDA when the installed wheel, driver, and model support it; otherwise NepTrainKit explains why it is continuing on CPU. Explicit `CUDA` requests fail instead of silently changing backend.

`Settings → NEP Settings → NEP runtime updates` can install a compatible `nep-adapters` update without replacing NepTrainKit. NepTrainKit also checks this runtime in the background whenever the app opens; no-update and network-failure cases stay silent, while an available update opens an installation prompt. Pip installations store the managed wheel under the user configuration directory; the Windows standalone build stores it under `runtime/nep-adapters/versions` beside `NepTrainKit.exe`. A wheel is activated only after SHA256 verification and a fresh-process health check, and takes effect after restart.

Confirm the installed runtime with:

```bash
python -c "import nep_adapters as n; print(n.backend_status('cpu')); print(n.backend_status('cuda'))"
```

### Windows package

If you prefer not to compile NepTrainKit locally, download `NepTrainKit.windows-x86_64.zip` from [GitHub Releases](https://github.com/aboys-cb/NepTrainKit/releases). This package requires 64-bit Windows on x86_64 hardware.

## Documentation and support

- User documentation: [neptrainkit.readthedocs.io](https://neptrainkit.readthedocs.io/en/latest/)
- Release notes: [GitHub Releases](https://github.com/aboys-cb/NepTrainKit/releases)
- Bug reports and feature requests: [GitHub Issues](https://github.com/aboys-cb/NepTrainKit/issues)
- Community: [QQ group invitation](https://qm.qq.com/q/wPDQYHMhyg)

If this is your first time using NepTrainKit, begin with **Quickstart** and **Cleaning candidate structures before DFT** in the user documentation. If you already know which class of configurations you need, go directly to the Make Dataset card reference.

Training XYZ uses GPUMD's virial convention and row order
(`xx xy xz yx yy yz zx zy zz`). DeePMD NPY and Mixed NPY use the same
row order with reversed tensor indices. NepTrainKit transposes the
nine-component virial on import and export of both DeePMD layouts.

## Citation

If NepTrainKit contributes to your research, please cite:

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

## License and third-party code

NepTrainKit is licensed under the GNU General Public License v3.0 or later. See [LICENSE](./LICENSE) for details.

NEP computation is provided by the separate [nep-adapters](https://github.com/MagTheoryLab/NEPAdapters) dependency. NepTrainKit no longer vendors the NEP_CPU or GPUMD backend source trees.

See [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) for the remaining attribution in this repository. The `nep-adapters` distribution carries its own backend source notices and licenses.

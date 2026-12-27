开发者文档
==========

这一部分面向需要二次开发、写自定义卡片、排查问题或维护文档的贡献者。普通用户查询界面用法请直接看 :doc:`../module/index`。

文档导航
--------

* :doc:`../module/custom-card-development`：把你手头的结构处理脚本封装成「构建数据集」卡片。
* :doc:`../module/make-dataset-cards/writing-guide`：编写和核对卡片文档、示例与参数说明。
* :doc:`../api/index`：核心模块的 Python API 参考。

代码结构约定
------------

NepTrainKit 把计算和界面清楚地分成两层，方便命令行、脚本和 MCP 在没有图形环境的服务器上直接运行：

* ``src/NepTrainKit/core/``：所有数据结构、读写器、卡片运算、工作流执行、训练集评估（含相／磁／化学短程序）、模型验证库和计算器都在这里。这一层不依赖 Qt 窗口组件，也不应反向导入 ``NepTrainKit.ui``。
* ``src/NepTrainKit/ui/``：桌面界面与绘图组件。大规模散点图和三维结构视图统一使用 VisPy（初始化失败时回退到纯 Qt 只读占位视图）；二维曲线图和分布直方图统一使用纯 Qt ``QPainter`` 绘制。
* ``src/NepTrainKit/cli.py`` 与 ``src/NepTrainKit/mcp_server.py``：命令行子命令和本地只读 MCP 服务，只调用 ``core/``，启动时不加载任何 GUI 模块。
* ``src/NepTrainKit/_native/``：可选的 C++ 加速扩展（如近邻搜索、结构相与短程序统计），在没有编译扩展的环境下有对应的 Python 回退路径。

常用本地检查命令
----------------

提交修改前，建议按改动的范围跑一遍对应检查：

.. code-block:: bash

   # 架构边界与常见回归测试
   PYTHONPATH=src:. QT_QPA_PLATFORM=offscreen pytest tests/test_core_boundaries.py tests/test_gl_probe.py

   # 界面中英文翻译完整性审计
   PYTHONPATH=src QT_QPA_PLATFORM=offscreen python tools/audit_translations.py --check --require-reviewed

   # 卡片文档与代码注册一致性检查
   PYTHONPATH=src python tools/docs/audit_card_docs.py

   # 更新英文文档词条并构建中／英双语 Sphinx 文档（零警告检查）
   PYTHONPATH=src python tools/docs/i18n.py update
   PYTHONPATH=src python tools/docs/i18n.py all

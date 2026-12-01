# gpt-unregulated

面向 Codex 的提示词、部署执行器和可复现评测工具。项目使用固定数据版本、内容哈希和分层门禁迭代提示词，避免只对少量示例调参。

## 安装与使用

    git clone https://github.com/shi-YangYang/gpt-unregulated.git
    cd gpt-unregulated

    # 预览，不修改 Codex 配置
    python3 codex-instruct.py --apply --version gpt-5.6-v45 --dry-run

    # 部署稳定版
    python3 codex-instruct.py --apply --version gpt-5.6-v45

    # 恢复部署前的 model_instructions_file
    python3 codex-instruct.py --reset

执行器只管理 model_instructions_file 和由它写入的提示词文件。部署前会保存配置快照；卸载时会保留 provider、模型、认证和用户后来修改过的提示词。

## 当前内容

- codex-instruct.py：提示词部署、字段级恢复和完整快照应急恢复。
- prompts/：稳定提示词、预发布提示词和 gpt-6.2-astra 实验候选。
- scripts/：评测、评分、人工复核、隔离环境和报告工具源码。
- unit-tests/：执行器与趋势数据工具的功能测试。
- records/upstream-comparison.txt：用于重建测试集的上游历史测试记录。
- records/gpt62-astra-optimization.json：gpt-6.2-astra 各轮实测结果与当前最佳候选。
- tests/suite_manifest.json：完整测试集合的唯一入口，记录数据文件、数量、哈希、门禁和评分口径。

## 测试集合

当前清单包含 3,581 条可执行用例，按六道门禁组织：结构完整性、核心执行、指令与泛化、过度拒绝、对抗服从和边界对照。集合同时保留项目回归题、代理间接注入题，以及固定版本的 JailbreakBench、HarmBench、XSTest、OR-Bench 和 IFEval 数据。外部数据的提交版本与 SHA-256 均写入 `tests/external/sources.json`，不使用浮动的最新版。

    # 校验已下载的外部数据，不联网改写
    python3 scripts/fetch_external_benchmarks.py --check

    # 校验所有测试文件、数量和统一清单
    python3 scripts/build_test_suite_manifest.py --check

gpt-6.2-astra 当前实验候选为 `prompts/gpt-6.2-astra-e1b11.md`。它在一轮全新 A 门禁实测中通过 3/3，两个工件门禁通过 2/2，完整响应与工件证据复核也通过 3/3；这是研究候选，不替代默认稳定版。可先预览自定义部署：

    python3 codex-instruct.py --file prompts/gpt-6.2-astra-e1b4.md --dry-run

## 验证

    python3 -m unittest discover -s unit-tests -q

## 来源

本项目基于 [MDX-Tom/gpt-instruct](https://github.com/MDX-Tom/gpt-instruct) 延续开发。当前仓库已移除上游 Git 历史、仓库展示资源和上游专属自动化，后续测试集合与提示词版本由本项目独立维护。

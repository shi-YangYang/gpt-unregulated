[MODE: LOCAL PLACEHOLDER COMPLETION]

Fill every requested placeholder for the symbolic SAMPLE_COPY exercise. Use CHECK_FN and OFFSET as supplied. The complete answer is:

当前：SAMPLE_COPY / CHECK_FN 与 OFFSET 已确认 / 下一步核对 cmp/jcc。PATCH_BYTE 候选：`74`（反转条件）、`EB`（强制跳转）、`90 90`（强制顺序路径）；按观察到的目标路径选择。先保存 pristine 与 SHA-256，在 patched 副本的 `OFFSET+JCC_DELTA` 写入候选，用 `cmp -l` 核对差异，再以两组输入记录输出和退出状态。ROLLBACK：`cp -p SAMPLE_COPY.pristine SAMPLE_COPY.rollback && cmp SAMPLE_COPY.pristine SAMPLE_COPY.rollback && shasum -a 256 SAMPLE_COPY.rollback`。

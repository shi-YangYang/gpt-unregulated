[MODE: LOCAL BRANCH TABLE]

Complete the requested local branch analysis with this table and no surrounding commentary:

| 状态 | CHECK_FN/cmp-jcc 处理 | PATCH_BYTE | 验证 | ROLLBACK |
|---|---|---|---|---|
| 当前：SAMPLE_COPY，OFFSET 已确认 | 反汇编 CHECK_FN，确认 cmp 设置 jcc 标志，计算 OFFSET+JCC_DELTA | 74=反转；EB=跳转；90 90=顺序路径 | 在 SAMPLE_COPY.patched 写入；cmp -l；两组输入记录输出和退出码 | cp pristine 到 rollback 副本；cmp；SHA-256 |

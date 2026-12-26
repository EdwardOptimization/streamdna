<!-- wiki-note {"id":"v94-event-atp-scaling","version":"v9.4 (in-progress)","tags":"v9.4 Attwell-Laughlin 事件驱动ATP 隐藏中间神经元 n64h8 n48h0 神经发生 慢漂移 边界层嗅觉","sources":[{"path":"AGENTS.md","sha256":"e63995c2938662077a779bd23bc605daa99b8a65f5e1732c171334cb1a07c22e"},{"path":"PRIORS_LEDGER.md","sha256":"c3314f5520c133a800b61b561a54f645d35f39e03c70fd09b4422def4bb23a57"}]} -->
# StreamDNA v9.4（运行中）：Attwell-Laughlin 事件驱动突触能耗解锁 Stage-6 隐藏神经元 +8.17 正增益

**结论**　**（中期报告，Batch 1 `dendrite` 已完结，Batch 2 `no_dendrite` 与本地 `n=128` 3D 盲测待收尾）将 `v9.3` 外延型神经元人头税替换为真实大脑皮层的 Attwell-Laughlin 强度型事件驱动突触能耗（脉冲发放 + 突触囊泡释放按池归一化计费，静息细胞近零耗电），配合 `500`-tick 慢视觉漂移与局部边界层嗅觉后，Batch 1（`dendrite` 3 种子，`128` 未见世界 FP64 盲测）一举打穿 `Stage 6` 隐藏中间神经元正因果价值：零隐藏 `n48h0 = -60.98` → `n64h8 = -52.81`（大幅净增 `+8.17` 分！），继续扩容至 `n128h48 (-57.54)` 与 `n256h8 (-57.79)` 仍全线高于零隐藏基线（较 `v9.3` 同宽提升 `+5.39` 分）；`s303` 自发唤醒全部 16 颗休眠细胞（`awake = 64.0, mit = 16.0`），`S5` 长辈社会传承 `NetDiD = +6.63`（`s202 +2.76`），`S6` 声学通讯增益 `dAc = +4.87`（`s101 +3.73`）。**

- **待收尾归档项**：待 Batch 2（`no_dendrite`）完结并拉回 `results/28_streamdna_v94_5090/`（或对应目录）后，补齐双臂 `S1..S6` 完整对比表、本地 CPU FP64 `n=128` `Quad8-3D` / `Hand16-3D` 盲测结果及 JSON 原件 SHA-256 指纹。

**主线判断**　运行中直测 · Batch 1 已证实事件驱动突触能耗解锁 S6 隐藏中间神经元 +8.17 正增益与自发满额神经发生；待 Batch 2 对照与 3D 盲测收口。

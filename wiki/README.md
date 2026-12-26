# `streamdna` Knowledge Wiki · 具身纯两胞系统发生与跨宇宙零重训迁移

本目录是 `streamdna` 仓库的**单仓实验阶段与版本细节知识库**，隶属四仓联合研究体系（跨仓总纲与对比见旗舰仓 [`scaling-local-optimizers-up`](https://github.com/EdwardOptimization/scaling-local-optimizers-up) 的总控 Wiki）。本库专门沉淀具身线的 **`S1 → S6` 六阶段物理生态规范、跨宇宙 3D/连续流盲考协议、完备长流 $\mu$P 与代谢物理细节，以及 `v7.1 → v9.4` 逐版本实验卡**。

## 目录结构与职责

- [**`pages/focus.md` · 当前具身主线焦点（`v9.4`）与核心红线**](pages/focus.md)：当前正在验证的科学问题、最新中期/冻结盲测读数、`core/` 零拐杖红线与下一道门禁。
- [**`pages/stages.md` · `S1 → S6` 物理生态阶段与 3D 跨宇宙高考规范**](pages/stages.md)：每一阶段的物理规则、感官/运动端口、能量守恒账本、防作弊负对照（`Stone / Spin / Const / [NO_PLAST] / n48h0`）及 3D MuJoCo `Quad8-3D` / `Hand16-3D` 盲考细节。
- **`notes/` · 带 SHA-256 指纹核验的逐版实验卡**：
  - [`v71-v80-scaling-and-2cell.md`](notes/v71-v80-scaling-and-2cell.md)：`v7.1` `32×` 零重训部署幂律与 `v8.0` `D=15` 延迟归因 + `Pure-2-Cell` 拆拐杖验证；
  - [`v90-v91-six-stage-phylogeny.md`](notes/v90-v91-six-stage-phylogeny.md)：`v9.0 → v9.1` 100% 索引对称 `Pure-2-Cell` 六阶段系统发生、按需中性基因翻倍（`1→8 KB`）与首次 3D 跨宇宙高考；
  - [`v92-v93-dendritic-complete-mup.md`](notes/v92-v93-dendritic-complete-mup.md)：`v9.2` 慢毒致死结算 + 1-float 无标签树突信使 $\delta_i$，以及 `v9.3` 完备长流 $\mu$P 双臂 `S1→S6`（$\Delta L_\phi$ 峰值 `+40.35`、`Hand16` `768/768` 局 `100%` 掌心保持）与外延人头税扩容悬崖诊断；
  - [`v94-event-atp-scaling.md`](notes/v94-event-atp-scaling.md)：`v9.4` Attwell-Laughlin 事件驱动突触能耗 + Batch 1 `Stage 6` 隐藏中间神经元 `+8.17` 分正增益突破（待 Batch 2 收尾补齐）。

## 快速只读命令（零第三方依赖）

```bash
python3 -IB wiki/tools/wiki.py focus          # 查看当前具身线焦点、红线与待办门禁
python3 -IB wiki/tools/wiki.py stages         # 查看 S1->S6 阶段物理规则与 3D 跨宇宙盲考协议
python3 -IB wiki/tools/wiki.py notes          # 列出所有版本实验卡及主线判断
python3 -IB wiki/tools/wiki.py notes v92-v93-dendritic-complete-mup
python3 -IB wiki/tools/wiki.py search n64h8   # 多关键词全文交集检索
python3 -IB wiki/tools/wiki.py check          # 校验单 H1、相对链接、SHA-256 指纹与路径卫生
```

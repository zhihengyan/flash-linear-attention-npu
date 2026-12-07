# ChunkGatedDeltaRuleFwdPrepare 开发期验证记录

## 1. 基线与目标

当前候选：在当前 S5 dump 完成后、当前 S7 前，提前执行已具备输入的下一 pack KKT，随后继续当前 S7。唯一主要变量是 KKT 的 pack 级发射位置，其他计算和 tiling 不变。

| 模型 case | shape / dtype / SoC | 当前参考 | 目标 | 测量配置 |
| --- | --- | --- | --- | --- |
| c0 | B1/HK16/HV32/T11274/K=V128，BF16，varlen，Ascend950 | candidate 三次重复约 605.0～608.1 µs；仅作历史参考 | 正常 A/B 正向收益超过波动 | 相同输入、OPP、设备和预热；msprof Task Duration + 正常非打点 performance_device |
| c1 | B2/HK32/HV32/T8192/K=V128，BF16，dense，Ascend950 | candidate 三次重复约 853.8～859.3 µs；仅作历史参考 | 同上 | 同 c0 |

| 模型 case | 轮次 / 状态 | 触发证据或预计关键路径 | 结构决策或候选与唯一主要变量 | 精度结果 | 性能前后值 | 瓶颈变化 | 依据或结论 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| c0 | 基线 | 局部窗口中 AIV 等下一 pack KKT，AIC 仍在 S7 | 仅改变下一 pack KKT 发射位置 | 待测 | 待测 | 待测 | 候选；buffer/credit 未闭合前不进入编码 |
| c1 | 基线 | G=1 需独立验证 | 同 c0 | 待测 | 待测 | 待测 | 不从 c0 外推 |

## 2. 精度与边界验证

CPU 标杆与 mixed_tolerance_bm 沿用 `tests/atk/chunk_gated_delta_rule_fwd_prepare/`。至少覆盖：

- G=1/2/3/4；
- full/tail、partial pack、singleton 和最后 pack；
- outputA=0/1；
- fixed/varlen；
- owner/sibling 与 KKT slot 回绕；
- 公共融合接口 c0/c1。

每项检查当前 pack A、W/U、下一 pack KKT 和 NegL 均正确；下一 pack drain/S6 不得读取未完成的 S7 或覆盖仍在消费的 vb/kbg。正常运行关闭执行记录。

## 3. 性能采用条件

1. 全部受影响精度用例通过；
2. c0/c1 均有正常非打点同条件 A/B；
3. 新增同步未造成其他 pack 的暴露等待，收益超过波动；
4. 机制侧确认 KKT 等待缩短且 S7/drain/S6 未形成新瓶颈；
5. 若下一 S1 未 ready 导致当前 S7 反而延迟，或新增 credit 抵消收益，候选记为放弃并回退。

## 4. 追溯表

| 设计项 | 代码位置与实际实现 | 开发期证据 |
| --- | --- | --- |
| KKT pack 级发射顺序 | `chunk_gated_delta_rule_fwd_prepare.h`：首pack原地Stage2_AicPack；后续在S5后、S7前lookahead | 静态顺序与设计一致；编译、精度和性能待测 |
| ubKkt/L0/A/alias credit | direct-K改用kHeAicDirectK=4；KKT/L0C沿用现有FIX_M闭环 | nol2+full+outputA、G=1/2/3/4、tail/singleton待设备验证 |
| S7→drain/S6保护 | 每pack发布S7Done；AIV在下一S3后、drain前等待 | 等待不位于S1前，避免S1/S7环；最后pack仍末尾wait/drain |
| S3/S6跨代flag | S6(P)与S3(P+1)可有序在飞，AIC按S7(P)→S4(P+1)消费 | 重复确定性、GVA和tail专项待测 |

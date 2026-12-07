# ChunkFwdO 开发期验证记录

## 1. 基线与目标

当前候选：A' 在 phase1 完成后提前发布 ready，使 S4 与 phase2 Os' 重叠。唯一主要变量是 A' ready 的发布时间，不改变计算语义、tile、workspace 容量或其他调度。

| 模型 case | shape / dtype / SoC | 当前参考 | 目标 | 测量配置 |
| --- | --- | --- | --- | --- |
| c0 | B1/HK16/HV32/T11274/K=V128，BF16，varlen，Ascend950 | main 融合路径 Task Duration 361.798 µs；仅作历史参考 | 正常 A/B 正向收益超过波动 | 相同输入、OPP、设备和预热；msprof Task Duration + 正常非打点 performance_device |
| c1 | B2/HK32/HV32/T8192/K=V128，BF16，dense，Ascend950 | main 融合路径 Task Duration 642.905 µs；仅作历史参考 | 同上 | 同 c0 |

| 模型 case | 轮次 / 状态 | 触发证据或预计关键路径 | 结构决策或候选与唯一主要变量 | 精度结果 | 性能前后值 | 瓶颈变化 | 依据或结论 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| c0 | 基线 | S4 当前等待完整 Stage3 VF | 仅改变 A' ready 发布时间 | 待测 | 待测 | 待测 | 当前为候选 |
| c1 | 基线 | 同 c0 | 同 c0 | 待测 | 待测 | 待测 | 当前为候选 |

## 2. 精度与边界验证

CPU 标杆沿用 `tests/atk/chunk_fwd_o/executor_chunk_fwd_o.py`，混合容差不变。至少覆盖：

- A5 BF16，useExp2=true，BSND；
- full chunk 与 tail chunk；
- G=1 和 G=2；
- 多 group 连续执行及最后 group；
- varlen；
- A' 双 bank 回绕与输出 drain；
- 公共融合接口 c0/c1。

每项同时检查 A' 发布后对应 bank 在 S4 消费完成前不被覆盖，Os' 与最终 O 的结果不变。正常运行关闭所有诊断记录。

## 3. 性能采用条件

1. 全部受影响精度用例通过；
2. c0/c1 均有正常非打点同条件 A/B；
3. 收益超过波动，无其他支持场景的不可接受回退；
4. 机制侧确认 A' ready 提前，且 S4 与 Os' 确实发生重叠；
5. 若拆 VF 和新增同步的成本抵消收益，候选记为放弃并回退。

## 4. 追溯表

### 4.1 前置正确性修复

`chunk_fwd_o_vector.h` 的 Stage3/Stage5 已改为按 `headOffset/2` 选择 localSlot，与 Stage1/AIC 对齐；该修复不改变 flag 数量、VF 计算或性能调度。CG3/CG4、partial group、determinism 和 MSS 结果待设备验证，未验证前不宣称修复通过。

### 4.2 A' 提前释放

| 设计项 | 代码位置与实际实现 | 开发期证据 |
| --- | --- | --- |
| A' phase1/Os' phase2 拆分 | `chunk_fwd_o_vector.h`：Stage3APrime64VF/Stage3OsPrime64VF | 计算体从原Stage3Gate64VF拆分；编译与精度待测 |
| A' ready 与 bank 生命周期 | 全部A' colBlock DataCopy及MTE3_V后发布原flag1；owner随后执行Os' | 未新增flag/event；首次、切换、回绕、最后group待设备验证 |
| S4 与 Os' 重叠 | AIC S4代码不变，消费提前发布的同一token | 正常A/B与诊断时间轴待测；当前不宣称收益 |

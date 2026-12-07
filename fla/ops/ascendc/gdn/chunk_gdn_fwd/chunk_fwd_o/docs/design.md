# ChunkFwdO 设计

方案设计规则版本：V2

接口与支持范围见 `api.md`。本设计只修改 Ascend950 A5 kernel，兼容路径、公开 ABI 和 CPU 标杆不变。

## 1. 目标

### 1.1 目标场景

在保持 `O=scale×(Os'+A'@V)` 数值语义的前提下，将 Stage3 的 A' 与 Os' 拆开：A' 完整上传 L1 后立即发布现有 ready，使 AIC 的 S4 与 owner AIV 的 Os' 计算重叠。

先独立修复 CG3/CG4 的 Stage3/Stage5 local slot 映射，使二者与 Stage1/AIC 的 `headOffset/2` 一致。该修复单独提交、单独验证，不作为性能收益。

模型 case 与基线见 `validation.md`：c0 为 B1/HK16/HV32/T11274 varlen，c1 为 B2/HK32/HV32/T8192 dense，均 BF16、K=V=128、Ascend950。性能采用条件是精度通过且正常同条件 A/B 收益超过波动；当前没有预支收益。

### 1.2 任务域与映射

`CG=tiling.taskGroupSize`，通常为4，G=3 时为3。每个 groupTask 对应一个 `(chunk,headGroup)`，AIC/AIV 以 grid-stride 处理；headOffset 按奇偶分给 AIV0/AIV1，owner 的 localSlot 为 `headOffset/2`。

c0 共1416个 groupTask、28个 AIC group；core0～7 有51个任务，其余核50个。非 owner subblock 仍参加每 head 的跨核握手，保证两条有序 flag 链计数一致。

## 2. Stage 0–5 完整详设

### 2.1 Stage 结果

| Stage | 执行单元 | 功能 | 主要结果 |
| --- | --- | --- | --- |
| S1 | AIV | 准备 gateO/gateA | 两 slot gate UB |
| S2 | AIC | QK 与 QH | A_raw/O_s_raw 到 owner UB |
| S3a | AIV | A_raw×gateA、mask、BF16 cast | A' UB→L1 |
| S3b | AIV | O_s_raw×gateO | Os' 留 owner UB |
| S4 | AIC | A'@V | Ol 到 owner UB |
| S5 | AIV | scale×(Os'+Ol)、cast、输出 | GM O |

S2 的两个原始输出都 ready 后 S3 才能开始。S4 只依赖 S3a 和 V，不依赖 S3b；S5 必须同时等待 S3b 和 S4。

### 2.2 UB/L1/L0 地址与生命周期

单 AIV UB 总预算248 KiB，布局保持不变：

```text
UB[0,0.5) KiB       gateO slot0；S1写，S3b读
UB[0.5,32.5) KiB    gateA slot0/1；每份16 KiB，S1写，S3a读
UB[32.5,33) KiB     g scratch；S1临时
UB[33,97) KiB       Osraw/Os' slot0/1；每份32 KiB，S2写，S3b原位更新，S5读
UB[97,129) KiB      A_raw slot0/1；每份16 KiB，S2写，S3a读
UB[129,193) KiB     Ol slot0/1；每份32 KiB，S4写，S5读
UB[208,224) KiB     预留A' FP32区，本路径不使用
UB[224,240) KiB     A' BF16 slot0/1；每份8 KiB，S3a写，MTE3读
UB[240,248) KiB     空闲；本次不扩槽
```

L1/L0 布局保持不变：

```text
L1[0,64) KiB        Q，两slot
L1[64,128) KiB      K，两slot
L1[128,256) KiB     H，四head
L1[256,288) KiB     A'，四head；S3a MTE3写，S4末次读
L1[288,352) KiB     V，四head；S4读
L0A/L0B             两slot，每slot32 KiB
L0C                 两slot，每slot128 KiB；S4写，Fixpipe到Ol
```

A'、Os'、Ol 的 UB 区间互不重叠，因此 S4 Fixpipe 写 Ol 可与 S3b 写 Os' 并行。A' L1 下一 group 的复用由上一 group 全部 S4/S5 完成后的 group token 保护。

GM workspace 的现有 A' helper 在 A5 process 中未使用，本次不接入，也不改变 host workspace 大小。

### 2.3 S1/S2/S4/S5

这些 Stage 的公式、物理 layout、搬运和 cast 保持现状。S2 按 `ownerSubBlock=headOffset%2`、`localSlot=headOffset/2` 写 A_raw/O_s_raw；S4 使用同样的 owner/localSlot 写 Ol。

前置正确性修复：Stage3 和 Stage5 在进入每个 group 时，不再从 slot0 开始仅对 owner 翻转，而是在每次 head 循环直接执行：

```text
streamSlot_ = headOffset / 2
```

非 owner 与 owner 因此使用同一 head 对应的逻辑 slot；实际数据仍只由 owner 访问。

### 2.4 Stage3 拆分

新增两个 VF，计算体从现有 `Stage3Gate64VF` 原样拆出：

```text
Stage3APrime64VF<FullChunk>(aPrime, aRaw, gateA, validRows)
Stage3OsPrime64VF<FullChunk>(oS, gateO, validRows)
```

A' 保留四行主循环、标量尾行、下三角 Select、FP32→BF16 CAST_RINT 和无效行补零。Os' 保留逐行 Gather gateO、两个V tile及无效行补零。两者均不得引入新的中间精度变化。

owner 顺序：

```text
Wait S2 ready
Wait slot的前次MTE3完成
执行 Stage3APrime64VF
Set/Wait V_MTE3
完成全部 A' UB→L1 colBlock DataCopy
Set MTE3_V
CrossCoreSetFlag<PIPE_MTE3>(vecToCubeFlag_)
执行 Stage3OsPrime64VF
```

非 owner 顺序：

```text
Wait S2 ready
CrossCoreSetFlag<PIPE_MTE3>(vecToCubeFlag_)
```

每 head 仍只发布一次 vecToCubeFlag，数量与基线完全一致。S4 的 AIC 代码不变，收到同一 flag 后即可消费完整 A' L1。

### 2.5 full/tail/无效任务

`FullChunk` 仍由 `loc.chunkLen==64` 选择。A' 和 Os' 都只计算有效行，并将 `[validRows,64)` 置零；无效行不参与 Gather 之外的高风险计算。空 head 不执行 VF，但非 owner/末组 flag 配平保持不变。

## 3. 同步方案

| 资源 | 方向/数量 | 保护对象 | 复用条件 |
| --- | --- | --- | --- |
| CrossCore flag 3 | AIC→AIV，每head两次 | S2 A_raw/O_s_raw ready；S4 Ol ready | 每head严格同序消费 |
| CrossCore flag 1 | AIV→AIC，每head一次+每group一次 | S3a A' L1 ready；group S5完成 | S4逐head消费；下一group首S2/末尾drain消费group token |
| V_MTE3 stream[2] | 每AIV本地 | A' VF→MTE3；S5输出VF→MTE3 | Set/Wait配对 |
| MTE3_V stream[2] | 每AIV本地 | slot前次输出完成、A'上传完成、S5输出完成 | 初始预置；Stage3/5复用，末尾两slot drain |
| MTE2_V[2] | 每AIV本地 | S1 g读入 | Set/Wait配对 |

首 group 两个 MTE3_V slot 在 Init 预置。每 group 首 S2 在需要时等待上一 group 的 S5 token；最后 group 由 AIC 额外等待 group token，AIV 最后等待两个本地 MTE3 slot。

## 4. 数值稳定性与验证

本次不修改 Exp、Gather、mask、cast 或有效区计算，R21 风险与基线相同。拆分后 A' 和 Os' 的计算顺序相对各自输入不变，新增的只是跨核发布时间。

验证按 `validation.md` 执行，必须先独立验证 CG3/CG4 slot 修复，再以唯一变量测试 A' 提前发布。重点覆盖 full/tail、G=1/2/3/4、partial/最后 group、varlen、grid-stride、determinism 和 MSS。若新增 VF/同步成本抵消收益，回退性能改动，正确性修复单独保留。

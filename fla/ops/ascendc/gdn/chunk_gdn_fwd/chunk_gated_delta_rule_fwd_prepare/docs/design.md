# ChunkGatedDeltaRuleFwdPrepare 设计

方案设计规则版本：V2

接口与支持范围见 `api.md`。本设计只修改 Ascend950 arch35 kernel，公开 ABI、host tiling、workspace 大小和 CPU 标杆不变。

## 1. 目标

### 1.1 目标场景

在当前 pack 全部 S5 dump 完成后、当前 S7 前，提前执行下一 pack 已具备输入的 KKT，随后继续当前 S7。目标是减少下一 pack AIV S3 对 KKT 的暴露等待，不改变 KKT/A/W/U 的计算工作量。

模型 case 与基线见 `validation.md`：c0 为 B1/HK16/HV32/T11274 varlen，c1 为 B2/HK32/HV32/T8192 dense，均 BF16、K=V=128、Ascend950。采用条件是全部受影响精度通过且正常同条件 A/B 收益超过波动；当前没有预支收益。

### 1.2 任务域与映射

pack 大小：G=3 为3，其余为4。AIV0 处理 task0/2，AIV1 处理 task1/3，UB ping/pong 为 `(taskIdx>>1)&1`。每个 HK 只由 owner task 计算一次 KKT，sibling 复用结果。AIC/AIV 按 `pack += numCore` grid-stride。

c0 共1416个 pack；core0～7 有51个 full pack，core8～15 有50 full+1 tail，core16～27 有50个 full pack。每 pack 两个 KKT owner。c1 共2048个 pack，每 pack 四个 owner，core0～3 有74个 pack，其余73个。

## 2. Stage 0–7 详设

### 2.1 Stage 结果

| Stage | 执行单元 | 功能 | 主要结果 |
| --- | --- | --- | --- |
| S0 | AIV/AIC | I_vcs、共享I和临时区初始化 | 常驻辅助量 |
| S1 | AIV/AIC | g/β/cumsum及K准备 | g'/β、L1 K |
| S2 | AIC | K@K^T | KKT到owner/sibling UB |
| S3 | AIV | gate、-L、两个对角叶求逆 | NegL/逆叶到L1 |
| S4 | AIC | I预填、LeafLeft@NegL、Y中转 | Y到L1并释放NegL |
| S5 | AIC | 非对角组合与A输出 | A到L1/GM |
| S6 | AIV | vb=Vβ、kbg=Kβexp(G) | vb/kbg到L1 |
| S7 | AIC | W=A@kbg、U=A@vb | W/U到GM或retained UB |

真实依赖保持：S1 K→S2；S2与S1 gate→S3；S3→S4→S5；S5 A与S6共同→S7。S6不依赖S5，可与S4/S5重叠。S4 Dump后释放NegL，下一 pack S1不需要等待S5/S7。

### 2.2 UB 地址与生命周期

单 AIV UB 峰值保持236 KiB（V=128）：

```text
UB[9,10) KiB        g'/β两slot，跨Stage常驻
UB[10,90) KiB       S1输入释放后由S3复用；ping/pong各含LPacked/ResVcs/LFull
UB[32,64) KiB       S6 K ping/pong，S3后使用
UB[64,128) KiB      S6 V；V128两16KiB，V256两32KiB
UB[75,140) KiB      S1 q/k hats/rstd，S6前释放
UB[140,156) KiB     KKT ping；S2 Fixpipe写，当前S3末次读
UB[156,172) KiB     KKT pong；同上
UB[172,188) KiB     S7 W ping；Fixpipe写，后续drain读
UB[188,204) KiB     S7 W pong；同上
UB[204,220) KiB     S7 U ping；V128 retained，后续drain读
UB[220,236) KiB     S7 U pong；同上
UB[236,248) KiB     空闲；本方案不新增buffer
```

lookaheads 位于当前 S5 后，当前 pack 所有 S3 已被 S4 等待，故 ubKkt 可复用。KKT UB与S6/S7 retained区不重叠。S7Done必须在drain前显式等待，不能再依赖下一KKT的隐式顺序。

### 2.3 L1/L0 地址与生命周期

```text
L1[0,64) KiB        Y四slot；S4写，S5读
L1[64,128) KiB      KHat/NegL四slot alias；S2读K后S3写NegL，S4消费NegL
L1[128,192) KiB     LeafRight四slot
L1[192,256) KiB     LeafLeft四slot
L1[256,288) KiB     A四slot；S5写，S7读
L1[288,352) KiB     kbg四slot；S6写，S7读
L1[352,480) KiB     vb四slot；S6写，S7读
L1[480,496) KiB     共享I
L1[496,512) KiB     空闲；本方案不解alias、不扩槽
```

L0A/L0B：KKT使用 `[0,16)/[16,32)` pair；S7使用 `[32,48)/[48,64)` P pair，不直接重叠。L0C：KKT task0/1与S7 W/U视图重叠，现有 `KKT MMAD→Fixpipe→Set FIX_M→S7同bank Wait FIX_M` 顺序保留，无需新增L0C。

Y workspace仍为每核4×16 KiB，host workspace大小不变。

### 2.4 KKT pack helper与direct-K event

提取现有 S2 owner 循环为 `Stage2_AicPack(PackWalk)`，循环内公式和 owner/sibling通知不变。

`nol2+full` 的 direct GM→L1 K 不再复用 `MTE2_MTE1(t)`，因为0..3由当前S4/S5的Y/A credit持有。新增单个 AIC 本地事件：

```text
kHeAicDirectK = 4
SetFlag<MTE2_MTE1>(4)
WaitFlag<MTE2_MTE1>(4)
```

每次direct copy立即Set/Wait，四个task可顺序复用同一ID。跨核flag不变。

### 2.5 AIC pack 顺序

```text
首pack：
  Wait FIX_MTE1(0)
  Stage2_AicPack(P)

每pack：
  Stage4(P)
  Stage5(P)全部task
  若存在下一pack：Stage2_AicPack(P+1)
  Stage7(P)全部task
  NotifyAivStage7Done()        // 每pack必发
  Set FIX_MTE1(0)
```

下一 pack 开始时不再重复执行已 lookahead 的 KKT。最后 pack 没有下一KKT，但仍发布最终S7Done。

### 2.6 AIV pack 顺序

删除pack顶部按tail/singleton条件等待S7Done的逻辑，避免与AIC等待下一S1形成环。

```text
每pack：
  S1(P)
  S3 PrepareGate(P)
  S3主体(P)
  若非首pack：
      WaitAicStage7Done()       // 明确等待上一pack S7
      DrainPackWuToGm(P-1)
  S6(P)

所有pack后：
  WaitAicStage7Done()
  DrainPackWuToGm(last)
```

S7Done每pack只生产一次，由下一pack两条AIV在同一有序点消费；最后pack由末尾drain消费。tail、singleton与full使用同一闭环。

## 3. 同步资源

| 资源 | 方向/数量 | 语义与复用 |
| --- | --- | --- |
| CrossCore id0..3 | AIV→AIC / AIC→AIV | S1 K ready与S2 KKT ready；当前S3已消费后可给下一pack复用 |
| CrossCore id4..7 | AIV→AIC | S3 ready；S4消费后由S6 ready复用。lookahead允许S6(P)与S3(P+1)两个有序credit同时在飞，AIC按S7(P)→S4(P+1)同序消费 |
| CrossCore id8..11 | AIC→AIV | S4 Dump/Y ready与NegL free |
| CrossCore mode2 id0xF | AIC→AIV | S7Done；每pack发布，drain前消费 |
| AIC MTE2_MTE1 id0..3 | AIC本地 | S4 Y与S5 A credit，保持到S5/S7消费 |
| AIC MTE2_MTE1 id4 | AIC本地 | direct-K copy，新增且立即配对 |
| AIV kHeUb0/1、kHeS3Pack | AIV本地 | 原有S0/S1/S3/S6事件不变 |

首pack前仍预置S4 free与FIX/M credit。新顺序不存在“AIC等下一S1、AIV却在S1前等上一S7”的环；S7等待只放在下一S3之后。

## 4. 数值稳定性与验证

KKT、VCS、Exp、cast、mask和tail计算顺序不变，R21风险与基线一致。变化仅为pack级发射与显式S7 credit。

验证按 `validation.md` 执行。重点包含 `nol2+full+outputA=True` 的direct-K/A-credit冲突、G=1/2/3/4、V128/256、tail、partial/singleton、varlen、determinism和MSS。新增 final singleton 专项：HK=HV=5、T=3329，覆盖最后nThis=1且M=1；单pack T=64验证无lookahead路径。若新增credit抵消收益或提前等待下一S1造成回退，候选放弃并回退。

# ChunkFwdO API

本文记录本次性能优化冻结的接口与支持范围。调用示例和目录说明见 `../README.md`；本次优化不改变公开接口、ABI、数学语义、精度标准或默认路由。

## 1. ACLNN 接口

两段式接口保持不变：

```cpp
aclnnStatus aclnnChunkFwdOGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v,
    const aclTensor *h, const aclTensor *g,
    const aclIntArray *cuSeqlensOptional, const aclIntArray *chunkOffsetsOptional,
    double scale, int64_t chunkSize, bool useExp2, bool stateVFirst,
    const char *outputLayout, const aclTensor *oOut,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnChunkFwdO(
    void *workspace, uint64_t workspaceSize,
    aclOpExecutor *executor, aclrtStream stream);
```

## 2. 输入、输出与属性

- `q/k`：`[B,HK,T,K]`，同形。
- `v`：`[B,HV,T,V]`；`g`：`[B,HV,T]`。
- `h`：dense 为 `[B,numChunks,HV,K,V]`，varlen 为 `[1,totalChunks,HV,K,V]`。
- `o`：由 `outputLayout` 决定，支持 BNSD/BSND/TND/NTD。
- `scale`：调用方显式提供，通常取 `1/sqrt(K)`。
- `chunkSize`：64/128；`K=128`；`V=128/256`；`HV % HK == 0`。
- `q/k/v/h/o` 使用 BF16 或 FP16 且 dtype 一致；`g` 支持 FP32 或与 q 相同的低精度类型。
- `cuSeqlens/chunkOffsets` 成对出现，varlen 仅支持 B=1。
- `stateVFirst` 表示 h 的末两维是否按 `[V,K]` 解释。

## 3. 数学语义

每个 chunk、value head 计算：

```text
R = Q @ K^T
A'[i,j] = BF16(R[i,j] × exp(g[i]-g[j]))，j <= i；其余为0
S = Q @ H
Os'[i,:] = exp(g[i]) × S[i,:]
Ol = A' @ V
O = BF16(scale × (Os' + Ol))
```

`useExp2` 只改变指数底，不改变依赖关系。不同 `(chunk,hv)` 间没有 FwdO 内部状态递推。

## 4. 本次优化边界

只允许改变 A' 计算完成后的发布时间，以及 A' 消费方 S4 的启动时机。必须保持：

- A' 的数值、mask、有效区、dtype 和写回路径不变；
- Os'、Ol 和最终 O 的计算顺序与精度标准不变；
- A' 只有在对应 bank 数据完整且对 AIC 可见后才能发布 ready；
- 任何输出布局、GVA、full/tail、varlen 和最后 group 行为不变。

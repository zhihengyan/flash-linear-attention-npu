# ChunkGatedDeltaRuleFwdPrepare API

本文记录本次性能优化冻结的接口与支持范围。参数表、调用示例和目录说明见 `../README.md`；本次优化不改变公开接口、ABI、数学语义、精度标准或默认路由。

## 1. ACLNN 接口

两段式接口保持 `aclnnChunkGatedDeltaRuleFwdPrepareGetWorkspaceSize` 与 `aclnnChunkGatedDeltaRuleFwdPrepare` 不变。输入为 q/k/v/g/beta，以及可选的 a_log、dt_bias、cu_seqlens、chunk_indices；属性为 chunk_size、allow_neg_eigval、use_exp2、output_a。

输出保持：

```text
g_cumsum / w / u / A
以及按开关存在的 q_hat / k_hat / q_rstd / k_rstd / beta_eff
```

`outputA=false` 时不写公开 A；A 占位参数和内部 W/U 计算契约不变。

## 2. 当前支持范围

- q/k：`[B,HK,T,128]`；v：`[B,HV,T,V]`；g/beta：`[B,HV,T]`。
- V=128/256，chunkSize=64，q/k/v 为 BF16。
- `HV % HK == 0`，Ascend950 的 `HV/HK ∈ {1,2,3,4}`。
- varlen 时 `cuSeqlens/chunkIndices` 成对出现且 B=1。
- 核内 L2Norm、fused gate、beta sigmoid、allowNegEigval、useExp2 的语义保持 README 与 CPU 标杆不变。

## 3. 数学语义

对每个 chunk、value head，令 `hk=hv/(HV/HK)`：

```text
G = chunk_local_cumsum(g)
S = K_hk @ K_hk^T
L[i,j] = beta[i] × S[i,j] × exp(clip(G[i]-G[j],-50,50))，i>j
A = (I + L)^-1
Rk = K_hk × beta × exp(G)
Rv = V_hv × beta
W = A @ Rk
U = A @ Rv
```

开关存在时先执行对应的 L2Norm、gate、sigmoid 和 exp2 处理。不同 `(chunk,hv)` task 间没有 Prepare 数学递推。

## 4. 本次优化边界

只允许在真实输入已就绪、全部 buffer 和同步约束可闭合时，提前下一 pack 的 KKT。必须保持：

- KKT、A、W/U 的计算公式、计算 dtype、mask、tail 和输出顺序不变；
- 当前 pack 的 S4/S5/S7 不因提前等待下一 pack 输入而被错误阻塞；
- KKT 结果覆盖、L0/L1/UB 复用、W/U drain 和 S6 覆盖均有明确 ready/free 闭环；
- G=1/2/3/4、full/tail、varlen、outputA 和最后 pack 行为不变。

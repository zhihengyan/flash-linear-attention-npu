#ifndef ASCEND_TIMER_COMMON_H
#define ASCEND_TIMER_COMMON_H

#include <stdint.h>

namespace AscendTimer
{
enum FixedTiming : int32_t
{
    KERNEL_TIMING_IDX = 0,
    FIXED_TIMING_COUNT
};

// Dynamic slots are localPackSeq * TasksPerPack() + taskIdx. Events use Overwrite so their
// absolute timestamps can be compared across AIC/AIV. Instant events have
// adjacent Tik/Tok calls and represent a point, not a duration.
enum DynamicTimingType : int32_t
{
    AIV_S1_TASK,
    AIV_S1_WAIT_NEGL_FREE,
    AIV_S1_UPLOAD_K,
    AIV_S1_GATE_BETA,
    AIV_S3,
    AIV_S6,
    AIV_WU_DRAIN,
    AIV_S7_WAIT,
    AIC_S1_DIRECT_K_COPY,
    AIC_S2_WAIT_S1,
    AIC_S2_KKT,
    AIC_S3_WAIT,
    AIC_S4_PREFILL_I,
    AIC_S4_ACC,
    AIC_S4_NEGL_TO_L0B,
    AIC_S4_Y_DUMP,
    AIC_S4_FREE_SET,
    AIC_S5_WAIT_Y,
    AIC_S5_COMPUTE,
    AIC_S5_DUMP,
    AIC_S6_WAIT,
    AIC_S7,
    AIV_S3_WAIT_KKT,
    AIV_S0,
    AIV_S1_Q_NORM,
    AIV_S3_PREPARE_GATE,
    AIC_S7_WAIT_A,
    // ---- FwdH：一个 head 的一个 chunk 记一次（对应 GDN 理论 ⑤ 的 C1/V1/C2/V2） ----
    H_C1_WH,
    H_V1_VALUE,
    H_C2_KG_RIGHT,
    H_V2_STATE,
    // ---- FwdO：一个 head 的一个 chunk 记一次（对应 GDN 理论 ⑥ 的 C1/V1/C2/C3/V2） ----
    O_V1_GATE,
    O_C1_QK,
    O_C2_QH,
    O_V2_MASK,
    O_C3_ATTNV,
    O_V3_OUTPUT,
    // ---- Prepare 重叠归因：pack 级窗口（iter = 本核第几个 pack） ----
    // 起点在 S7 等待之后、终点在本 pack 最后一条指令，所以包间排空落在
    // 相邻窗口的间隙里；pack_gap - AIV_S7_WAIT 即纯排空。
    AIV_PACK,
    AIC_PACK,
    // ---- Prepare 重叠归因：AIV_S3 五个子段（iter 与 AIV_S3 同索引，task 级） ----
    AIV_S3_KKT_MUL,     // MulKktGateVF
    AIV_S3_PACK,        // PackDiagLeavesFromUb
    AIV_S3_NEGL_L1,     // UbNd64ToL1Nz8：写 NegL，覆盖 KHat
    AIV_S3_VCS,         // MulReduceScatterVF32（32x32 叶子三角逆）
    AIV_S3_LEAF_UP,     // UploadDiagLeavesToL1
    DYNAMIC_TYPE_COUNT_ENUM
};

// Prepare：最忙的 c1 group 约 300 个 slot（含尾部 drain/wait）。
// FwdH：每核 head 数 × 每序列 chunk 数，c1 为 3 × 128 = 384，故上限取 512。
static constexpr int MAX_DYNAMIC_ITER = 512;
static constexpr int N_TIMING_ITEM_PER_CORE = FIXED_TIMING_COUNT + DYNAMIC_TYPE_COUNT_ENUM * MAX_DYNAMIC_ITER;
static constexpr int N_TIMING_COUNTER_PER_CORE = N_TIMING_ITEM_PER_CORE * 2;
static constexpr int N_TIMING_COUNTER_PER_CORE_ALIGN = (N_TIMING_COUNTER_PER_CORE + 15) / 16 * 16;
static constexpr int N_CORE_COUNT = 96;
static constexpr int N_TIMING_COUNTER = N_TIMING_COUNTER_PER_CORE_ALIGN * N_CORE_COUNT;
static constexpr int DYNAMIC_TYPE_COUNT = DYNAMIC_TYPE_COUNT_ENUM;
static constexpr int DYNAMIC_ITER_PER_CORE_ALIGN = (DYNAMIC_TYPE_COUNT + 15) / 16 * 16;
static constexpr int DYNAMIC_ITER_TOTAL_SIZE = DYNAMIC_ITER_PER_CORE_ALIGN * N_CORE_COUNT;
}

#ifndef PREPARE_TIMER_DIAGNOSTIC
#define PREPARE_TIMER_DIAGNOSTIC 0
#endif
// 三个 kernel 共用同一份布局。GDN_TIMER_DIAGNOSTIC 是统一开关，
// 未显式给出时沿用 Prepare 原来的 PREPARE_TIMER_DIAGNOSTIC，保持既有构建方式不变。
#ifndef GDN_TIMER_DIAGNOSTIC
#define GDN_TIMER_DIAGNOSTIC PREPARE_TIMER_DIAGNOSTIC
#endif
#ifndef ENABLE_TIMER
#define ENABLE_TIMER GDN_TIMER_DIAGNOSTIC
#endif
#ifndef ASCEND_TIMER_EXPLICIT_GM_PUBLISH
#define ASCEND_TIMER_EXPLICIT_GM_PUBLISH 1
#endif
#if ENABLE_TIMER
#define TIMER_BLOCK(code) \
    do                    \
    {                     \
        code ;            \
    } while (0);
#else
#define TIMER_BLOCK(code) \
    do                    \
    {                     \
    } while (0);
#endif

#endif // ASCEND_TIMER_COMMON_H

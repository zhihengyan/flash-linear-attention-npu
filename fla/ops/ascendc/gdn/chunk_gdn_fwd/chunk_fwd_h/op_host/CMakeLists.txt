# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Tianjin University, Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# -----------------------------------------------------------------------------------------------------------
add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE
        chunk_fwd_h_def.cpp
    )
endif()

add_modules_sources(OPTYPE chunk_fwd_h ACLNNTYPE aclnn_exclude)
add_ops_compile_options(
    OP_NAME ChunkFwdH
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
            -I${CMAKE_CURRENT_SOURCE_DIR}/../../../../common
)

# 诊断计时开关：GDN_TIMER_DIAGNOSTIC=1（或沿用 PREPARE_TIMER_DIAGNOSTIC=1）
# 时打开计时并追加 workspace 尾部；默认关闭，workspace 与指令流不变。
if("$ENV{GDN_TIMER_DIAGNOSTIC}" STREQUAL "1" OR "$ENV{PREPARE_TIMER_DIAGNOSTIC}" STREQUAL "1")
    set(GDN_TIMER_DEFINITIONS PREPARE_TIMER_DIAGNOSTIC=1 GDN_TIMER_DIAGNOSTIC=1 ENABLE_TIMER=1)
else()
    set(GDN_TIMER_DEFINITIONS PREPARE_TIMER_DIAGNOSTIC=0 GDN_TIMER_DIAGNOSTIC=0 ENABLE_TIMER=0)
endif()
add_ops_compile_options(
    OP_NAME ChunkFwdH
    COMPILE_DEFINITIONS ${GDN_TIMER_DEFINITIONS}
)

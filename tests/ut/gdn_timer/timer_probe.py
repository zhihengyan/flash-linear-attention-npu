"""GDN fwd 三算子（Prepare/FwdH/FwdO）AscendTimerV2 采集公共件。

约定（与 AscendTimerV2.hpp 一致）：

* 诊断计时区追加在 ACLNN user workspace 末尾，由各算子的 tiling 在
  ``GDN_TIMER_DIAGNOSTIC=1`` 构建下自动加出来；关闭构建时 workspace 不变。
* 采集器自己持有 workspace，kernel 跑完后按同样的布局读尾部，因此公共
  Stable ABI 不变，也不需要算子暴露额外输出。
* 计时区 = ``N_TIMING_COUNTER`` 个 start/end 对 + ``DYNAMIC_ITER_TOTAL_SIZE``
  个每核迭代数，总长 ``parse_timer_csv.TOTAL_BUFFER_SIZE`` 个 int64。
"""
from __future__ import annotations

import contextlib
import csv
import ctypes
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch

_TESTS_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_TESTS_DIR / "atk" / "common"))
sys.path.insert(0, str(_TESTS_DIR / "ut" / "chunk_gated_delta_rule_fwd_prepare"))

from aclnn_error_probe import _CallContext, runtime  # noqa: E402
import parse_timer_csv as timer_parser  # noqa: E402
import trace_parser  # noqa: E402

TIMER_LAYOUT = "workspace_tail_start_end_int64"
TIMER_BYTES = timer_parser.TOTAL_BUFFER_SIZE * 8

# c0/c1 是 GDN prefill 实际形状（B 为 batch，T 为每序列长度）。
PRESETS = {
    "c0": {"B": 1, "HK": 16, "HV": 32, "T": 11274, "K": 128, "V": 128},
    "c1": {"B": 2, "HK": 32, "HV": 32, "T": 8192, "K": 128, "V": 128},
}


def resolve_spec(preset: str | None, spec_json: str | None) -> dict:
    """命令行 spec 优先级：显式 JSON > preset。"""
    if spec_json:
        with open(spec_json, encoding="utf-8") as stream:
            return json.load(stream)
    if preset:
        return dict(PRESETS[preset], chunk_size=64)
    raise SystemExit("需要 --preset {c0,c1} 或 --spec-json <file>")


def begin_call():
    """构造一次 raw ACLNN 调用上下文。"""
    api = runtime()
    context = _CallContext(api)
    return api, context


def end_call(api, context, executor):
    if executor.value:
        destroy = api.symbol("aclDestroyOpExecutor")
        destroy.argtypes, destroy.restype = [ctypes.c_void_p], ctypes.c_int
        destroy(executor)
    context.destroy()


def get_workspace_size(api, symbol, argtypes, args, executor):
    """调 ``<symbol>GetWorkspaceSize``，返回 workspace 字节数。"""
    get_workspace = api.symbol(symbol + "GetWorkspaceSize")
    get_workspace.argtypes = argtypes
    get_workspace.restype = ctypes.c_int
    workspace_size = ctypes.c_uint64()
    api._recent_error_message()
    status = get_workspace(*args, ctypes.byref(workspace_size), ctypes.byref(executor))
    if status != 0:
        raise RuntimeError(f"{symbol} GetWorkspaceSize failed: aclnnStatus={status}: "
                           f"{api._recent_error_message()}")
    if not executor.value:
        raise RuntimeError(f"{symbol} GetWorkspaceSize returned a null executor")
    return int(workspace_size.value)


def alloc_workspace(workspace_size, device):
    """计时区必须真的存在，否则说明构建没开诊断开关。"""
    if workspace_size < TIMER_BYTES:
        raise RuntimeError(
            f"workspace {workspace_size} B 小于计时区 {TIMER_BYTES} B；"
            "请用 GDN_TIMER_DIAGNOSTIC=1 重新编译"
        )
    return torch.zeros(workspace_size, dtype=torch.uint8, device=device)


def launch(api, symbol, workspace, workspace_size, executor):
    """跑一次 kernel，返回 device 侧耗时（us，含 launch 开销）。"""
    call = api.symbol(symbol)
    call.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p]
    call.restype = ctypes.c_int
    stream = ctypes.c_void_p(int(torch.npu.current_stream().npu_stream))
    start_event = torch.npu.Event(enable_timing=True)
    end_event = torch.npu.Event(enable_timing=True)
    api._recent_error_message()
    start_event.record()
    status = call(ctypes.c_void_p(workspace.data_ptr()), workspace_size, executor, stream)
    end_event.record()
    if status != 0:
        raise RuntimeError(f"{symbol} launch failed: aclnnStatus={status}: "
                           f"{api._recent_error_message()}")
    torch.npu.synchronize()
    return start_event.elapsed_time(end_event) * 1000.0


def kernel_window_cycles(timer, work_dir):
    """各核 KERNEL_TIMING 窗口的中位数（cycles），用于标定 cycles/us。"""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_path = work_dir / "_calib_raw.csv"
    parsed_path = work_dir / "_calib_parsed.csv"
    np.savetxt(raw_path, timer.reshape(-1, 1), fmt="%d")
    with contextlib.redirect_stdout(io.StringIO()):
        timer_parser.parse_and_dump(str(raw_path), str(parsed_path), cycles_per_us=None)
    windows = []
    with open(parsed_path, newline="") as stream:
        for row in csv.DictReader(stream):
            value = int(row["KERNEL_TIMING_duration_cycles"])
            if value > 0:
                windows.append(value)
    if not windows:
        raise RuntimeError("标定失败：没有有效的 KERNEL_TIMING 窗口")
    windows.sort()
    return windows[len(windows) // 2]


def read_timer(workspace, workspace_size):
    tail = workspace[workspace_size - TIMER_BYTES:].cpu().numpy().tobytes()
    timer = np.frombuffer(tail, dtype=np.int64).copy()
    if timer.size != timer_parser.TOTAL_BUFFER_SIZE:
        raise RuntimeError(f"计时区读出 {timer.size} 个 int64，期望 "
                           f"{timer_parser.TOTAL_BUFFER_SIZE}")
    return timer


def _sha256(path):
    if path is None:
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export(timer, output_dir, *, symbol, kernel, spec, cycles_per_us=None, shared_clock=False,
           bitwise_match=None, kernel_us=None, window_cycles=None):
    """落 raw/parsed/trace/metadata，不参与任何计时循环。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "rank_0_npu_time.csv"
    parsed_path = output_dir / f"rank_0_{kernel}_timer_parsed.csv"
    np.savetxt(raw_path, timer.reshape(-1, 1), fmt="%d")
    timer_parser.parse_and_dump(str(raw_path), str(parsed_path), cycles_per_us=cycles_per_us)
    timer_parser.print_summary(str(parsed_path))

    trace_path = None
    if cycles_per_us is not None:
        if not shared_clock:
            raise ValueError("导出 trace 需要显式 --shared-clock")
        base_cycle = trace_parser.find_min_start(parsed_path)
        events = trace_parser.generate_trace_json(
            parsed_path, 0, base_cycle, cycles_per_us=cycles_per_us, shared_clock=True
        )
        trace_path = output_dir / "rank_0_npu_time.json"
        with open(trace_path, "w", encoding="utf-8") as stream:
            json.dump(events, stream, indent=2, ensure_ascii=False, allow_nan=False)

    metadata = {
        "symbol": symbol,
        "kernel": kernel,
        "timer_layout": TIMER_LAYOUT,
        "timer_int64_values": int(timer.size),
        "spec": spec,
        "raw_sha256": _sha256(raw_path),
        "parsed_sha256": _sha256(parsed_path),
        "trace_sha256": _sha256(trace_path),
        "public_raw_bitwise_match": bitwise_match,
        "cycles_per_us": cycles_per_us,
        "kernel_us": kernel_us,
        "kernel_window_cycles": window_cycles,
        "shared_clock": bool(shared_clock),
        "kernel_window_semantics": "per-core instruction-stream endpoint; no added barrier",
    }
    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, ensure_ascii=False)
    return {"raw": raw_path, "parsed": parsed_path, "trace": trace_path,
            "metadata": metadata_path}


def assert_bitwise(public, raw, names):
    """公共 API 与 raw 路径逐位比对（证明打点没有改结果）。"""
    if isinstance(public, torch.Tensor):
        public = (public,)
    public = list(public)
    if len(public) != len(raw):
        raise AssertionError(f"公共/raw 输出个数不同：{len(public)} vs {len(raw)}")
    for name, expected, value in zip(names, public, raw):
        if expected is None or value is None:
            if (expected is None) != (value is None):
                raise AssertionError(f"{name}: 可选输出存在性不同")
            continue
        torch.testing.assert_close(value, expected, rtol=0, atol=0, equal_nan=True)


def prepare_runtime(device):
    import torch_npu  # noqa: F401

    torch.npu.config.allow_internal_format = False
    torch.npu.set_compile_mode(jit_compile=False)
    torch.npu.set_device(device)
    return torch.device(f"npu:{device}")

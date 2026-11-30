"""FwdH 的 AscendTimerV2 采集器（raw ACLNN，自持 workspace）。

公共 Stable ABI 不变：本脚本自己分配 ACLNN workspace，kernel 跑完后按
``timer_probe.TIMER_LAYOUT`` 读尾部计时区。默认还会跑一次公共 API 并逐位
比对，用来证明打点没有改结果。

用法（内网）：
    python tests/ut/gdn_timer/run_fwd_h_timer.py --preset c0 --output-dir out/h_c0
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
from pathlib import Path

import torch

_TESTS_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_TESTS_DIR / "ut" / "gdn_timer"))
sys.path.insert(0, str(_TESTS_DIR / "atk" / "chunk_fwd_h"))

import timer_probe  # noqa: E402

_SYMBOL = "aclnnChunkFwdH"
_OUTPUT_NAMES = ("h", "v_new", "final_state")
_CHUNK_SIZE = 64


def _build_spec(spec):
    """把采集用 spec 补成 ATK executor 能吃的形状描述。"""
    full = {
        "B": int(spec["B"]),
        "HK": int(spec["HK"]),
        "HV": int(spec["HV"]),
        "T": int(spec["T"]),
        "K": int(spec["K"]),
        "V": int(spec["V"]),
        "chunk_size": int(spec.get("chunk_size", _CHUNK_SIZE)),
        "dtype": "bf16",
        "mode": "g",
        "gate_dtype": spec.get("gate_dtype", "fp32"),
        "gate_step_scale": 0.02,
        "input_scale": 0.05,
        "state_scale": 0.05,
        "seed": int(spec.get("seed", 20260817)),
        "output_final_state": bool(spec.get("output_final_state", False)),
        "use_exp2": bool(spec.get("use_exp2", True)),
        "state_v_first": bool(spec.get("state_v_first", False)),
        "save_new_value": True,
        "seqlens": spec.get("seqlens", ""),
    }
    return full


def _allocate_outputs(inputs, spec):
    k, u = inputs.k, inputs.u
    batch, _, tokens, k_dim = k.shape
    v_heads, v_dim = u.shape[1], u.shape[3]
    chunks = (tokens + _CHUNK_SIZE - 1) // _CHUNK_SIZE
    device = k.device
    h = torch.empty((batch, chunks, v_heads, k_dim, v_dim), dtype=torch.bfloat16, device=device)
    v_new = torch.empty(tuple(u.shape), dtype=torch.bfloat16, device=device)
    final_state = None
    if spec["output_final_state"]:
        shape = ((batch, v_heads, v_dim, k_dim) if spec["state_v_first"]
                 else (batch, v_heads, k_dim, v_dim))
        final_state = torch.empty(shape, dtype=torch.float32, device=device)
    return {"h": h, "v_new": v_new, "final_state": final_state}


def launch_raw(spec):
    """跑一次 raw ACLNN，返回 ``(outputs, timer_int64)``。"""
    from executor_chunk_fwd_h import build_inputs

    device = torch.device(f"npu:{torch.npu.current_device()}")
    inputs = build_inputs(spec, device)
    outputs = _allocate_outputs(inputs, spec)
    api, context = timer_probe.begin_call()
    executor = ctypes.c_void_p()
    try:
        handles = [context.tensor(value, name, acl_format_override=2)
                   for name, value in (("k", inputs.k), ("w", inputs.w), ("u", inputs.u),
                                       ("g", inputs.g), ("gk", inputs.gk),
                                       ("initial_state", inputs.initial_state))]
        cu = context.int_array(list(inputs.cu_seqlens) if inputs.cu_seqlens else None)
        idx = context.int_array(list(inputs.chunk_indices) if inputs.chunk_indices else None)
        out_handles = [context.tensor(outputs[name], name, acl_format_override=2)
                       for name in _OUTPUT_NAMES]
        argtypes = ([ctypes.c_void_p] * 6
                    + [ctypes.c_bool, ctypes.c_int64, ctypes.c_bool]
                    + [ctypes.c_void_p] * 2
                    + [ctypes.c_bool, ctypes.c_bool]
                    + [ctypes.c_void_p] * 3
                    + [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_void_p)])
        args = (handles + [bool(spec["output_final_state"]), int(_CHUNK_SIZE), True, cu, idx,
                           bool(spec["use_exp2"]), bool(spec["state_v_first"])]
                + out_handles)
        workspace_size = timer_probe.get_workspace_size(api, _SYMBOL, argtypes, args, executor)
        workspace = timer_probe.alloc_workspace(workspace_size, inputs.k.device)
        kernel_us = timer_probe.launch(api, _SYMBOL, workspace, workspace_size, executor)
        timer = timer_probe.read_timer(workspace, workspace_size)
        return [outputs[name] for name in _OUTPUT_NAMES], timer, kernel_us
    finally:
        timer_probe.end_call(api, context, executor)


def _public_call(spec):
    from executor_chunk_fwd_h import build_inputs, run_npu

    device = torch.device(f"npu:{torch.npu.current_device()}")
    inputs = build_inputs(spec, device)
    return run_npu(spec, inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=sorted(timer_probe.PRESETS))
    parser.add_argument("--spec-json", type=str)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--skip-public-compare", action="store_true")
    parser.add_argument("--cycles-per-us", type=float,
                        help="不给则在设备上标定（KERNEL_TIMING 中位窗口 / device us）")
    parser.add_argument("--no-calibrate", action="store_true", help="只出 cycles，不做 us 换算")
    parser.add_argument("--shared-clock", action="store_true")
    args = parser.parse_args()

    timer_probe.prepare_runtime(args.device)
    spec = _build_spec(timer_probe.resolve_spec(args.preset, args.spec_json))

    bitwise = None
    if not args.skip_public_compare:
        expected = _public_call(spec)
        torch.npu.synchronize()
        bitwise = True
    actual, timer, kernel_us = launch_raw(spec)
    if not args.skip_public_compare:
        timer_probe.assert_bitwise(expected, actual, _OUTPUT_NAMES)

    window_cycles = None
    cycles_per_us = args.cycles_per_us
    if cycles_per_us is None and not args.no_calibrate:
        if kernel_us > 0:
            window_cycles = timer_probe.kernel_window_cycles(timer, args.output_dir)
            cycles_per_us = window_cycles / kernel_us
            print(f"[INFO] 标定 cycles_per_us = {window_cycles} / {kernel_us:.2f}us = "
                  f"{cycles_per_us:.1f}")
        else:
            print("[WARN] device 时间取不到，退化为只出 cycles")

    paths = timer_probe.export(timer, args.output_dir, symbol=_SYMBOL, kernel="fwd_h", spec=spec,
                               cycles_per_us=cycles_per_us,
                               shared_clock=bool(args.shared_clock or cycles_per_us is not None),
                               bitwise_match=bitwise, kernel_us=kernel_us,
                               window_cycles=window_cycles)
    print(json.dumps({key: str(value) if value is not None else None
                      for key, value in paths.items()}, indent=2))


if __name__ == "__main__":
    main()

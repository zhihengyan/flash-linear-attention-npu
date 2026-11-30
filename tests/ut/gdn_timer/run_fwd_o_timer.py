"""FwdO 的 AscendTimerV2 采集器（raw ACLNN，自持 workspace）。

用法（内网）：
    python tests/ut/gdn_timer/run_fwd_o_timer.py --preset c0 --output-dir out/o_c0
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import sys
from pathlib import Path

import torch

_TESTS_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_TESTS_DIR / "ut" / "gdn_timer"))
sys.path.insert(0, str(_TESTS_DIR / "atk" / "chunk_fwd_o"))

import timer_probe  # noqa: E402

_SYMBOL = "aclnnChunkFwdO"
_OUTPUT_NAMES = ("o",)
_CHUNK_SIZE = 64


def _build_spec(spec):
    return {
        "B": int(spec["B"]),
        "HK": int(spec["HK"]),
        "HV": int(spec["HV"]),
        "T": int(spec["T"]),
        "K": int(spec["K"]),
        "V": int(spec["V"]),
        "chunk_size": int(spec.get("chunk_size", _CHUNK_SIZE)),
        "dtype": "bf16",
        "seed": int(spec.get("seed", 20260817)),
        "scale": float(spec.get("scale", 1.0 / math.sqrt(int(spec["K"])))),
        "use_exp2": bool(spec.get("use_exp2", True)),
        "state_v_first": bool(spec.get("state_v_first", False)),
        "output_layout": str(spec.get("output_layout", "BSND")),
    }


def _allocate_outputs(inputs, spec):
    q, v = inputs["q"], inputs["v"]
    batch, tokens = q.shape[0], q.shape[2]
    v_heads, v_dim = v.shape[1], v.shape[3]
    shape = ((batch, tokens, v_heads, v_dim) if spec["output_layout"] == "BSND"
             else (batch, v_heads, tokens, v_dim))
    return torch.empty(shape, dtype=torch.bfloat16, device=q.device)


def launch_raw(spec):
    from executor_chunk_fwd_o import build_inputs

    device = torch.device(f"npu:{torch.npu.current_device()}")
    inputs = build_inputs(spec, device)
    o = _allocate_outputs(inputs, spec)
    api, context = timer_probe.begin_call()
    executor = ctypes.c_void_p()
    try:
        handles = [context.tensor(inputs[name], name, acl_format_override=2)
                   for name in ("q", "k", "v", "h", "g")]
        cu = context.int_array(None)
        offsets = context.int_array(None)
        o_handle = context.tensor(o, "o", acl_format_override=2)
        argtypes = ([ctypes.c_void_p] * 5
                    + [ctypes.c_void_p] * 2
                    + [ctypes.c_double, ctypes.c_int64, ctypes.c_bool, ctypes.c_bool,
                       ctypes.c_char_p]
                    + [ctypes.c_void_p]
                    + [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_void_p)])
        args = (handles + [cu, offsets,
                           float(spec["scale"]), int(_CHUNK_SIZE), bool(spec["use_exp2"]),
                           bool(spec["state_v_first"]), spec["output_layout"].encode(),
                           o_handle])
        workspace_size = timer_probe.get_workspace_size(api, _SYMBOL, argtypes, args, executor)
        workspace = timer_probe.alloc_workspace(workspace_size, inputs["q"].device)
        timer_probe.launch(api, _SYMBOL, workspace, workspace_size, executor)
        timer = timer_probe.read_timer(workspace, workspace_size)
        return [o], timer
    finally:
        timer_probe.end_call(api, context, executor)


def _public_call(spec):
    from executor_chunk_fwd_o import build_inputs, run_npu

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
    parser.add_argument("--cycles-per-us", type=float)
    parser.add_argument("--shared-clock", action="store_true")
    args = parser.parse_args()

    timer_probe.prepare_runtime(args.device)
    spec = _build_spec(timer_probe.resolve_spec(args.preset, args.spec_json))

    bitwise = None
    if not args.skip_public_compare:
        expected = _public_call(spec)
        torch.npu.synchronize()
        bitwise = True
    actual, timer = launch_raw(spec)
    if not args.skip_public_compare:
        timer_probe.assert_bitwise(expected, actual, _OUTPUT_NAMES)

    paths = timer_probe.export(timer, args.output_dir, symbol=_SYMBOL, kernel="fwd_o", spec=spec,
                               cycles_per_us=args.cycles_per_us,
                               shared_clock=args.shared_clock, bitwise_match=bitwise)
    print(json.dumps({key: str(value) if value is not None else None
                      for key, value in paths.items()}, indent=2))


if __name__ == "__main__":
    main()

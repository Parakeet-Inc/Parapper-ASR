#!/usr/bin/env python3
"""Convert constant-RHS ONNX MatMul nodes to HQQ W4A8 MatMulNBits.

The ONNX Runtime HQQ quantizer emits weight-only ``MatMulNBits`` nodes but does
not currently expose ``accuracy_level`` on ``HQQWeightOnlyQuantConfig``.  This
tool therefore applies HQQ first and then sets ``accuracy_level=4`` explicitly,
which requests block-wise INT8 activation computation in the CPU kernel.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import onnx
from onnx import ModelProto, TensorProto

from ..graph_rewrites import (
    QuantizationContractError,
    attribute_int,
    lower_eligible_gemm_to_matmul,
    lower_fastconformer_pointwise_conv_pairs_to_matmul,
    set_attribute_int,
)


BITS = 4
BLOCK_SIZE = 32
ACCURACY_LEVEL = 4


def _initializer_names(model: ModelProto) -> set[str]:
    return {initializer.name for initializer in model.graph.initializer}


def audit_quantization(model: ModelProto, *, require_w4a8: bool = False) -> dict[str, Any]:
    """Return graph counts and optionally enforce the HQQ W4A8 node contract."""

    initializer_names = _initializer_names(model)
    node_counts = Counter(node.op_type for node in model.graph.node)
    eligible_matmuls = [
        node
        for node in model.graph.node
        if node.op_type == "MatMul" and len(node.input) >= 2 and node.input[1] in initializer_names
    ]
    dynamic_rhs_matmuls = [
        node
        for node in model.graph.node
        if node.op_type == "MatMul" and (len(node.input) < 2 or node.input[1] not in initializer_names)
    ]
    nbits_nodes = [node for node in model.graph.node if node.op_type == "MatMulNBits"]

    contracts = Counter(
        (
            attribute_int(node, "bits"),
            attribute_int(node, "block_size"),
            attribute_int(node, "accuracy_level"),
        )
        for node in nbits_nodes
    )
    if require_w4a8:
        for node in nbits_nodes:
            bits = attribute_int(node, "bits")
            block_size = attribute_int(node, "block_size")
            accuracy_level = attribute_int(node, "accuracy_level")
            if bits != BITS:
                raise QuantizationContractError(
                    f"{node.name or '<unnamed>'}: expected bits={BITS}, got {bits}"
                )
            if block_size != BLOCK_SIZE:
                raise QuantizationContractError(
                    f"{node.name or '<unnamed>'}: expected block_size={BLOCK_SIZE}, got {block_size}"
                )
            if accuracy_level != ACCURACY_LEVEL:
                raise QuantizationContractError(
                    f"{node.name or '<unnamed>'}: expected accuracy_level=4 (W4A8), got "
                    f"{accuracy_level}"
                )

    initializer_bytes = sum(
        _tensor_storage_bytes(initializer) for initializer in model.graph.initializer
    )
    return {
        "node_count": len(model.graph.node),
        "node_types": dict(sorted(node_counts.items())),
        "initializer_count": len(model.graph.initializer),
        "initializer_storage_bytes": initializer_bytes,
        "eligible_matmul_count": len(eligible_matmuls),
        "gemm_count": node_counts["Gemm"],
        "dynamic_rhs_matmul_count": len(dynamic_rhs_matmuls),
        "matmul_nbits_count": len(nbits_nodes),
        "matmul_nbits_contracts": [
            {
                "bits": bits,
                "block_size": block_size,
                "accuracy_level": accuracy_level,
                "count": count,
            }
            for (bits, block_size, accuracy_level), count in sorted(
                contracts.items(), key=lambda item: tuple(-1 if value is None else value for value in item[0])
            )
        ],
        "qdq_quantize_linear_count": node_counts["QuantizeLinear"],
        "qdq_dequantize_linear_count": node_counts["DequantizeLinear"],
        "dynamic_quantize_linear_count": node_counts["DynamicQuantizeLinear"],
        "matmul_integer_count": node_counts["MatMulInteger"],
        "conv_integer_count": node_counts["ConvInteger"],
    }


def _tensor_storage_bytes(tensor: onnx.TensorProto) -> int:
    if tensor.raw_data:
        return len(tensor.raw_data)
    if tensor.external_data:
        for entry in tensor.external_data:
            if entry.key == "length":
                return int(entry.value)
    element_sizes = {
        TensorProto.FLOAT: 4,
        TensorProto.FLOAT16: 2,
        TensorProto.BFLOAT16: 2,
        TensorProto.DOUBLE: 8,
        TensorProto.INT64: 8,
        TensorProto.UINT64: 8,
        TensorProto.INT32: 4,
        TensorProto.UINT32: 4,
        TensorProto.INT16: 2,
        TensorProto.UINT16: 2,
        TensorProto.INT8: 1,
        TensorProto.UINT8: 1,
        TensorProto.INT4: 0.5,
        TensorProto.UINT4: 0.5,
    }
    size = element_sizes.get(tensor.data_type, 0)
    elements = 1
    for dimension in tensor.dims:
        elements *= int(dimension)
    return int(elements * size)


def quantize_hqq_w4a8(
    input_path: Path,
    output_path: Path,
    *,
    nodes_to_exclude: list[str] | None = None,
) -> dict[str, Any]:
    """Quantize one model and return a serializable before/after report."""

    from onnxruntime.quantization import QuantFormat
    from onnxruntime.quantization.matmul_nbits_quantizer import (
        HQQWeightOnlyQuantConfig,
        MatMulNBitsQuantizer,
    )

    logging.getLogger("onnxruntime.quantization.matmul_nbits_quantizer").setLevel(logging.WARNING)

    input_path = input_path.resolve()
    output_path = output_path.resolve()
    if input_path == output_path:
        raise ValueError("input_path and output_path must differ")
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = onnx.load(str(input_path), load_external_data=True)
    before = audit_quantization(model)
    pointwise_lowering = lower_fastconformer_pointwise_conv_pairs_to_matmul(model)
    lowered_gemm_count, skipped_gemm_nodes = lower_eligible_gemm_to_matmul(model)
    prepared = audit_quantization(model)
    if prepared["eligible_matmul_count"] == 0:
        raise QuantizationContractError(
            f"{input_path.name}: no constant-RHS MatMul or supported Gemm nodes found"
        )

    quantizer = MatMulNBitsQuantizer(
        model=model,
        nodes_to_exclude=nodes_to_exclude,
        algo_config=HQQWeightOnlyQuantConfig(
            block_size=BLOCK_SIZE,
            bits=BITS,
            axis=1,
            quant_format=QuantFormat.QOperator,
            op_types_to_quantize=("MatMul",),
        ),
    )
    quantizer.process()

    quantized_model = quantizer.model.model
    for node in quantized_model.graph.node:
        if node.op_type == "MatMulNBits":
            set_attribute_int(node, "accuracy_level", ACCURACY_LEVEL)

    after = audit_quantization(quantized_model, require_w4a8=True)
    after["remaining_eligible_matmul_count"] = after["eligible_matmul_count"]
    if after["matmul_nbits_count"] == 0:
        raise QuantizationContractError(f"{input_path.name}: HQQ produced no MatMulNBits nodes")

    quantizer.model.save_model_to_file(str(output_path), use_external_data_format=True)
    return {
        "input": str(input_path),
        "output": str(output_path),
        "algorithm": "HQQ",
        "bits": BITS,
        "block_size": BLOCK_SIZE,
        "accuracy_level": ACCURACY_LEVEL,
        "eligible_matmul_count": before["eligible_matmul_count"],
        "prepared_eligible_matmul_count": prepared["eligible_matmul_count"],
        "fastconformer_pointwise_lowering": pointwise_lowering,
        "lowered_gemm_count": lowered_gemm_count,
        "skipped_gemm_nodes": skipped_gemm_nodes,
        "excluded_node_count": len(nodes_to_exclude or []),
        "matmul_nbits_count": after["matmul_nbits_count"],
        "remaining_eligible_matmul_count": after["eligible_matmul_count"],
        "before": before,
        "after": after,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--exclude-node", action="append", default=[])
    parser.add_argument("--report", type=Path)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    report = quantize_hqq_w4a8(
        args.input,
        args.output,
        nodes_to_exclude=args.exclude_node,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

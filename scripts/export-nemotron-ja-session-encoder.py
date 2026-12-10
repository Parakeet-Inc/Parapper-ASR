"""Prepare a Japanese Nemotron encoder shared by all five session latencies."""

import argparse
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from nemotron_pointwise_onnx import optimize_quantized_pointwise


def export_encoder(source: Path, destination: Path) -> None:
    if source.resolve() == destination.resolve():
        raise ValueError("Write the dynamic encoder to a different file")
    model = onnx.load(source, load_external_data=False)
    graph = model.graph
    nodes = {node.name: node for node in graph.node}
    inputs = {value.name: value for value in graph.input}
    outputs = {value.name: value for value in graph.output}
    if any(tensor.data_location == TensorProto.EXTERNAL for tensor in graph.initializer):
        raise ValueError("Expected an encoder with embedded weights")
    metadata = {entry.key: entry.value for entry in model.metadata_props}
    expected_metadata = {
        "prompt": "ja-JP",
        "chunk_size_ms": "160",
        "chunk_shift": "16",
        "window_size": "25",
    }
    if any(metadata.get(key) != value for key, value in expected_metadata.items()):
        raise ValueError("Expected the 160 ms Japanese encoder export")

    # The 160 ms trace embeds the window width. The host specializes this axis
    # once when creating an ONNX Runtime session for its selected latency.
    shape = inputs["audio_signal"].type.tensor_type.shape
    if [dim.dim_value for dim in shape.dim] != [1, 128, 25]:
        raise ValueError("Expected the 160 ms Japanese encoder trace")
    shape.dim[2].dim_param = "feature_frames"
    outputs["outputs"].type.tensor_type.shape.dim[2].dim_param = "chunk_frames"

    def constant(name, number):
        return helper.make_node(
            "Constant",
            [],
            [name],
            name=name,
            value=numpy_helper.from_array(np.asarray(number, dtype=np.int64)),
        )

    def op(kind, name, *inputs, **attributes):
        return helper.make_node(kind, inputs, [name], name=name, **attributes)

    prefix = "nemotron_dynamic/"
    position, context, stride, cache, zero, one = (
        prefix + name for name in ("axis", "overlap", "stride", "cache", "zero", "one")
    )
    signal_shape, frames, shift, chunk, mask_chunk, left_chunks, positions = (
        prefix + name
        for name in ("shape", "frames", "shift", "chunk", "mask_chunk", "left_chunks", "positions")
    )
    graph_nodes = [
        constant(position, 2),
        constant(context, 9),
        constant(stride, 8),
        constant(cache, 56),
        constant(zero, 0),
        constant(one, 1),
        op("Shape", signal_shape, "audio_signal"),
        op("Gather", frames, signal_shape, position, axis=0),
        op("Sub", shift, frames, context),
        op("Div", chunk, shift, stride),
        op("Cast", mask_chunk, chunk, to=TensorProto.INT32),
        op("Div", left_chunks, cache, chunk),
        op("Range", positions, zero, frames, one),
    ]

    dedicated_constants = {}
    for node_name, expected, value in (
        ("/Constant_15", np.asarray(2, dtype=np.int32), mask_chunk),
        ("/Constant_18", np.asarray(28, dtype=np.int64), left_chunks),
        ("/pre_encode/conv/Constant_4", np.asarray(25, dtype=np.int64), frames),
        ("/pre_encode/conv/Constant_7", np.arange(25, dtype=np.int64), positions),
    ):
        node = nodes[node_name]
        array = numpy_helper.to_array(node.attribute[0].t)
        if node.op_type != "Constant" or not np.array_equal(array, expected) or array.dtype != expected.dtype:
            raise ValueError(f"Unexpected trace constant: {node_name}")
        dedicated_constants[node.output[0]] = value

    # The trace deduplicates the 160 ms literal "2" with unrelated constants.
    # Redirect only the consumers for the output slice and encoded-length clamp.
    for node_name, expected_op, old_constant in (
        ("/Unsqueeze_91", "Unsqueeze", "/Constant_2"),
        ("/Cast_25", "Cast", "/Constant_2"),
    ):
        node = nodes[node_name]
        if node.op_type != expected_op or node.input[0] != nodes[old_constant].output[0]:
            raise ValueError(f"Unexpected output slice or length clamp: {node_name}")
        node.input[0] = chunk

    for node in graph.node:
        if node.op_type == "Constant" and node.output[0] in dedicated_constants:
            continue
        for index, value in enumerate(node.input):
            node.input[index] = dedicated_constants.get(value, value)
        graph_nodes.append(node)
    del graph.node[:]
    graph.node.extend(graph_nodes)
    del graph.value_info[:]
    for field in ("chunk_size_ms", "chunk_shift", "window_size"):
        metadata.pop(field, None)
    metadata["supported_chunk_sizes_ms"] = "80,160,320,560,1120"
    onnx.helper.set_model_props(model, metadata)
    optimize_quantized_pointwise(model)
    with tempfile.TemporaryDirectory(dir=destination.parent) as work_dir:
        candidate = Path(work_dir) / destination.name
        onnx.save(model, candidate)
        onnx.checker.check_model(candidate)
        candidate.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    arguments = parser.parse_args()
    export_encoder(arguments.source, arguments.destination)

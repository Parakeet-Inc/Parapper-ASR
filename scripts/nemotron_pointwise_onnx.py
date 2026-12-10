"""Keep quantized Japanese Nemotron pointwise operations in time-major layout."""

from collections import defaultdict

import numpy as np
import onnx
from onnx import ModelProto, NodeProto, TensorProto, helper, numpy_helper


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unexpected Nemotron pointwise graph: {message}")


def _is_time_channel_transpose(node: NodeProto) -> bool:
    return node.op_type == "Transpose" and any(
        attr.name == "perm" and tuple(attr.ints) == (0, 2, 1) for attr in node.attribute
    )


def _other_input(node: NodeProto, name: str) -> str:
    return node.input[1] if node.input[0] == name else node.input[0]


def optimize_quantized_pointwise(model: ModelProto) -> int:
    """Lower the 24 quantized Conformer pairs without re-quantizing the weights."""
    graph = model.graph
    nodes = list(graph.node)
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    producers = {output: node for node in nodes for output in node.output}
    consumers = defaultdict(list)
    for node in nodes:
        for name in node.input:
            consumers[name].append(node)

    targets = []
    for node in nodes:
        if node.op_type != "ConvInteger":
            continue
        weight = initializers.get(node.input[1])
        if (weight is not None and weight.data_type == TensorProto.UINT8
                and len(weight.dims) == 3 and weight.dims[2] == 1):
            targets.append(node)
    if len(targets) != 48:
        return 0

    def next_op(node: NodeProto, op: str) -> NodeProto:
        followers = consumers[node.output[0]]
        _require(len(followers) == 1 and followers[0].op_type == op, f"{node.op_type} should feed {op}")
        return followers[0]

    removed = set()
    added = defaultdict(list)
    for index, conv in enumerate(targets):
        prefix = f"nemotron_pointwise_{index:02d}"
        attrs = {attr.name: helper.get_attribute_value(attr) for attr in conv.attribute}
        _require(attrs == {"dilations": [1], "group": 1, "kernel_shape": [1], "pads": [0, 0], "strides": [1]},
                 "only ungrouped pointwise convolutions preserve this layout")
        cast = next_op(conv, "Cast")
        product = next_op(cast, "Mul")
        dql = producers[conv.input[0]]
        _require(dql.op_type == "DynamicQuantizeLinear" and dql.output[2] == conv.input[2],
                 "expected dynamic activation scale and zero point")
        scales = producers[_other_input(product, cast.output[0])]
        _require(scales.op_type == "Mul" and dql.output[1] in scales.input,
                 "expected activation and weight scale product")

        weight, zero = conv.input[1], conv.input[3]
        scale = _other_input(scales, dql.output[1])
        _require(all(len(consumers[v]) == 1 for v in (weight, zero, scale, *dql.output, *scales.output)),
                 "quantized values must be private to the pointwise convolution")
        kernel = numpy_helper.to_array(initializers[weight])
        _require(tuple(initializers[scale].dims) == (1, kernel.shape[0], 1), "expected per-channel scale")
        _require(tuple(initializers[zero].dims) == () and int(numpy_helper.to_array(initializers[zero])) == 128,
                 "expected the original scalar UINT8 zero point")
        initializers[weight].CopyFrom(numpy_helper.from_array(kernel[:, :, 0].T.copy(), weight))
        flat_scale = numpy_helper.to_array(initializers[scale]).reshape(-1)
        initializers[scale].CopyFrom(numpy_helper.from_array(flat_scale, scale))

        source, target = dql.input[0], product.output[0]
        following = consumers[target]
        _require(len(following) == 1, "expected a single pointwise output consumer")
        after = following[0]
        if after.op_type == "Split":
            # Keep both INT8 MatMul and GLU time-major. Convert the smaller GLU output
            # back to channel-major for the cached depthwise convolution.
            before = producers[source]
            _require(_is_time_channel_transpose(before) and consumers[source] == [dql],
                     "expected channel-major input to the first pointwise convolution")
            axis = next((attr for attr in after.attribute if attr.name == "axis"), None)
            _require(axis is not None and axis.i == 1 and len(after.output) == 2, "expected channel-axis GLU split")
            gate, body = consumers[after.output[1]], consumers[after.output[0]]
            _require(len(gate) == len(body) == 1 and gate[0].op_type == "Sigmoid" and body[0].op_type == "Mul"
                     and tuple(consumers[gate[0].output[0]]) == tuple(body), "expected the two pointwise GLU branches")
            axis.i = 2
            source = before.input[0]
            removed.add(id(before))
            glu = body[0]
            original = glu.output[0]
            glu.output[0] = f"{prefix}_glu_ntc"
            added[id(glu)].append(helper.make_node("Transpose", [glu.output[0]], [original],
                                                   name=f"{prefix}_glu_to_nct", perm=[0, 2, 1]))
        else:
            # The SiLU feeding the second pointwise convolution commutes with transpose.
            # Keep both it and the resulting MatMul time-major for the residual addition.
            _require(_is_time_channel_transpose(after), "expected time-major output after the second convolution")
            activation = producers[source]
            act_inputs = [v for v in activation.input if v in producers and _is_time_channel_transpose(producers[v])]
            _require(activation.op_type == "Mul" and len(act_inputs) == 1, "expected transposed SiLU input")
            x = act_inputs[0]
            before = producers[x]
            sigmoid = producers[_other_input(activation, x)]
            _require(sigmoid.op_type == "Sigmoid" and sigmoid.input[0] == x
                     and {id(v) for v in consumers[x]} == {id(sigmoid), id(activation)}
                     and consumers[sigmoid.output[0]] == [activation] and consumers[source] == [dql],
                     "expected an isolated SiLU subgraph")
            activation.input[list(activation.input).index(x)] = before.input[0]
            sigmoid.input[0] = before.input[0]
            target = after.output[0]
            removed.update((id(before), id(after)))

        added[id(conv)].append(helper.make_node(
            "DynamicQuantizeMatMul", [source, weight, scale, zero], [target], name=prefix, domain="com.microsoft",
        ))
        removed.update(id(node) for node in (dql, conv, cast, scales, product))

    rewritten = []
    for node in nodes:
        if id(node) not in removed:
            rewritten.append(node)
        rewritten.extend(added[id(node)])
    del graph.node[:]
    del graph.value_info[:]
    graph.node.extend(rewritten)
    if not any(opset.domain == "com.microsoft" for opset in model.opset_import):
        model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    return len(targets)

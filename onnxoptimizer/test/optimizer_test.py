# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io
import os
import unittest
from collections import OrderedDict
from typing import Optional

import numpy as np  # type: ignore

try:
    import torch
    import torchvision as tv

    has_tv = True
except ImportError:
    has_tv = False

import onnx
import pytest
from onnx import (
    ModelProto,
    TensorProto,
    checker,
    helper,
    numpy_helper,
    parser,
    shape_inference,
)
from onnx.numpy_helper import to_array
from onnx.reference import ReferenceEvaluator

try:
    import onnxruntime as rt

    has_ort = True
except ImportError:
    has_ort = False

import onnxoptimizer

TensorShape = list[int]
TensorShapes = dict[Optional[str], TensorShape]

LATEST_STABLE_OPSET_VERSION = 13


class TestOptimizer(unittest.TestCase):
    def _compare(
        self,
        model_opt: onnx.ModelProto,
        model_ori: onnx.ModelProto,
        n_times: int = 5,
        input_shapes: TensorShapes | None = None,
        verbose=True,
    ) -> bool:
        """
        :param input_shapes: Shapes of generated random inputs
        :param model_opt: The simplified ONNX model
        :param model_ori: The original ONNX model
        :param n_times: Generate n random inputs
        """

        def get_shape_from_value_info_proto(v: onnx.ValueInfoProto) -> list[int]:
            return [dim.dim_value for dim in v.type.tensor_type.shape.dim]

        def get_value_info_all(m: onnx.ModelProto, name: str) -> onnx.ValueInfoProto | None:
            for v in m.graph.value_info:
                if v.name == name:
                    return v

            for v in m.graph.input:
                if v.name == name:
                    return v

            for v in m.graph.output:
                if v.name == name:
                    return v

            return None

        def get_shape(m: onnx.ModelProto, name: str) -> TensorShape:
            """
            Note: This method relies on onnx shape inference, which is not reliable. So only use it on input or output tensors
            """
            v = get_value_info_all(m, name)
            if v is not None:
                return get_shape_from_value_info_proto(v)
            raise RuntimeError(f'Cannot get shape of "{name}"')

        def get_elem_type(m: onnx.ModelProto, name: str) -> int | None:
            v = get_value_info_all(m, name)
            if v is not None:
                return v.type.tensor_type.elem_type
            return None

        def get_np_type_from_elem_type(elem_type: int) -> int:
            sizes = (
                None,
                np.float32,
                np.uint8,
                np.int8,
                np.uint16,
                np.int16,
                np.int32,
                np.int64,
                str,
                bool,
                np.float16,
                np.double,
                np.uint32,
                np.uint64,
                np.complex64,
                np.complex128,
                np.float16,
            )
            assert len(sizes) == 17
            size = sizes[elem_type]
            assert size is not None
            return size

        def get_input_names(model: onnx.ModelProto) -> list[str]:
            input_names = list(
                {ipt.name for ipt in model.graph.input}
                - {x.name for x in model.graph.initializer}
            )
            return input_names

        def generate_rand_input(model, input_shapes: TensorShapes | None = None):
            if input_shapes is None:
                input_shapes = {}
            input_names = get_input_names(model)
            full_input_shapes = {ipt: get_shape(model, ipt) for ipt in input_names}
            assert None not in input_shapes
            full_input_shapes.update(input_shapes)  # type: ignore
            for key in full_input_shapes:
                if np.prod(full_input_shapes[key]) <= 0:
                    raise RuntimeError(
                        f'The shape of input "{key}" has dynamic size, '
                        "please set an input shape manually"
                    )

            inputs = {
                ipt: np.array(
                    np.random.rand(*full_input_shapes[ipt]),
                    dtype=get_np_type_from_elem_type(get_elem_type(model, ipt)),
                )
                for ipt in input_names
            }
            return inputs

        def forward(
            model, inputs=None, input_shapes: TensorShapes | None = None
        ) -> dict[str, np.ndarray]:
            if input_shapes is None:
                input_shapes = {}
            sess_options = rt.SessionOptions()
            sess_options.graph_optimization_level = rt.GraphOptimizationLevel(0)
            sess_options.log_severity_level = 3
            sess = rt.InferenceSession(
                model.SerializeToString(),
                sess_options=sess_options,
                providers=["CPUExecutionProvider"],
            )
            if inputs is None:
                inputs = generate_rand_input(model, input_shapes=input_shapes)
            outputs = [x.name for x in sess.get_outputs()]
            run_options = rt.RunOptions()
            run_options.log_severity_level = 3
            res = OrderedDict(zip(outputs, sess.run(outputs, inputs, run_options=run_options)))
            return res

        if input_shapes is None:
            input_shapes = {}
        onnx.checker.check_model(model_opt)
        for _i in range(n_times):
            rand_input = generate_rand_input(model_opt, input_shapes=input_shapes)
            res_ori = forward(model_ori, inputs=rand_input)
            res_opt = forward(model_opt, inputs=rand_input)

            for name in res_opt:
                if not np.allclose(res_opt[name], res_ori[name], rtol=1e-4, atol=1e-5):
                    if verbose:
                        print(
                            f"Tensor {name} changes after optimization. The max diff is {np.max(np.abs(res_opt[name] - res_ori[name]))}."
                        )
                        print("After optimization:")
                        print(res_opt[name])
                        print("Before optimization:")
                        print(res_ori[name])
                        print("----------------")
                    return False
        return True

    # type: (Union[GraphProto, ModelProto], Sequence[Text], bool, **Any) -> ModelProto
    def _optimized(
        self,
        graph_or_model,
        opts,
        fixed_point=False,
        compare_result=True,
        check=True,
        input_shapes_for_comparing=None,
        **kwargs,
    ):
        if compare_result and not check:
            self.fail("compare_result cannot be True if check is False")

        if isinstance(graph_or_model, ModelProto):
            orig_model = graph_or_model
        else:
            opset_imports = kwargs.pop("opset_imports", None)
            if opset_imports is None:
                opset_imports = [helper.make_opsetid("", LATEST_STABLE_OPSET_VERSION)]

            orig_model = helper.make_model(
                graph_or_model,
                producer_name="onnx-test",
                opset_imports=opset_imports,
                ir_version=10,
                **kwargs,
            )
        if check:
            checker.check_model(orig_model)
        optimized_model = onnxoptimizer.optimize(orig_model, opts, fixed_point)
        # NOTE(daquexian): Some passes (like lift_lexical_references) generate illegal model intentionally
        if check:
            checker.check_model(optimized_model)
        if compare_result and len(optimized_model.graph.node) > 0:
            if has_ort:
                assert self._compare(
                    optimized_model, orig_model, input_shapes=input_shapes_for_comparing
                )
            else:
                print("Skip onnxruntime test because it is not installed.")
        return optimized_model

    # input_types and output_types are lists of triples of (name, type, shape)
    # NOTE(daquexian): only values that change across loop iterations should be in `input_types` and `output_types`. The pseudocode showing how loop op works is:
    # loop_value_inputs = graph_value_inputs
    # while cond:
    #   loop_value_outputs = body(loop_value_inputs)
    #   loop_value_inputs = loop_value_outputs
    # graph_value_outputs = loop_value_outputs
    def _make_fake_loop_op(
        self,
        body_nodes,  # type: Sequence[NodeProto]
        # type: Sequence[Tuple[TensorProto.DataType, Sequence[int], Text]]
        input_types,
        # type: Sequence[Tuple[TensorProto.DataType, Sequence[int], Text]]
        output_types,
        check_legality=True,
    ):  # type: (...) -> List[NodeProto]
        if check_legality:
            assert len(input_types) == len(output_types)
        zero = helper.make_tensor("trip_count_value", TensorProto.INT64, (), [1])
        true = helper.make_tensor("condition", TensorProto.BOOL, (), [True])
        # lcd is a dummy loop-carried dependency that only exists because
        # right now the schema checker is broken and assumes a variadic
        # input needs at least one value.
        graph_inputs = [
            helper.make_tensor_value_info("i", TensorProto.INT64, ()),
            helper.make_tensor_value_info("cond", TensorProto.BOOL, ()),
        ]
        for type, shape, name in input_types:
            graph_inputs.append(helper.make_tensor_value_info("_" + name, type, shape))
        graph_outputs = [helper.make_tensor_value_info("cond", TensorProto.BOOL, ())]
        for type, shape, name in output_types:
            graph_outputs.append(helper.make_tensor_value_info("_" + name, type, shape))
        body_graph = helper.make_graph(body_nodes, "body_graph", graph_inputs, graph_outputs)
        loop_inputs = ["trip_count", "condition"]
        loop_inputs.extend([name for _, _, name in input_types])
        # TODO: fix checker to accept 0-input variadic inputs
        if len(loop_inputs) == 2:
            loop_inputs.append("")
        loop_outputs = [name for _, _, name in output_types]
        retval_nodes = [
            helper.make_node("Constant", [], ["trip_count"], value=zero),
            helper.make_node("Constant", [], ["condition"], value=true),
            helper.make_node("Loop", loop_inputs, loop_outputs, body=body_graph),
        ]
        return retval_nodes

    def _make_fake_if_op(
        self,
        true_nodes,  # type: Sequence[NodeProto]
        false_nodes,  # type: Sequence[NodeProto]
        # type: Sequence[Tuple[TensorProto.DataType, Sequence[int], Text]]
        output_types,
    ):  # type: (...) -> List[NodeProto]
        true = helper.make_tensor("condition", TensorProto.BOOL, (), [True])
        true_graph = helper.make_graph(true_nodes, "true_graph", [], [])
        false_graph = helper.make_graph(false_nodes, "false_graph", [], [])
        if_inputs = ["condition"]
        if_outputs = [name for _, _, name in output_types]
        retval_nodes = [
            helper.make_node("Constant", [], ["condition"], value=true),
            helper.make_node(
                "If",
                if_inputs,
                if_outputs,
                then_branch=true_graph,
                else_branch=false_graph,
            ),
        ]
        return retval_nodes

    # fn is a function that takes a single node as argument
    # type: (GraphProto, Callable[[NodeProto], None]) -> None
    def _visit_all_nodes_recursive(self, graph, fn):
        for node in graph.node:
            fn(node)
            for attr in node.attribute:
                if attr.g is not None:
                    self._visit_all_nodes_recursive(attr.g, fn)
                if len(attr.graphs):
                    for gr in attr.graphs:
                        self._visit_all_nodes_recursive(gr, fn)

    def test_get_available_passes(self):  # type: () -> None
        # FIXME does not guarantees to be listing all
        graph = helper.make_graph([], "dummy_graph", [], [])
        list_of_passes = onnxoptimizer.get_available_passes()
        assert isinstance(list_of_passes, (list)) and len(list_of_passes) > 0
        for pass_name in list_of_passes:
            # If pass_name is invalid it throws a RuntimeError
            self._optimized(graph, [pass_name])

    def test_eliminate_identity_single_use(self):  # type: () -> None
        nodes = [
            helper.make_node("Add", ["X", "Y"], ["A"]),
            helper.make_node("Identity", ["A"], ["B"]),
        ]
        nodes.extend(
            self._make_fake_loop_op(
                [
                    helper.make_node("Relu", ["_B"], ["_B1"]),
                    helper.make_node("Identity", ["_B1"], ["_B2"]),
                ],
                [(TensorProto.FLOAT, (5,), "B")],
                [(TensorProto.FLOAT, (5,), "B2")],
            )
        )
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5,)),
            ],
            [
                helper.make_tensor_value_info("B", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("B2", TensorProto.FLOAT, (5,)),
            ],
        )
        optimized_model = self._optimized(graph, ["eliminate_identity"])

        # All identity nodes should have been eliminated
        def check_identity(node):  # type: (NodeProto) -> None
            assert node.op_type != "Identity"

        self._visit_all_nodes_recursive(optimized_model.graph, check_identity)
        # Use of the output from the Identity node in the main graph should
        # have been replaced with the input to the identity node
        assert len(optimized_model.graph.output) == 2
        assert optimized_model.graph.output[0].name == "B"
        # Use of the output from the Identity node in the loop graph should
        # have been replaced with the input to that identity node
        assert len(optimized_model.graph.node[3].attribute[0].g.output) == 2
        assert optimized_model.graph.node[3].attribute[0].g.output[1].name == "_B2"

    # type: () -> None
    def test_eliminate_identity_both_graph_input_and_output(self):
        # We should not eliminate an op when its input is also graph input,
        # and its output is also graph output, because we want to always keep
        # the name of graph input and output unchanged.
        identity = helper.make_node("Identity", ["A"], ["B"])
        graph = helper.make_graph(
            [identity],
            "test",
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, (5,))],
            [helper.make_tensor_value_info("B", TensorProto.FLOAT, (5,))],
        )
        optimized_model = self._optimized(graph, ["eliminate_identity"])

        assert optimized_model.graph == graph

    def test_eliminate_if_with_const_true_cond(self):  # type: () -> None
        true = helper.make_tensor("condition", TensorProto.BOOL, (), [True])

        subgraph_output_info = helper.make_tensor_value_info("C", TensorProto.FLOAT, (5,))

        sin = helper.make_node("Sin", ["A"], ["B"])
        hard_sigmoid = helper.make_node("HardSigmoid", ["B"], ["C"], alpha=0.4, beta=0.6)
        true_graph = helper.make_graph(
            [sin, hard_sigmoid], "true_graph", [], [subgraph_output_info]
        )

        identity = helper.make_node("Identity", ["A"], ["C"])
        false_graph = helper.make_graph([identity], "false_graph", [], [subgraph_output_info])

        graph = helper.make_graph(
            [
                helper.make_node("Constant", [], ["condition"], value=true),
                helper.make_node(
                    "If",
                    ["condition"],
                    ["result"],
                    then_branch=true_graph,
                    else_branch=false_graph,
                ),
            ],
            "test",
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, (5,))],
            [helper.make_tensor_value_info("result", TensorProto.FLOAT, (5,))],
        )
        optimized_model = self._optimized(graph, ["eliminate_if_with_const_cond"])
        assert len(optimized_model.graph.node) == 3
        assert optimized_model.graph.node[0].op_type == "Constant"
        assert optimized_model.graph.node[1].op_type == "Sin"
        assert optimized_model.graph.node[2].op_type == "HardSigmoid"

    def test_eliminate_if_with_const_false_cond(self):  # type: () -> None
        true = helper.make_tensor("condition", TensorProto.BOOL, (), [False])

        subgraph_output_info = helper.make_tensor_value_info("C", TensorProto.FLOAT, (5,))

        sin = helper.make_node("Sin", ["A"], ["B"])
        hard_sigmoid = helper.make_node("HardSigmoid", ["B"], ["C"], alpha=0.4, beta=0.6)
        true_graph = helper.make_graph(
            [sin, hard_sigmoid], "true_graph", [], [subgraph_output_info]
        )

        identity = helper.make_node("Identity", ["A"], ["C"])
        false_graph = helper.make_graph([identity], "false_graph", [], [subgraph_output_info])

        graph = helper.make_graph(
            [
                helper.make_node("Constant", [], ["condition"], value=true),
                helper.make_node(
                    "If",
                    ["condition"],
                    ["result"],
                    then_branch=true_graph,
                    else_branch=false_graph,
                ),
            ],
            "test",
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, (5,))],
            [helper.make_tensor_value_info("result", TensorProto.FLOAT, (5,))],
        )
        optimized_model = self._optimized(graph, ["eliminate_if_with_const_cond"])
        assert len(optimized_model.graph.node) == 2
        assert optimized_model.graph.node[0].op_type == "Constant"
        assert optimized_model.graph.node[1].op_type == "Identity"

    def test_eliminate_if_with_const_cond_with_subgraph_param(self):  # type: () -> None
        true = helper.make_tensor("condition", TensorProto.BOOL, (), [True])

        subgraph_output_info = helper.make_tensor_value_info("C", TensorProto.FLOAT, (5,))

        sin = helper.make_node("Sin", ["A"], ["B"])
        add = helper.make_node("Add", ["B", "D"], ["C"])
        true_graph = helper.make_graph(
            [sin, add],
            "true_graph",
            [],
            [subgraph_output_info],
            [numpy_helper.from_array(np.ones((5,), dtype=np.float32), name="D")],
        )

        identity = helper.make_node("Identity", ["A"], ["C"])
        false_graph = helper.make_graph([identity], "false_graph", [], [subgraph_output_info])

        graph = helper.make_graph(
            [
                helper.make_node("Constant", [], ["condition"], value=true),
                helper.make_node(
                    "If",
                    ["condition"],
                    ["result"],
                    then_branch=true_graph,
                    else_branch=false_graph,
                ),
            ],
            "test",
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, (5,))],
            [helper.make_tensor_value_info("result", TensorProto.FLOAT, (5,))],
        )
        optimized_model = self._optimized(graph, ["eliminate_if_with_const_cond"])
        assert len(optimized_model.graph.node) == 3
        assert optimized_model.graph.node[0].op_type == "Constant"
        assert optimized_model.graph.node[1].op_type == "Sin"
        assert optimized_model.graph.node[2].op_type == "Add"

    def test_eliminate_if_with_const_cond_with_subgraph_output_initializer(
        self,
    ):  # type: () -> None
        # Regression test for onnxsim/onnxsim#452. When constant folding (here
        # emulated with extract_constant_to_initializer) turns the taken
        # branch's Constant into a subgraph initializer, the branch output is
        # forwarded straight from that initializer with no producing node.
        # eliminate_if_with_const_cond used to look this output up in value_dict,
        # default-insert a null Value, and segfault when replaceAllUsesWith
        # dereferenced it.
        true = helper.make_tensor("condition", TensorProto.BOOL, (), [True])

        subgraph_output_info = helper.make_tensor_value_info("C", TensorProto.FLOAT, (5,))

        # The taken branch's output "C" is produced directly by a Constant node,
        # which extract_constant_to_initializer will turn into a forwarded
        # subgraph initializer.
        const = helper.make_node(
            "Constant",
            [],
            ["C"],
            value=numpy_helper.from_array(np.ones((5,), dtype=np.float32)),
        )
        true_graph = helper.make_graph([const], "true_graph", [], [subgraph_output_info])

        identity = helper.make_node("Identity", ["A"], ["C"])
        false_graph = helper.make_graph([identity], "false_graph", [], [subgraph_output_info])

        graph = helper.make_graph(
            [
                helper.make_node("Constant", [], ["condition"], value=true),
                helper.make_node(
                    "If",
                    ["condition"],
                    ["result"],
                    then_branch=true_graph,
                    else_branch=false_graph,
                ),
            ],
            "test",
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, (5,))],
            [helper.make_tensor_value_info("result", TensorProto.FLOAT, (5,))],
        )
        optimized_model = self._optimized(
            graph,
            ["extract_constant_to_initializer", "eliminate_if_with_const_cond"],
        )
        # The If node must be inlined away without crashing, leaving the
        # forwarded initializer as the source of the graph output.
        assert all(node.op_type != "If" for node in optimized_model.graph.node)

    def test_eliminate_identity_graph_output(self):  # type: () -> None
        add = helper.make_node("Add", ["X", "Y"], ["A"])
        identity = helper.make_node("Identity", ["A"], ["B"])
        graph = helper.make_graph(
            [add, identity],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5,)),
            ],
            [helper.make_tensor_value_info("B", TensorProto.FLOAT, (5,))],
        )
        optimized_model = self._optimized(graph, ["eliminate_identity"])

        for node in optimized_model.graph.node:
            assert node.op_type != "Identity"
        assert (
            len(optimized_model.graph.output) == 1
            and optimized_model.graph.output[0].name == "B"
        )
        assert len(optimized_model.graph.node) == 1

    def test_eliminate_identity_multiple_uses(self):  # type: () -> None
        identity = helper.make_node("Identity", ["X"], ["Y"])
        add = helper.make_node("Add", ["Z", "Y"], ["A"])
        mul = helper.make_node("Mul", ["A", "Y"], ["B"])
        graph = helper.make_graph(
            [identity, add, mul],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("Z", TensorProto.FLOAT, (5,)),
            ],
            [helper.make_tensor_value_info("B", TensorProto.FLOAT, (5,))],
        )
        optimized_model = self._optimized(graph, ["eliminate_identity"])

        for node in optimized_model.graph.node:
            assert node.op_type != "Identity"
        assert len(optimized_model.graph.node) == 2

    def test_not_fuse_non_nop_flatten(self):
        identity = helper.make_node("Identity", ["A"], ["X"])
        flatten = helper.make_node("Flatten", ["X"], ["B"], axis=2)
        graph = helper.make_graph(
            [identity, flatten],
            "test",
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, (1, 10, 3, 1, 1))],
            [helper.make_tensor_value_info("B", TensorProto.FLOAT, (10, 3))],
        )

        optimized_model = self._optimized(graph, ["eliminate_nop_flatten"])

        assert len(optimized_model.graph.node) == 2
        assert optimized_model.graph.node[0].op_type == "Identity"
        assert optimized_model.graph.node[1].op_type == "Flatten"

    def test_nop_flatten_axis0_graph_output(self):
        add = helper.make_node("Add", ["X", "Y"], ["A"])
        flatten = helper.make_node("Flatten", ["A"], ["B"], axis=0)
        graph = helper.make_graph(
            [add, flatten],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 10)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1, 10)),
            ],
            [helper.make_tensor_value_info("B", TensorProto.FLOAT, (1, 10))],
            # the tensor_value_info of "A" is necessary to this optimizer
            value_info=[helper.make_tensor_value_info("A", TensorProto.FLOAT, (1, 10))],
        )
        # The existence of shape infos of graoh outputs is checked in _optimized
        optimized_model = self._optimized(graph, ["eliminate_nop_flatten"])

        assert len(optimized_model.graph.node) == 1
        assert optimized_model.graph.node[0].op_type == "Add"

    def test_nop_flatten_axis0(self):
        identity = helper.make_node("Identity", ["A"], ["X"])
        flatten = helper.make_node("Flatten", ["X"], ["B"], axis=0)
        graph = helper.make_graph(
            [identity, flatten],
            "test",
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, (1, 10))],
            [helper.make_tensor_value_info("B", TensorProto.FLOAT, (1, 10))],
            value_info=[helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 10))],
        )

        optimized_model = self._optimized(graph, ["eliminate_nop_flatten"])

        assert len(optimized_model.graph.node) == 1
        assert optimized_model.graph.node[0].op_type == "Identity"

    def test_nop_flatten_axis1(self):
        identity = helper.make_node("Identity", ["A"], ["X"])
        flatten = helper.make_node("Flatten", ["X"], ["B"], axis=1)
        graph = helper.make_graph(
            [identity, flatten],
            "test",
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, (2, 3))],
            [helper.make_tensor_value_info("B", TensorProto.FLOAT, (2, 3))],
            value_info=[helper.make_tensor_value_info("X", TensorProto.FLOAT, (2, 3))],
        )

        optimized_model = self._optimized(graph, ["eliminate_nop_flatten"])

        assert len(optimized_model.graph.node) == 1
        assert optimized_model.graph.node[0].op_type == "Identity"

    def test_eliminate_duplicate_initializer(self):  # type: () -> None
        types = [
            (TensorProto.INT32, np.int32),
            (TensorProto.INT64, np.int64),
            (TensorProto.FLOAT, np.float32),
            (TensorProto.DOUBLE, np.float64),
        ]
        for tp_type, np_type in types:
            add_1 = helper.make_node("Add", ["A", "I_0"], ["B"])
            add_2 = helper.make_node("Add", ["B", "I_1"], ["C"])
            i = np.random.rand(5).astype(np_type)
            graph = helper.make_graph(
                [add_1, add_2],
                "test",
                [helper.make_tensor_value_info("A", tp_type, (5,))],
                [helper.make_tensor_value_info("C", tp_type, (5,))],
                [
                    helper.make_tensor("I_0", tp_type, dims=(5,), vals=i.tobytes(), raw=True),
                    helper.make_tensor("I_1", tp_type, dims=(5,), vals=i.tobytes(), raw=True),
                ],
            )
            optimized_model = self._optimized(graph, ["eliminate_duplicate_initializer"])
            assert len(optimized_model.graph.node) == 2
            assert len(optimized_model.graph.initializer) == 1
            assert len(optimized_model.graph.input) == 1
            assert optimized_model.graph.node[0].input[1] == "I_0"

    def test_nop_cast(self):  # type: () -> None
        identity = helper.make_node("Identity", ["X"], ["A"])
        cast = helper.make_node("Cast", ["A"], ["B"], to=TensorProto.FLOAT)
        graph = helper.make_graph(
            [identity, cast],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (2, 3))],
            [helper.make_tensor_value_info("B", TensorProto.FLOAT, (2, 3))],
            value_info=[helper.make_tensor_value_info("A", TensorProto.FLOAT, (2, 3))],
        )

        optimized_model = self._optimized(graph, ["eliminate_nop_cast"])

        assert len(optimized_model.graph.node) == 1
        assert optimized_model.graph.node[0].op_type == "Identity"

    def test_nop_transpose_graph_output(self):  # type: () -> None
        add = helper.make_node("Add", ["X", "Y"], ["A"])
        trans = helper.make_node("Transpose", ["A"], ["B"], perm=[0, 1])
        graph = helper.make_graph(
            [add, trans],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (2, 3)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (2, 3)),
            ],
            [helper.make_tensor_value_info("B", TensorProto.FLOAT, (2, 3))],
        )
        # The existence of shape infos of graoh outputs is checked in _optimized
        optimized_model = self._optimized(graph, ["eliminate_nop_transpose"])

        def check_transpose(node):  # type: (NodeProto) -> None
            assert node.op_type != "Transpose"

        self._visit_all_nodes_recursive(optimized_model.graph, check_transpose)
        assert len(optimized_model.graph.node) == 1

    def test_nop_transpose(self):  # type: () -> None
        nodes = [
            helper.make_node("Identity", ["A"], ["X"]),
            helper.make_node("Transpose", ["X"], ["Y"], perm=[0, 1]),
        ]
        nodes.extend(
            self._make_fake_loop_op(
                [
                    helper.make_node("Identity", ["_Y"], ["Y1"]),
                    helper.make_node("Transpose", ["Y1"], ["_Y2"], perm=[0, 1]),
                ],
                [(TensorProto.FLOAT, (2, 3), "Y")],
                [(TensorProto.FLOAT, (2, 3), "Y2")],
            )
        )
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, (2, 3))],
            [
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (2, 3)),
                helper.make_tensor_value_info("Y2", TensorProto.FLOAT, (2, 3)),
            ],
            value_info=[helper.make_tensor_value_info("X", TensorProto.FLOAT, (2, 3))],
        )
        optimized_model = self._optimized(graph, ["eliminate_nop_transpose"])

        def check_transpose(node):  # type: (NodeProto) -> None
            assert node.op_type != "Transpose"

        self._visit_all_nodes_recursive(optimized_model.graph, check_transpose)
        # Use of the output from the Transpose node in the main graph should
        # have been replaced with the input to the identity node
        assert len(optimized_model.graph.output) == 2
        assert optimized_model.graph.output[0].name == "Y"
        # Use of the output from the Transpose node in the loop graph should
        # have been replaced with the input to that identity node
        assert len(optimized_model.graph.node[3].attribute[0].g.output) == 2
        assert optimized_model.graph.node[3].attribute[0].g.output[1].name == "_Y2"

    def test_nop_transpose_default(self):  # type: () -> None
        identity = helper.make_node("Identity", ["A"], ["X"])
        trans = helper.make_node("Transpose", ["X"], ["Y"])
        graph = helper.make_graph(
            [identity, trans],
            "test",
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, (2, 3))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (3, 2))],
        )
        optimized_model = self._optimized(graph, ["eliminate_nop_transpose"])

        assert optimized_model.graph == graph

    def test_nop_pad_opset10(self):  # type: () -> None
        identity = helper.make_node("Identity", ["A"], ["X"])
        pad = helper.make_node("Pad", ["X"], ["Y"], pads=[0, 0, 0, 0])
        graph = helper.make_graph(
            [identity, pad],
            "test",
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, (2, 3))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (2, 3))],
        )
        optimized_model = self._optimized(
            graph,
            ["eliminate_nop_pad"],
            False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        def check_pad(node):  # type: (NodeProto) -> None
            assert node.op_type != "Pad"

        self._visit_all_nodes_recursive(optimized_model.graph, check_pad)
        assert len(optimized_model.graph.output) == 1
        assert optimized_model.graph.output[0].name == "Y"
        assert len(optimized_model.graph.node) == 1

    def test_nop_pad_graph_output(self):  # type: () -> None
        add = helper.make_node("Add", ["X", "Y"], ["A"])
        pad = helper.make_node("Pad", ["A", "Pads"], ["B"])
        graph = helper.make_graph(
            [add, pad],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5,)),
            ],
            [helper.make_tensor_value_info("B", TensorProto.FLOAT, (5,))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(2,),
                    vals=np.array([0, 0]).astype(np.int64).tobytes(),
                    raw=True,
                )
            ],
        )
        # The existence of shape infos of graoh outputs is checked in _optimized
        optimized_model = self._optimized(graph, ["eliminate_nop_pad"])

        def check_pad(node):  # type: (NodeProto) -> None
            assert node.op_type != "Pad"

        self._visit_all_nodes_recursive(optimized_model.graph, check_pad)
        assert len(optimized_model.graph.node) == 1

    def test_nop_pad(self):  # type: () -> None
        identity = helper.make_node("Identity", ["A"], ["X"])
        pad = helper.make_node("Pad", ["X", "Pads"], ["Y"])
        graph = helper.make_graph(
            [identity, pad],
            "test",
            [
                helper.make_tensor_value_info("A", TensorProto.FLOAT, (2, 3)),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (2, 3))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(4,),
                    vals=np.array([0, 0, 0, 0]).astype(np.int64).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["eliminate_nop_pad"])

        def check_pad(node):  # type: (NodeProto) -> None
            assert node.op_type != "Pad"

        self._visit_all_nodes_recursive(optimized_model.graph, check_pad)
        assert len(optimized_model.graph.output) == 1
        assert optimized_model.graph.output[0].name == "Y"
        assert len(optimized_model.graph.node) == 1

    def test_nop_pad_default_opset10(self):  # type: () -> None
        identity = helper.make_node("Identity", ["A"], ["X"])
        pad = helper.make_node("Pad", ["X"], ["Y"], pads=[0, 0, 1, 1])
        graph = helper.make_graph(
            [identity, pad],
            "test",
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, (2, 3))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (2, 4))],
        )
        optimized_model = self._optimized(
            graph,
            ["eliminate_nop_pad"],
            False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        assert len(list(optimized_model.graph.node)) == 2
        assert optimized_model.graph == graph

    def test_nop_pad_default(self):  # type: () -> None
        identity = helper.make_node("Identity", ["A"], ["X"])
        pad = helper.make_node("Pad", ["X", "Pads"], ["Y"])
        graph = helper.make_graph(
            [identity, pad],
            "test",
            [
                helper.make_tensor_value_info("A", TensorProto.FLOAT, (2, 3)),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (2, 4))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(4,),
                    vals=np.array([0, 1, 0, 0]).astype(np.int64).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["eliminate_nop_pad"])

        assert len(list(optimized_model.graph.node)) == 2
        assert optimized_model.graph == graph

    def test_eliminate_unused_initializer(self):  # type: () -> None
        add = helper.make_node("Add", ["X", "Y"], ["Z"])
        graph = helper.make_graph(
            [add],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 2)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1, 2)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 2))],
            [
                helper.make_tensor(
                    "A",
                    TensorProto.FLOAT,
                    dims=(2, 3),
                    vals=np.random.randn(2, 3).astype(np.float32).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["eliminate_unused_initializer"])

        assert len(list(optimized_model.graph.initializer)) == 0

    def test_eliminate_unused_initializer_input(self):  # type: () -> None
        add = helper.make_node("Add", ["X", "Y"], ["Z"])
        graph = helper.make_graph(
            [add],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 2)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1, 2)),
                helper.make_tensor_value_info("A", TensorProto.FLOAT, (2, 3)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 2))],
            [
                helper.make_tensor(
                    "A",
                    TensorProto.FLOAT,
                    dims=(2, 3),
                    vals=np.random.randn(2, 3).astype(np.float32).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["eliminate_unused_initializer"])

        assert len(list(optimized_model.graph.initializer)) == 0
        assert len(optimized_model.graph.input) == 2

    # type: () -> None
    def test_eliminate_unused_initializer_no_eliminate_used_default(self):
        add = helper.make_node("Add", ["X", "A"], ["Z"])
        graph = helper.make_graph(
            [add],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 2)),
                helper.make_tensor_value_info("A", TensorProto.FLOAT, (1, 2)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 2))],
            [
                helper.make_tensor(
                    "A",
                    TensorProto.FLOAT,
                    dims=(1, 2),
                    vals=np.random.randn(1, 2).astype(np.float32).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["eliminate_unused_initializer"])

        assert len(list(optimized_model.graph.initializer)) == 1

    # type: () -> None
    def test_eliminate_unused_initializer_no_eliminate_used(self):
        nodes = [helper.make_node("Add", ["X", "A"], ["Z"])]
        nodes.extend(
            self._make_fake_loop_op(
                [helper.make_node("Add", ["_X", "A"], ["_Z2"])],
                [(TensorProto.FLOAT, (1, 2), "X")],
                [(TensorProto.FLOAT, (1, 2), "Z2")],
            )
        )
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 2)),
                helper.make_tensor_value_info("A", TensorProto.FLOAT, (1, 2)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 2))],
            [
                helper.make_tensor(
                    "A",
                    TensorProto.FLOAT,
                    dims=(1, 2),
                    vals=np.random.randn(1, 2).astype(np.float32).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["eliminate_unused_initializer"])

        # Add, Constant (trip count), Constant (cond), Loop
        assert len(list(optimized_model.graph.node)) == 4
        assert optimized_model.graph.node[0].op_type == "Add"
        assert optimized_model.graph.output[0].name == "Z"
        # Add
        assert len(optimized_model.graph.node[3].attribute[0].g.node) == 1
        assert optimized_model.graph.node[3].attribute[0].g.node[0].op_type == "Add"
        assert optimized_model.graph.node[3].attribute[0].g.output[1].name == "_Z2"

        assert len(list(optimized_model.graph.initializer)) == 1

    # type: () -> None
    def test_eliminate_unused_initializer_no_eliminate_output(self):
        add = helper.make_node("Add", ["X", "Y"], ["Z"])
        graph = helper.make_graph(
            [add],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 2)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1, 2)),
                helper.make_tensor_value_info("A", TensorProto.FLOAT, (2, 3)),
            ],
            [
                helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 2)),
                helper.make_tensor_value_info("A", TensorProto.FLOAT, (2, 3)),
            ],
            [
                helper.make_tensor(
                    "A",
                    TensorProto.FLOAT,
                    dims=(2, 3),
                    vals=np.random.randn(2, 3).astype(np.float32).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["eliminate_unused_initializer"])

        assert len(list(optimized_model.graph.initializer)) == 1
        assert "Z" in [o.name for o in optimized_model.graph.output]

    def test_extract_constant_to_initializer(self):  # type: () -> None
        conv = helper.make_node("Conv", ["X", "Y"], ["Z"])
        constant = helper.make_node(
            "Constant",
            [],
            ["A"],
            value=helper.make_tensor(
                name="bias",
                data_type=TensorProto.FLOAT,
                dims=(16, 1, 1),
                vals=np.random.randn(16).astype(np.float32).tolist(),
            ),
        )
        add = helper.make_node("Add", ["Z", "A"], ["B"])
        graph = helper.make_graph(
            [conv, constant, add],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 3, 3)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (16, 5, 3, 3)),
            ],
            [helper.make_tensor_value_info("B", TensorProto.FLOAT, (1, 16, 1, 1))],
        )
        optimized_model = self._optimized(graph, ["extract_constant_to_initializer"])

        self.assertEqual(len(optimized_model.graph.initializer), 1)
        init = optimized_model.graph.initializer[0]
        self.assertEqual(init.name, "A")
        self.assertEqual(init.dims, [16, 1, 1])
        self.assertEqual(init.data_type, TensorProto.FLOAT)

        self.assertEqual([n.op_type for n in optimized_model.graph.node], ["Conv", "Add"])

    def test_fuse_concats(self):  # type: () -> None
        nodes = [
            helper.make_node("Concat", ["A", "B", "C"], ["X"], axis=0),
            helper.make_node("Concat", ["D", "E", "F"], ["Y"], axis=0),
            helper.make_node("Concat", ["X", "G", "Y"], ["Z"], axis=0),
        ]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info("A", TensorProto.FLOAT, (2, 3, 4)),
                helper.make_tensor_value_info("B", TensorProto.FLOAT, (4, 3, 4)),
                helper.make_tensor_value_info("C", TensorProto.FLOAT, (2, 3, 4)),
                helper.make_tensor_value_info("D", TensorProto.FLOAT, (4, 3, 4)),
                helper.make_tensor_value_info("E", TensorProto.FLOAT, (2, 3, 4)),
                helper.make_tensor_value_info("F", TensorProto.FLOAT, (4, 3, 4)),
                helper.make_tensor_value_info("G", TensorProto.FLOAT, (4, 3, 4)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (22, 3, 4))],
        )
        optimized_model = self._optimized(
            graph, ["fuse_consecutive_concats"], True
        )  # two passes are needed to simplify the graph to its simplest state.

        assert len(optimized_model.graph.node) == 1
        assert len(optimized_model.graph.node[0].input) == 7
        assert optimized_model.graph.node[0].input == [
            "A",
            "B",
            "C",
            "G",
            "D",
            "E",
            "F",
        ]
        assert optimized_model.graph.node[0].op_type == "Concat"

    def test_fuse_concats_different_axis(self):  # type: () -> None
        nodes = [
            helper.make_node("Concat", ["A", "B", "C"], ["X"], axis=0),
            helper.make_node("Concat", ["D", "E", "F"], ["Y"], axis=1),
            helper.make_node("Concat", ["X", "Y"], ["Z"], axis=2),
        ]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info("A", TensorProto.FLOAT, (2, 9, 4)),
                helper.make_tensor_value_info("B", TensorProto.FLOAT, (4, 9, 4)),
                helper.make_tensor_value_info("C", TensorProto.FLOAT, (2, 9, 4)),
                helper.make_tensor_value_info("D", TensorProto.FLOAT, (8, 3, 4)),
                helper.make_tensor_value_info("E", TensorProto.FLOAT, (8, 3, 4)),
                helper.make_tensor_value_info("F", TensorProto.FLOAT, (8, 3, 4)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (8, 9, 8))],
        )
        optimized_model = self._optimized(graph, ["fuse_consecutive_concats"])

        assert optimized_model.graph == graph

    def test_fuse_transpose(self):  # type: () -> None
        nodes = [
            helper.make_node("Transpose", ["X"], ["Y"], perm=[1, 0, 2]),
            helper.make_node("Transpose", ["Y"], ["Z"], perm=[2, 0, 1]),
            helper.make_node("Transpose", ["Z"], ["A"], perm=[2, 0, 1]),
        ]
        nodes.extend(
            self._make_fake_loop_op(
                [
                    helper.make_node("Transpose", ["_X"], ["_Y2"], perm=[1, 0, 2]),
                    helper.make_node("Transpose", ["_Y2"], ["_Y3"], perm=[2, 0, 1]),
                    helper.make_node("Transpose", ["_Y3"], ["_Y4"], perm=[2, 0, 1]),
                ],
                [(TensorProto.FLOAT, (2, 3, 4), "X")],
                [(TensorProto.FLOAT, (2, 4, 3), "Y4")],
            )
        )
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (2, 3, 4))],
            [
                helper.make_tensor_value_info("A", TensorProto.FLOAT, (2, 4, 3)),
                helper.make_tensor_value_info("Y4", TensorProto.FLOAT, (4, 3, 2)),
            ],
        )
        original_model = helper.make_model(graph)
        shape_inference.infer_shapes(original_model)
        optimized_model = self._optimized(graph, ["fuse_consecutive_transposes"])
        shape_inference.infer_shapes(optimized_model)

        # Transpose, Constant (trip count), Constant (cond), Loop
        assert len(list(optimized_model.graph.node)) == 4
        # Transpose
        assert len(optimized_model.graph.node[3].attribute[0].g.node) == 1

    def test_fuse_transpose_default_graph_output(self):  # type: () -> None
        add = helper.make_node("Add", ["X", "Y"], ["A"])
        trans1 = helper.make_node("Transpose", ["A"], ["B"])
        trans2 = helper.make_node("Transpose", ["B"], ["C"])
        graph = helper.make_graph(
            [add, trans1, trans2],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (2, 3)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (2, 3)),
            ],
            [helper.make_tensor_value_info("C", TensorProto.FLOAT, (2, 3))],
        )
        # The existence of shape infos of graoh outputs is checked in _optimized
        optimized_model = self._optimized(
            graph, ["fuse_consecutive_transposes", "eliminate_deadend"]
        )

        def check_transpose(node):  # type: (NodeProto) -> None
            assert node.op_type != "Transpose"

        self._visit_all_nodes_recursive(optimized_model.graph, check_transpose)
        assert len(optimized_model.graph.node) == 1

    def test_fuse_transpose_default(self):  # type: () -> None
        identity1 = helper.make_node("Identity", ["A"], ["X"])
        trans1 = helper.make_node("Transpose", ["X"], ["Y"])
        trans2 = helper.make_node("Transpose", ["Y"], ["Z"])
        identity2 = helper.make_node("Identity", ["Z"], ["B"])
        graph = helper.make_graph(
            [identity1, trans1, trans2, identity2],
            "test",
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, (2, 3, 4))],
            [helper.make_tensor_value_info("B", TensorProto.FLOAT, (2, 3, 4))],
        )
        optimized_model = self._optimized(
            graph, ["fuse_consecutive_transposes", "eliminate_deadend"]
        )

        assert len(list(optimized_model.graph.node)) == 2
        assert optimized_model.graph.node[0].op_type == "Identity"
        assert optimized_model.graph.node[1].op_type == "Identity"

    def test_fuse_transpose_default_no_fuse(self):  # type: () -> None
        identity1 = helper.make_node("Identity", ["A"], ["X"])
        trans1 = helper.make_node("Transpose", ["X"], ["Y"])
        trans2 = helper.make_node("Transpose", ["Y"], ["Z"], perm=[0, 1, 2])
        identity2 = helper.make_node("Identity", ["Z"], ["B"])
        graph = helper.make_graph(
            [identity1, trans1, trans2, identity2],
            "test",
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, (2, 3, 4))],
            [helper.make_tensor_value_info("B", TensorProto.FLOAT, (4, 3, 2))],
        )
        optimized_model = self._optimized(graph, ["fuse_consecutive_transposes"])

        assert len(list(optimized_model.graph.node)) == 4
        assert optimized_model.graph == graph

    def test_fuse_transpose_into_gemm(self):  # type: () -> None
        nodes = [
            helper.make_node("Transpose", ["X"], ["A"], perm=[1, 0]),
            helper.make_node("Transpose", ["Y"], ["B"], perm=[1, 0]),
            helper.make_node("Gemm", ["A", "B", "C"], ["Z"]),
        ]
        nodes.extend(
            self._make_fake_loop_op(
                [
                    helper.make_node("Transpose", ["_X"], ["_A"], perm=[1, 0]),
                    helper.make_node("Transpose", ["Y"], ["_B"], perm=[1, 0]),
                    helper.make_node("Gemm", ["_A", "_B", "C"], ["_Z2"]),
                ],
                [(TensorProto.FLOAT, (2, 3), "X")],
                [(TensorProto.FLOAT, (3, 5), "Z2")],
            )
        )
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (2, 3)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5, 2)),
                helper.make_tensor_value_info("C", TensorProto.FLOAT, (3, 5)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (3, 5))],
        )
        optimized_model = self._optimized(graph, ["fuse_transpose_into_gemm"])

        # Gemm, Constant (trip count), Constant (cond), Loop
        assert len(list(optimized_model.graph.node)) == 4
        assert optimized_model.graph.node[0].op_type == "Gemm"
        # Gemm
        assert len(optimized_model.graph.node[3].attribute[0].g.node) == 1
        assert optimized_model.graph.node[3].attribute[0].g.node[0].op_type == "Gemm"

    def _conv_mul_graph(self, scale_shape, with_bias):
        # Conv(X, W[, B]) -> Mul(., S), with constant W/B/S.
        C_out, C_in, k = 4, 3, 3
        W = np.random.rand(C_out, C_in, k, k).astype(np.float32)
        S = np.random.rand(*scale_shape).astype(np.float32)
        inits = [
            numpy_helper.from_array(W, "W"),
            numpy_helper.from_array(S, "S"),
        ]
        conv_inputs = ["X", "W"]
        if with_bias:
            B = np.random.rand(C_out).astype(np.float32)
            inits.append(numpy_helper.from_array(B, "B"))
            conv_inputs.append("B")
        nodes = [
            helper.make_node("Conv", conv_inputs, ["Z"], pads=[1, 1, 1, 1]),
            helper.make_node("Mul", ["Z", "S"], ["Y"]),
        ]
        return helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, C_in, 8, 8))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1, C_out, 8, 8))],
            initializer=inits,
        )

    def _conv_output_feeds_mul(self, model):
        conv_outputs = {
            o for n in model.graph.node if n.op_type == "Conv" for o in n.output
        }
        return any(
            n.op_type == "Mul" and any(i in conv_outputs for i in n.input)
            for n in model.graph.node
        )

    def test_fuse_mul_into_conv_per_channel(self):  # type: () -> None
        # A per-output-channel scale (shape [1, C, 1, 1]) is folded into the Conv
        # weights, so no Mul consumes the Conv output any more. _optimized also
        # checks numerical equivalence via onnxruntime.
        for with_bias in (True, False):
            graph = self._conv_mul_graph((1, 4, 1, 1), with_bias)
            optimized_model = self._optimized(graph, ["fuse_mul_into_conv"])
            assert (
                sum(n.op_type == "Conv" for n in optimized_model.graph.node) == 1
            )
            assert not self._conv_output_feeds_mul(optimized_model)

    def test_fuse_mul_into_conv_scalar(self):  # type: () -> None
        graph = self._conv_mul_graph((1,), True)
        optimized_model = self._optimized(graph, ["fuse_mul_into_conv"])
        assert not self._conv_output_feeds_mul(optimized_model)

    def test_fuse_mul_into_conv_no_fuse_non_channel_scale(self):  # type: () -> None
        # A per-pixel scale ([1, 1, H, W]) is not a per-channel scale and must not
        # be folded into the weights.
        graph = self._conv_mul_graph((1, 1, 8, 8), False)
        optimized_model = self._optimized(graph, ["fuse_mul_into_conv"])
        assert self._conv_output_feeds_mul(optimized_model)

    def test_fuse_add_bias_into_conv_with_scalar_bias(self):  # type: () -> None
        nodes = [
            helper.make_node("Conv", ["X", "Y"], ["Z"]),
            helper.make_node("Add", ["Z", "A"], ["B"]),
        ]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 3, 3)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (16, 5, 3, 3)),
                helper.make_tensor_value_info("A", TensorProto.FLOAT, ()),
            ],
            [helper.make_tensor_value_info("B", TensorProto.FLOAT, (1, 16, 1, 1))],
        )
        optimized_model = self._optimized(graph, ["fuse_add_bias_into_conv"])

        # Unsqueeze, Conv
        assert len(optimized_model.graph.node) == 4
        assert optimized_model.graph.node[0].op_type == "Unsqueeze"
        assert optimized_model.graph.node[1].op_type == "Constant"
        assert optimized_model.graph.node[2].op_type == "Tile"
        assert optimized_model.graph.node[3].op_type == "Conv"

    def test_fuse_add_bias_into_conv_use_weight_shape(self):  # type: () -> None
        nodes = [
            helper.make_node("Conv", ["X", "Y"], ["Z"]),
            helper.make_node("Add", ["Z", "A"], ["B"]),
        ]
        # FIXME(daquexian): It looks like subgraph cannot get value info from parent subgraph
        # nodes.extend(self._make_fake_loop_op(
        #     [helper.make_node("Conv", ["_X", "Y"], ["_Z"]),
        #      helper.make_node("Add", ["_Z", "A"], ["_B2"])],
        #     [(TensorProto.FLOAT, (1, 5, 3, 3), "X")],
        #     [(TensorProto.FLOAT, (1, 16, 1, 1), "B2")]))
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 3, 3)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (16, 5, 3, 3)),
                helper.make_tensor_value_info("A", TensorProto.FLOAT, (16, 1, 1)),
            ],
            [helper.make_tensor_value_info("B", TensorProto.FLOAT, (1, 16, 1, 1))],
        )
        optimized_model = self._optimized(graph, ["fuse_add_bias_into_conv"])

        # # Squeeze, Conv, Constant (trip count), Constant (condition), Loop
        # assert len(list(optimized_model.graph.node)) == 5
        assert len(list(optimized_model.graph.node)) == 2
        assert optimized_model.graph.node[0].op_type == "Squeeze"
        assert optimized_model.graph.node[1].op_type == "Conv"
        assert optimized_model.graph.output[0].name == "B"
        # # Squeeze, Conv
        # assert len(optimized_model.graph.node[4].attribute[0].g.node) == 2
        # assert optimized_model.graph.node[4].attribute[0].g.node[0].op_type == 'Squeeze'
        # assert optimized_model.graph.node[4].attribute[0].g.node[1].op_type == 'Conv'
        # # Output 1 since 0 is 'cond'
        # assert optimized_model.graph.node[4].attribute[0].g.output[1].name == 'B2'

    # type: () -> None
    def test_fuse_add_bias_into_conv_use_weight_shape_with_tile(self):
        conv = helper.make_node("Conv", ["X", "Y"], ["Z"])
        add = helper.make_node("Add", ["Z", "A"], ["B"])
        graph = helper.make_graph(
            [conv, add],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 3, 3)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (16, 5, 3, 3)),
                helper.make_tensor_value_info("A", TensorProto.FLOAT, (1,)),
            ],
            [helper.make_tensor_value_info("B", TensorProto.FLOAT, (1, 16, 1, 1))],
        )
        optimized_model = self._optimized(graph, ["fuse_add_bias_into_conv"])

        assert len(list(optimized_model.graph.node)) == 3
        assert len(optimized_model.graph.value_info) == 1
        assert (
            optimized_model.graph.value_info[0].type.tensor_type.elem_type == TensorProto.INT64
        )
        assert len(optimized_model.graph.value_info[0].type.tensor_type.shape.dim) == 1
        assert optimized_model.graph.node[0].op_type == "Constant"
        assert optimized_model.graph.node[1].op_type == "Tile"
        assert optimized_model.graph.node[2].op_type == "Conv"
        assert optimized_model.graph.output[0].name == "B"

    def test_fuse_add_bias_into_conv_use_conv_shape(self):  # type: () -> None
        sub = helper.make_node("Sub", ["M", "N"], ["Y"])
        conv = helper.make_node("Conv", ["X", "Y"], ["Z"])
        add = helper.make_node("Add", ["Z", "A"], ["B"])
        graph = helper.make_graph(
            [sub, conv, add],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 3, 3)),
                helper.make_tensor_value_info("M", TensorProto.FLOAT, (16, 5, 3, 3)),
                helper.make_tensor_value_info("N", TensorProto.FLOAT, (16, 5, 3, 3)),
                helper.make_tensor_value_info("A", TensorProto.FLOAT, (1, 16, 1, 1)),
            ],
            [helper.make_tensor_value_info("B", TensorProto.FLOAT, (1, 16, 1, 1))],
            value_info=[helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 16, 1, 1))],
        )
        optimized_model = self._optimized(graph, ["fuse_add_bias_into_conv"])

        assert len(optimized_model.graph.node) == 3
        assert optimized_model.graph.node[0].op_type == "Sub"
        assert optimized_model.graph.node[1].op_type == "Squeeze"
        assert optimized_model.graph.node[2].op_type == "Conv"
        assert optimized_model.graph.output[0].name == "B"
        assert optimized_model.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT
        assert len(optimized_model.graph.output[0].type.tensor_type.shape.dim) == 4

    # type: () -> None
    def test_fuse_add_bias_into_conv_use_move_constant(self):
        conv = helper.make_node("Conv", ["X", "Y"], ["Z"])
        constant = helper.make_node(
            "Constant",
            [],
            ["A"],
            value=helper.make_tensor(
                name="bias",
                data_type=TensorProto.FLOAT,
                dims=(16, 1, 1),
                vals=np.random.randn(16).astype(np.float32).tolist(),
            ),
        )
        add = helper.make_node("Add", ["Z", "A"], ["B"])
        graph = helper.make_graph(
            [conv, constant, add],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 3, 3)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (16, 5, 3, 3)),
            ],
            [helper.make_tensor_value_info("B", TensorProto.FLOAT, (1, 16, 1, 1))],
            value_info=[
                helper.make_tensor_value_info("A", TensorProto.FLOAT, (16, 1, 1)),
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_add_bias_into_conv"])

        assert len(optimized_model.graph.node) == 3
        assert optimized_model.graph.node[0].op_type == "Constant"
        assert optimized_model.graph.node[1].op_type == "Squeeze"
        assert optimized_model.graph.node[2].op_type == "Conv"
        assert optimized_model.graph.output[0].name == "B"
        assert optimized_model.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT
        assert len(optimized_model.graph.output[0].type.tensor_type.shape.dim) == 4

    # type: () -> None
    def test_fuse_add_bias_into_conv_squeeze_1d_bias_no_fuse(self):
        conv = helper.make_node("Conv", ["X", "Y"], ["Z"])
        add = helper.make_node("Add", ["Z", "A"], ["B"])
        graph = helper.make_graph(
            [conv, add],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 3, 3)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (16, 5, 3, 3)),
                helper.make_tensor_value_info("A", TensorProto.FLOAT, (3,)),
            ],
            [helper.make_tensor_value_info("B", TensorProto.FLOAT, (1, 16, 1, 3))],
            value_info=[
                helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 16, 1, 1)),
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_add_bias_into_conv"])

        assert len(list(optimized_model.graph.node)) == 2
        assert optimized_model.graph.node[0].op_type == "Conv"
        assert optimized_model.graph.node[1].op_type == "Add"

    # type: () -> None
    def test_fuse_add_bias_into_conv_squeeze_3d_bias_no_fuse(self):
        conv = helper.make_node("Conv", ["X", "Y"], ["Z"])
        add = helper.make_node("Add", ["Z", "A"], ["B"])
        graph = helper.make_graph(
            [conv, add],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 3, 3)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (16, 5, 3, 3)),
                helper.make_tensor_value_info("A", TensorProto.FLOAT, (16, 3, 3)),
            ],
            [helper.make_tensor_value_info("B", TensorProto.FLOAT, (1, 16, 3, 3))],
            value_info=[
                helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 16, 1, 1)),
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_add_bias_into_conv"])

        assert len(list(optimized_model.graph.node)) == 2
        assert optimized_model.graph.node[0].op_type == "Conv"
        assert optimized_model.graph.node[1].op_type == "Add"

    # type: () -> None
    def test_fuse_add_bias_into_conv_squeeze_4d_bias_no_fuse(self):
        conv = helper.make_node("Conv", ["X", "Y"], ["Z"])
        add = helper.make_node("Add", ["Z", "A"], ["B"])
        graph = helper.make_graph(
            [conv, add],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 3, 3)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (16, 5, 3, 3)),
                helper.make_tensor_value_info("A", TensorProto.FLOAT, (1, 16, 3, 3)),
            ],
            [helper.make_tensor_value_info("B", TensorProto.FLOAT, (1, 16, 3, 3))],
        )
        optimized_model = self._optimized(graph, ["fuse_add_bias_into_conv"])

        assert len(list(optimized_model.graph.node)) == 2
        assert optimized_model.graph.node[0].op_type == "Conv"
        assert optimized_model.graph.node[1].op_type == "Add"

    def test_fuse_matmul_add_bias_into_gemm(self):  # type: () -> None
        matmul = helper.make_node("MatMul", ["X", "Y"], ["Z"])
        add = helper.make_node("Add", ["Z", "B"], ["A"])
        graph = helper.make_graph(
            [matmul, add],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (32, 10)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (10, 16)),
                helper.make_tensor_value_info("B", TensorProto.FLOAT, (16,)),
            ],
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, (32, 16))],
        )
        optimized_model = self._optimized(
            graph, ["fuse_matmul_add_bias_into_gemm", "eliminate_deadend"]
        )
        assert len(list(optimized_model.graph.node)) == 1
        assert optimized_model.graph.node[0].op_type == "Gemm"

    def test_fuse_matmul_add_bias_into_gemm_2d_bias(self):  # type: () -> None
        matmul = helper.make_node("MatMul", ["X", "Y"], ["Z"])
        add = helper.make_node("Add", ["Z", "B"], ["A"])
        graph = helper.make_graph(
            [matmul, add],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (32, 10)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (10, 16)),
                helper.make_tensor_value_info("B", TensorProto.FLOAT, (1, 16)),
            ],
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, (32, 16))],
        )
        optimized_model = self._optimized(
            graph, ["fuse_matmul_add_bias_into_gemm", "eliminate_deadend"]
        )

        assert len(list(optimized_model.graph.node)) == 1
        assert optimized_model.graph.node[0].op_type == "Gemm"

    # type: () -> None
    def test_fuse_matmul_add_bias_into_gemm_2d_bias_same_shape(self):
        matmul = helper.make_node("MatMul", ["X", "Y"], ["Z"])
        add = helper.make_node("Add", ["Z", "B"], ["A"])
        graph = helper.make_graph(
            [matmul, add],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (32, 10)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (10, 16)),
                helper.make_tensor_value_info("B", TensorProto.FLOAT, (32, 16)),
            ],
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, (32, 16))],
        )
        optimized_model = self._optimized(
            graph, ["fuse_matmul_add_bias_into_gemm", "eliminate_deadend"]
        )

        assert len(list(optimized_model.graph.node)) == 1
        assert optimized_model.graph.node[0].op_type == "Gemm"

    def test_fuse_matmul_add_bias_into_gemm_must_keep_topological_order(self):
        matmul = helper.make_node("MatMul", ["X", "Y"], ["Z"], name="matmul")
        bias = helper.make_node("MatMul", ["M", "N"], ["B"], name="bias")
        add = helper.make_node("Add", ["Z", "B"], ["A"], name="add")
        graph = helper.make_graph(
            [matmul, bias, add],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (32, 10)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (10, 16)),
                helper.make_tensor_value_info("M", TensorProto.FLOAT, (32, 10)),
                helper.make_tensor_value_info("N", TensorProto.FLOAT, (10, 16)),
            ],
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, (32, 16))],
            value_info=[
                helper.make_tensor_value_info("B", TensorProto.FLOAT, (32, 16)),
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_matmul_add_bias_into_gemm"])

        assert len(list(optimized_model.graph.node)) == 3
        assert optimized_model.graph.node[0].op_type == "MatMul"
        assert optimized_model.graph.node[1].op_type == "MatMul"
        assert optimized_model.graph.node[2].op_type == "Gemm"

    # type: () -> None
    def test_fuse_matmul_add_bias_into_gemm_2d_bias_bcast_no_fuse(self):
        matmul = helper.make_node("MatMul", ["X", "Y"], ["Z"])
        add = helper.make_node("Add", ["Z", "B"], ["A"])
        graph = helper.make_graph(
            [matmul, add],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 10)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (10, 16)),
                helper.make_tensor_value_info("B", TensorProto.FLOAT, (16, 16)),
            ],
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, (16, 16))],
        )
        optimized_model = self._optimized(graph, ["fuse_matmul_add_bias_into_gemm"])

        assert optimized_model.graph == graph

    # type: () -> None
    def test_fuse_matmul_add_bias_into_gemm_3d_matmul_no_fuse(self):
        matmul = helper.make_node("MatMul", ["X", "Y"], ["Z"])
        add = helper.make_node("Add", ["Z", "B"], ["A"])
        graph = helper.make_graph(
            [matmul, add],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (2, 3, 4)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (2, 4, 3)),
                helper.make_tensor_value_info("B", TensorProto.FLOAT, (3, 3)),
            ],
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, (2, 3, 3))],
        )
        optimized_model = self._optimized(graph, ["fuse_matmul_add_bias_into_gemm"])

        assert optimized_model.graph == graph

    # type: () -> None
    def test_fuse_matmul_add_bias_into_gemm_3d_bias_no_fuse(self):
        matmul = helper.make_node("MatMul", ["X", "Y"], ["Z"])
        add = helper.make_node("Add", ["Z", "B"], ["A"])
        graph = helper.make_graph(
            [matmul, add],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (32, 10)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (10, 16)),
                helper.make_tensor_value_info("B", TensorProto.FLOAT, (4, 1, 16)),
            ],
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, (32, 16))],
        )
        # 3d bias for 2d matmul is not legal. So disable onnxruntime checking
        optimized_model = self._optimized(
            graph, ["fuse_matmul_add_bias_into_gemm"], compare_result=False
        )

        assert optimized_model.graph == graph

    # type: () -> None
    def test_fuse_matmul_add_bias_into_gemm_multiple_use_no_fuse(self):
        matmul = helper.make_node("MatMul", ["X", "Y"], ["Z"])
        identity = helper.make_node("Identity", ["Z"], ["A1"])
        add = helper.make_node("Add", ["Z", "B"], ["A2"])
        graph = helper.make_graph(
            [matmul, add, identity],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (32, 10)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (10, 16)),
                helper.make_tensor_value_info("B", TensorProto.FLOAT, (1, 16)),
            ],
            [
                helper.make_tensor_value_info("A1", TensorProto.FLOAT, (32, 16)),
                helper.make_tensor_value_info("A2", TensorProto.FLOAT, (32, 16)),
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_matmul_add_bias_into_gemm"])

        assert optimized_model.graph == graph

    # type: () -> None
    def test_fuse_pad_into_conv_no_optional_value_opset10(self):
        pad = helper.make_node(
            "Pad", ["X"], ["P"], mode="constant", pads=[0, 0, 0, 0, 0, 0, 1, 1]
        )
        conv = helper.make_node("Conv", ["P", "Y"], ["Z"])
        graph = helper.make_graph(
            [pad, conv],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 2, 2)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (16, 5, 3, 3)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 16, 1, 1))],
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_pad_into_conv"],
            False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        assert len(list(optimized_model.graph.node)) == 1
        assert optimized_model.graph.node[0].op_type == "Conv"
        assert optimized_model.graph.node[0].attribute[0].name == "pads"
        assert list(optimized_model.graph.node[0].attribute[0].ints) == [0, 0, 1, 1]

    def test_fuse_pad_into_conv_with_nonzero_attribute_opset10(self):
        pad = helper.make_node(
            "Pad", ["X"], ["P"], mode="constant", pads=[0, 0, 1, 1, 0, 0, 1, 1], value=2.0
        )
        conv = helper.make_node("Conv", ["P", "W"], ["Y"], kernel_shape=[1, 1])
        graph = helper.make_graph(
            [pad, conv],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 1, 2, 2))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1, 1, 4, 4))],
            [helper.make_tensor("W", TensorProto.FLOAT, (1, 1, 1, 1), [1.0])],
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_pad_into_conv"],
            compare_result=False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        assert optimized_model.graph == graph

    def test_fuse_pad_into_conv_no_optional_value(self):  # type: () -> None
        pad = helper.make_node("Pad", ["X", "Pads"], ["P"], mode="constant")
        conv = helper.make_node("Conv", ["P", "Y"], ["Z"])
        graph = helper.make_graph(
            [pad, conv],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 2, 2)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (16, 5, 3, 3)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 16, 1, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(8,),
                    vals=np.array([0, 0, 0, 0, 0, 0, 1, 1]).astype(np.int64).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_conv"])

        assert len(list(optimized_model.graph.node)) == 1
        assert optimized_model.graph.node[0].op_type == "Conv"
        assert optimized_model.graph.node[0].attribute[0].name == "pads"
        assert list(optimized_model.graph.node[0].attribute[0].ints) == [0, 0, 1, 1]

    def test_fuse_pad_into_conv_with_optional_value(self):  # type: () -> None
        pad = helper.make_node("Pad", ["X", "Pads", "Constant_value"], ["P"], mode="constant")
        conv = helper.make_node("Conv", ["P", "Y"], ["Z"])
        graph = helper.make_graph(
            [pad, conv],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 2, 2)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (16, 5, 3, 3)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 16, 1, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(8,),
                    vals=np.array([0, 0, 0, 0, 0, 0, 1, 1]).astype(np.int64).tobytes(),
                    raw=True,
                ),
                helper.make_tensor(
                    "Constant_value",
                    TensorProto.FLOAT,
                    dims=(),
                    vals=np.array([0]).astype(np.float32).tobytes(),
                    raw=True,
                ),
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_conv"])

        assert len(list(optimized_model.graph.node)) == 1
        assert optimized_model.graph.node[0].op_type == "Conv"
        assert optimized_model.graph.node[0].attribute[0].name == "pads"
        assert list(optimized_model.graph.node[0].attribute[0].ints) == [0, 0, 1, 1]

    # type: () -> None
    def test_fuse_pad_into_conv_with_nonzero_optional_value(self):
        pad = helper.make_node("Pad", ["X", "Pads", "Constant_value"], ["P"], mode="constant")
        conv = helper.make_node("Conv", ["P", "Y"], ["Z"])
        graph = helper.make_graph(
            [pad, conv],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 2, 2)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (16, 5, 3, 3)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 16, 1, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(8,),
                    vals=np.array([0, 0, 0, 0, 0, 0, 1, 1]).astype(np.int64).tobytes(),
                    raw=True,
                ),
                helper.make_tensor(
                    "Constant_value",
                    TensorProto.FLOAT,
                    dims=(),
                    # non-zero Constant_value -> so no pad
                    vals=np.array([25]).astype(np.float32).tobytes(),
                    raw=True,
                ),
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_conv"])

        assert optimized_model.graph == graph

    def test_fuse_pad_into_conv_1d_opset10(self):  # type: () -> None
        pad = helper.make_node("Pad", ["X"], ["P"], mode="constant", pads=[0, 0, 1, 0, 0, 1])
        conv = helper.make_node("Conv", ["P", "Y"], ["Z"])
        graph = helper.make_graph(
            [pad, conv],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 30)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (16, 5, 32)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 16, 1))],
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_pad_into_conv"],
            False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        assert len(list(optimized_model.graph.node)) == 1
        assert optimized_model.graph.node[0].op_type == "Conv"
        assert optimized_model.graph.node[0].attribute[0].name == "pads"
        assert list(optimized_model.graph.node[0].attribute[0].ints) == [1, 1]

    def test_fuse_pad_into_conv_1d(self):  # type: () -> None
        pad = helper.make_node("Pad", ["X", "Pads"], ["P"], mode="constant")
        conv = helper.make_node("Conv", ["P", "Y"], ["Z"])
        graph = helper.make_graph(
            [pad, conv],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 30)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (16, 5, 32)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 16, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(6,),
                    vals=np.array([0, 0, 1, 0, 0, 1]).astype(np.int64).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_conv"])

        assert len(list(optimized_model.graph.node)) == 1
        assert optimized_model.graph.node[0].op_type == "Conv"
        assert optimized_model.graph.node[0].attribute[0].name == "pads"
        assert list(optimized_model.graph.node[0].attribute[0].ints) == [1, 1]

    # type: () -> None
    def test_fuse_pad_into_conv_existing_conv_pad_opset10(self):
        pad = helper.make_node(
            "Pad", ["X"], ["P"], mode="constant", pads=[0, 0, 0, 0, 0, 0, 1, 1]
        )
        conv = helper.make_node("Conv", ["P", "Y"], ["Z"], pads=[1, 1, 0, 0])
        graph = helper.make_graph(
            [pad, conv],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 2, 2)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (16, 5, 4, 4)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 16, 1, 1))],
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_pad_into_conv"],
            False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        assert len(list(optimized_model.graph.node)) == 1
        assert optimized_model.graph.node[0].op_type == "Conv"
        assert optimized_model.graph.node[0].attribute[0].name == "pads"
        assert list(optimized_model.graph.node[0].attribute[0].ints) == [1, 1, 1, 1]

    def test_fuse_pad_into_conv_existing_conv_pad(self):  # type: () -> None
        pad = helper.make_node("Pad", ["X", "Pads"], ["P"], mode="constant")
        conv = helper.make_node("Conv", ["P", "Y"], ["Z"], pads=[1, 1, 0, 0])
        graph = helper.make_graph(
            [pad, conv],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 2, 2)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (16, 5, 4, 4)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 16, 1, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(8,),
                    vals=np.array([0, 0, 0, 0, 0, 0, 1, 1]).astype(np.int64).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_conv"])

        assert len(list(optimized_model.graph.node)) == 1
        assert optimized_model.graph.node[0].op_type == "Conv"
        assert optimized_model.graph.node[0].attribute[0].name == "pads"
        assert list(optimized_model.graph.node[0].attribute[0].ints) == [1, 1, 1, 1]

    # type: () -> None
    def test_fuse_pad_into_conv_pad_feature_no_fuse_opset10(self):
        pad = helper.make_node(
            "Pad", ["X"], ["P"], mode="constant", pads=[0, 1, 0, 0, 0, 0, 0, 0]
        )
        conv = helper.make_node("Conv", ["P", "Y"], ["Z"])
        graph = helper.make_graph(
            [pad, conv],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 4, 3, 3)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (16, 5, 3, 3)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 16, 1, 1))],
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_pad_into_conv"],
            False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        assert optimized_model.graph == graph

    def test_fuse_pad_into_conv_pad_feature_no_fuse(self):  # type: () -> None
        pad = helper.make_node("Pad", ["X", "Pads"], ["P"], mode="constant")
        conv = helper.make_node("Conv", ["P", "Y"], ["Z"])
        graph = helper.make_graph(
            [pad, conv],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 4, 3, 3)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (16, 5, 3, 3)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 16, 1, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(8,),
                    vals=np.array([0, 1, 0, 0, 0, 0, 0, 0]).astype(np.int64).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_conv"])

        assert optimized_model.graph == graph

    # type: () -> None
    def test_fuse_pad_into_conv_negative_pad_no_fuse_opset10(self):
        pad = helper.make_node(
            "Pad", ["X"], ["P"], mode="constant", pads=[0, 0, 0, 0, 0, 0, -1, -1]
        )
        conv = helper.make_node("Conv", ["P", "Y"], ["Z"])
        graph = helper.make_graph(
            [pad, conv],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 4, 4)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (16, 5, 3, 3)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 16, 1, 1))],
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_pad_into_conv"],
            False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        assert optimized_model.graph == graph

    def test_fuse_pad_into_conv_negative_pad_no_fuse(self):  # type: () -> None
        pad = helper.make_node("Pad", ["X", "Pads"], ["P"], mode="constant")
        conv = helper.make_node("Conv", ["P", "Y"], ["Z"])
        graph = helper.make_graph(
            [pad, conv],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 4, 4)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (16, 5, 3, 3)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 16, 1, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(8,),
                    vals=np.array([0, 0, 0, 0, 0, 0, -1, -1]).astype(np.int64).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_conv"])

        assert optimized_model.graph == graph

    # type: () -> None
    def test_fuse_pad_into_conv_reflection_pad_no_fuse_opset10(self):
        pad = helper.make_node(
            "Pad", ["X"], ["P"], mode="reflect", pads=[0, 0, 0, 0, 0, 0, 1, 1]
        )
        conv = helper.make_node("Conv", ["P", "Y"], ["Z"])
        graph = helper.make_graph(
            [pad, conv],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 2, 2)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (16, 5, 3, 3)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 16, 1, 1))],
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_pad_into_conv"],
            False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        assert optimized_model.graph == graph

    # type: () -> None
    def test_fuse_pad_into_conv_reflection_pad_no_fuse(self):
        pad = helper.make_node("Pad", ["X", "Pads"], ["P"], mode="reflect")
        conv = helper.make_node("Conv", ["P", "Y"], ["Z"])
        graph = helper.make_graph(
            [pad, conv],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 2, 2)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (16, 5, 3, 3)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 16, 1, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(8,),
                    vals=np.array([0, 0, 0, 0, 0, 0, 1, 1]).astype(np.int64).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_conv"])

        assert optimized_model.graph == graph

    # type: () -> None
    def test_fuse_pad_into_conv_with_notset_autopad(self):
        pad = helper.make_node(
            "Pad", ["X"], ["P"], mode="constant", pads=[0, 0, 0, 0, 0, 0, 1, 1]
        )
        conv = helper.make_node("Conv", ["P", "Y"], ["Z"], auto_pad="NOTSET")
        graph = helper.make_graph(
            [pad, conv],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 2, 2)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (16, 5, 3, 3)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 16, 1, 1))],
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_pad_into_conv"],
            False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        assert len(list(optimized_model.graph.node)) == 1
        assert optimized_model.graph.node[0].op_type == "Conv"
        assert optimized_model.graph.node[0].attribute[0].name == "pads"
        assert list(optimized_model.graph.node[0].attribute[0].ints) == [0, 0, 1, 1]

    def test_fuse_pad_into_maxpool_indices(self) -> None:
        for indices_use in ["graph_output", "consumer", "unused"]:
            with self.subTest(indices_use=indices_use):
                nodes = [
                    helper.make_node("Pad", ["X", "pads", "fill"], ["P"]),
                    helper.make_node("MaxPool", ["P"], ["Y", "indices"], kernel_shape=[3, 3]),
                ]
                outputs = [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1, 2, 2])]
                if indices_use == "consumer":
                    nodes.append(helper.make_node("Identity", ["indices"], ["I"]))
                if indices_use != "unused":
                    outputs.append(
                        helper.make_tensor_value_info(
                            "I" if indices_use == "consumer" else "indices",
                            TensorProto.INT64,
                            [1, 1, 2, 2],
                        )
                    )
                graph = helper.make_graph(
                    nodes,
                    "maxpool_indices",
                    [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 1, 2, 2])],
                    outputs,
                    [
                        numpy_helper.from_array(
                            np.array([0, 0, 1, 1, 0, 0, 1, 1], np.int64), "pads"
                        ),
                        numpy_helper.from_array(np.array(-np.inf, np.float32), "fill"),
                    ],
                )
                optimized = self._optimized(graph, ["fuse_pad_into_pool"])
                assert any(n.op_type == "Pad" for n in optimized.graph.node) == (
                    indices_use != "unused"
                )

    def test_fuse_pad_into_avgpool_no_optional_value_opset10(self):
        pad = helper.make_node(
            "Pad", ["X"], ["P"], mode="constant", pads=[0, 0, 0, 0, 0, 0, 1, 1]
        )
        avg_pool = helper.make_node(
            "AveragePool", ["P"], ["Z"], count_include_pad=1, kernel_shape=[3, 3]
        )
        graph = helper.make_graph(
            [pad, avg_pool],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 2, 2))],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1, 1))],
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_pad_into_pool"],
            False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        assert len(list(optimized_model.graph.node)) == 1
        assert optimized_model.graph.node[0].op_type == "AveragePool"
        assert optimized_model.graph.node[0].attribute[2].name == "pads"
        assert list(optimized_model.graph.node[0].attribute[2].ints) == [0, 0, 1, 1]

    def test_fuse_pad_into_maxpool_no_optional_value_opset10(self):
        # A Pad with the default constant value (0) must NOT be folded into a
        # MaxPool: MaxPool pads with -inf, so zero-padding changes the result.
        # See https://github.com/onnxsim/onnxsim/issues/290
        pad = helper.make_node(
            "Pad", ["X"], ["P"], mode="constant", pads=[0, 0, 0, 0, 0, 0, 1, 1]
        )
        max_pool = helper.make_node("MaxPool", ["P"], ["Z"], kernel_shape=[3, 3])
        graph = helper.make_graph(
            [pad, max_pool],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 2, 2))],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1, 1))],
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_pad_into_pool"],
            False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        assert optimized_model.graph == graph

    def test_fuse_pad_into_maxpool_neg_inf_value_opset10(self):
        # A Pad with constant value -inf is the correct fill value for MaxPool
        # and can be folded into it.
        pad = helper.make_node(
            "Pad",
            ["X"],
            ["P"],
            mode="constant",
            pads=[0, 0, 0, 0, 0, 0, 1, 1],
            value=float("-inf"),
        )
        max_pool = helper.make_node("MaxPool", ["P"], ["Z"], kernel_shape=[3, 3])
        graph = helper.make_graph(
            [pad, max_pool],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 2, 2))],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1, 1))],
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_pad_into_pool"],
            False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        assert len(list(optimized_model.graph.node)) == 1
        assert optimized_model.graph.node[0].op_type == "MaxPool"
        assert optimized_model.graph.node[0].attribute[1].name == "pads"
        assert list(optimized_model.graph.node[0].attribute[1].ints) == [0, 0, 1, 1]

    def test_fuse_pad_into_avgpool_no_optional_value(self):
        pad = helper.make_node("Pad", ["X", "Pads"], ["P"], mode="constant")
        avg_pool = helper.make_node(
            "AveragePool", ["P"], ["Z"], count_include_pad=1, kernel_shape=[3, 3]
        )
        graph = helper.make_graph(
            [pad, avg_pool],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 2, 2)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(8,),
                    vals=np.array([0, 0, 0, 0, 0, 0, 1, 1]).astype(np.int64).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_pool"])

        assert len(list(optimized_model.graph.node)) == 1
        assert optimized_model.graph.node[0].op_type == "AveragePool"
        assert optimized_model.graph.node[0].attribute[2].name == "pads"
        assert list(optimized_model.graph.node[0].attribute[2].ints) == [0, 0, 1, 1]

    def test_fuse_pad_into_maxpool_no_optional_value(self):
        # No constant_value input => Pad defaults to 0, which must NOT be folded
        # into MaxPool (MaxPool pads with -inf).
        # See https://github.com/onnxsim/onnxsim/issues/290
        pad = helper.make_node("Pad", ["X", "Pads"], ["P"], mode="constant")
        max_pool = helper.make_node("MaxPool", ["P"], ["Z"], kernel_shape=[3, 3])
        graph = helper.make_graph(
            [pad, max_pool],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 2, 2)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(8,),
                    vals=np.array([0, 0, 0, 0, 0, 0, 1, 1]).astype(np.int64).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_pool"])

        assert optimized_model.graph == graph

    def test_fuse_pad_into_avgpool_with_optional_value(self):
        pad = helper.make_node("Pad", ["X", "Pads", "Constant_value"], ["P"], mode="constant")
        avg_pool = helper.make_node(
            "AveragePool", ["P"], ["Z"], count_include_pad=1, kernel_shape=[3, 3]
        )
        graph = helper.make_graph(
            [pad, avg_pool],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 2, 2)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(8,),
                    vals=np.array([0, 0, 0, 0, 0, 0, 1, 1]).astype(np.int64).tobytes(),
                    raw=True,
                ),
                helper.make_tensor(
                    "Constant_value",
                    TensorProto.FLOAT,
                    dims=(),
                    vals=np.array([0]).astype(np.float32).tobytes(),
                    raw=True,
                ),
            ],
        )

        optimized_model = self._optimized(graph, ["fuse_pad_into_pool"])

        assert len(list(optimized_model.graph.node)) == 1
        assert optimized_model.graph.node[0].op_type == "AveragePool"
        assert optimized_model.graph.node[0].attribute[2].name == "pads"
        assert list(optimized_model.graph.node[0].attribute[2].ints) == [0, 0, 1, 1]

    def test_fuse_pad_into_maxpool_with_zero_optional_value(self):
        # This is the exact case reported in
        # https://github.com/onnxsim/onnxsim/issues/290 : a Pad with an explicit
        # constant value of 0 must NOT be folded into a MaxPool.
        pad = helper.make_node("Pad", ["X", "Pads", "Constant_value"], ["P"], mode="constant")
        max_pool = helper.make_node("MaxPool", ["P"], ["Z"], kernel_shape=[3, 3])
        graph = helper.make_graph(
            [pad, max_pool],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 2, 2)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(8,),
                    vals=np.array([0, 0, 0, 0, 0, 0, 1, 1]).astype(np.int64).tobytes(),
                    raw=True,
                ),
                helper.make_tensor(
                    "Constant_value",
                    TensorProto.FLOAT,
                    dims=(),
                    vals=np.array([0]).astype(np.float32).tobytes(),
                    raw=True,
                ),
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_pool"])

        assert optimized_model.graph == graph

    def test_fuse_pad_into_maxpool_with_neg_inf_optional_value(self):
        # A Pad with constant value -inf is the correct fill value for MaxPool
        # and can be folded into it.
        pad = helper.make_node("Pad", ["X", "Pads", "Constant_value"], ["P"], mode="constant")
        max_pool = helper.make_node("MaxPool", ["P"], ["Z"], kernel_shape=[3, 3])
        graph = helper.make_graph(
            [pad, max_pool],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 2, 2)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(8,),
                    vals=np.array([0, 0, 0, 0, 0, 0, 1, 1]).astype(np.int64).tobytes(),
                    raw=True,
                ),
                helper.make_tensor(
                    "Constant_value",
                    TensorProto.FLOAT,
                    dims=(),
                    vals=np.array([float("-inf")]).astype(np.float32).tobytes(),
                    raw=True,
                ),
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_pool"])

        assert len(list(optimized_model.graph.node)) == 1
        assert optimized_model.graph.node[0].op_type == "MaxPool"
        assert optimized_model.graph.node[0].attribute[1].name == "pads"
        assert list(optimized_model.graph.node[0].attribute[1].ints) == [0, 0, 1, 1]

    def test_fuse_pad_into_avgpool_with_nonzero_optional_value(self):
        pad = helper.make_node("Pad", ["X", "Pads", "Constant_value"], ["P"], mode="constant")
        avg_pool = helper.make_node("AveragePool", ["P"], ["Z"], kernel_shape=[3, 3])
        graph = helper.make_graph(
            [pad, avg_pool],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 2, 2)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(8,),
                    vals=np.array([0, 0, 0, 0, 0, 0, 1, 1]).astype(np.int64).tobytes(),
                    raw=True,
                ),
                helper.make_tensor(
                    "Constant_value",
                    TensorProto.FLOAT,
                    dims=(),
                    # non-zero Constant_value -> so no pad
                    vals=np.array([25]).astype(np.float32).tobytes(),
                    raw=True,
                ),
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_pool"])

        assert optimized_model.graph == graph

    def test_fuse_pad_into_maxpool_with_nonzero_optional_value(self):
        pad = helper.make_node("Pad", ["X", "Pads", "Constant_value"], ["P"], mode="constant")
        max_pool = helper.make_node("MaxPool", ["P"], ["Z"], kernel_shape=[3, 3])
        graph = helper.make_graph(
            [pad, max_pool],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 2, 2)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(8,),
                    vals=np.array([0, 0, 0, 0, 0, 0, 1, 1]).astype(np.int64).tobytes(),
                    raw=True,
                ),
                helper.make_tensor(
                    "Constant_value",
                    TensorProto.FLOAT,
                    dims=(),
                    # non-zero Constant_value -> so no pad
                    vals=np.array([25]).astype(np.float32).tobytes(),
                    raw=True,
                ),
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_pool"])
        assert optimized_model.graph == graph

    def test_fuse_pad_into_avgpool_1d_opset10(self):
        pad = helper.make_node("Pad", ["X"], ["P"], mode="constant", pads=[0, 0, 1, 0, 0, 1])
        avg_pool = helper.make_node(
            "AveragePool", ["P"], ["Z"], count_include_pad=1, kernel_shape=[3]
        )
        graph = helper.make_graph(
            [pad, avg_pool],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 1))],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1))],
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_pad_into_pool"],
            False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        assert len(list(optimized_model.graph.node)) == 1
        assert optimized_model.graph.node[0].op_type == "AveragePool"
        assert optimized_model.graph.node[0].attribute[2].name == "pads"
        assert list(optimized_model.graph.node[0].attribute[2].ints) == [1, 1]

    def test_fuse_pad_into_maxpool_1d_opset10(self):
        # Default constant value (0) => must NOT fold into MaxPool.
        pad = helper.make_node("Pad", ["X"], ["P"], mode="constant", pads=[0, 0, 1, 0, 0, 1])
        max_pool = helper.make_node("MaxPool", ["P"], ["Z"], kernel_shape=[3])
        graph = helper.make_graph(
            [pad, max_pool],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 1))],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1))],
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_pad_into_pool"],
            False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        assert optimized_model.graph == graph

    def test_fuse_pad_into_maxpool_1d_neg_inf_opset10(self):
        pad = helper.make_node(
            "Pad", ["X"], ["P"], mode="constant", pads=[0, 0, 1, 0, 0, 1],
            value=float("-inf"),
        )
        max_pool = helper.make_node("MaxPool", ["P"], ["Z"], kernel_shape=[3])
        graph = helper.make_graph(
            [pad, max_pool],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 1))],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1))],
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_pad_into_pool"],
            False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        assert len(list(optimized_model.graph.node)) == 1
        assert optimized_model.graph.node[0].op_type == "MaxPool"
        assert optimized_model.graph.node[0].attribute[1].name == "pads"
        assert list(optimized_model.graph.node[0].attribute[1].ints) == [1, 1]

    def test_fuse_pad_into_avgpool_preserves_ceil_mode_windows(self):
        x = np.array([[[2.0, 4.0, 6.0, 8.0]]], dtype=np.float32)
        cases = (
            (1, 0, 1, [3.0, 7.0, 0.0], ["Pad", "AveragePool"]),
            (0, 0, 1, [3.0, 7.0], ["AveragePool"]),
            (1, 1, 0, [1.0, 5.0, 8.0], ["AveragePool"]),
        )
        for ceil_mode, left, right, expected, operators in cases:
            with self.subTest(ceil_mode=ceil_mode, left=left, right=right):
                pads = numpy_helper.from_array(
                    np.array([0, 0, left, 0, 0, right], dtype=np.int64), "Pads"
                )
                graph = helper.make_graph(
                    [
                        helper.make_node("Pad", ["X", "Pads"], ["P"]),
                        helper.make_node(
                            "AveragePool",
                            ["P"],
                            ["Y"],
                            kernel_shape=[2],
                            strides=[2],
                            ceil_mode=ceil_mode,
                            count_include_pad=1,
                        ),
                    ],
                    "test",
                    [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 1, 4])],
                    [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1, None])],
                    [pads],
                )
                model = helper.make_model(
                    graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=10
                )
                optimized = self._optimized(model, ["fuse_pad_into_pool"], compare_result=False)
                (original_result,) = ReferenceEvaluator(model).run(None, {"X": x})
                (optimized_result,) = ReferenceEvaluator(optimized).run(None, {"X": x})
                # The optimized model must compute what the original computes.
                np.testing.assert_array_equal(optimized_result, original_result)
                # The expected values match onnxruntime, PyTorch and onnx <= 1.23.
                # The AveragePool reference implementation in onnx 1.24.0 divides
                # a ceil_mode window that extends past the input by the full kernel
                # size when count_include_pad=1 (a regression from
                # https://github.com/onnx/onnx/pull/8174), so skip the check there.
                if not (ceil_mode and onnx.__version__ == "1.24.0"):
                    np.testing.assert_array_equal(original_result.ravel(), expected)
                assert [node.op_type for node in optimized.graph.node] == operators

    def test_fuse_pad_into_avgpool_1d(self):
        pad = helper.make_node("Pad", ["X", "Pads"], ["P"], mode="constant")
        avg_pool = helper.make_node(
            "AveragePool", ["P"], ["Z"], count_include_pad=1, kernel_shape=[3]
        )
        graph = helper.make_graph(
            [pad, avg_pool],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 1)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(6,),
                    vals=np.array([0, 0, 1, 0, 0, 1]).astype(np.int64).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_pool"])

        assert len(list(optimized_model.graph.node)) == 1
        assert optimized_model.graph.node[0].op_type == "AveragePool"
        assert optimized_model.graph.node[0].attribute[2].name == "pads"
        assert list(optimized_model.graph.node[0].attribute[2].ints) == [1, 1]

    def test_fuse_pad_into_maxpool_1d(self):
        # No constant_value input => Pad defaults to 0 => must NOT fold.
        pad = helper.make_node("Pad", ["X", "Pads"], ["P"], mode="constant")
        max_pool = helper.make_node("MaxPool", ["P"], ["Z"], kernel_shape=[3])
        graph = helper.make_graph(
            [pad, max_pool],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 1)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(6,),
                    vals=np.array([0, 0, 1, 0, 0, 1]).astype(np.int64).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_pool"])

        assert optimized_model.graph == graph

    def test_fuse_pad_into_maxpool_1d_neg_inf(self):
        pad = helper.make_node(
            "Pad", ["X", "Pads", "Constant_value"], ["P"], mode="constant"
        )
        max_pool = helper.make_node("MaxPool", ["P"], ["Z"], kernel_shape=[3])
        graph = helper.make_graph(
            [pad, max_pool],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 1)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(6,),
                    vals=np.array([0, 0, 1, 0, 0, 1]).astype(np.int64).tobytes(),
                    raw=True,
                ),
                helper.make_tensor(
                    "Constant_value",
                    TensorProto.FLOAT,
                    dims=(),
                    vals=np.array([float("-inf")]).astype(np.float32).tobytes(),
                    raw=True,
                ),
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_pool"])

        assert len(list(optimized_model.graph.node)) == 1
        assert optimized_model.graph.node[0].op_type == "MaxPool"
        assert optimized_model.graph.node[0].attribute[1].name == "pads"
        assert list(optimized_model.graph.node[0].attribute[1].ints) == [1, 1]

    def test_fuse_pad_into_avgpool_existing_avgpool_pad_opset10(self):
        pad = helper.make_node(
            "Pad", ["X"], ["P"], mode="constant", pads=[0, 0, 0, 0, 0, 0, 1, 1]
        )
        avg_pool = helper.make_node(
            "AveragePool",
            ["P"],
            ["Z"],
            count_include_pad=1,
            kernel_shape=[3, 3],
            pads=[1, 1, 0, 0],
        )
        graph = helper.make_graph(
            [pad, avg_pool],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 1, 1))],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1, 1))],
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_pad_into_pool"],
            False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        assert len(list(optimized_model.graph.node)) == 1
        assert optimized_model.graph.node[0].op_type == "AveragePool"
        assert optimized_model.graph.node[0].attribute[2].name == "pads"
        assert list(optimized_model.graph.node[0].attribute[2].ints) == [1, 1, 1, 1]

    def test_fuse_pad_into_maxpool_existing_maxpool_pad_opset10(self):
        # Default constant value (0) => must NOT fold into MaxPool.
        pad = helper.make_node(
            "Pad", ["X"], ["P"], mode="constant", pads=[0, 0, 0, 0, 0, 0, 1, 1]
        )
        max_pool = helper.make_node(
            "MaxPool", ["P"], ["Z"], kernel_shape=[3, 3], pads=[1, 1, 0, 0]
        )
        graph = helper.make_graph(
            [pad, max_pool],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 1, 1))],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1, 1))],
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_pad_into_pool"],
            False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        assert optimized_model.graph == graph

    def test_fuse_pad_into_maxpool_existing_maxpool_pad_neg_inf_opset10(self):
        pad = helper.make_node(
            "Pad", ["X"], ["P"], mode="constant", pads=[0, 0, 0, 0, 0, 0, 1, 1],
            value=float("-inf"),
        )
        max_pool = helper.make_node(
            "MaxPool", ["P"], ["Z"], kernel_shape=[3, 3], pads=[1, 1, 0, 0]
        )
        graph = helper.make_graph(
            [pad, max_pool],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 1, 1))],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1, 1))],
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_pad_into_pool"],
            False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        assert len(list(optimized_model.graph.node)) == 1
        assert optimized_model.graph.node[0].op_type == "MaxPool"
        assert optimized_model.graph.node[0].attribute[1].name == "pads"
        assert list(optimized_model.graph.node[0].attribute[1].ints) == [1, 1, 1, 1]

    def test_fuse_pad_into_avgpool_existing_avgpool_pad(self):
        pad = helper.make_node("Pad", ["X", "Pads"], ["P"], mode="constant")
        avg_pool = helper.make_node(
            "AveragePool",
            ["P"],
            ["Z"],
            count_include_pad=1,
            kernel_shape=[3, 3],
            pads=[1, 1, 0, 0],
        )
        graph = helper.make_graph(
            [pad, avg_pool],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 1, 1)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(8,),
                    vals=np.array([0, 0, 0, 0, 0, 0, 1, 1]).astype(np.int64).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_pool"])

        assert len(list(optimized_model.graph.node)) == 1
        assert optimized_model.graph.node[0].op_type == "AveragePool"
        assert optimized_model.graph.node[0].attribute[2].name == "pads"
        assert list(optimized_model.graph.node[0].attribute[2].ints) == [1, 1, 1, 1]

    def test_fuse_pad_into_maxpool_existing_maxpool_pad(self):
        # No constant_value input => Pad defaults to 0 => must NOT fold.
        pad = helper.make_node("Pad", ["X", "Pads"], ["P"], mode="constant")
        max_pool = helper.make_node(
            "MaxPool", ["P"], ["Z"], kernel_shape=[3, 3], pads=[1, 1, 0, 0]
        )
        graph = helper.make_graph(
            [pad, max_pool],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 1, 1)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(8,),
                    vals=np.array([0, 0, 0, 0, 0, 0, 1, 1]).astype(np.int64).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_pool"])

        assert optimized_model.graph == graph

    def test_fuse_pad_into_maxpool_existing_maxpool_pad_neg_inf(self):
        pad = helper.make_node(
            "Pad", ["X", "Pads", "Constant_value"], ["P"], mode="constant"
        )
        max_pool = helper.make_node(
            "MaxPool", ["P"], ["Z"], kernel_shape=[3, 3], pads=[1, 1, 0, 0]
        )
        graph = helper.make_graph(
            [pad, max_pool],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 1, 1)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(8,),
                    vals=np.array([0, 0, 0, 0, 0, 0, 1, 1]).astype(np.int64).tobytes(),
                    raw=True,
                ),
                helper.make_tensor(
                    "Constant_value",
                    TensorProto.FLOAT,
                    dims=(),
                    vals=np.array([float("-inf")]).astype(np.float32).tobytes(),
                    raw=True,
                ),
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_pool"])

        assert len(list(optimized_model.graph.node)) == 1
        assert optimized_model.graph.node[0].op_type == "MaxPool"
        assert optimized_model.graph.node[0].attribute[1].name == "pads"
        assert list(optimized_model.graph.node[0].attribute[1].ints) == [1, 1, 1, 1]

    def _pad_into_avgpool_model(self, opset, pool_attrs, output_len):
        # X = [3, 9] is padded with one zero at the beginning of the spatial
        # axis, so the AveragePool sees [0, 3, 9] as real data.
        pads = [0, 0, 1, 0, 0, 0]
        if opset <= 10:
            pad = helper.make_node("Pad", ["X"], ["P"], mode="constant", pads=pads)
            initializers = []
        else:
            pad = helper.make_node("Pad", ["X", "Pads"], ["P"], mode="constant")
            initializers = [numpy_helper.from_array(np.array(pads, np.int64), "Pads")]
        avg_pool = helper.make_node(
            "AveragePool", ["P"], ["Z"], kernel_shape=[3], **pool_attrs
        )
        graph = helper.make_graph(
            [pad, avg_pool],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 1, 2))],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 1, output_len))],
            initializers,
        )
        return helper.make_model(
            graph,
            producer_name="onnx-test",
            opset_imports=[helper.make_opsetid("", opset)],
            ir_version=10,
        )

    def test_fuse_pad_into_avgpool_existing_pad_excluded_from_count_keeps_values(self):
        # count_include_pad=0 (also the default) excludes the pool's own
        # padding from the divisor, while the zero added by Pad is data and
        # must be counted. A single count_include_pad cannot express both, so
        # fusing changes the result (onnx/optimizer#347).
        x = np.array([[[3.0, 9.0]]], dtype=np.float32)
        # Windows over [0, 3, 9, <pool pad>]: (0+3+9)/3 and (3+9)/2.
        expected = np.array([[[4.0, 6.0]]], dtype=np.float32)
        for opset in (10, 13):
            for pool_attrs in (
                {"pads": [0, 1]},
                {"pads": [0, 1], "count_include_pad": 0},
            ):
                with self.subTest(opset=opset, pool_attrs=pool_attrs):
                    model = self._pad_into_avgpool_model(opset, pool_attrs, 2)
                    optimized_model = self._optimized(model, ["fuse_pad_into_pool"])

                    for candidate in (model, optimized_model):
                        (actual,) = ReferenceEvaluator(candidate).run(None, {"X": x})
                        np.testing.assert_array_equal(actual, expected)

    def test_fuse_pad_into_avgpool_without_existing_pad_excluded_from_count(self):
        # Without nonzero pool padding, counting every padded element is
        # exactly what Pad + AveragePool computes, so the fusion still applies.
        x = np.array([[[3.0, 9.0]]], dtype=np.float32)
        expected = np.array([[[4.0]]], dtype=np.float32)  # (0+3+9)/3
        for opset in (10, 13):
            for pool_attrs in ({}, {"count_include_pad": 0, "pads": [0, 0]}):
                with self.subTest(opset=opset, pool_attrs=pool_attrs):
                    model = self._pad_into_avgpool_model(opset, pool_attrs, 1)
                    optimized_model = self._optimized(model, ["fuse_pad_into_pool"])

                    assert [n.op_type for n in optimized_model.graph.node] == ["AveragePool"]
                    attrs = {
                        a.name: helper.get_attribute_value(a)
                        for a in optimized_model.graph.node[0].attribute
                    }
                    assert attrs["pads"] == [1, 0]
                    assert attrs["count_include_pad"] == 1
                    (actual,) = ReferenceEvaluator(optimized_model).run(None, {"X": x})
                    np.testing.assert_array_equal(actual, expected)

    def test_fuse_pad_into_avgpool_with_valid_autopad(self):
        pad = helper.make_node("Pad", ["X", "Pads"], ["P"])
        avg_pool = helper.make_node(
            "AveragePool", ["P"], ["Z"], kernel_shape=[1, 2], auto_pad="VALID"
        )
        graph = helper.make_graph(
            [pad, avg_pool],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 1, 1, 2))],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 1, 1, 3))],
            [helper.make_tensor("Pads", TensorProto.INT64, (8,), [0, 0, 0, 1, 0, 0, 0, 1])],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_pool"])

        assert len(optimized_model.graph.node) == 1
        pool = optimized_model.graph.node[0]
        assert pool.op_type == "AveragePool"
        attrs = {attr.name: helper.get_attribute_value(attr) for attr in pool.attribute}
        assert "auto_pad" not in attrs
        assert attrs["pads"] == [0, 1, 0, 1]
        assert attrs["count_include_pad"] == 1

    def _pad_pool_graph(
        self, pool_op, pad_pads, kernel, out_len, pad_value=None, **pool_attrs
    ):
        inputs = ["X", "Pads"]
        initializers = [helper.make_tensor("Pads", TensorProto.INT64, (6,), pad_pads)]
        if pad_value is not None:
            inputs.append("Value")
            initializers.append(
                helper.make_tensor("Value", TensorProto.FLOAT, (), [pad_value])
            )
        pad = helper.make_node("Pad", inputs, ["P"])
        pool = helper.make_node(
            pool_op, ["P"], ["Z"], kernel_shape=[kernel], strides=[1], **pool_attrs
        )
        return helper.make_graph(
            [pad, pool],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 1, 4))],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 1, out_len))],
            initializers,
        )

    def _assert_pad_pool_unchanged(self, graph, optimized_model):
        """Compare graph inputs/outputs (names, types, shapes), each node's domain,
        op_type, wiring and attributes, and each initializer's dtype, dims and values."""

        def summary(g):
            nodes = [
                (
                    n.domain,
                    n.op_type,
                    list(n.input),
                    list(n.output),
                    {a.name: helper.get_attribute_value(a) for a in n.attribute},
                )
                for n in g.node
            ]
            inits = {
                t.name: (t.data_type, list(t.dims), numpy_helper.to_array(t).tolist())
                for t in g.initializer
            }
            return list(g.input), list(g.output), nodes, inits

        assert summary(optimized_model.graph) == summary(graph)

    def _assert_pad_pool_no_fuse(self, graph, **kwargs):
        optimized_model = self._optimized(
            graph,
            ["fuse_pad_into_pool"],
            opset_imports=[helper.make_opsetid("", 22)],
            **kwargs,
        )
        self._assert_pad_pool_unchanged(graph, optimized_model)

    def test_fuse_pad_into_avgpool_pad_as_wide_as_kernel_no_fuse(self):
        self._assert_pad_pool_no_fuse(
            self._pad_pool_graph("AveragePool", [0, 0, 2, 0, 0, 0], 2, 5, auto_pad="VALID")
        )

    def test_fuse_pad_into_maxpool_pad_as_wide_as_kernel_no_fuse(self):
        self._assert_pad_pool_no_fuse(
            self._pad_pool_graph(
                "MaxPool", [0, 0, 0, 0, 0, 2], 2, 5, pad_value=-np.inf, auto_pad="VALID"
            )
        )

    def test_fuse_pad_into_avgpool_combined_pad_reaches_kernel_no_fuse(self):
        self._assert_pad_pool_no_fuse(
            self._pad_pool_graph(
                "AveragePool", [0, 0, 1, 0, 0, 0], 2, 5, pads=[1, 0], count_include_pad=1
            )
        )

    def test_fuse_pad_into_avgpool_ceil_mode_leading_pad_reaches_kernel_no_fuse(self):
        # Leading-only padding passes the ceil_mode guard; the kernel bound still applies.
        self._assert_pad_pool_no_fuse(
            self._pad_pool_graph("AveragePool", [0, 0, 2, 0, 0, 0], 2, 5, ceil_mode=1)
        )

    def test_fuse_pad_into_avgpool_pad_width_overflow_no_fuse(self):
        """Structure-only: an INT64_MAX Pad width cannot run, so compare_result=False
        skips the numerical comparison; this checks only that the graph is unchanged."""
        big = np.iinfo(np.int64).max
        self._assert_pad_pool_no_fuse(
            self._pad_pool_graph(
                "AveragePool", [0, 0, big, 0, 0, 0], 2, 5, pads=[1, 0], count_include_pad=1
            ),
            compare_result=False,
        )

    def test_fuse_pad_into_avgpool_auto_pad_notset(self):
        graph = self._pad_pool_graph(
            "AveragePool", [0, 0, 1, 0, 0, 1], 3, 4, auto_pad="NOTSET"
        )
        optimized_model = self._optimized(
            graph, ["fuse_pad_into_pool"], opset_imports=[helper.make_opsetid("", 22)]
        )

        assert len(optimized_model.graph.node) == 1
        pool = optimized_model.graph.node[0]
        assert pool.op_type == "AveragePool"
        assert list(pool.input) == ["X"]
        attrs = {attr.name: helper.get_attribute_value(attr) for attr in pool.attribute}
        assert "auto_pad" not in attrs
        assert attrs["pads"] == [1, 1]
        assert attrs["count_include_pad"] == 1

    def test_fuse_pad_into_avgpool_auto_pad_same_no_fuse(self):
        # k=2, stride 1: the implicit pad totals 1, so SAME_UPPER pads the end and
        # SAME_LOWER the start. The Pad (1 < k) would fuse under NOTSET or VALID.
        for auto_pad in ("SAME_UPPER", "SAME_LOWER"):
            with self.subTest(auto_pad=auto_pad):
                self._assert_pad_pool_no_fuse(
                    self._pad_pool_graph(
                        "AveragePool", [0, 0, 1, 0, 0, 0], 2, 5, auto_pad=auto_pad
                    )
                )

    def test_fuse_pad_into_pool_valid_autopad_existing_pads_no_fuse(self):
        # VALID ignores the pool's own pads; fusing would turn them on.
        for pool_op, pad_value, attrs in (
            ("MaxPool", -np.inf, {}),
            ("AveragePool", None, {"count_include_pad": 1}),
        ):
            with self.subTest(pool_op=pool_op):
                self._assert_pad_pool_no_fuse(
                    self._pad_pool_graph(
                        pool_op,
                        [0, 0, 1, 0, 0, 0],
                        3,
                        3,
                        pad_value=pad_value,
                        auto_pad="VALID",
                        pads=[1, 1],
                        **attrs,
                    )
                )

    def test_fuse_pad_into_avgpool_valid_autopad_keeps_values(self):
        x = np.array([[[2.0, 4.0]]], dtype=np.float32)
        expected = np.array([[[1.0, 3.0, 2.0]]], dtype=np.float32)
        for pool_attrs in ({}, {"pads": [0, 0]}):
            with self.subTest(pool_attrs=pool_attrs):
                pad = helper.make_node("Pad", ["X", "Pads"], ["P"])
                avg_pool = helper.make_node(
                    "AveragePool", ["P"], ["Z"], kernel_shape=[2], auto_pad="VALID", **pool_attrs
                )
                graph = helper.make_graph(
                    [pad, avg_pool],
                    "test",
                    [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 1, 2))],
                    [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 1, 3))],
                    [helper.make_tensor("Pads", TensorProto.INT64, (6,), [0, 0, 1, 0, 0, 1])],
                )
                model = helper.make_model(
                    graph, opset_imports=[helper.make_opsetid("", 22)], ir_version=10
                )
                optimized_model = self._optimized(model, ["fuse_pad_into_pool"])

                assert [n.op_type for n in optimized_model.graph.node] == ["AveragePool"]
                for candidate in (model, optimized_model):
                    (actual,) = ReferenceEvaluator(candidate).run(None, {"X": x})
                    np.testing.assert_array_equal(actual, expected)

    def test_fuse_pad_into_maxpool_with_valid_autopad(self):
        graph = self._pad_pool_graph(
            "MaxPool", [0, 0, 1, 0, 0, 2], 3, 5, pad_value=-np.inf, auto_pad="VALID"
        )
        optimized_model = self._optimized(
            graph, ["fuse_pad_into_pool"], opset_imports=[helper.make_opsetid("", 22)]
        )

        assert len(optimized_model.graph.node) == 1
        pool = optimized_model.graph.node[0]
        assert pool.op_type == "MaxPool"
        assert list(pool.input) == ["X"]
        attrs = {attr.name: helper.get_attribute_value(attr) for attr in pool.attribute}
        assert "auto_pad" not in attrs
        assert attrs["pads"] == [1, 2]

    def test_fuse_pad_into_avgpool_pad_smaller_than_kernel(self):
        graph = self._pad_pool_graph("AveragePool", [0, 0, 2, 0, 0, 0], 3, 4, auto_pad="VALID")
        optimized_model = self._optimized(
            graph, ["fuse_pad_into_pool"], opset_imports=[helper.make_opsetid("", 22)]
        )

        assert len(optimized_model.graph.node) == 1
        pool = optimized_model.graph.node[0]
        assert pool.op_type == "AveragePool"
        attrs = {attr.name: helper.get_attribute_value(attr) for attr in pool.attribute}
        assert "auto_pad" not in attrs
        assert attrs["pads"] == [2, 0]
        assert attrs["count_include_pad"] == 1

    def test_fuse_pad_into_avgpool_combined_pad_smaller_than_kernel(self):
        # Both sources are asymmetric: pool pads [1, 0] plus Pad [0, 2] give [1, 2],
        # with the end side at kernel - 1.
        graph = self._pad_pool_graph(
            "AveragePool", [0, 0, 0, 0, 0, 2], 3, 5, pads=[1, 0], count_include_pad=1
        )
        optimized_model = self._optimized(
            graph, ["fuse_pad_into_pool"], opset_imports=[helper.make_opsetid("", 22)]
        )

        assert len(optimized_model.graph.node) == 1
        pool = optimized_model.graph.node[0]
        assert pool.op_type == "AveragePool"
        assert list(pool.input) == ["X"]
        attrs = {attr.name: helper.get_attribute_value(attr) for attr in pool.attribute}
        assert attrs["pads"] == [1, 2]
        assert attrs["count_include_pad"] == 1

    def test_fuse_pad_into_avgpool_pad_feature_no_fuse_opset10(self):
        pad = helper.make_node(
            "Pad", ["X"], ["P"], mode="constant", pads=[0, 1, 0, 0, 0, 0, 0, 0]
        )
        avg_pool = helper.make_node("AveragePool", ["P"], ["Z"], kernel_shape=[3, 3])
        graph = helper.make_graph(
            [pad, avg_pool],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 4, 3, 3))],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 4, 1, 1))],
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_pad_into_pool"],
            False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        assert optimized_model.graph == graph

    def test_fuse_pad_into_maxpool_pad_feature_no_fuse_opset10(self):
        pad = helper.make_node(
            "Pad", ["X"], ["P"], mode="constant", pads=[0, 1, 0, 0, 0, 0, 0, 0]
        )
        max_pool = helper.make_node("MaxPool", ["P"], ["Z"], kernel_shape=[3, 3])
        graph = helper.make_graph(
            [pad, max_pool],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 4, 3, 3))],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 4, 1, 1))],
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_pad_into_pool"],
            False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        assert optimized_model.graph == graph

    def test_fuse_pad_into_avgpool_pad_feature_no_fuse(self):
        pad = helper.make_node("Pad", ["X", "Pads"], ["P"], mode="constant")
        avg_pool = helper.make_node("AveragePool", ["P"], ["Z"], kernel_shape=[3, 3])
        graph = helper.make_graph(
            [pad, avg_pool],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 4, 3, 3)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 4, 1, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(8,),
                    vals=np.array([0, 1, 0, 0, 0, 0, 0, 0]).astype(np.int64).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_pool"])

        assert optimized_model.graph == graph

    def test_fuse_pad_into_maxpool_pad_feature_no_fuse(self):
        pad = helper.make_node("Pad", ["X", "Pads"], ["P"], mode="constant")
        max_pool = helper.make_node("MaxPool", ["P"], ["Z"], kernel_shape=[3, 3])
        graph = helper.make_graph(
            [pad, max_pool],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 4, 3, 3)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 4, 1, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(8,),
                    vals=np.array([0, 1, 0, 0, 0, 0, 0, 0]).astype(np.int64).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_pool"])

        assert optimized_model.graph == graph

    def test_fuse_pad_into_avgpool_negative_pad_no_fuse_opset10(self):
        pad = helper.make_node(
            "Pad", ["X"], ["P"], mode="constant", pads=[0, 0, 0, 0, 0, 0, -1, -1]
        )
        avg_pool = helper.make_node("AveragePool", ["P"], ["Z"], kernel_shape=[3, 3])
        graph = helper.make_graph(
            [pad, avg_pool],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 3, 3))],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1, 1))],
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_pad_into_pool"],
            False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        assert optimized_model.graph == graph

    def test_fuse_pad_into_maxpool_negative_pad_no_fuse_opset10(self):
        pad = helper.make_node(
            "Pad", ["X"], ["P"], mode="constant", pads=[0, 0, 0, 0, 0, 0, -1, -1]
        )
        max_pool = helper.make_node("MaxPool", ["P"], ["Z"], kernel_shape=[3, 3])
        graph = helper.make_graph(
            [pad, max_pool],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 3, 3))],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1, 1))],
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_pad_into_pool"],
            False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        assert optimized_model.graph == graph

    def test_fuse_pad_into_avgpool_negative_pad_no_fuse(self):
        pad = helper.make_node("Pad", ["X", "Pads"], ["P"], mode="constant")
        avg_pool = helper.make_node("AveragePool", ["P"], ["Z"], kernel_shape=[3, 3])
        graph = helper.make_graph(
            [pad, avg_pool],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 3, 3)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(8,),
                    vals=np.array([0, 0, 0, 0, 0, 0, -1, -1]).astype(np.int64).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_pool"])

        assert optimized_model.graph == graph

    def test_fuse_pad_into_maxpool_negative_pad_no_fuse(self):
        pad = helper.make_node("Pad", ["X", "Pads"], ["P"], mode="constant")
        max_pool = helper.make_node("MaxPool", ["P"], ["Z"], kernel_shape=[3, 3])
        graph = helper.make_graph(
            [pad, max_pool],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 3, 3)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(8,),
                    vals=np.array([0, 0, 0, 0, 0, 0, -1, -1]).astype(np.int64).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_pool"])

        assert optimized_model.graph == graph

    def test_fuse_pad_into_avgpool_reflection_pad_no_fuse_opset10(self):
        pad = helper.make_node(
            "Pad", ["X"], ["P"], mode="reflect", pads=[0, 0, 0, 0, 0, 0, 1, 1]
        )
        avg_pool = helper.make_node("AveragePool", ["P"], ["Z"], kernel_shape=[3, 3])
        graph = helper.make_graph(
            [pad, avg_pool],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 3, 3))],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1, 1))],
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_pad_into_pool"],
            False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        assert optimized_model.graph == graph

    def test_fuse_pad_into_maxpool_reflection_pad_no_fuse_opset10(self):
        pad = helper.make_node(
            "Pad", ["X"], ["P"], mode="reflect", pads=[0, 0, 0, 0, 0, 0, 1, 1]
        )
        max_pool = helper.make_node("MaxPool", ["P"], ["Z"], kernel_shape=[3, 3])
        graph = helper.make_graph(
            [pad, max_pool],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 3, 3))],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1, 1))],
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_pad_into_pool"],
            False,
            opset_imports=[helper.make_opsetid("", 10)],
        )

        assert optimized_model.graph == graph

    def test_fuse_pad_into_avgpool_reflection_pad_no_fuse(self):
        pad = helper.make_node("Pad", ["X", "Pads"], ["P"], mode="reflect")
        avg_pool = helper.make_node("AveragePool", ["P"], ["Z"], kernel_shape=[3, 3])
        graph = helper.make_graph(
            [pad, avg_pool],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 3, 3)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(8,),
                    vals=np.array([0, 0, 0, 0, 0, 0, 1, 1]).astype(np.int64).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_pool"])

        assert optimized_model.graph == graph

    def test_fuse_pad_into_maxpool_reflection_pad_no_fuse(self):
        pad = helper.make_node("Pad", ["X", "Pads"], ["P"], mode="reflect")
        max_pool = helper.make_node("MaxPool", ["P"], ["Z"], kernel_shape=[3, 3])
        graph = helper.make_graph(
            [pad, max_pool],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 5, 3, 3)),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 5, 1, 1))],
            [
                helper.make_tensor(
                    "Pads",
                    TensorProto.INT64,
                    dims=(8,),
                    vals=np.array([0, 0, 0, 0, 0, 0, 1, 1]).astype(np.int64).tobytes(),
                    raw=True,
                )
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_pad_into_pool"])

        assert optimized_model.graph == graph

    def test_fuse_consecutive_squeezes(self):  # type: () -> None
        nodes = [
            helper.make_node("Squeeze", ["X", "X_axes"], ["Y"]),
            helper.make_node("Squeeze", ["Y", "Y_axes"], ["Z"]),
        ]
        nodes.extend(
            self._make_fake_loop_op(
                [
                    helper.make_node("Squeeze", ["_X", "X_axes"], ["_Y"]),
                    helper.make_node("Squeeze", ["_Y", "Y_axes"], ["_Z2"]),
                ],
                [(TensorProto.FLOAT, (1, 1, 2, 3, 1, 1, 1, 1, 8, 9), "X")],
                [(TensorProto.FLOAT, (2, 3, 1, 8, 9), "Z2")],
            )
        )
        initializers = [
            helper.make_tensor(name, TensorProto.INT64, npa.shape, npa.tobytes(), raw=True)
            for name, npa in [
                ("X_axes", np.array([0, 4, 5], dtype=np.int64)),
                ("Y_axes", np.array([0, 3], dtype=np.int64)),
            ]
        ]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info(
                    "X", TensorProto.FLOAT, (1, 1, 2, 3, 1, 1, 1, 1, 8, 9)
                ),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (2, 3, 1, 8, 9))],
            initializer=initializers,
        )
        optimized_model = self._optimized(graph, ["fuse_consecutive_squeezes"])

        # Squeeze, Constant (trip count), Constant (cond), Loop
        assert optimized_model.graph.node[0].op_type == "Squeeze"
        for init in optimized_model.graph.initializer:
            if init.name == optimized_model.graph.node[0].input[1]:
                assert list(to_array(init)) == [0, 1, 4, 5, 6]
        assert len(list(optimized_model.graph.node)) == 4

    def test_fuse_consecutive_squeezes_default(self):  # type: () -> None
        squeeze1 = helper.make_node("Squeeze", ["X", "X_axes"], ["Y"])
        squeeze2 = helper.make_node("Squeeze", ["Y", "Y_axes"], ["Z"])
        squeeze3 = helper.make_node("Squeeze", ["Z", "Z_axes"], ["A"])
        nodes = [squeeze1, squeeze2, squeeze3]
        initializers = [
            helper.make_tensor(name, TensorProto.INT64, npa.shape, npa.tobytes(), raw=True)
            for name, npa in [
                ("X_axes", np.array([0, 4, 5], dtype=np.int64)),
                ("Y_axes", np.array([0, 3], dtype=np.int64)),
                ("Z_axes", np.array([2], dtype=np.int64)),
            ]
        ]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info(
                    "X", TensorProto.FLOAT, (1, 1, 2, 3, 1, 1, 1, 1, 8, 9)
                ),
            ],
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, (2, 3, 8, 9))],
            initializer=initializers,
        )
        optimized_model = self._optimized(graph, ["fuse_consecutive_squeezes"])

        assert optimized_model.graph.node[0].op_type == "Squeeze"
        for init in optimized_model.graph.initializer:
            if init.name == optimized_model.graph.node[0].input[1]:
                assert list(to_array(init)) == [0, 1, 4, 5, 6, 7]
        assert len(list(optimized_model.graph.node)) == 1

    def test_fuse_consecutive_squeezes_random(self):  # type: () -> None
        x_shape = [1, 1, 1, 3, 4, 1, 6, 1, 1, 9]
        s1_one_indices = [i for i, a in enumerate(x_shape) if a == 1]
        s1_axes = np.random.choice(
            s1_one_indices,
            size=np.random.randint(low=1, high=len(s1_one_indices) - 1),
            replace=False,
        ).astype(np.int64)
        s2_x_shape = [a for i, a in enumerate(x_shape) if i not in s1_axes]
        s2_one_indices = [i for i, a in enumerate(s2_x_shape) if a == 1]
        s2_axes = np.array(s2_one_indices).astype(np.int64)

        squeeze1 = helper.make_node("Squeeze", ["X", "X_axes"], ["Y"])
        squeeze2 = helper.make_node("Squeeze", ["Y", "Y_axes"], ["Z"])
        initializers = [
            helper.make_tensor(name, TensorProto.INT64, npa.shape, npa.tobytes(), raw=True)
            for name, npa in [("X_axes", s1_axes), ("Y_axes", s2_axes)]
        ]
        nodes = [squeeze1, squeeze2]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, x_shape),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (3, 4, 6, 9))],
            initializer=initializers,
        )
        optimized_model = self._optimized(graph, ["fuse_consecutive_squeezes"])

        assert optimized_model.graph.node[0].op_type == "Squeeze"
        for init in optimized_model.graph.initializer:
            if init.name == optimized_model.graph.node[0].input[1]:
                assert list(to_array(init)) == [0, 1, 2, 5, 7, 8]
        assert len(list(optimized_model.graph.node)) == 1

    def test_fuse_consecutive_squeezes_multi_uses(self):  # type: () -> None
        squeeze1 = helper.make_node("Squeeze", ["X", "X_axes"], ["Y"])
        add = helper.make_node("Add", ["Y", "A"], ["Z2"])
        squeeze2 = helper.make_node("Squeeze", ["Y", "Y_axes"], ["Z"])
        initializers = [
            helper.make_tensor(name, TensorProto.INT64, npa.shape, npa.tobytes(), raw=True)
            for name, npa in [
                ("X_axes", np.array([0, 4, 5], dtype=np.int64)),
                ("Y_axes", np.array([0, 3], dtype=np.int64)),
            ]
        ]
        graph = helper.make_graph(
            [squeeze1, add, squeeze2],
            "test",
            [
                helper.make_tensor_value_info(
                    "X", TensorProto.FLOAT, (1, 1, 2, 3, 1, 1, 1, 1, 8, 9)
                ),
                helper.make_tensor_value_info("A", TensorProto.FLOAT, (1,)),
            ],
            [
                helper.make_tensor_value_info("Z", TensorProto.FLOAT, (2, 3, 1, 8, 9)),
                helper.make_tensor_value_info("Z2", TensorProto.FLOAT, (1, 2, 3, 1, 1, 8, 9)),
            ],
            initializer=initializers,
        )
        optimized_model = self._optimized(graph, ["fuse_consecutive_squeezes"])

        assert optimized_model.graph.node[0].op_type == "Squeeze"
        assert optimized_model.graph.node[2].op_type == "Squeeze"
        assert optimized_model.graph.node[2].input[0] == "X"
        assert len(list(optimized_model.graph.node)) == 3
        for init in optimized_model.graph.initializer:
            if init.name == optimized_model.graph.node[0].input[1]:
                assert list(to_array(init)) == [0, 4, 5]
            if init.name == optimized_model.graph.node[2].input[1]:
                assert list(to_array(init)) == [0, 1, 4, 5, 6]

    def test_fuse_consecutive_squeezes_negative_axes(self):  # type: () -> None
        graph = parser.parse_graph("""
           agraph (float[5, 7, 1, 1] X) => (float[5, 7] Z)
           {
              Axes = Constant<value=int64[1]{-1}> ()
              Y = Squeeze (X, Axes)
              Z = Squeeze (Y, Axes)
           }
        """)
        optimized_model = self._optimized(graph, ["fuse_consecutive_squeezes"])
        assert len(optimized_model.graph.node) == 3

    def test_fuse_consecutive_squeeze_unsqueeze(self):  # type: () -> None
        # Squeeze followed by an inverse Unsqueeze cancels out, leaving only the
        # trailing consumer (Relu) fed directly by the input.
        nodes = [
            helper.make_node("Squeeze", ["X", "axes"], ["Y"]),
            helper.make_node("Unsqueeze", ["Y", "axes"], ["Z"]),
            helper.make_node("Relu", ["Z"], ["W"]),
        ]
        initializers = [
            helper.make_tensor(
                "axes", TensorProto.INT64, (2,),
                np.array([1, 3], dtype=np.int64).tobytes(), raw=True,
            )
        ]
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (2, 1, 3, 1))],
            [helper.make_tensor_value_info("W", TensorProto.FLOAT, (2, 1, 3, 1))],
            initializer=initializers,
        )
        optimized_model = self._optimized(
            graph, ["fuse_consecutive_squeeze_unsqueeze", "eliminate_deadend"]
        )
        assert len(optimized_model.graph.node) == 1
        assert optimized_model.graph.node[0].op_type == "Relu"
        assert optimized_model.graph.node[0].input[0] == "X"

    def test_fuse_consecutive_unsqueeze_squeeze(self):  # type: () -> None
        # Unsqueeze followed by an inverse Squeeze cancels out.
        nodes = [
            helper.make_node("Unsqueeze", ["X", "axes"], ["Y"]),
            helper.make_node("Squeeze", ["Y", "axes"], ["Z"]),
            helper.make_node("Relu", ["Z"], ["W"]),
        ]
        initializers = [
            helper.make_tensor(
                "axes", TensorProto.INT64, (2,),
                np.array([1, 3], dtype=np.int64).tobytes(), raw=True,
            )
        ]
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (2, 3))],
            [helper.make_tensor_value_info("W", TensorProto.FLOAT, (2, 3))],
            initializer=initializers,
        )
        optimized_model = self._optimized(
            graph, ["fuse_consecutive_squeeze_unsqueeze", "eliminate_deadend"]
        )
        assert len(optimized_model.graph.node) == 1
        assert optimized_model.graph.node[0].op_type == "Relu"
        assert optimized_model.graph.node[0].input[0] == "X"

    def test_fuse_consecutive_squeeze_unsqueeze_no_fuse(self):  # type: () -> None
        # Different axes must NOT be eliminated.
        nodes = [
            helper.make_node("Squeeze", ["X", "sq_axes"], ["Y"]),
            helper.make_node("Unsqueeze", ["Y", "un_axes"], ["Z"]),
        ]
        initializers = [
            helper.make_tensor(
                "sq_axes", TensorProto.INT64, (1,),
                np.array([1], dtype=np.int64).tobytes(), raw=True,
            ),
            helper.make_tensor(
                "un_axes", TensorProto.INT64, (1,),
                np.array([0], dtype=np.int64).tobytes(), raw=True,
            ),
        ]
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (2, 1, 3))],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1, 2, 3))],
            initializer=initializers,
        )
        optimized_model = self._optimized(
            graph, ["fuse_consecutive_squeeze_unsqueeze", "eliminate_deadend"]
        )
        assert len(optimized_model.graph.node) == 2

    def test_fuse_consecutive_squeeze_unsqueeze_negative_axes(self):  # type: () -> None
        # Negative axes that resolve to the same positions still cancel out.
        graph = parser.parse_graph("""
           agraph (float[2, 1, 3, 1] X) => (float[2, 1, 3, 1] W)
           {
              Axes = Constant<value=int64[2]{1, -1}> ()
              Y = Squeeze (X, Axes)
              Z = Unsqueeze (Y, Axes)
              W = Relu (Z)
           }
        """)
        optimized_model = self._optimized(
            graph, ["fuse_consecutive_squeeze_unsqueeze", "eliminate_deadend"]
        )
        assert all(
            n.op_type not in ("Squeeze", "Unsqueeze")
            for n in optimized_model.graph.node
        )

    def test_fuse_consecutive_softmax_log_optional_axis(self) -> None:
        fuse = ["fuse_consecutive_log_softmax"]
        for opset in (11, 13, 18):
            for axis in (None, 1, -1):
                modes = [(fuse, False)]
                if axis is None:
                    modes += [
                        (None, False),
                        (fuse, True),
                        (None, True),
                        ([*fuse, "eliminate_deadend"], False),
                    ]
                for passes, fixed_point in modes:
                    with self.subTest(
                        opset=opset, axis=axis, passes=passes, fixed_point=fixed_point
                    ):
                        attributes = {} if axis is None else {"axis": axis}
                        graph = helper.make_graph(
                            [
                                helper.make_node("Softmax", ["X"], ["S"], **attributes),
                                helper.make_node("Log", ["S"], ["Y"]),
                            ],
                            "test",
                            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (2, 3, 4))],
                            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (2, 3, 4))],
                        )
                        optimized = self._optimized(
                            graph,
                            passes,
                            fixed_point=fixed_point,
                            opset_imports=[helper.make_opsetid("", opset)],
                        )
                        checker.check_model(optimized, full_check=True)
                        shape_inference.infer_shapes(optimized, strict_mode=True)
                        fused = [
                            node
                            for node in optimized.graph.node
                            if node.op_type == "LogSoftmax"
                        ]
                        self.assertEqual(len(fused), 1)
                        self.assertFalse(
                            any(node.op_type == "Log" for node in optimized.graph.node)
                        )
                        self.assertEqual(
                            {attr.name: attr.i for attr in fused[0].attribute}, attributes
                        )
                        self.assertEqual(list(fused[0].input), ["X"])
                        self.assertEqual(fused[0].output[0], optimized.graph.output[0].name)
                        self.assertEqual(
                            optimized.graph.output[0].type.tensor_type,
                            graph.output[0].type.tensor_type,
                        )
                        self.assertEqual(
                            [(item.domain, item.version) for item in optimized.opset_import],
                            [("", opset)],
                        )
                        if passes is not None and "eliminate_deadend" in passes:
                            self.assertEqual(len(optimized.graph.node), 1)

    def test_fuse_consecutive_softmax_log_multiple_uses(self) -> None:
        for opset in (11, 13, 18):
            for extra_use in ("softmax_output", "softmax_consumer", "log_consumer"):
                with self.subTest(opset=opset, extra_use=extra_use):
                    nodes = [
                        helper.make_node("Softmax", ["X"], ["S"]),
                        helper.make_node("Log", ["S"], ["Y"]),
                    ]
                    outputs = [
                        helper.make_tensor_value_info("Y", TensorProto.FLOAT, (2, 3, 4))
                    ]
                    if extra_use == "softmax_output":
                        outputs.append(
                            helper.make_tensor_value_info("S", TensorProto.FLOAT, (2, 3, 4))
                        )
                    else:
                        source = "S" if extra_use == "softmax_consumer" else "Y"
                        nodes.append(helper.make_node("Exp", [source], ["E"]))
                        outputs.append(
                            helper.make_tensor_value_info("E", TensorProto.FLOAT, (2, 3, 4))
                        )
                    graph = helper.make_graph(
                        nodes,
                        "test",
                        [helper.make_tensor_value_info("X", TensorProto.FLOAT, (2, 3, 4))],
                        outputs,
                    )
                    optimized = self._optimized(
                        graph,
                        ["fuse_consecutive_log_softmax"],
                        opset_imports=[helper.make_opsetid("", opset)],
                    )
                    if extra_use != "log_consumer":
                        self.assertEqual(graph, optimized.graph)
                    else:
                        fused = next(
                            node
                            for node in optimized.graph.node
                            if node.op_type == "LogSoftmax"
                        )
                        consumer = next(
                            node for node in optimized.graph.node if node.op_type == "Exp"
                        )
                        self.assertFalse(
                            any(node.op_type == "Log" for node in optimized.graph.node)
                        )
                        self.assertEqual(list(consumer.input), list(fused.output))
                        self.assertEqual(optimized.graph.output[0].name, fused.output[0])
                        self.assertEqual(list(optimized.graph.output), list(graph.output))

    @pytest.mark.xfail
    def test_fuse_consecutive_softmax_log_axis(self):  # type: () -> None
        for axis in range(3):
            softmax = helper.make_node("Softmax", ["X"], ["Y"], axis=axis)
            log = helper.make_node("Log", ["Y"], ["Z"])
            graph = helper.make_graph(
                [softmax, log],
                "test",
                [helper.make_tensor_value_info("X", TensorProto.FLOAT, (5, 7, 11))],
                [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (5, 7, 11))],
            )
            optimized_model = self._optimized(graph, ["fuse_consecutive_log_softmax"])

            assert (
                optimized_model.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT
            )
            assert len(optimized_model.graph.output) == 1
            assert len(optimized_model.graph.node) == 1
            assert optimized_model.graph.node[0].op_type == "LogSoftmax"
            assert optimized_model.graph.node[0].attribute[0].name == "axis"
            assert optimized_model.graph.node[0].attribute[0].i == axis

    def test_fuse_consecutive_softmax_log_side_effect(self):  # type: () -> None
        softmax = helper.make_node("Softmax", ["X"], ["Y"], axis=2)
        log = helper.make_node("Log", ["Y"], ["Z"])
        graph = helper.make_graph(
            [softmax, log],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (5, 7, 11))],
            [
                helper.make_tensor_value_info("Z", TensorProto.FLOAT, (5, 7, 11)),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5, 7, 11)),
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_consecutive_log_softmax"])

        assert graph == optimized_model.graph

    # type: () -> None
    @pytest.mark.xfail
    def test_fuse_consecutive_softmax_log_multiple_out(self):
        softmax = helper.make_node("Softmax", ["X"], ["Y"], axis=2)
        log = helper.make_node("Log", ["Y"], ["Z"])
        exp = helper.make_node("Exp", ["Z"], ["Z1"])
        graph = helper.make_graph(
            [softmax, log, exp],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (5, 7, 11))],
            [
                helper.make_tensor_value_info("Z", TensorProto.FLOAT, (5, 7, 11)),
                helper.make_tensor_value_info("Z1", TensorProto.FLOAT, (5, 7, 11)),
            ],
        )
        optimized_model = self._optimized(graph, ["fuse_consecutive_log_softmax"])

        assert len(optimized_model.graph.output) == 2
        assert len(optimized_model.graph.node) == 2
        assert optimized_model.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT
        assert optimized_model.graph.output[1].type.tensor_type.elem_type == TensorProto.FLOAT
        assert optimized_model.graph.node[0].op_type == "LogSoftmax"
        assert optimized_model.graph.node[0].attribute[0].name == "axis"
        assert optimized_model.graph.node[0].attribute[0].i == 2
        assert optimized_model.graph.node[1].op_type == "Exp"

    def test_preserve_value_info(self):  # type: () -> None
        trans1 = helper.make_node("Transpose", ["X"], ["Y"], perm=[1, 0, 2])
        trans2 = helper.make_node("Transpose", ["Y"], ["Z"], perm=[2, 0, 1])
        trans3 = helper.make_node("Transpose", ["Z"], ["A"], perm=[2, 0, 1])
        graph = helper.make_graph(
            [trans1, trans2, trans3],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (2, 3, 4))],
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, (2, 4, 3))],
        )
        vi = helper.make_tensor_value_info("Y", TensorProto.FLOAT, (3, 2, 4))
        graph.value_info.extend([vi])
        optimized_model = self._optimized(graph, ["nop"])
        assert list(optimized_model.graph.value_info) == [vi]
        assert len(list(optimized_model.graph.node)) == 3

    def test_split(self):  # type: () -> None
        node = onnx.helper.make_node(
            "Constant",
            inputs=[],
            outputs=["X"],
            value=onnx.helper.make_tensor(
                name="X",
                data_type=TensorProto.FLOAT,
                dims=[1],
                vals=[5],
            ),
        )
        graph = helper.make_graph(
            [node],
            "test-optimize-split",
            [],
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1,))],
        )

        init_model = self._optimized(graph, ["split_init"])
        self.assertEqual(len(init_model.graph.node), 1)
        self.assertEqual(len(init_model.graph.output), 1)
        self.assertEqual(init_model.graph.node[0].op_type, "Constant")

        predict_model = self._optimized(graph, ["split_predict"])
        self.assertEqual(len(predict_model.graph.node), 0)
        self.assertEqual(len(predict_model.graph.input), 1)
        self.assertEqual(predict_model.graph.input[0].name, "X")

    def test_lift_lex_loop(self):  # type: () -> None
        nodes = [helper.make_node("Identity", ["X"], ["Y"])]
        # 'lift_lexical_references' is legacy code and I don't know how it works.
        # More error occurs if I make this loop op legal.
        # So don't check legality here
        nodes.extend(
            self._make_fake_loop_op(
                [
                    helper.make_node("Identity", ["X"], ["_Y2"]),
                    helper.make_node("Identity", ["Y"], ["_Y3"]),
                ],
                [],
                [(TensorProto.FLOAT, (5,), "Y2"), (TensorProto.FLOAT, (5,), "Y3")],
                check_legality=False,
            )
        )
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (5,))],
            [
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("Y2", TensorProto.FLOAT, (5,)),
            ],
        )
        # "lift_lexical_references" pass produces a graph that does not conform to
        # the ONNX spec. Disable checking.
        optimized_model = self._optimized(
            graph, ["lift_lexical_references"], compare_result=False
        )
        assert len(optimized_model.graph.node) == 4
        # body_graph, __control_inputs
        assert len(optimized_model.graph.node[3].attribute) == 2
        assert optimized_model.graph.node[3].attribute[1].name == "__control_inputs"
        assert optimized_model.graph.node[3].attribute[1].strings[0] == b"X"
        assert optimized_model.graph.node[3].attribute[1].strings[1] == b"Y"

    def test_lift_lex_if(self):  # type: () -> None
        nodes = [helper.make_node("Identity", ["X"], ["Y"])]
        nodes.extend(
            self._make_fake_if_op(
                [
                    helper.make_node("Identity", ["X"], ["_Y2"]),
                    helper.make_node("Identity", ["Y"], ["_Y3"]),
                ],
                [
                    helper.make_node("Identity", ["X"], ["_Y2"]),
                    helper.make_node("Identity", ["X"], ["_Y3"]),
                ],
                [(TensorProto.FLOAT, (5,), "Y2"), (TensorProto.FLOAT, (5,), "Y3")],
            )
        )
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (5,))],
            [
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("Y2", TensorProto.FLOAT, (5,)),
            ],
        )
        # "If" node now diverges from ONNX schema. Disable checking.
        optimized_model = self._optimized(
            graph, ["lift_lexical_references"], compare_result=False
        )

        # Identity, Constant (condition), If
        assert len(optimized_model.graph.node) == 3
        # else_branch, then_branch, __control_inputs
        assert len(optimized_model.graph.node[2].attribute) == 3
        assert optimized_model.graph.node[2].attribute[2].name == "__control_inputs"
        assert optimized_model.graph.node[2].attribute[2].strings[0] == b"X"
        assert optimized_model.graph.node[2].attribute[2].strings[1] == b"Y"

    def test_fuse_bn_into_conv_simple(self):  # type: () -> None
        for tensor_type, np_type in [(TensorProto.FLOAT, np.float32)]:
            conv = helper.make_node("Conv", ["X", "W", "B"], ["Y"])
            bn = helper.make_node(
                "BatchNormalization", ["Y", "scale", "b", "mean", "var"], ["Z"]
            )

            W = np.random.randn(3, 2, 5, 5).astype(np_type) + 2
            B = (
                np.random.randn(
                    3,
                ).astype(np_type)
                + 2
            )
            scale = (
                np.random.randn(
                    3,
                ).astype(np_type)
                + 2
            )
            b = (
                np.random.randn(
                    3,
                ).astype(np_type)
                + 2
            )
            mean = (
                np.random.randn(
                    3,
                ).astype(np_type)
                + 2
            )
            var = (
                np.abs(
                    np.random.randn(
                        3,
                    ).astype(np_type)
                )
                + 2
            )

            initializers = [
                helper.make_tensor(name, tensor_type, npa.shape, npa.tobytes(), raw=True)
                for name, npa in [
                    ("W", W),
                    ("B", B),
                    ("scale", scale),
                    ("b", b),
                    ("mean", mean),
                    ("var", var),
                ]
            ]
            graph = helper.make_graph(
                [conv, bn],
                "test",
                [helper.make_tensor_value_info("X", tensor_type, (5, 2, 28, 28))],
                [helper.make_tensor_value_info("Z", tensor_type, (5, 3, 24, 24))],
                initializer=initializers,
                value_info=[helper.make_tensor_value_info("Y", tensor_type, (5, 3, 24, 24))],
            )
            self._optimized(graph, ["fuse_bn_into_conv"])

    def test_fuse_bn_into_conv_transpose_simple(self):  # type: () -> None
        for tensor_type, np_type in [(TensorProto.FLOAT, np.float32)]:
            conv = helper.make_node(
                "ConvTranspose", ["X", "W", "B"], ["Y"], strides=(2, 2)
            )
            bn = helper.make_node(
                "BatchNormalization", ["Y", "scale", "b", "mean", "var"], ["Z"]
            )

            # ConvTranspose weight layout is (in_channels, out_channels, kH, kW),
            # which is transposed relative to Conv's (out_channels, in_channels,
            # kH, kW). Use distinct in/out channel counts so the fusion exercises
            # the correct (out-channel) axis instead of accidentally passing when
            # in_channels == out_channels.
            in_channels, out_channels = 4, 6
            W = np.random.randn(in_channels, out_channels, 2, 2).astype(np_type) + 2
            B = (
                np.random.randn(
                    out_channels,
                ).astype(np_type)
                + 2
            )
            scale = (
                np.random.randn(
                    out_channels,
                ).astype(np_type)
                + 2
            )
            b = (
                np.random.randn(
                    out_channels,
                ).astype(np_type)
                + 2
            )
            mean = (
                np.random.randn(
                    out_channels,
                ).astype(np_type)
                + 2
            )
            var = (
                np.abs(
                    np.random.randn(
                        out_channels,
                    ).astype(np_type)
                )
                + 2
            )

            initializers = [
                helper.make_tensor(name, tensor_type, npa.shape, npa.tobytes(), raw=True)
                for name, npa in [
                    ("W", W),
                    ("B", B),
                    ("scale", scale),
                    ("b", b),
                    ("mean", mean),
                    ("var", var),
                ]
            ]
            graph = helper.make_graph(
                [conv, bn],
                "test",
                [helper.make_tensor_value_info("X", tensor_type, (1, in_channels, 8, 8))],
                [helper.make_tensor_value_info("Z", tensor_type, (1, out_channels, 16, 16))],
                initializer=initializers,
                value_info=[
                    helper.make_tensor_value_info(
                        "Y", tensor_type, (1, out_channels, 16, 16)
                    )
                ],
            )
            optimized_model = self._optimized(graph, ["fuse_bn_into_conv"])

            # The BatchNormalization node must be fused away.
            assert all(
                node.op_type != "BatchNormalization"
                for node in optimized_model.graph.node
            )

    def _internal_test_deadend_elimination(self, fixed):  # type: (bool) -> None
        softmax = helper.make_node("Softmax", ["X"], ["Y"], axis=2)
        log = helper.make_node("Log", ["Y"], ["Z"])
        exp = helper.make_node("Exp", ["Z"], ["Z1"])
        exp1 = helper.make_node("Log", ["Z"], ["Z2"])
        exp2 = helper.make_node("Sqrt", ["Z1"], ["Z3"])
        graph = helper.make_graph(
            [softmax, log, exp, exp1, exp2],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (5, 7, 11))],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (5, 7, 11))],
        )
        optimized_model = self._optimized(graph, ["eliminate_deadend"], fixed)
        assert len(optimized_model.graph.output) == 1
        assert len(optimized_model.graph.node) == 2
        assert optimized_model.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT
        assert optimized_model.graph.node[0].op_type == "Softmax"
        assert optimized_model.graph.node[0].attribute[0].name == "axis"
        assert optimized_model.graph.node[0].attribute[0].i == 2
        assert optimized_model.graph.node[1].op_type == "Log"

    def test_deadend_elimination_simple(self):  # type: () -> None
        self._internal_test_deadend_elimination(False)

    def test_deadend_elimination_simple_fixed(self):  # type: () -> None
        self._internal_test_deadend_elimination(True)

    def _get_argmax_output_shape(self, input_shape, axis, keepdims):
        assert keepdims
        output_shape = list(input_shape[:])
        output_shape[axis] = 1
        output_shape = tuple(output_shape)
        return output_shape

    # type: () -> None

    def test_eliminate_nop_monotone_argmax_basic_no_node_axis(self):
        input_shape = (5, 7, 11)
        for node_name in ["Exp"]:
            for axis in range(3):
                node = helper.make_node(node_name, ["X"], ["Y"])
                argmax = helper.make_node("ArgMax", ["Y"], ["Z"], axis=axis)
                output_shape = self._get_argmax_output_shape(input_shape, axis, True)
                graph = helper.make_graph(
                    [node, argmax],
                    "test",
                    [helper.make_tensor_value_info("X", TensorProto.FLOAT, input_shape)],
                    [helper.make_tensor_value_info("Z", TensorProto.INT64, output_shape)],
                )
                optimized_model = self._optimized(graph, ["eliminate_nop_monotone_argmax"])
                assert len(optimized_model.graph.output) == 1
                assert len(optimized_model.graph.node) == 1
                assert (
                    optimized_model.graph.output[0].type.tensor_type.elem_type
                    == TensorProto.INT64
                )
                assert optimized_model.graph.node[0].op_type == "ArgMax"
                assert optimized_model.graph.node[0].attribute[0].name == "axis"
                assert optimized_model.graph.node[0].attribute[0].i == axis

    # type: () -> None
    def test_eliminate_nop_monotone_argmax_basic_with_node_axis(self):
        input_shape = (5, 7, 11)
        for node_name in ["Softmax", "LogSoftmax"]:
            for axis_n in range(3):
                for axis_max in range(3):
                    node = helper.make_node(node_name, ["X"], ["Y"], axis=axis_n)
                    argmax = helper.make_node("ArgMax", ["Y"], ["Z"], axis=axis_max)
                    output_shape = self._get_argmax_output_shape(input_shape, axis_max, True)
                    graph = helper.make_graph(
                        [node, argmax],
                        "test",
                        [helper.make_tensor_value_info("X", TensorProto.FLOAT, input_shape)],
                        [helper.make_tensor_value_info("Z", TensorProto.INT64, output_shape)],
                    )
                    optimized_model = self._optimized(graph, ["eliminate_nop_monotone_argmax"])
                    if axis_max == axis_n:
                        assert len(optimized_model.graph.output) == 1
                        assert len(optimized_model.graph.node) == 1
                        assert (
                            optimized_model.graph.output[0].type.tensor_type.elem_type
                            == TensorProto.INT64
                        )
                        assert optimized_model.graph.node[0].op_type == "ArgMax"
                        assert optimized_model.graph.node[0].attribute[0].name == "axis"
                        assert optimized_model.graph.node[0].attribute[0].i == axis_max
                    else:
                        assert optimized_model.graph == graph

    # type: () -> None
    def test_eliminate_nop_monotone_argmax_multiple_out(self):
        input_shape = (5, 7, 11)
        for node_name in ["Exp"]:
            for axis in range(3):
                node = helper.make_node(node_name, ["X"], ["Y"])
                node2 = helper.make_node(node_name, ["Y"], ["Z1"])
                argmax = helper.make_node("ArgMax", ["Y"], ["Z"], axis=axis)
                argmax_output_shape = self._get_argmax_output_shape(input_shape, axis, True)
                graph = helper.make_graph(
                    [node, node2, argmax],
                    "test",
                    [helper.make_tensor_value_info("X", TensorProto.FLOAT, input_shape)],
                    [
                        helper.make_tensor_value_info(
                            "Z", TensorProto.INT64, argmax_output_shape
                        ),
                        helper.make_tensor_value_info("Z1", TensorProto.FLOAT, input_shape),
                    ],
                )
                optimized_model = self._optimized(graph, ["eliminate_nop_monotone_argmax"])
                assert optimized_model.graph == graph

    # type: () -> None
    def test_eliminate_nop_monotone_argmax_consecutive(self):
        # type: (GraphProto, ModelProto, bool, int) -> None
        input_shape = (5, 7, 11)

        def _assertion(graph, optimized_model, axis_aligned, true_axis):
            if axis_aligned:
                assert len(optimized_model.graph.output) == 1
                assert len(optimized_model.graph.node) == 1
                assert (
                    optimized_model.graph.output[0].type.tensor_type.elem_type
                    == TensorProto.INT64
                )
                assert optimized_model.graph.node[0].op_type == "ArgMax"
                assert optimized_model.graph.node[0].attribute[0].name == "axis"
                assert optimized_model.graph.node[0].attribute[0].i == true_axis
            else:
                assert optimized_model.graph == graph

        # no axis X no axis test
        for node_name_0 in ["Exp"]:
            for node_name_1 in ["Exp"]:
                for axis in range(3):
                    node = helper.make_node(node_name_0, ["X"], ["Y"])
                    node2 = helper.make_node(node_name_1, ["Y"], ["Y1"])
                    argmax = helper.make_node("ArgMax", ["Y1"], ["Z"], axis=axis)
                    output_shape = self._get_argmax_output_shape(input_shape, axis, True)
                    graph = helper.make_graph(
                        [node, node2, argmax],
                        "test",
                        [helper.make_tensor_value_info("X", TensorProto.FLOAT, input_shape)],
                        [helper.make_tensor_value_info("Z", TensorProto.INT64, output_shape)],
                    )
                    optimized_model = self._optimized(
                        graph, ["eliminate_nop_monotone_argmax"], True
                    )
                    _assertion(graph, optimized_model, True, axis)
        # no axis X axis test
        for node_name_0 in ["Exp"]:
            for node_name_1 in ["Softmax", "LogSoftmax"]:
                for axis_0 in range(3):
                    for axis_1 in range(3):
                        node = helper.make_node(node_name_0, ["X"], ["Y"])
                        node2 = helper.make_node(node_name_1, ["Y"], ["Y1"], axis=axis_0)
                        argmax = helper.make_node("ArgMax", ["Y1"], ["Z"], axis=axis_1)
                        output_shape = self._get_argmax_output_shape(input_shape, axis_1, True)
                        graph = helper.make_graph(
                            [node, node2, argmax],
                            "test",
                            [
                                helper.make_tensor_value_info(
                                    "X", TensorProto.FLOAT, (5, 7, 11)
                                )
                            ],
                            [
                                helper.make_tensor_value_info(
                                    "Z", TensorProto.INT64, output_shape
                                )
                            ],
                        )
                        optimized_model = self._optimized(
                            graph, ["eliminate_nop_monotone_argmax"], True
                        )
                        _assertion(graph, optimized_model, axis_0 == axis_1, axis_1)
        # axis X axis test
        for node_name_0 in ["Softmax", "LogSoftmax"]:
            for node_name_1 in ["Softmax", "LogSoftmax"]:
                for axis_0 in range(3):
                    for axis_1 in range(3):
                        for axis_2 in range(3):
                            node = helper.make_node(node_name_0, ["X"], ["Y"], axis=axis_0)
                            node2 = helper.make_node(node_name_1, ["Y"], ["Y1"], axis=axis_1)
                            argmax = helper.make_node("ArgMax", ["Y1"], ["Z"], axis=axis_2)
                            output_shape = self._get_argmax_output_shape(
                                input_shape, axis_2, True
                            )
                            graph = helper.make_graph(
                                [node, node2, argmax],
                                "test",
                                [
                                    helper.make_tensor_value_info(
                                        "X", TensorProto.FLOAT, input_shape
                                    )
                                ],
                                [
                                    helper.make_tensor_value_info(
                                        "Z", TensorProto.INT64, output_shape
                                    )
                                ],
                            )
                            optimized_model = self._optimized(
                                graph, ["eliminate_nop_monotone_argmax"], True
                            )
                            if axis_0 == axis_1:  # we can reduce both of the monotonic ops
                                _assertion(graph, optimized_model, axis_1 == axis_2, axis_2)
                            elif axis_1 == axis_2:  # we can reduce one of the monotonic ops
                                assert len(optimized_model.graph.output) == 1
                                assert len(optimized_model.graph.node) == 2
                                assert (
                                    optimized_model.graph.output[0].type.tensor_type.elem_type
                                    == TensorProto.INT64
                                )
                                assert optimized_model.graph.node[-1].op_type == "ArgMax"
                                assert (
                                    optimized_model.graph.node[-1].attribute[0].name == "axis"
                                )
                                assert optimized_model.graph.node[-1].attribute[0].i == axis_2
                            else:  # we can't reduce anything
                                assert optimized_model.graph == graph

    def test_eliminate_nop_dropout(self):  # type: () -> None
        node = helper.make_node("Dropout", ["X"], ["Y"])
        node1 = helper.make_node("Log", ["Y"], ["Z"])
        graph = helper.make_graph(
            [node, node1],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (5, 7))],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (5, 7))],
        )
        optimized_model = self._optimized(graph, ["eliminate_nop_dropout"], False)

        # we don't want to eliminate the dropoutin opset 12,
        # even when it';s an optional parameter (defaults to 0)
        assert optimized_model.graph == graph

    # type: () -> None
    def test_eliminate_nop_dropout_opset11_graph_output(self):
        node = helper.make_node("Log", ["X"], ["Y"])
        node1 = helper.make_node("Dropout", ["Y"], ["Z"], ratio=0.0)
        graph = helper.make_graph(
            [node, node1],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (5, 7))],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (5, 7))],
        )
        optimized_model = self._optimized(
            graph,
            ["eliminate_nop_dropout"],
            False,
            opset_imports=[helper.make_opsetid("", 11)],
        )

        assert len(optimized_model.graph.output) == 1
        assert len(optimized_model.graph.node) == 1
        assert optimized_model.graph.node[0].op_type == "Log"
        assert optimized_model.graph.output[0].name == "Z"

    def test_eliminate_nop_dropout_opset11(self):  # type: () -> None
        for ratio in [0.0, 0.5]:
            graph = parser.parse_graph(f"""
               agraph (float[5, 7] X) => (float[5, 7] Z)
               {{
                  Y = Dropout<ratio={ratio}> (X)
                  Z = Log(Y)
               }}
            """)
            optimized_model = self._optimized(
                graph,
                ["eliminate_nop_dropout"],
                False,
                opset_imports=[helper.make_opsetid("", 11)],
            )

            if ratio > 0.0:
                assert optimized_model.graph == graph
            else:
                assert len(optimized_model.graph.output) == 1
                assert len(optimized_model.graph.node) == 1
                assert optimized_model.graph.node[0].op_type == "Log"

    def test_eliminate_shape_op(self):  # type: () -> None
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 2])
        Y = helper.make_tensor_value_info("Y", TensorProto.INT64, [2])
        X2 = helper.make_tensor_value_info("X2", TensorProto.FLOAT, [3, 2])

        node_def = helper.make_node(
            "Relu",
            ["X"],
            ["X2"],
        )

        node_def2 = helper.make_node(
            "Shape",
            ["X2"],
            ["Y"],
        )

        graph = helper.make_graph(
            [node_def, node_def2],  # nodes
            "test",  # name
            [X],  # inputs
            [Y],  # outputs
            value_info=[X2],
        )
        optimized_model = self._optimized(graph, ["eliminate_shape_op"], False)

        assert len(optimized_model.graph.node) == 1
        assert optimized_model.graph.node[0].op_type == "Relu"

    def test_eliminate_shape_op_clamps_start_beyond_rank(self):  # type: () -> None
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 2])
        X2 = helper.make_tensor_value_info("X2", TensorProto.INT64, [0])
        Y = helper.make_tensor_value_info("Y", TensorProto.INT64, [0])
        graph = helper.make_graph(
            [
                helper.make_node("Shape", ["X"], ["X2"], start=5),
                helper.make_node("Identity", ["X2"], ["Y"]),
            ],
            "test",
            [X],
            [Y],
            value_info=[X2],
        )
        optimized_model = self._optimized(
            graph,
            ["eliminate_shape_op"],
            False,
            opset_imports=[helper.make_opsetid("", 15)],
        )

        assert len(optimized_model.graph.node) == 1
        assert optimized_model.graph.node[0].op_type == "Identity"
        assert numpy_helper.to_array(optimized_model.graph.initializer[0]).tolist() == []

    # Some exporters use negative dim to represent dynamic shapes.
    def test_not_eliminate_shape_op_with_negative_dim(self):  # type: () -> None
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, -1])
        Y = helper.make_tensor_value_info("Y", TensorProto.INT64, [2])
        X2 = helper.make_tensor_value_info("X2", TensorProto.FLOAT, [3, -1])

        node_def = helper.make_node(
            "Relu",
            ["X"],
            ["X2"],
        )

        node_def2 = helper.make_node(
            "Shape",
            ["X2"],
            ["Y"],
        )

        graph = helper.make_graph(
            [node_def, node_def2],  # nodes
            "test",  # name
            [X],  # inputs
            [Y],  # outputs
            value_info=[X2],
        )
        optimized_model = self._optimized(
            graph, ["eliminate_shape_op"], False, compare_result=False
        )

        assert len(optimized_model.graph.node) == 2
        assert optimized_model.graph.node[0].op_type == "Relu"
        assert optimized_model.graph.node[1].op_type == "Shape"

    def test_eliminate_nop_expand(self):  # type: () -> None
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 2])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 2])
        shape = helper.make_tensor(
            "shape", TensorProto.INT64, [2], np.array([1, 1], dtype=np.int64)
        )

        node_def = helper.make_node(
            "Expand",
            ["X", "shape"],
            ["X2"],
        )

        node_def2 = helper.make_node(
            "Identity",
            ["X2"],
            ["Y"],
        )

        graph = helper.make_graph(
            [node_def, node_def2],  # nodes
            "test",  # name
            [X],  # inputs
            [Y],  # outputs
            [shape],  # initialzer
        )
        optimized_model = self._optimized(graph, ["eliminate_nop_expand"], False)

        assert len(optimized_model.graph.node) == 1
        assert optimized_model.graph.node[0].op_type == "Identity"

    def test_rename_input_output(self):  # type: () -> None
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 2])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 2])
        shape = helper.make_tensor(
            "shape", TensorProto.INT64, [2], np.array([1, 1], dtype=np.int64)
        )

        node_def = helper.make_node(
            "Expand",
            ["X", "shape"],
            ["X2"],
        )

        node_def2 = helper.make_node(
            "Identity",
            ["X2"],
            ["Y"],
        )

        graph = helper.make_graph(
            [node_def, node_def2],  # nodes
            "test",  # name
            [X],  # inputs
            [Y],  # outputs
            [shape],  # initialzer
        )
        optimized_model = self._optimized(graph, ["rename_input_output"], compare_result=False)

        assert optimized_model.graph.input[0].name == "input_0"
        assert optimized_model.graph.output[0].name == "output_0"

    def test_rename_input_output_with_env_variable(self):  # type: () -> None
        os.environ["OPTIMIZER_RENAME_INPUT_PATTERN"] = "INPUT__%d_"
        os.environ["OPTIMIZER_RENAME_OUTPUT_PATTERN"] = "OUTPUT__%d_"

        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 2])
        X1 = helper.make_tensor_value_info("X1", TensorProto.FLOAT, [3, 2])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 2])

        node_def = helper.make_node(
            "Add",
            ["X", "X1"],
            ["X2"],
        )

        node_def2 = helper.make_node(
            "Identity",
            ["X2"],
            ["Y"],
        )

        graph = helper.make_graph(
            [node_def, node_def2],  # nodes
            "test",  # name
            [X, X1],  # inputs
            [Y],  # outputs
        )
        optimized_model = self._optimized(graph, ["rename_input_output"], compare_result=False)

        assert optimized_model.graph.input[0].name == "INPUT__0_"
        assert optimized_model.graph.input[1].name == "INPUT__1_"
        assert optimized_model.graph.output[0].name == "OUTPUT__0_"

    def test_set_unique_name_for_node(self):  # type: () -> None
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 2])
        X1 = helper.make_tensor_value_info("X1", TensorProto.FLOAT, [3, 2])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 2])

        node_def = helper.make_node(
            "Add",
            ["X", "X1"],
            ["X2"],
        )

        node_def2 = helper.make_node(
            "Identity",
            ["X2"],
            ["Y"],
        )

        graph = helper.make_graph(
            [node_def, node_def2],  # nodes
            "test",  # name
            [X, X1],  # inputs
            [Y],  # outputs
        )

        assert not graph.node[0].HasField("name")
        assert not graph.node[1].HasField("name")

        optimized_model = self._optimized(
            graph, ["set_unique_name_for_nodes"], compare_result=False
        )

        assert optimized_model.graph.node[0].HasField("name")
        assert optimized_model.graph.node[1].HasField("name")

    # def test_larger_model(self):  # type: () -> None
    #     os.environ["OPTIMIZER_RENAME_INPUT_PATTERN"] = "input_%d"
    #     os.environ["OPTIMIZER_RENAME_OUTPUT_PATTERN"] = "output_%d"
    #     X = helper.make_tensor_value_info('X', TensorProto.FLOAT, [1024, 1024, 1024])
    #     Y = helper.make_tensor_value_info('Y', TensorProto.FLOAT, [1024, 1024, 1024])
    #     one = helper.make_tensor('one', TensorProto.FLOAT, [1024, 1024, 1024],
    #         np.ones((1024, 1024, 1024), dtype=np.float32).tobytes(), raw=True)

    #     node_def = helper.make_node(
    #         'Mul',
    #         ['X', 'one'],
    #         ['X2'],
    #     )

    #     node_def2 = helper.make_node(
    #         'Identity',
    #         ['X2'],
    #         ['Y'],
    #     )

    #     graph = helper.make_graph(
    #         [node_def, node_def2],        # nodes
    #         'test',      # name
    #         [X],  # inputs
    #         [Y],  # outputs
    #         [one],
    #     )

    #     model = helper.make_model(graph)
    #     optimized_model = self._optimized(model, ["rename_input_output"], compare_result=False, check=False)

    #     assert isinstance(optimized_model, ModelProto)
    #     assert optimized_model.graph.input[0].name == "input_0"
    #     assert optimized_model.graph.output[0].name == "output_0"

    def test_fuse_concat_into_reshape1(self):  # type: () -> None
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 4, 5])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 4, 5])
        shape = helper.make_tensor(
            "shape", TensorProto.INT64, [2], np.array([4, 5], dtype=np.int64)
        )
        indices = helper.make_tensor(
            "indices", TensorProto.INT64, [1], np.array([0], dtype=np.int64)
        )
        axes = helper.make_tensor(
            "axes", TensorProto.INT64, [1], np.array([0], dtype=np.int64)
        )
        X2 = helper.make_tensor_value_info("X2", TensorProto.INT64, [1])

        node_def = helper.make_node(
            "Shape",
            ["X"],
            ["X1"],
        )
        node_def1 = helper.make_node(
            "Gather",
            ["X1", "indices"],
            ["X2"],
            axis=0,
        )
        node_def2 = helper.make_node(
            "Concat",
            ["X2", "shape"],
            ["X3"],
            axis=0,
        )
        node_def3 = helper.make_node(
            "Reshape",
            ["X", "X3"],
            ["Y"],
        )

        graph = helper.make_graph(
            [node_def, node_def1, node_def2, node_def3],  # nodes
            "test",  # name
            [X],  # inputs
            [Y],  # outputs
            [shape, indices, axes],  # initialzer
            value_info=[X2],
        )
        optimized_model = self._optimized(
            graph, ["fuse_concat_into_reshape", "eliminate_deadend"], False
        )

        assert len(optimized_model.graph.node) == 1
        assert optimized_model.graph.node[0].op_type == "Reshape"

    def test_fuse_concat_and_reshape2(self):  # type: () -> None
        # This case is not supported by fuse_concat_and_reshape for now.
        # Just test that no invalid model is genereated.
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["N", 4, 5])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["N", 4, 5, 1])
        shape = helper.make_tensor(
            "shape", TensorProto.INT64, [1], np.array([1], dtype=np.int64)
        )

        node_def = helper.make_node(
            "Shape",
            ["X"],
            ["X1"],
        )
        node_def2 = helper.make_node(
            "Concat",
            ["X1", "shape"],
            ["X2"],
            axis=0,
        )
        node_def3 = helper.make_node(
            "Reshape",
            ["X", "X2"],
            ["Y"],
        )

        graph = helper.make_graph(
            [node_def, node_def2, node_def3],  # nodes
            "test",  # name
            [X],  # inputs
            [Y],  # outputs
            [shape],  # initialzer
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_concat_into_reshape", "eliminate_deadend"],
            False,
            input_shapes_for_comparing={"X": [2, 4, 5]},
        )

        assert len(optimized_model.graph.node) == 3

    def test_fuse_concat_into_reshape3(self):  # type: () -> None
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["N", 4, 5])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["N", 4, 5, 1])
        shape = helper.make_tensor(
            "shape", TensorProto.INT32, [3], np.array([4, 5, 1], dtype=np.int64)
        )
        indices = helper.make_tensor(
            "indices", TensorProto.INT64, [1], np.array([0], dtype=np.int64)
        )
        axes = helper.make_tensor(
            "axes", TensorProto.INT64, [1], np.array([0], dtype=np.int64)
        )
        X3 = helper.make_tensor_value_info("X3", TensorProto.INT32, [1])

        node_def = helper.make_node(
            "Shape",
            ["X"],
            ["X1"],
        )
        node_def1 = helper.make_node(
            "Gather",
            ["X1", "indices"],
            ["X2"],
            axis=0,
        )
        node_def2 = helper.make_node("Cast", ["X2"], ["X3"], to=TensorProto.INT32)
        node_def3 = helper.make_node(
            "Concat",
            ["X3", "shape"],
            ["X4"],
            axis=0,
        )
        node_def4 = helper.make_node("Cast", ["X4"], ["X5"], to=TensorProto.INT64)
        node_def5 = helper.make_node(
            "Reshape",
            ["X", "X5"],
            ["Y"],
        )

        graph = helper.make_graph(
            [node_def, node_def1, node_def2, node_def3, node_def4, node_def5],
            "test",  # name
            [X],  # inputs
            [Y],  # outputs
            [shape, indices, axes],  # initialzer
            value_info=[X3],
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_concat_into_reshape", "eliminate_deadend"],
            False,
            input_shapes_for_comparing={"X": [2, 4, 5]},
        )

        assert len(optimized_model.graph.node) == 1

    def test_fuse_concat_into_reshape_multiple_consumers(self):  # type: () -> None
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 4, 5])
        Y1 = helper.make_tensor_value_info("Y1", TensorProto.FLOAT, [3, 4, 5])
        Y2 = helper.make_tensor_value_info("Y2", TensorProto.INT64, [1])
        shape = helper.make_tensor(
            "shape", TensorProto.INT64, [2], np.array([4, 5], dtype=np.int64)
        )
        indices = helper.make_tensor(
            "indices", TensorProto.INT64, [1], np.array([0], dtype=np.int64)
        )
        axes = helper.make_tensor(
            "axes", TensorProto.INT64, [1], np.array([0], dtype=np.int64)
        )
        X2 = helper.make_tensor_value_info("X2", TensorProto.INT64, [1])

        node_def = helper.make_node(
            "Shape",
            ["X"],
            ["X1"],
        )
        node_def1 = helper.make_node(
            "Gather",
            ["X1", "indices"],
            ["X2"],
            axis=0,
        )
        node_def2 = helper.make_node(
            "Concat",
            ["X2", "shape"],
            ["X3"],
            axis=0,
        )
        node_def3 = helper.make_node(
            "Reshape",
            ["X", "X3"],
            ["Y1"],
        )
        node_def4 = helper.make_node(
            "Shape",
            ["X3"],
            ["Y2"],
        )

        graph = helper.make_graph(
            [node_def, node_def1, node_def2, node_def3, node_def4],  # nodes
            "test",  # name
            [X],  # inputs
            [Y1, Y2],  # outputs
            [shape, indices, axes],  # initialzer
            value_info=[X2],
        )
        optimized_model = self._optimized(
            graph, ["fuse_concat_into_reshape", "eliminate_deadend"], False
        )

        assert len(optimized_model.graph.node) == 5
        assert optimized_model.graph.node[3].input[1] != "X3"

    def test_eliminate_shape_gather(self):  # type: () -> None
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 2])
        Y = helper.make_tensor_value_info("Y", TensorProto.INT64, [2])
        X2 = helper.make_tensor_value_info("X2", TensorProto.FLOAT, [3, 2])
        indices = helper.make_tensor(
            "indices", TensorProto.INT64, [1], np.array([1], dtype=np.int64)
        )

        node_def = helper.make_node(
            "Relu",
            ["X"],
            ["X2"],
        )
        node_def2 = helper.make_node(
            "Shape",
            ["X2"],
            ["X3"],
        )
        node_def3 = helper.make_node(
            "Gather",
            ["X3", "indices"],
            ["X4"],
        )
        node_def4 = helper.make_node(
            "Identity",
            ["X4"],
            ["Y"],
        )

        graph = helper.make_graph(
            [node_def, node_def2, node_def3, node_def4],  # nodes
            "test",  # name
            [X],  # inputs
            [Y],  # outputs
            [indices],  # initializer
            value_info=[X2],
        )
        optimized_model = self._optimized(graph, ["eliminate_shape_gather"], False)

        assert len(optimized_model.graph.node) == 3

    def test_eliminate_shape_gather_preserves_indices_shape(self):  # type: () -> None
        for rank in range(5):
            indices_shape = [1] * rank
            X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])
            Y = helper.make_tensor_value_info("Y", TensorProto.INT64, indices_shape)
            indices = helper.make_tensor("indices", TensorProto.INT64, indices_shape, [0])
            graph = helper.make_graph(
                [
                    helper.make_node("Shape", ["X"], ["shape"]),
                    helper.make_node("Gather", ["shape", "indices"], ["Y"]),
                ],
                "test",
                [X],
                [Y],
                [indices],
            )
            for passes in (["eliminate_shape_gather"], None):
                optimized_model = self._optimized(graph, passes, compare_result=False)
                checker.check_model(optimized_model, full_check=True)
                assert all(node.op_type != "Gather" for node in optimized_model.graph.node)
                result = next(
                    tensor
                    for tensor in optimized_model.graph.initializer
                    if tensor.name == optimized_model.graph.output[0].name
                )
                assert list(result.dims) == indices_shape
                assert result.data_type == TensorProto.INT64
                np.testing.assert_array_equal(
                    to_array(result), np.full(indices_shape, 2, dtype=np.int64)
                )

    def _shape_gather_graph(self, index):  # type: (int) -> GraphProto
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 2])
        Y = helper.make_tensor_value_info("Y", TensorProto.INT64, [1])
        X2 = helper.make_tensor_value_info("X2", TensorProto.FLOAT, [3, 2])
        indices = helper.make_tensor(
            "indices", TensorProto.INT64, [1], np.array([index], dtype=np.int64)
        )
        nodes = [
            helper.make_node("Relu", ["X"], ["X2"]),
            helper.make_node("Shape", ["X2"], ["X3"]),
            helper.make_node("Gather", ["X3", "indices"], ["X4"]),
            helper.make_node("Identity", ["X4"], ["Y"]),
        ]
        return helper.make_graph(
            nodes, "test", [X], [Y], [indices], value_info=[X2]
        )

    def test_eliminate_shape_gather_index_out_of_range(self):  # type: () -> None
        # A Gather index >= the rank of the shaped tensor must not abort the
        # pass (this used to fail an ONNX_ASSERT and crash the process). The
        # index cannot be statically resolved to an axis, so the pass should
        # decline to rewrite and leave all four nodes untouched.
        graph = self._shape_gather_graph(5)
        # compare_result=False: the model keeps a deliberately out-of-bounds
        # Gather index, so it cannot be executed by onnxruntime for output
        # comparison. We only assert the pass declines to rewrite.
        optimized_model = self._optimized(
            graph, ["eliminate_shape_gather"], compare_result=False
        )
        assert len(optimized_model.graph.node) == 4

    def test_eliminate_shape_gather_negative_index_out_of_range(self):  # type: () -> None
        # A negative index that stays negative after normalization (here -5 on
        # a rank-2 shape) likewise must not crash. dims.size() is unsigned, so
        # the guard has to reject the negative value before the comparison.
        graph = self._shape_gather_graph(-5)
        # compare_result=False for the same reason as above: an out-of-bounds
        # index makes the graph non-executable under onnxruntime.
        optimized_model = self._optimized(
            graph, ["eliminate_shape_gather"], compare_result=False
        )
        assert len(optimized_model.graph.node) == 4

    def test_eliminate_nop_reshape(self):  # type: () -> None
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 4, 5])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 4, 5])
        shape = helper.make_tensor(
            "shape", TensorProto.INT64, [3], np.array([0, 4, 5], dtype=np.int64)
        )

        node_def = helper.make_node(
            "Reshape",
            ["X", "shape"],
            ["X1"],
        )
        node_def1 = helper.make_node(
            "Identity",
            ["X1"],
            ["Y"],
        )

        graph = helper.make_graph(
            [node_def, node_def1],  # nodes
            "test",  # name
            [X],  # inputs
            [Y],  # outputs
            [shape],  # initialzer
        )
        optimized_model = self._optimized(graph, ["eliminate_nop_reshape"], False)

        assert len(optimized_model.graph.node) == 1
        assert optimized_model.graph.node[0].op_type == "Identity"

    def test_eliminate_nop_reshape_with_neg_1(self):  # type: () -> None
        graph = parser.parse_graph("""
           agraph (float[5, 7] X) => (float[5, 7] Z)
           {
              Shape = Constant<value=int64[2]{5, -1}> ()
              Y = Reshape (X, Shape)
              Z = Identity(Y)
           }
        """)
        optimized_model = self._optimized(
            graph, ["eliminate_nop_reshape", "eliminate_deadend"], False
        )

        assert len(optimized_model.graph.node) == 1
        assert optimized_model.graph.node[0].op_type == "Identity"

    def test_eliminate_nop_reshape_with_neg_1_and_another_unknown_dim(self):  # type: () -> None
        graph = parser.parse_graph("""
           agraph (float[2, N, 4] X) => (float[2, 8, M, 2] Z)
           {
              Shape = Constant<value=int64[4]{2, 8, -1, 2}> ()
              Y = Reshape (X, Shape)
              Z = Identity(Y)
           }
        """)
        optimized_model = self._optimized(
            graph,
            ["eliminate_nop_reshape", "eliminate_deadend"],
            False,
            input_shapes_for_comparing={"X": [2, 4, 4]},
        )

        assert len(optimized_model.graph.node) == 3
        assert optimized_model.graph.node[0].op_type == "Constant"
        assert optimized_model.graph.node[1].op_type == "Reshape"
        assert optimized_model.graph.node[2].op_type == "Identity"

    def test_eliminate_nop_reshape_with_allowzero(self):  # type: () -> None
        graph = parser.parse_graph("""
           agraph (float[N, 0] X) => (float[0, M] Z)
           {
              Shape = Constant<value=int64[2]{0, 5}> ()
              Y = Reshape (X, Shape)
              Z = Identity(Y)
           }
        """)
        optimized_model = self._optimized(
            graph, ["eliminate_nop_reshape", "eliminate_deadend"], False, compare_result=False
        )

        assert len(optimized_model.graph.node) == 3

    def test_eliminate_slice_after_shape_respects_shape_start(self):  # type: () -> None
        cases = [
            ([0], [1], [1], [3]),
            ([-1], [-3], [-1], [4, 3]),
        ]
        observed = []
        for starts, ends, steps, expected in cases:
            graph = helper.make_graph(
                [
                    helper.make_node("Shape", ["X"], ["shape"], start=1, end=3),
                    helper.make_node(
                        "Slice",
                        ["shape", "starts", "ends", "axes", "steps"],
                        ["Y"],
                    ),
                ],
                "shape_slice_start_offset",
                [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3, 4])],
                [
                    helper.make_tensor_value_info(
                        "Y", TensorProto.INT64, [len(expected)]
                    )
                ],
                [
                    helper.make_tensor("starts", TensorProto.INT64, [1], starts),
                    helper.make_tensor("ends", TensorProto.INT64, [1], ends),
                    helper.make_tensor("axes", TensorProto.INT64, [1], [0]),
                    helper.make_tensor("steps", TensorProto.INT64, [1], steps),
                ],
            )

            optimized_model = self._optimized(
                graph,
                ["eliminate_slice_after_shape"],
                compare_result=False,
                opset_imports=[helper.make_opsetid("", 15)],
            )

            output_name = optimized_model.graph.output[0].name
            output_initializer = next(
                tensor
                for tensor in optimized_model.graph.initializer
                if tensor.name == output_name
            )
            observed.append(list(output_initializer.int64_data))

        self.assertEqual(observed, [expected for _, _, _, expected in cases])

    def test_eliminate_shape_slice(self):  # type: () -> None
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 4, 5])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 4, 5])
        start = helper.make_tensor(
            "start", TensorProto.INT64, [1], np.array([-1], dtype=np.int64)
        )
        end = helper.make_tensor(
            "end", TensorProto.INT64, [1], np.array([999], dtype=np.int64)
        )

        node_def = helper.make_node(
            "Shape",
            ["X"],
            ["X1"],
        )
        node_def1 = helper.make_node(
            "Slice",
            ["X1", "start", "end"],
            ["X2"],
        )
        node_def2 = helper.make_node("Cast", ["X2"], ["X3"], to=TensorProto.FLOAT)
        node_def3 = helper.make_node("Mul", ["X", "X3"], ["Y"])

        graph = helper.make_graph(
            [node_def, node_def1, node_def2, node_def3],  # nodes
            "test",  # name
            [X],  # inputs
            [Y],  # outputs
            [start, end],  # initialzer
        )
        optimized_model = self._optimized(
            graph, ["eliminate_slice_after_shape", "eliminate_deadend"], False
        )

        assert len(optimized_model.graph.node) == 2

    def test_fuse_einsum_into_matmul_1(self):  # type: () -> None
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 4, 5, 6])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 4, 5, 5])

        node_def = helper.make_node("Einsum", ["X", "X"], ["Y"], equation="bhid,bhjd->bhij")

        graph = helper.make_graph(
            [node_def],
            "test",
            [X],
            [Y],  # nodes  # name  # inputs  # outputs
        )
        optimized_model = self._optimized(graph, ["replace_einsum_with_matmul"], False)

        assert len(optimized_model.graph.node) == 2

    def test_fuse_einsum_into_matmul_2(self):  # type: () -> None
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 4, 5, 6])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 4, 6, 5])
        Z = helper.make_tensor_value_info("Z", TensorProto.FLOAT, [3, 4, 5, 5])

        node_def = helper.make_node("Einsum", ["X", "Y"], ["Y1"], equation="bhij,bhjd->bhid")
        node_def1 = helper.make_node("Identity", ["Y1"], ["Z"])
        graph = helper.make_graph(
            [node_def, node_def1],  # nodes
            "test",  # name
            [X, Y],  # inputs
            [Z],  # outputs
        )
        optimized_model = self._optimized(graph, ["replace_einsum_with_matmul"], False)

        assert len(optimized_model.graph.node) == 2
        assert optimized_model.graph.node[0].op_type == "MatMul"

    def test_fuse_einsum_into_matmul_diagonal(self):  # type: () -> None
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 2])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 2])
        Z = helper.make_tensor_value_info("Z", TensorProto.FLOAT, [2, 2])

        node_def = helper.make_node("Einsum", ["X", "Y"], ["Z"], equation="ii,ij->ij")
        graph = helper.make_graph([node_def], "test", [X, Y], [Z])
        optimized_model = self._optimized(graph, ["replace_einsum_with_matmul"], False)

        assert optimized_model.graph == graph

    def test_eliminate_nop_concat(self):  # type: () -> None
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 4, 5, 6])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 4, 6, 5])

        node_def = helper.make_node("Concat", ["X"], ["Y1"], axis=0)
        node_def1 = helper.make_node("Identity", ["Y1"], ["Y"])
        graph = helper.make_graph(
            [node_def, node_def1],  # nodes
            "test",  # name
            [X],  # inputs
            [Y],  # outputs
        )
        optimized_model = self._optimized(graph, ["eliminate_nop_concat"], False)

        assert len(optimized_model.graph.node) == 1
        assert optimized_model.graph.node[0].op_type == "Identity"

    def test_eliminate_nop_split1(self):  # type: () -> None
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 4, 5, 6])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 4, 6, 5])

        node_def = helper.make_node("Split", ["X"], ["Y1"], axis=0, split=[3])
        node_def1 = helper.make_node("Identity", ["Y1"], ["Y"])
        graph = helper.make_graph(
            [node_def, node_def1],  # nodes
            "test",  # name
            [X],  # inputs
            [Y],  # outputs
        )
        opset_imports = [helper.make_opsetid("", 11)]
        optimized_model = self._optimized(
            graph, ["eliminate_nop_split"], False, opset_imports=opset_imports
        )

        assert len(optimized_model.graph.node) == 1
        assert optimized_model.graph.node[0].op_type == "Identity"

    def test_eliminate_nop_split2(self):  # type: () -> None
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 4, 5, 6])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 4, 6, 5])
        Z = helper.make_tensor_value_info("Z", TensorProto.FLOAT, [1, 4, 6, 5])

        node_def = helper.make_node("Split", ["X"], ["Y1", "Y2"], axis=0, split=[2, 1])
        node_def1 = helper.make_node("Identity", ["Y1"], ["Y"])
        node_def2 = helper.make_node("Identity", ["Y2"], ["Z"])
        graph = helper.make_graph(
            [node_def, node_def1, node_def2],  # nodes
            "test",  # name
            [X],  # inputs
            [Y, Z],  # outputs
        )
        opset_imports = [helper.make_opsetid("", 11)]
        optimized_model = self._optimized(
            graph, ["eliminate_nop_split"], False, opset_imports=opset_imports
        )

        assert len(optimized_model.graph.node) == 3
        assert optimized_model.graph.node[0].op_type == "Split"

    def test_eliminate_nop_with_unit_half_precision(self):  # type: () -> None
        for tensor_type in [TensorProto.FLOAT16, TensorProto.BFLOAT16]:
            one = helper.make_tensor("one", tensor_type, [2], [1.0, 1.0])
            mul = helper.make_node("Mul", ["X", "one"], ["X1"])
            relu = helper.make_node("Relu", ["X1"], ["Y"])
            graph = helper.make_graph(
                [mul, relu],
                "test",
                [helper.make_tensor_value_info("X", tensor_type, [3, 2])],
                [helper.make_tensor_value_info("Y", tensor_type, [3, 2])],
                [one],
            )
            optimized_model = self._optimized(
                graph,
                ["eliminate_nop_with_unit", "eliminate_deadend"],
                compare_result=False,
            )

            assert len(optimized_model.graph.node) == 1, tensor_type
            assert optimized_model.graph.node[0].op_type == "Relu"
            assert optimized_model.graph.node[0].input[0] == "X"

    def test_eliminate_nop_with_unit(self):  # type: () -> None
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 2])
        Y = helper.make_tensor_value_info("Y", TensorProto.BOOL, [3, 2])
        one = helper.make_tensor(
            "one", TensorProto.FLOAT, [2], np.array([1, 1], dtype=np.float32)
        )
        zero = helper.make_tensor(
            "zero", TensorProto.FLOAT, [2], np.array([0, 0], dtype=np.float32)
        )
        bool_one = helper.make_tensor(
            "bool_one", TensorProto.BOOL, [2], np.array([1, 1], dtype=np.int32)
        )
        bool_zero = helper.make_tensor(
            "bool_zero", TensorProto.BOOL, [2], np.array([0, 0], dtype=np.int32)
        )
        empty = helper.make_tensor("empty", TensorProto.BOOL, [0], np.array([], dtype=bool))
        X9 = helper.make_tensor_value_info("X9", TensorProto.BOOL, [2])
        X10 = helper.make_tensor_value_info("X10", TensorProto.BOOL, [2])

        node_def = helper.make_node(
            "Mul",
            ["X", "one"],
            ["X1"],
        )
        node_def1 = helper.make_node(
            "Mul",
            ["one", "X1"],
            ["X2"],
        )
        node_def2 = helper.make_node(
            "Add",
            ["X2", "zero"],
            ["X3"],
        )
        node_def3 = helper.make_node(
            "Add",
            ["zero", "X3"],
            ["X4"],
        )
        node_def4 = helper.make_node(
            "Sub",
            ["X4", "zero"],
            ["X5"],
        )
        node_def5 = helper.make_node(
            "Div",
            ["X5", "one"],
            ["X6"],
        )
        node_def6 = helper.make_node(
            "Pow",
            ["X6", "one"],
            ["X7"],
        )
        node_def7 = helper.make_node(
            "Sub",
            ["zero", "X7"],
            ["X8"],
        )
        node_def8 = helper.make_node("Cast", ["X8"], ["X9"], to=TensorProto.BOOL)
        node_def9 = helper.make_node(
            "Or",
            ["bool_zero", "X9"],
            ["X10"],
        )
        node_def10 = helper.make_node(
            "And",
            ["bool_one", "X10"],
            ["X11"],
        )
        node_def11 = helper.make_node("Concat", ["empty", "X11"], ["X12"], axis=0)
        node_def12 = helper.make_node("Concat", ["X12", "X12", "empty"], ["X13"], axis=0)
        node_def13 = helper.make_node(
            "Identity",
            ["X13"],
            ["Y"],
        )

        graph = helper.make_graph(
            [
                node_def,
                node_def1,
                node_def2,
                node_def3,
                node_def4,
                node_def5,
                node_def6,
                node_def7,
                node_def8,
                node_def9,
                node_def10,
                node_def11,
                node_def12,
                node_def13,
            ],  # nodes
            "test",  # name
            [X],  # inputs
            [Y],  # outputs
            [one, zero, bool_one, bool_zero, empty],  # initialzer
            value_info=[X9, X10],
        )
        # onnxruntime crashes in CI, don't know why
        optimized_model = self._optimized(
            graph,
            ["eliminate_nop_with_unit", "eliminate_deadend", "eliminate_nop_concat"],
            True,
            compare_result=False,
        )

        assert len(optimized_model.graph.node) == 4
        assert optimized_model.graph.node[2].op_type == "Concat"
        assert len(optimized_model.graph.node[2].input) == 2

    def test_fuse_reduction_unsqueeze(self):  # type: () -> None
        # type: (Tuple[int, ...], List[int], List[int], bool) -> Tuple[int, ...]
        def _calculate_post_transform_shape(
            input_shape, reduction_axes, unsqueeze_axes, keepdim
        ):
            post_reduce_shape = None
            if keepdim:
                post_reduce_shape = tuple(
                    (x if i not in reduction_axes else 1) for i, x in enumerate(input_shape)
                )
            else:
                post_reduce_shape = tuple(
                    x for i, x in enumerate(input_shape) if i not in reduction_axes
                )
            post_unsqueeze_shape = list(post_reduce_shape)
            for ax in unsqueeze_axes:
                post_unsqueeze_shape.insert(ax, 1)
            return tuple(post_unsqueeze_shape)

        for reduction in [
            "ReduceL1",
            "ReduceL2",
            "ReduceLogSum",
            "ReduceLogSumExp",
            "ReduceMax",
            "ReduceMean",
            "ReduceMin",
            "ReduceProd",
            "ReduceSum",
            "ReduceSumSquare",
        ]:
            for axes1 in [[1], [1, 2], [2]]:
                for axes2 in [[0], [0, 1], [1]]:
                    for keepdim in [False, True]:
                        input_shape = (5, 7, 9)
                        output_shape = _calculate_post_transform_shape(
                            input_shape, axes1, axes2, keepdim
                        )  # type: Tuple[int, ...]
                        axes2_arr = np.array(axes2, dtype=np.int64)
                        graph_input = [
                            helper.make_tensor_value_info("X", TensorProto.FLOAT, input_shape),
                        ]
                        graph_initializer = [
                            helper.make_tensor(
                                "Y_axes",
                                TensorProto.INT64,
                                axes2_arr.shape,
                                axes2_arr.tobytes(),
                                raw=True,
                            )
                        ]
                        if reduction in ("ReduceSum"):
                            axes1_arr = np.array(axes1, dtype=np.int64)
                            node = helper.make_node(
                                reduction, ["X", "X_axes"], ["Y"], keepdims=keepdim
                            )
                            graph_initializer.append(
                                helper.make_tensor(
                                    "X_axes",
                                    TensorProto.INT64,
                                    axes1_arr.shape,
                                    axes1_arr.tobytes(),
                                    raw=True,
                                )
                            )
                        else:
                            node = helper.make_node(
                                reduction, ["X"], ["Y"], axes=axes1, keepdims=keepdim
                            )

                        node1 = helper.make_node("Unsqueeze", ["Y", "Y_axes"], ["Z"])
                        graph = helper.make_graph(
                            [node, node1],
                            "test",
                            graph_input,
                            [
                                helper.make_tensor_value_info(
                                    "Z", TensorProto.FLOAT, output_shape
                                )
                            ],
                            initializer=graph_initializer,
                        )
                        optimized_model = self._optimized(
                            graph, ["fuse_consecutive_reduce_unsqueeze"], False
                        )

                        if keepdim or axes1 != axes2:
                            assert optimized_model.graph == graph
                        else:
                            assert len(optimized_model.graph.output) == 1
                            assert len(optimized_model.graph.node) == 1
                            assert (
                                optimized_model.graph.output[0].type.tensor_type.elem_type
                                == TensorProto.FLOAT
                            )
                            assert optimized_model.graph.node[-1].op_type == reduction

                            if reduction in ("ReduceSum"):
                                for init in optimized_model.graph.initializer:
                                    if init.name == optimized_model.graph.node[-1].input[1]:
                                        assert list(to_array(init)) == axes1
                            else:
                                assert (
                                    optimized_model.graph.node[-1].attribute[0].name == "axes"
                                )
                                assert (
                                    optimized_model.graph.node[-1].attribute[0].ints == axes1
                                )
                            optimized_output_shape = tuple(
                                x.dim_value
                                for x in optimized_model.graph.output[
                                    0
                                ].type.tensor_type.shape.dim
                            )
                            assert optimized_output_shape == output_shape

    def test_split_predict_and_lift_lexical_references_for_caffe2_backend(self):
        model_str = b'\x08\x06\x12\x07pytorch\x1a\x031.9:\xe5\x02\n\'\x12\x011"\x08Constant*\x18\n\x05value*\x0c\x10\x07J\x08\x05\x00\x00\x00\x00\x00\x00\x00\xa0\x01\x04\n \x12\x012"\x08Constant*\x11\n\x05value*\x05\x10\tJ\x01\x01\xa0\x01\x04\n\xd1\x01\n\x011\n\x012\n\x03x.1\x12\x013"\x04Loop*\xba\x01\n\x04body2\xae\x01\n\x1a\n\x04x.11\n\x03i.1\x12\x017\x1a\x05Add_0"\x03Add\n\x1c\n\x012\x12\x018\x1a\nIdentity_1"\x08Identity\x12\x11torch-jit-export1Z\r\n\x03i.1\x12\x06\n\x04\x08\x07\x12\x00Z\x0e\n\x04cond\x12\x06\n\x04\x08\t\x12\x00Z\x1a\n\x04x.11\x12\x12\n\x10\x08\x07\x12\x0c\n\x02\x08\x01\n\x02\x08\x02\n\x02\x08\x03b\x0b\n\x018\x12\x06\n\x04\x08\t\x12\x00b\x17\n\x017\x12\x12\n\x10\x08\x07\x12\x0c\n\x02\x08\x01\n\x02\x08\x02\n\x02\x08\x03\xa0\x01\x05\x12\x10torch-jit-exportZ\x19\n\x03x.1\x12\x12\n\x10\x08\x07\x12\x0c\n\x02\x08\x01\n\x02\x08\x02\n\x02\x08\x03b\x17\n\x013\x12\x12\n\x10\x08\x07\x12\x0c\n\x02\x08\x01\n\x02\x08\x02\n\x02\x08\x03B\x02\x10\t'
        model = onnx.load_from_string(model_str)
        passes = [
            "fuse_consecutive_transposes",
            "eliminate_nop_transpose",
            "fuse_transpose_into_gemm",
            "lift_lexical_references",
            "split_predict",
        ]
        self._optimized(model, passes, fixed_point=True, compare_result=False, check=False)

    @pytest.mark.xfail
    @unittest.skipUnless(has_tv, "This test needs torchvision")
    def test_torchvision_fasterrcnn_fpn(self):  # type: () -> None
        model = tv.models.detection.fasterrcnn_resnet50_fpn(pretrained=False)
        x = (torch.rand(3, 300, 400), torch.rand(3, 500, 400))
        with io.BytesIO() as f:
            torch.onnx.export(model, x, f, opset_version=18)
            model = onnx.load_model_from_string(f.getvalue())
            self._optimized(
                model, onnxoptimizer.get_fuse_and_elimination_passes(), fixed_point=True
            )

    # # maskrcnn is only supported in opset 11 and higher
    # @unittest.skipUnless(has_tv, "This test needs torchvision")
    # def test_torchvision_maskrcnn_fpn_opset11(self):  # type: () -> None
    #     model = tv.models.detection.maskrcnn_resnet50_fpn(pretrained=False)
    #     x = (torch.rand(3, 300, 400), torch.rand(3, 500, 400))
    #     with io.BytesIO() as f:
    #         torch.onnx.export(model, x, f, dynamo=False)
    #         model = onnx.load_model_from_string(f.getvalue())
    #         self._optimized(
    #             model, onnxoptimizer.get_fuse_and_elimination_passes(), fixed_point=True
    #         )

    # keypointrcnn is only supported in opset 11 and higher
    @pytest.mark.xfail
    @unittest.skipUnless(has_tv, "This test needs torchvision")
    def test_torchvision_keypointrcnn_fpn(self):  # type: () -> None
        model = tv.models.detection.keypointrcnn_resnet50_fpn(pretrained=False)
        x = (torch.rand(3, 300, 400), torch.rand(3, 500, 400))
        with io.BytesIO() as f:
            torch.onnx.export(model, x, f, opset_version=18)
            model = onnx.load_model_from_string(f.getvalue())
            self._optimized(
                model, onnxoptimizer.get_fuse_and_elimination_passes(), fixed_point=True
            )

    @unittest.skipUnless(has_tv, "This test needs torchvision")
    def test_torchvision_shufflenet_v2(self):  # type: () -> None
        model = tv.models.shufflenet_v2_x1_0(pretrained=False).eval()
        x = torch.rand(1, 3, 224, 224)
        with io.BytesIO() as f:
            torch.onnx.export(model, x, f)
            model = onnx.load_model_from_string(f.getvalue())
            self._optimized(
                model, onnxoptimizer.get_fuse_and_elimination_passes(), fixed_point=True
            )

    @unittest.skipUnless(has_tv, "This test needs torchvision")
    def test_torchvision_mnasnet(self):  # type: () -> None
        model = tv.models.mnasnet1_0(pretrained=False).eval()
        x = torch.rand(1, 3, 224, 224)
        with io.BytesIO() as f:
            torch.onnx.export(model, x, f)
            model = onnx.load_model_from_string(f.getvalue())
            self._optimized(
                model, onnxoptimizer.get_fuse_and_elimination_passes(), fixed_point=True
            )

    @unittest.skipUnless(has_tv, "This test needs torchvision")
    def test_torchvision_deeplabv3(self):  # type: () -> None
        model = tv.models.segmentation.deeplabv3_resnet50(pretrained=False).eval()
        x = torch.rand(1, 3, 224, 224)
        with io.BytesIO() as f:
            torch.onnx.export(model, x, f)
            model = onnx.load_model_from_string(f.getvalue())
            self._optimized(
                model, onnxoptimizer.get_fuse_and_elimination_passes(), fixed_point=True
            )

    def test_adjust_add(self):  # type: () -> None
        shapes = [3, 4, 5, 6]
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, shapes)
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, shapes)

        I0 = helper.make_tensor(
            "I0", TensorProto.FLOAT, shapes, np.zeros(shapes, dtype=np.float32)
        )

        I1 = helper.make_tensor(
            "I1", TensorProto.FLOAT, shapes, np.zeros(shapes, dtype=np.float32)
        )

        node_def = helper.make_node("Add", ["I0", "X"], ["Y1"])
        node_def1 = helper.make_node("Add", ["I1", "Y1"], ["Y2"])
        node_def2 = helper.make_node("Add", ["Y1", "Y2"], ["Y"])
        graph = helper.make_graph(
            [node_def, node_def1, node_def2],  # nodes
            "test",  # name
            [X],  # inputs
            [Y],  # outputs
            [I0, I1],  # initializer
        )
        optimized_model = self._optimized(graph, ["adjust_add", "eliminate_deadend"], False)
        assert len(optimized_model.graph.node) == 3
        assert optimized_model.graph.node[0].op_type == "Add"
        assert optimized_model.graph.node[1].op_type == "Add"
        assert optimized_model.graph.node[0].input[0] == "X"
        assert optimized_model.graph.node[0].input[1] == "I0"
        assert optimized_model.graph.node[1].input[0] == "Y1"
        assert optimized_model.graph.node[1].input[1] == "I1"
        assert optimized_model.graph.node[2].input[0] == "Y1"
        assert optimized_model.graph.node[2].input[1] == "Y2"

    def test_adjust_slice_and_matmul(self):  # type: () -> None
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 1, 6, 5])

        indices = helper.make_tensor("indices", TensorProto.INT64, [], [0])
        axes = helper.make_tensor("axes", TensorProto.INT64, [1], [0])
        t1 = helper.make_tensor(
            "t1",
            TensorProto.FLOAT,
            [3, 4, 5, 6],
            np.random.rand(3, 4, 5, 6).astype(np.float32),
        )
        t2 = helper.make_tensor(
            "t2", TensorProto.FLOAT, [6, 6], np.random.rand(6, 6).astype(np.float32)
        )

        start = helper.make_tensor("start", TensorProto.INT64, [1], [0])
        slice_axes = helper.make_tensor("slice_axes", TensorProto.INT64, [1], [1])
        node_def = helper.make_node("Shape", ["X"], ["X1"])
        node_def1 = helper.make_node("Gather", ["X1", "indices"], ["X2"], axis=0)
        node_def2 = helper.make_node("Unsqueeze", ["X2", "axes"], ["X3"])
        node_def3 = helper.make_node("Slice", ["t1", "start", "X3", "slice_axes"], ["X4"])
        node_def4 = helper.make_node("MatMul", ["X4", "t2"], ["Y"])

        graph = helper.make_graph(
            [
                node_def,
                node_def1,
                node_def2,
                node_def3,
                node_def4,
            ],  # nodes
            "test",  # name
            [X],  # inputs
            [Y],  # outputs
            [indices, axes, t1, t2, start, slice_axes],
        )
        optimized_model = self._optimized(
            graph, ["adjust_slice_and_matmul", "eliminate_deadend"], False
        )

        assert len(optimized_model.graph.node) == 5
        assert optimized_model.graph.node[3].op_type == "MatMul"
        assert optimized_model.graph.node[4].op_type == "Slice"

    def _make_slice_matmul_model(
        self,
        x_shape,
        rhs_shape,
        axes,
        slices,
        *,
        constant_nodes=False,
        index_dtype=np.int64,
        dtype=np.float32,
        opset=13,
    ):
        X = (np.arange(np.prod(x_shape), dtype=dtype) + 1).reshape(x_shape)
        B = (np.arange(np.prod(rhs_shape), dtype=dtype) + 1).reshape(rhs_shape)
        constants = {"X": X, "B": B, "axes": np.array(axes, dtype=index_dtype)}
        dynamic = len(slices) > 1
        inputs = []
        cases = []
        for starts, ends, steps in slices:
            indices = {
                "starts": np.array(starts, dtype=index_dtype),
                "ends": np.array(ends, dtype=index_dtype),
            }
            if steps is not None:
                indices["steps"] = np.array(steps, dtype=index_dtype)
            selection = [slice(None)] * X.ndim
            for i, axis in enumerate(axes):
                step = steps[i] if steps is not None else 1
                selection[axis] = slice(starts[i], ends[i], step)
            cases.append((indices if dynamic else {}, [X[tuple(selection)] @ B]))
        if dynamic:
            inputs = [
                helper.make_tensor_value_info(
                    name, numpy_helper.from_array(value).data_type, value.shape
                )
                for name, value in indices.items()
            ]
        else:
            constants.update(indices)
        nodes = []
        initializers = []
        for name, value in constants.items():
            tensor = numpy_helper.from_array(value, name)
            if constant_nodes:
                nodes.append(helper.make_node("Constant", [], [name], value=tensor))
            else:
                initializers.append(tensor)
        slice_inputs = ["X", "starts", "ends", "axes"]
        if "steps" in indices:
            slice_inputs.append("steps")
        nodes.extend(
            [
                helper.make_node("Slice", slice_inputs, ["sliced"]),
                helper.make_node("MatMul", ["sliced", "B"], ["Y"]),
            ]
        )
        expected = cases[0][1][0]
        output_shape = [None] * expected.ndim if dynamic else expected.shape
        graph = helper.make_graph(
            nodes,
            "slice_matmul",
            inputs,
            [
                helper.make_tensor_value_info(
                    "Y", numpy_helper.from_array(expected).data_type, output_shape
                )
            ],
            initializers,
        )
        # Leave intermediate value_info absent: the guard must use Tensor ranks.
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=10
        )
        return model, cases

    def _assert_slice_matmul(self, model, cases, reorder, *, fixed_point=False, passes=None):
        if passes is None:
            passes = ["adjust_slice_and_matmul", "eliminate_deadend"]
        optimized = onnxoptimizer.optimize(model, passes, fixed_point)
        evaluators = []
        for candidate in (model, optimized):
            checker.check_model(candidate, full_check=True)
            inferred = shape_inference.infer_shapes(candidate, strict_mode=True)
            checker.check_model(inferred, full_check=True)
            evaluators.append(ReferenceEvaluator(candidate))
            if has_ort:
                options = rt.SessionOptions()
                options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_DISABLE_ALL
                options.log_severity_level = 3
                evaluators.append(
                    rt.InferenceSession(
                        candidate.SerializeToString(),
                        options,
                        providers=["CPUExecutionProvider"],
                    )
                )
        for feeds, expected_outputs in cases:
            for evaluator in evaluators:
                actual_outputs = evaluator.run(None, feeds)
                self.assertEqual(len(actual_outputs), len(expected_outputs))
                for actual, expected in zip(actual_outputs, expected_outputs):
                    self.assertEqual(actual.shape, expected.shape)
                    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
        producer = next(node for node in optimized.graph.node if "Y" in node.output)
        self.assertEqual(producer.op_type, "Slice" if reorder else "MatMul")
        if reorder:
            matmul = next(
                node for node in optimized.graph.node if node.output[0] == producer.input[0]
            )
            self.assertEqual(matmul.op_type, "MatMul")
            self.assertEqual(list(matmul.input), ["X", "B"])
        else:
            self.assertEqual(producer.input[0], "sliced")
        return optimized

    def test_adjust_slice_and_matmul_broadcast_batch(self):
        # Reversing a singleton X batch must not reverse the broadcasted B batches.
        variants = [
            ((1, 3, 4), (2, 4, 5), [0], [-1], [np.iinfo(np.int64).min], [-1]),
            ((2, 3, 4), (2, 4, 5), [0], [1], [2], [1]),
            ((3, 4), (2, 4, 5), [0], [1], [2], [1]),
            ((2, 3, 4), (2, 1, 4, 5), [-2], [1], [2], [1]),
            ((2, 3, 4), (1, 4, 5), [-2], [1], [2], [1]),
        ]
        for x_shape, rhs_shape, axes, starts, ends, steps in variants:
            with self.subTest(x_shape=x_shape, rhs_shape=rhs_shape, axes=axes):
                model, cases = self._make_slice_matmul_model(
                    x_shape, rhs_shape, axes, [(starts, ends, steps)]
                )
                self._assert_slice_matmul(model, cases, False)

    def test_adjust_slice_and_matmul_vector_rhs(self):
        for axis in (-3, -2, 0):
            with self.subTest(axis=axis):
                model, cases = self._make_slice_matmul_model(
                    (2, 3, 4), (4,), [axis], [([1], [2], [1])]
                )
                self._assert_slice_matmul(model, cases, False)

    def test_adjust_slice_and_matmul_matrix_rhs(self):
        variants = [
            ((3, 4), [0], [1], [3], None),
            ((2, 3, 4), [-2], [1], [3], [1]),
            ((2, 3, 4, 5), [0, -2], [-1, 2], [-3, -4], [-1, -1]),
            ((3, 4), [0], [1], [1], [1]),
            ((2, 0), [0], [0], [1], None),
        ]
        for constant_nodes in (False, True):
            for x_shape, axes, starts, ends, steps in variants:
                with self.subTest(x_shape=x_shape, axes=axes, constant_nodes=constant_nodes):
                    model, cases = self._make_slice_matmul_model(
                        x_shape,
                        (x_shape[-1], 5),
                        axes,
                        [(starts, ends, steps)],
                        constant_nodes=constant_nodes,
                    )
                    self._assert_slice_matmul(model, cases, True)

    def test_adjust_slice_and_matmul_dynamic_indices(self):
        # Reuse one optimized graph for different bounds, directions and empty slices.
        for constant_nodes in (False, True):
            for index_dtype in (np.int32, np.int64):
                for opset in (13, 18):
                    with self.subTest(
                        constant_nodes=constant_nodes, index_dtype=index_dtype, opset=opset
                    ):
                        model, cases = self._make_slice_matmul_model(
                            (2, 3, 4),
                            (4, 5),
                            [-2],
                            [
                                ([0], [2], [1]),
                                ([-1], [np.iinfo(index_dtype).min], [-1]),
                                ([1], [1], [1]),
                            ],
                            constant_nodes=constant_nodes,
                            index_dtype=index_dtype,
                            opset=opset,
                        )
                        self._assert_slice_matmul(model, cases, True, fixed_point=True)

    def test_adjust_slice_and_matmul_contracting_axis(self):
        for x_shape, rhs_shape, axis in (
            ((3, 4), (2, 5), -1),
            ((3, 4), (2, 5), 1),
            ((4,), (2, 5), 0),
        ):
            with self.subTest(x_shape=x_shape, axis=axis):
                model, cases = self._make_slice_matmul_model(
                    x_shape, rhs_shape, [axis], [([0], [2], [1])]
                )
                self._assert_slice_matmul(model, cases, False)

    def test_adjust_slice_and_matmul_shared_inputs(self):
        for shared in ("axes", "sliced", "X"):
            with self.subTest(shared=shared):
                model, cases = self._make_slice_matmul_model(
                    (2, 3, 4), (4, 5), [-2], [([1], [2], [1])]
                )
                X = to_array(next(t for t in model.graph.initializer if t.name == "X"))
                expected = {
                    "axes": np.array([-2], dtype=np.int64),
                    "sliced": X[:, 1:2],
                    "X": X,
                }
                value = expected[shared]
                model.graph.node.append(helper.make_node("Identity", [shared], ["copy"]))
                model.graph.output.append(
                    helper.make_tensor_value_info(
                        "copy", numpy_helper.from_array(value).data_type, value.shape
                    )
                )
                cases[0][1].append(value)
                optimized = self._assert_slice_matmul(model, cases, shared != "sliced")
                original_axes = next(t for t in model.graph.initializer if t.name == "axes")
                optimized_axes = next(
                    t for t in optimized.graph.initializer if t.name == "axes"
                )
                self.assertEqual(original_axes, optimized_axes)

    def test_adjust_slice_and_matmul_unavailable_constants(self):
        for kind in ("overridable", "dynamic_axes", "value_ints", "implicit_axes"):
            with self.subTest(kind=kind):
                model, cases = self._make_slice_matmul_model(
                    (3, 4), (4, 5), [0], [([1], [2], None)]
                )
                if kind in ("overridable", "dynamic_axes"):
                    name = "X" if kind == "overridable" else "axes"
                    tensor = next(t for t in model.graph.initializer if t.name == name)
                    value = to_array(tensor)
                    model.graph.input.append(
                        helper.make_tensor_value_info(name, tensor.data_type, tensor.dims)
                    )
                    if kind == "dynamic_axes":
                        model.graph.initializer.remove(tensor)
                    else:
                        value = value + 10
                        B = to_array(next(t for t in model.graph.initializer if t.name == "B"))
                        cases[0][1][0] = value[1:2] @ B
                    cases[0][0][name] = value
                elif kind == "value_ints":
                    tensor = next(t for t in model.graph.initializer if t.name == "axes")
                    model.graph.initializer.remove(tensor)
                    model.graph.node.insert(
                        0, helper.make_node("Constant", [], ["axes"], value_ints=[0])
                    )
                else:
                    del model.graph.node[0].input[3:]
                self._assert_slice_matmul(model, cases, False)

    def test_adjust_slice_and_matmul_call_modes(self):
        for passes, fixed_point, reorder in (
            (["adjust_slice_and_matmul"], False, True),
            (["adjust_slice_and_matmul"], True, True),
            (onnxoptimizer.get_fuse_and_elimination_passes(), False, False),
        ):
            with self.subTest(passes=passes, fixed_point=fixed_point):
                model, cases = self._make_slice_matmul_model(
                    (3, 4), (4, 5), [-2], [([1], [2], None)], dtype=np.float64
                )
                self._assert_slice_matmul(
                    model, cases, reorder, passes=passes, fixed_point=fixed_point
                )

    def test_fuse_consecutive_slices_1(self):  # type: () -> None
        graph = parser.parse_graph("""
               agraph (float[1, 3, 640, 640] X) => (float[1, 3, 320, 320] Z)
               {
                  t0 = Constant<value=int64[1]{0}>()
                  t1 = Constant<value=int64[1]{1}>()
                  t2 = Constant<value=int64[1]{2}>()
                  t3 = Constant<value=int64[1]{3}>()
                  t640 = Constant<value=int64[1]{640}>()
                  Y = Slice(X, t0, t640, t2, t2)
                  Z = Slice(Y, t0, t640, t3, t2)
               }
            """)

        optimized_model = self._optimized(
            graph,
            [
                "extract_constant_to_initializer",
                "fuse_consecutive_slices",
                "eliminate_deadend",
            ],
            False,
        )

        assert len(optimized_model.graph.node) == 5
        assert optimized_model.graph.node[0].op_type == "Concat"
        assert optimized_model.graph.node[1].op_type == "Concat"
        assert optimized_model.graph.node[2].op_type == "Concat"
        assert optimized_model.graph.node[3].op_type == "Concat"
        assert optimized_model.graph.node[4].op_type == "Slice"

    def test_fuse_consecutive_slices_2(self):  # type: () -> None
        graph = parser.parse_graph("""
               agraph (float[1, 3, 640, 640] X) => (float[1, 3, 320, 320] Z)
               {
                  t0 = Constant<value=int64[1]{0}>()
                  t1 = Constant<value=int64[1]{1}>()
                  t2 = Constant<value=int64[1]{2}>()
                  t3 = Constant<value=int64[1]{3}>()
                  t640 = Constant<value=int64[1]{640}>()
                  Y = Slice(X, t1, t640, t2, t2)
                  Z = Slice(Y, t0, t640, t3, t2)
               }
            """)

        optimized_model = self._optimized(
            graph,
            [
                "extract_constant_to_initializer",
                "fuse_consecutive_slices",
                "eliminate_deadend",
            ],
            False,
        )

        assert len(optimized_model.graph.node) == 5
        assert optimized_model.graph.node[0].op_type == "Concat"
        assert optimized_model.graph.node[1].op_type == "Concat"
        assert optimized_model.graph.node[2].op_type == "Concat"
        assert optimized_model.graph.node[3].op_type == "Concat"
        assert optimized_model.graph.node[4].op_type == "Slice"

    def test_fuse_consecutive_slices_3(self):  # type: () -> None
        graph = parser.parse_graph("""
               agraph (float[1, 3, 640, 640] X) => (float[1, 3, 320, 320] Z)
               {
                  t0 = Constant<value=int64[1]{0}>()
                  t1 = Constant<value=int64[1]{1}>()
                  t2 = Constant<value=int64[1]{2}>()
                  t3 = Constant<value=int64[1]{3}>()
                  t640 = Constant<value=int64[1]{640}>()
                  Y = Slice(X, t0, t640, t2, t2)
                  Z = Slice(Y, t1, t640, t3, t2)
               }
            """)

        optimized_model = self._optimized(
            graph,
            [
                "extract_constant_to_initializer",
                "fuse_consecutive_slices",
                "eliminate_deadend",
            ],
            False,
        )

        assert len(optimized_model.graph.node) == 5
        assert optimized_model.graph.node[0].op_type == "Concat"
        assert optimized_model.graph.node[1].op_type == "Concat"
        assert optimized_model.graph.node[2].op_type == "Concat"
        assert optimized_model.graph.node[3].op_type == "Concat"
        assert optimized_model.graph.node[4].op_type == "Slice"

    def test_fuse_consecutive_slices_4(self):  # type: () -> None
        graph = parser.parse_graph("""
               agraph (float[1, 3, 640, 640] X) => (float[1, 3, 320, 320] Z)
               {
                  t0 = Constant<value=int64[1]{0}>()
                  t1 = Constant<value=int64[1]{1}>()
                  t2 = Constant<value=int64[1]{2}>()
                  t3 = Constant<value=int64[1]{3}>()
                  t640 = Constant<value=int64[1]{640}>()
                  Y = Slice(X, t1, t640, t2, t2)
                  Z = Slice(Y, t1, t640, t3, t2)
               }
            """)

        optimized_model = self._optimized(
            graph,
            [
                "extract_constant_to_initializer",
                "fuse_consecutive_slices",
                "eliminate_deadend",
            ],
            False,
        )

        assert len(optimized_model.graph.node) == 5
        assert optimized_model.graph.node[0].op_type == "Concat"
        assert optimized_model.graph.node[1].op_type == "Concat"
        assert optimized_model.graph.node[2].op_type == "Concat"
        assert optimized_model.graph.node[3].op_type == "Concat"
        assert optimized_model.graph.node[4].op_type == "Slice"

    def test_fuse_consecutive_slices_optional_steps(self):
        # Both omitting a trailing input and using an empty name mean default steps.
        for first, second in [
            ([""], ["step"]),
            (["steps"], [""]),
            ([""], [""]),
            ([], ["step"]),
            (["steps"], []),
            ([], []),
        ]:
            with self.subTest(first=first, second=second):
                graph = parser.parse_graph("""
                    agraph (float[4, 5, 6] X) => (float[?, ?, ?] Z)
                    {
                        starts = Constant<value=int64[2]{0, 0}>()
                        ends = Constant<value=int64[2]{4, 5}>()
                        axes = Constant<value=int64[2]{0, 1}>()
                        steps = Constant<value=int64[2]{2, 1}>()
                        start = Constant<value=int64[1]{0}>()
                        end = Constant<value=int64[1]{6}>()
                        axis = Constant<value=int64[1]{-1}>()
                        step = Constant<value=int64[1]{2}>()
                        Y = Slice(X, starts, ends, axes)
                        Z = Slice(Y, start, end, axis)
                    }
                """)
                graph.node[-2].input.extend(first)
                graph.node[-1].input.extend(second)
                graph.value_info.append(
                    helper.make_tensor_value_info("Y", TensorProto.FLOAT, [None, 5, 6])
                )
                model = helper.make_model(
                    graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=10
                )
                optimized = self._optimized(
                    model,
                    ["fuse_consecutive_slices", "eliminate_deadend"],
                    compare_result=False,
                )
                checker.check_model(optimized, full_check=True)
                slices = [n for n in optimized.graph.node if n.op_type == "Slice"]
                assert len(slices) == 1
                assert len(slices[0].input) == (
                    5 if "steps" in first or "step" in second else 4
                )
                feeds = {"X": np.arange(120, dtype=np.float32).reshape(4, 5, 6)}
                np.testing.assert_array_equal(
                    ReferenceEvaluator(optimized).run(None, feeds)[0],
                    ReferenceEvaluator(model).run(None, feeds)[0],
                )

    def test_fuse_consecutive_slices_with_same_axes(self):  # type: () -> None
        graph = parser.parse_graph("""
               agraph (float[1, 3, 640, 640] X) => (float[1, 3, 320, 320] Z)
               {
                  t0 = Constant<value=int64[1]{0}>()
                  t1 = Constant<value=int64[1]{1}>()
                  t2 = Constant<value=int64[1]{2}>()
                  tn2 = Constant<value=int64[1]{-2}>()
                  t3 = Constant<value=int64[1]{3}>()
                  t640 = Constant<value=int64[1]{640}>()
                  Y = Slice(X, t1, t640, t2, t2)
                  Z = Slice(Y, t1, t640, tn2, t2)
               }
            """)

        optimized_model = self._optimized(
            graph,
            [
                "extract_constant_to_initializer",
                "fuse_consecutive_slices",
                "eliminate_deadend",
            ],
            False,
        )

        assert len(optimized_model.graph.node) == 2
        assert optimized_model.graph.node[0].op_type == "Slice"
        assert optimized_model.graph.node[1].op_type == "Slice"

    def test_eliminate_common_subexression(self):  # type: () -> None
        graph = parser.parse_graph("""
               agraph (float[1, 1280] X) => (float[1, 1280] Z)
               {
                  S1 = Sigmoid(X)
                  S2 = Sigmoid(X)
                  M1 = Mul(X, S1)
                  M2 = Mul(X, S2)
                  Z = Add(M1, M2)
               }
            """)

        optimized_model = self._optimized(
            graph, ["eliminate_common_subexpression", "eliminate_deadend"], False
        )

        assert len(optimized_model.graph.node) == 3
        assert optimized_model.graph.node[0].op_type == "Sigmoid"
        assert optimized_model.graph.node[1].op_type == "Mul"
        assert optimized_model.graph.node[2].op_type == "Add"

    def test_eliminate_common_subexression_with_attribute(self):  # type: () -> None
        graph = parser.parse_graph("""
               agraph (float[4, 64, 160, 160] X) => (float[4, 64, 160, 160] Z)
               {
                  R1 = ReduceMean<axes=[2, 3], keepdims=1>(X)
                  R2 = ReduceMean<axes=[2, 3], keepdims=1>(X)
                  S1 = Add(X, R1)
                  S2 = Add(X, R2)
                  M1 = Sqrt(S2)
                  Z = Div(S1, M1)
               }
            """)

        optimized_model = self._optimized(
            graph, ["eliminate_common_subexpression", "eliminate_deadend"], False
        )

        assert len(optimized_model.graph.node) == 4
        assert optimized_model.graph.node[0].op_type == "ReduceMean"
        assert optimized_model.graph.node[1].op_type == "Add"
        assert optimized_model.graph.node[2].op_type == "Sqrt"
        assert optimized_model.graph.node[3].op_type == "Div"

    def test_eliminate_common_subexression_with_attribute1(self):  # type: () -> None
        graph = parser.parse_graph("""
               agraph (float[4, 64, 160, 160] X) => (float[4, 64, 160, 160] Z)
               {
                  R1 = ReduceMean<axes=[2, 3], keepdims=1>(X)
                  R2 = ReduceMean<axes=[3], keepdims=1>(X)
                  S1 = Add(X, R1)
                  S2 = Add(X, R2)
                  M1 = Sqrt(S2)
                  Z = Div(S1, M1)
               }
            """)

        optimized_model = self._optimized(
            graph, ["eliminate_common_subexpression", "eliminate_deadend"], False
        )

        assert len(optimized_model.graph.node) == 6

    def test_eliminate_common_subexpression_respects_domain(self):  # type: () -> None
        local_add = helper.make_function(
            "local",
            "Add",
            ["A", "B"],
            ["C"],
            [helper.make_node("Mul", ["A", "B"], ["C"])],
            [helper.make_opsetid("", 13)],
        )
        graph = helper.make_graph(
            [
                helper.make_node("Add", ["X", "X"], ["standard"]),
                helper.make_node("Add", ["X", "X"], ["local"], domain="local"),
                helper.make_node("Add", ["standard", "local"], ["Y"]),
            ],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [])],
        )
        model = helper.make_model(
            graph,
            producer_name="onnx-test",
            opset_imports=[
                helper.make_opsetid("", 13),
                helper.make_opsetid("local", 1),
            ],
            functions=[local_add],
            ir_version=10,
        )

        self._optimized(model, ["eliminate_common_subexpression"])

    def _test_fuse_qkv_with_opset(self, opset_version):  # type: (int) -> None
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4096, 320])
        Y1 = helper.make_tensor_value_info("Y1", TensorProto.FLOAT, [1, 4096, 8, 40])
        Y2 = helper.make_tensor_value_info("Y2", TensorProto.FLOAT, [1, 4096, 8, 40])
        Y3 = helper.make_tensor_value_info("Y3", TensorProto.FLOAT, [1, 4096, 8, 40])

        I0 = helper.make_tensor(
            "I0", TensorProto.FLOAT, [320], np.random.random(320).astype(np.float32)
        )

        I1 = helper.make_tensor(
            "I1", TensorProto.FLOAT, [320], np.random.random(320).astype(np.float32)
        )

        I2 = helper.make_tensor(
            "I2",
            TensorProto.FLOAT,
            [320, 320],
            np.random.random((320, 320)).astype(np.float32),
        )

        I3 = helper.make_tensor(
            "I3",
            TensorProto.FLOAT,
            [320, 320],
            np.random.random((320, 320)).astype(np.float32),
        )

        I4 = helper.make_tensor(
            "I4",
            TensorProto.FLOAT,
            [320, 320],
            np.random.random((320, 320)).astype(np.float32),
        )

        shape = helper.make_tensor("shape", TensorProto.INT64, [4], [1, 4096, 8, 40])

        node_def = helper.make_node("Mul", ["X", "I0"], ["Z1"])
        node_def1 = helper.make_node("Add", ["Z1", "I1"], ["Z2"])
        node_def2 = helper.make_node("MatMul", ["Z2", "I2"], ["Z3"])
        node_def3 = helper.make_node("MatMul", ["Z2", "I3"], ["Z4"])
        node_def4 = helper.make_node("MatMul", ["Z2", "I4"], ["Z5"])
        node_def5 = helper.make_node("Reshape", ["Z3", "shape"], ["Y1"])
        node_def6 = helper.make_node("Reshape", ["Z4", "shape"], ["Y2"])
        node_def7 = helper.make_node("Reshape", ["Z5", "shape"], ["Y3"])
        graph = helper.make_graph(
            [
                node_def,
                node_def1,
                node_def2,
                node_def3,
                node_def4,
                node_def5,
                node_def6,
                node_def7,
            ],  # nodes
            "test",  # name
            [X],  # inputs
            [Y1, Y2, Y3],  # outputs
            [I0, I1, I2, I3, I4, shape],  # initializer
        )
        optimized_model = self._optimized(
            graph,
            ["fuse_qkv", "eliminate_deadend"],
            False,
            opset_imports=[helper.make_opsetid("", opset_version)],
        )
        assert len(optimized_model.graph.node) == 8
        assert optimized_model.graph.node[0].op_type == "Mul"
        assert optimized_model.graph.node[1].op_type == "Add"
        assert optimized_model.graph.node[2].op_type == "Concat"
        assert optimized_model.graph.node[3].op_type == "MatMul"
        assert optimized_model.graph.node[4].op_type == "Split"

    def test_fuse_qkv(self):  # type: () -> None
        for opset_version in [11, 15]:
            self._test_fuse_qkv_with_opset(opset_version)
        self._test_fuse_qkv_with_opset(LATEST_STABLE_OPSET_VERSION)

    def test_fuse_qkv_does_not_fuse_vector_weights(self):  # type: () -> None
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])
        Y0 = helper.make_tensor_value_info("Y0", TensorProto.FLOAT, [2])
        Y1 = helper.make_tensor_value_info("Y1", TensorProto.FLOAT, [2])
        Y2 = helper.make_tensor_value_info("Y2", TensorProto.FLOAT, [2])

        W0 = helper.make_tensor("W0", TensorProto.FLOAT, [3], [1, 2, 3])
        W1 = helper.make_tensor("W1", TensorProto.FLOAT, [3], [4, 1, 2])
        W2 = helper.make_tensor("W2", TensorProto.FLOAT, [3], [2, 5, 1])

        graph = helper.make_graph(
            [
                helper.make_node("MatMul", ["X", "W0"], ["Y0"]),
                helper.make_node("MatMul", ["X", "W1"], ["Y1"]),
                helper.make_node("MatMul", ["X", "W2"], ["Y2"]),
            ],
            "fuse_qkv_vector_weights",
            [X],
            [Y0, Y1, Y2],
            [W0, W1, W2],
        )

        optimized_model = self._optimized(graph, ["fuse_qkv"])

        assert len(optimized_model.graph.node) == 3
        assert all(node.op_type == "MatMul" for node in optimized_model.graph.node)

    def test_fuse_consecutive_unsqueezes_opset13(self):  # type: () -> None
        graph = parser.parse_graph("""
               agraph (float[4, 64, 160, 160] X) => (float[1, 1, 1, 4, 64, 1, 160, 160, 1, 1, 1] Z)
               {
                  R1 = Constant<value=int64[4]{0, 1, 4, -1}>()
                  R2 = Constant<value=int64[3]{1, -1, -2}>()
                  S1 = Unsqueeze(X, R1)
                  Z = Unsqueeze(S1, R2)
               }
            """)

        optimized_model = self._optimized(
            graph, ["fuse_consecutive_unsqueezes", "eliminate_deadend"], False
        )

        assert len(optimized_model.graph.node) == 1
        assert optimized_model.graph.node[0].op_type == "Unsqueeze"

    def test_fuse_consecutive_unsqueezes_opset11(self):  # type: () -> None
        model = parser.parse_model("""
                <
                    ir_version: 7,
                    opset_import:["": 11]
                >
               agraph (float[4, 64, 160, 160] X) => (float[1, 1, 1, 4, 64, 1, 160, 160, 1, 1, 1] Z)
               {
                  S1 = Unsqueeze<axes=[0, 1, 4, -1]>(X)
                  Z = Unsqueeze<axes=[1, -1, -2]>(S1)
               }
            """)

        optimized_model = self._optimized(
            model, ["fuse_consecutive_unsqueezes", "eliminate_deadend"], False
        )

        assert len(optimized_model.graph.node) == 1
        assert optimized_model.graph.node[0].op_type == "Unsqueeze"

    def test_eliminate_consecutive_idempotent_op(self):
        model = parser.parse_model("""
                <
                    ir_version: 7,
                    opset_import:["": 11]
                >
               agraph (float[1, 4, 5] X) => (float[2, 5, 2] Z)
               {
                  Shape1 = Constant<value=int64[2]{5, 4}>()
                  Shape2 = Constant<value=int64[3]{1, 20, 1}>()
                  Shape3 = Constant<value=int64[3]{2, 5, 2}>()
                  T1 = Reshape(X, Shape1)
                  T2 = Reshape(T1, Shape2)
                  Z = Reshape(T2, Shape3)
               }
            """)

        optimized_model = self._optimized(
            model, ["eliminate_consecutive_idempotent_ops", "eliminate_deadend"], True
        )

        assert len(optimized_model.graph.node) == 2
        assert optimized_model.graph.node[0].op_type == "Constant"
        assert optimized_model.graph.node[1].op_type == "Reshape"

    def test_eliminate_consecutive_idempotent_sign_op(self):
        model = parser.parse_model("""
                <
                    ir_version: 7,
                    opset_import:["": 11]
                >
               agraph (float[1, 2, 3] X) => (float[1, 2, 3] Z)
               {
                  T1 = Sign(X)
                  T2 = Sign(T1)
                  T3 = Sign(T2)
                  Z = Sign(T3)
               }
            """)

        optimized_model = self._optimized(
            model, ["eliminate_consecutive_idempotent_ops", "eliminate_deadend"], True
        )
        assert len(optimized_model.graph.node) == 1
        assert optimized_model.graph.node[0].op_type == "Sign"

    def test_rewrite_where(self):
        model = parser.parse_model("""
                <
                    ir_version: 7,
                    opset_import:["": 11]
                >
               agraph (bool[4] A, float[4] X, float[4] Y) => (float[4] F, float[4] H)
               {
                  B = Not(A)
                  Z = Where(B, X, Y)
                  F = Sign(Z)
                  M = And(A,A)
                  G = Where(M, X, Y)
                  H = Sign(G)
               }
            """)

        optimized_model = self._optimized(model, ["rewrite_where"], True)

        assert len(optimized_model.graph.node) == 5
        assert {i.op_type for i in optimized_model.graph.node} == {"Where", "And", "Sign"}
        assert optimized_model.graph.node[0].input == ["A", "Y", "X"]
        assert optimized_model.graph.node[3].input == ["M", "X", "Y"]

    @staticmethod
    def _make_function_model():
        # Build a model that contains a model-local function directly with
        # onnx.helper (no torch dependency). The main graph has a redundant
        # Identity node so the optimizer has something to do, while the
        # function itself should be carried over untouched.
        func = helper.make_function(
            domain="custom",
            fname="CustomRelu",
            inputs=["x"],
            outputs=["y"],
            nodes=[
                helper.make_node("Relu", ["x"], ["t"]),
                helper.make_node("Add", ["t", "t"], ["y"]),
            ],
            opset_imports=[helper.make_opsetid("", LATEST_STABLE_OPSET_VERSION)],
        )

        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [4])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [4])
        graph = helper.make_graph(
            [
                helper.make_node("Identity", ["X"], ["X_id"]),
                helper.make_node("CustomRelu", ["X_id"], ["Y"], domain="custom"),
            ],
            "function_graph",
            [X],
            [Y],
        )
        model = helper.make_model(
            graph,
            producer_name="onnx-test",
            functions=[func],
            opset_imports=[
                helper.make_opsetid("", LATEST_STABLE_OPSET_VERSION),
                helper.make_opsetid("custom", 1),
            ],
            ir_version=10,
        )
        checker.check_model(model)
        return model

    def test_preserve_functions(self):  # type: () -> None
        model = self._make_function_model()
        assert len(model.functions) == 1

        optimized_model = self._optimized(
            model, ["eliminate_identity", "eliminate_deadend"], True
        )

        # The optimizer must not drop model-local functions.
        assert len(optimized_model.functions) == len(model.functions)
        opt_func = optimized_model.functions[0]
        assert opt_func.name == "CustomRelu"
        assert opt_func.domain == "custom"
        # The function body is left as-is.
        assert [n.op_type for n in opt_func.node] == ["Relu", "Add"]
        # The redundant Identity in the main graph is eliminated, and the call
        # to the function is preserved.
        assert [n.op_type for n in optimized_model.graph.node] == ["CustomRelu"]
        assert optimized_model.graph.node[0].domain == "custom"

    def test_preserve_multiple_functions_from_parser(self):  # type: () -> None
        # The onnx text parser is an equally valid way to spell out functions.
        model = parser.parse_model("""
                <
                    ir_version: 10,
                    opset_import: ["": 13, "custom": 1]
                >
                agraph (float[4] X) => (float[4] Y)
                {
                    T = custom.FnA(X)
                    Y = custom.FnB(T)
                }
                <
                    domain: "custom",
                    opset_import: ["": 13]
                >
                FnA (x) => (y)
                {
                    y = Relu(x)
                }
                <
                    domain: "custom",
                    opset_import: ["": 13]
                >
                FnB (x) => (y)
                {
                    y = Neg(x)
                }
            """)
        assert len(model.functions) == 2

        optimized_model = self._optimized(
            model, ["eliminate_deadend"], True, compare_result=False
        )

        assert len(optimized_model.functions) == 2
        assert {f.name for f in optimized_model.functions} == {"FnA", "FnB"}


if __name__ == "__main__":
    unittest.main()

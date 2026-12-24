// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// ATTENTION: The code in this file is highly EXPERIMENTAL.
// Adventurous users should note that the APIs will probably change.

/// this pass can simplify focus network

#pragma once

#include "onnxoptimizer/pass.h"
#include "onnxoptimizer/passes/pass_util.h"

namespace ONNX_NAMESPACE {
namespace optimization {

struct FuseConsecutiveSlices final : public PredicateBasedPass {
  explicit FuseConsecutiveSlices()
      : PredicateBasedPass(PassType::Fuse, PassEfficiency::Complete,
                           PassOptimizationType::Memory) {}

  std::string getPassName() const override {
    return "fuse_consecutive_slices";
  }

  bool patternMatchPredicate(Node* node) override {
    if (!CheckKind(node, kSlice, 0, kSlice)) {
      return false;
    }
    Node* first = PrevNode(node, 0);
    std::vector<int64_t> first_axes, second_axes;
    if (!GetValueFromInput(first, 3, first_axes) ||
        !GetValueFromInput(node, 3, second_axes)) {
      return false;
    }

    // Slice preserves rank even when the intermediate has no value_info.
    const Value* data = node->input(0);
    if (!data->has_sizes()) {
      data = first->input(0);
    }
    if (!data->has_sizes()) {
      return false;
    }
    const int64_t rank = data->sizes().size();
    for (auto& axis : first_axes) {
      axis = AddYIfNegative(axis, rank);
    }
    for (auto& axis : second_axes) {
      axis = AddYIfNegative(axis, rank);
    }
    return !HasIntersection(std::move(first_axes), std::move(second_axes));
  }

  bool runTransform(Node* second, Graph& graph,
                    NodeDestroyType& destroy_current) override {
    Node* first = PrevNode(second, 0);
    auto concat = [&](Value* lhs, Value* rhs) {
      Node* node = graph.create(kConcat, 1);
      node->addInput(lhs);
      node->addInput(rhs);
      node->i_(kaxis, 0);
      node->insertBefore(second);
      return node->output();
    };

    auto has_steps = [](Node* slice) {
      return slice->inputs().size() == 5 &&
             slice->input(4)->node()->kind() != kUndefined;
    };
    // Omit steps when both default. Otherwise supply one unit step per axis.
    if (has_steps(first) || has_steps(second)) {
      auto steps = [&](Node* slice) {
        if (has_steps(slice)) {
          return slice->input(4);
        }
        std::vector<int64_t> axes;
        GetValueFromInput(slice, 3, axes);
        Tensor ones;
        ones.elem_type() = ONNX_NAMESPACE::TensorProto_DataType_INT64;
        ones.sizes().push_back(axes.size());
        ones.int64s().assign(axes.size(), 1);
        return graph.addInitializerAndCreateValue(ones);
      };
      Value* merged = concat(steps(first), steps(second));
      if (second->inputs().size() == 5) {
        second->replaceInput(4, merged);
      } else {
        second->addInput(merged);
      }
    } else if (second->inputs().size() == 5) {
      second->removeInput(4);
    }

    for (int i = 1; i <= 3; ++i) {
      second->replaceInput(i, concat(first->input(i), second->input(i)));
    }
    second->replaceInput(0, first->input(0));
    destroy_current = NodeDestroyType::DestroyZero;
    return true;
  }
};

}  // namespace optimization
}  // namespace ONNX_NAMESPACE

// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// ATTENTION: The code in this file is highly EXPERIMENTAL.
// Adventurous users should note that the APIs will probably change.

#pragma once

// Before:
//   P = Pad(X) - opset 10 and below (or) Pad(X, Pads, [constant_value]) - opset
//   11 and above Z = pool(P, Y)
// After:
//   Z = pool(X, Y) with "pads" attribute set
//
// The pass only fires when Pad uses mode=constant and the constant value
// matches the value the pool implicitly uses for its own padding:
//   - AveragePool (with count_include_pad=1): constant_value = 0
//   - MaxPool:                                constant_value = -inf
// MaxPool ignores its padded elements, which is equivalent to padding with
// -inf. Folding a zero-padding Pad into a MaxPool is therefore incorrect
// (see https://github.com/onnxsim/onnxsim/issues/290).

#include <limits>
#include <numeric>

#include "onnx/defs/tensor_util.h"
#include "onnxoptimizer/pass.h"
#include "onnxoptimizer/passes/pass_util.h"

namespace ONNX_NAMESPACE {
namespace optimization {

struct FusePadIntoPool final : public PredicateBasedPass {
  explicit FusePadIntoPool()
      : PredicateBasedPass(PassType::Fuse, PassEfficiency::Complete,
                           PassOptimizationType::Compute) {}
  std::string getPassName() const override {
    return "fuse_pad_into_pool";
  }

  bool patternMatchPredicate(Node* node) override {
    return CheckKind(node, "AveragePool", 0, kPad) ||
           CheckKind(node, "MaxPool", 0, kPad);
  }

  bool runTransform(Node* n, Graph& graph,
                    NodeDestroyType& destroy_current) override {
    destroy_current = NodeDestroyType::DestroyZero;

    // check if Pad is only used by pool
    if (n->inputs()[0]->uses().size() > 1) {
      return false;
    }

    Node* pool = n;
    Node* pad = n->inputs()[0]->node();

    // MaxPool indices address the explicitly padded input before fusion.
    if (pool->kind() == Symbol("MaxPool") && pool->outputs().size() > 1 &&
        !pool->outputs()[1]->uses().empty()) {
      return false;
    }

    // Process 'pads' data
    std::vector<int64_t> pads;
    if (!GetValueFromAttrOrInput(pad, kpads, 1, pads)) {
      return false;
    }

    // Process 'mode'
    std::string default_pad_mode{"constant"};
    std::string pad_mode =
        GetValueFromAttrWithDefault(pad, kmode, default_pad_mode);

    // cannot fuse if the pad mode is not "Constant"
    if (pad_mode != default_pad_mode) {
      return false;
    }

    // Process 'Constant_value'
    //
    // The Pad can only be fused when it fills the padded region with the same
    // value the pool implicitly uses for its own padding:
    //   - AveragePool (with count_include_pad=1): 0
    //   - MaxPool: -inf (MaxPool ignores padded elements, which is equivalent
    //     to padding with -inf). Folding a zero-padding Pad into a MaxPool
    //     would change the result whenever a window's real values are all
    //     negative -- see https://github.com/onnxsim/onnxsim/issues/290.
    const bool is_maxpool = pool->kind() == Symbol("MaxPool");
    const double required_pad_value =
        is_maxpool ? -std::numeric_limits<double>::infinity() : double(0);
    {
      union ConstantValueType {
        int32_t i32;
        int64_t i64;
        float f32;
        double f64;
        uint8_t ui8;
        int8_t i8;
        uint16_t ui16;
        int16_t i16;
      } cv;

#define Match_ConstantValueFromInput(token) \
  (GetValueFromInput(pad, 2, cv.token) &&   \
   static_cast<double>(cv.token) == required_pad_value)

      bool pad_value_matches;
      if (GetValueFromAttr(pad, kvalue, cv.f64)) {
        // Explicit 'value' attribute (opset 10 and below).
        pad_value_matches = (cv.f64 == required_pad_value);
      } else if (pad->inputs().size() >= 3 &&
                 !pad->input(2)->uniqueName().empty()) {
        // Explicit 'constant_value' input (opset 11 and above).
        pad_value_matches = Match_ConstantValueFromInput(i32) ||
                            Match_ConstantValueFromInput(i64) ||
                            Match_ConstantValueFromInput(f32) ||
                            Match_ConstantValueFromInput(f64) ||
                            Match_ConstantValueFromInput(ui8) ||
                            Match_ConstantValueFromInput(i8) ||
                            Match_ConstantValueFromInput(ui16) ||
                            Match_ConstantValueFromInput(i16);
      } else {
        // No constant value specified: Pad defaults to 0.
        pad_value_matches = (required_pad_value == double(0));
      }

#undef Match_ConstantValueFromInput

      if (!pad_value_matches) {
        return false;
      }
    }

    // check if some values in 'pads' prevents us from fusing it into 'Conv'
    // node
    int pads_size = static_cast<int>(pads.size());

    // check if padding is applied only on feature dims
    if (pads[0] != 0 || pads[1] != 0 || pads[pads_size / 2] != 0 ||
        pads[pads_size / 2 + 1] != 0) {
      return false;
    }

    // check if padding is only positive
    if (std::any_of(pads.begin(), pads.end(),
                    [](int64_t local_value) { return local_value < 0; })) {
      return false;
    }

    // Ceil mode skips windows starting in implicit trailing padding. The same
    // windows are valid when the trailing padding is part of the input tensor.
    const bool ceil_mode =
        GetValueFromAttrWithDefault(pool, Symbol("ceil_mode"), int64_t{0}) != 0;
    if (ceil_mode && std::any_of(pads.begin() + pads_size / 2, pads.end(),
                                 [](int64_t value) { return value > 0; })) {
      return false;
    }

    // The fused AveragePool must count the zeros added by Pad, which are real
    // data, so the pass sets count_include_pad=1 below. If the pool already has
    // nonzero padding excluded from the divisor (count_include_pad=0, also the
    // default), a single count_include_pad cannot express both rules, so do not
    // fuse.
    if (pool->kind() == Symbol("AveragePool") && pool->hasAttribute(kpads)) {
      const int64_t existing_count_include_pad =
          GetValueFromAttrWithDefault(pool, kcount_include_pad, int64_t{0});
      const auto& existing_pool_pads = pool->is(kpads);
      if (existing_count_include_pad == 0 &&
          std::any_of(existing_pool_pads.begin(), existing_pool_pads.end(),
                      [](int64_t local_value) { return local_value != 0; })) {
        return false;
      }
    }

    // Explicit pads cannot be combined with auto_pad.
    const bool has_auto_pad = pool->hasAttribute(Symbol("auto_pad"));
    if (has_auto_pad) {
      const auto& auto_pad = pool->s(Symbol("auto_pad"));
      if (auto_pad != "NOTSET" && auto_pad != "VALID") {
        return false;
      }
    }

    int pool_pads_size = pads_size - 4;
    std::vector<int64_t> pool_pads(pool_pads_size, 0);
    // Fuse into existing padding, if available
    if (pool->hasAttribute(kpads)) {
      pool_pads = pool->is(kpads);
      if (static_cast<int>(pool_pads.size()) != pool_pads_size) {
        return false;
      }
    }

    for (int i = 2, j = 0; i < pads_size / 2; ++i, ++j) {
      pool_pads[j] += pads[i];
      pool_pads[pool_pads_size / 2 + j] += pads[pads_size / 2 + i];
    }

    // Pool padding must be smaller than the kernel on each side (ONNX Runtime
    // rejects the model otherwise), so keep a Pad that would reach it separate.
    if (!pool->hasAttribute(kkernel_shape)) {
      return false;
    }
    const auto& kernel_shape = pool->is(kkernel_shape);
    if (static_cast<int>(kernel_shape.size()) != pool_pads_size / 2) {
      return false;
    }
    for (int j = 0; j < pool_pads_size / 2; ++j) {
      if (pool_pads[j] >= kernel_shape[j] ||
          pool_pads[pool_pads_size / 2 + j] >= kernel_shape[j]) {
        return false;
      }
    }

    if (has_auto_pad) {
      pool->removeAttribute(Symbol("auto_pad"));
    }

    if (pool->kind() == Symbol("AveragePool")) {
      int64_t count_include_pad = 1;
      pool->i_(kcount_include_pad, count_include_pad);
    }

    pool->is_(kpads, std::move(pool_pads));
    pool->replaceInput(0, pad->inputs()[0]);
    pad->destroy();

    return true;
  }
};

}  // namespace optimization
}  // namespace ONNX_NAMESPACE

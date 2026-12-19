/*
 * SPDX-FileCopyrightText: ONNX Project Contributors
 *
 * SPDX-License-Identifier: Apache-2.0
 */

/* Compiled as C to check that the C API header is usable from C code. */
#include <onnxoptimizer/c_api/onnxoptimizer_c_api.h>

bool onnxopt_c_api_header_check(void) {
  const char** passes = C_API_GetAvailablePasses();
  bool ok = passes != NULL && passes[0] != NULL;
  C_API_ReleasePasses(&passes);
  return ok && passes == NULL;
}

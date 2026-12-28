// SPDX-FileCopyrightText: ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#ifndef ONNXOPTIMIZER_C_API_H
#define ONNXOPTIMIZER_C_API_H

#include <stdbool.h>
#include <stddef.h>

#if defined(__cplusplus) && __cplusplus >= 201402L
#define ONNXOPTIMIZER_C_API_DEPRECATED(msg) [[deprecated(msg)]]
#elif defined(_MSC_VER)
#define ONNXOPTIMIZER_C_API_DEPRECATED(msg) __declspec(deprecated(msg))
#elif defined(__GNUC__)
#define ONNXOPTIMIZER_C_API_DEPRECATED(msg) __attribute__((deprecated(msg)))
#else
#define ONNXOPTIMIZER_C_API_DEPRECATED(msg)
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Pass lists, both those returned and those passed in, are arrays of
   C strings terminated by a NULL pointer. */

/// caller must call C_API_ReleasePasses to free memory
const char** C_API_GetAvailablePasses();

/// caller must call C_API_ReleasePasses to free memory
const char** C_API_GetFuseAndEliminationPass();

void C_API_ReleasePasses(const char*** passes);

// caller must call free to release mp_out buffer
bool C_API_Optimize(const char* mp_in, const size_t mp_in_size,
                    const char** passes, const bool fix_point, void** mp_out,
                    size_t* mp_out_size);

// data_file_name is used only when save_external_data is true; otherwise it
// may be NULL
bool C_API_OptimizeFromFile(const char* import_model_path,
                            const char* export_model_path, const char** passes,
                            const bool fix_point, const bool save_external_data,
                            const char* data_file_name);

/// Misspelled former name of C_API_OptimizeFromFile, kept so that existing
/// code still compiles and links. It will be removed in a future release.
ONNXOPTIMIZER_C_API_DEPRECATED("use C_API_OptimizeFromFile")
bool C_API_OtimizeFromFile(const char* import_model_path,
                           const char* export_model_path, const char** passes,
                           const bool fix_point, const bool save_external_data,
                           const char* data_file_name);

#ifdef __cplusplus
}
#endif

#endif
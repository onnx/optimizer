// SPDX-FileCopyrightText: ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <onnx/defs/parser.h>
#include <onnx/onnx_pb.h>
#include <onnxoptimizer/c_api/onnxoptimizer_c_api.h>
#include <onnxoptimizer/model_util.h>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>

namespace {

onnx::ModelProto NopReshapeModel() {
  const char* graph_str = R"(
        <
            ir_version: 7,
            opset_import: [ "": 10]
        >
        agraph (float[5, 7] X) => (float[5, 7] Z)
        {
            Shape = Constant<value=int64[2]{5, -1}> ()
            Y = Reshape (X, Shape)
            Z = Identity(Y)
        }
    )";
  onnx::ModelProto model;
  const auto status = onnx::OnnxParser::Parse(model, graph_str);
  EXPECT_TRUE(status.IsOK());
  return model;
}

void ExpectOnlyIdentity(const onnx::ModelProto& model) {
  ASSERT_EQ(model.graph().node().size(), 1);
  EXPECT_EQ(model.graph().node()[0].op_type(), "Identity");
}

const char* kPasses[] = {"eliminate_nop_reshape", "eliminate_deadend", NULL};

}  // namespace

// Defined in c_api_header_check.c, which is compiled as C.
extern "C" bool onnxopt_c_api_header_check(void);

TEST(CApiTest, UsableFromC) {
  EXPECT_TRUE(onnxopt_c_api_header_check());
}

TEST(CApiTest, GetAndReleasePasses) {
  const char** passes = C_API_GetAvailablePasses();
  ASSERT_NE(passes, nullptr);
  bool found = false;
  size_t count = 0;
  for (const char** it = passes; *it; ++it, ++count) {
    found = found || std::strcmp(*it, "eliminate_nop_reshape") == 0;
  }
  EXPECT_GT(count, 1u);
  EXPECT_TRUE(found);
  C_API_ReleasePasses(&passes);
  EXPECT_EQ(passes, nullptr);

  const char** fuse_passes = C_API_GetFuseAndEliminationPass();
  ASSERT_NE(fuse_passes, nullptr);
  EXPECT_NE(fuse_passes[0], nullptr);
  C_API_ReleasePasses(&fuse_passes);
  EXPECT_EQ(fuse_passes, nullptr);
}

TEST(CApiTest, Optimize) {
  std::string in;
  ASSERT_TRUE(NopReshapeModel().SerializeToString(&in));

  for (bool fix_point : {false, true}) {
    void* out = nullptr;
    size_t out_size = 0;
    ASSERT_TRUE(C_API_Optimize(in.data(), in.size(), kPasses, fix_point, &out,
                               &out_size));
    ASSERT_NE(out, nullptr);
    onnx::ModelProto optimized;
    ASSERT_TRUE(optimized.ParseFromArray(out, static_cast<int>(out_size)));
    std::free(out);
    ExpectOnlyIdentity(optimized);
  }
}

TEST(CApiTest, OptimizeRejectsEmptyPassList) {
  std::string in;
  ASSERT_TRUE(NopReshapeModel().SerializeToString(&in));
  const char* no_passes[] = {NULL};
  void* out = nullptr;
  size_t out_size = 0;
  EXPECT_FALSE(
      C_API_Optimize(in.data(), in.size(), no_passes, false, &out, &out_size));
}

TEST(CApiTest, OptimizeFromFileWithoutExternalData) {
  const auto dir =
      std::filesystem::temp_directory_path() / "onnxopt_c_api_test";
  std::filesystem::create_directories(dir);
  const std::string in_path = (dir / "in.onnx").string();
  const std::string out_path = (dir / "out.onnx").string();
  auto model = NopReshapeModel();
  onnx::optimization::saveModel(&model, in_path);

  // data_file_name may be NULL when save_external_data is false.
  ASSERT_TRUE(C_API_OptimizeFromFile(in_path.c_str(), out_path.c_str(), kPasses,
                                     false, false, NULL));

  onnx::ModelProto optimized;
  onnx::optimization::loadModel(&optimized, out_path);
  ExpectOnlyIdentity(optimized);
  std::filesystem::remove_all(dir);
}

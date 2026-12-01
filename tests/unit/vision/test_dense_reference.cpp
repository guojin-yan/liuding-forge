// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include <jyppx/liuding/training/amp/autocast.hpp>
#include <jyppx/liuding/vision/models/extended/detectors.hpp>
#include <jyppx/liuding/vision/tasks/dense_detection.hpp>
#include <jyppx/liuding/vision/tasks/workflow/binding.hpp>

#include <torch/torch.h>

#include <cmath>
#include <fstream>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

// Private product matcher, observed independently of the differentiable loss.
namespace jyppx::liuding::vision::tasks::reference_math {
Tensor Match(const Tensor&, const Tensor&, const std::vector<std::int64_t>&,
             bool, double);
}
namespace jyppx::liuding::vision::tests {
namespace {
namespace ex = models::extended;
namespace t = tasks;
using J = nlohmann::json;
using I = std::int64_t;
J Fixture() {
  std::ifstream f(JYPPX_DENSE_REFERENCE_FIXTURE);
  return J::parse(f);
}
Tensor Input(const J& value, std::vector<I> shape, const Device& device) {
  return torch::tensor(value.get<std::vector<float>>(), torch::kFloat32)
      .reshape(shape)
      .to(device);
}
void Close(const Tensor& x, const Tensor& y) {
  ASSERT_EQ(x.sizes(), y.sizes());
  ASSERT_TRUE(torch::isfinite(x).all().item<bool>());
  EXPECT_TRUE(torch::allclose(x, y, 2e-4, 2e-5))
      << (x - y).abs().max().item<double>();
}
std::vector<Tensor> Raw(const J& c, const Device& d) {
  I n = c.at("n");
  bool fcos = c.at("fcos");
  return {
      Input(c.at("logits"), {2, n, 3}, d).requires_grad_(true),
      Input(c.at("regression"), {2, n, 4}, d).requires_grad_(true),
      Input(c.at("centerness"), {2, n, fcos ? 1 : 0}, d).requires_grad_(true),
      Input(c.at("anchors"), {n, 4}, d),
      torch::tensor(c.at("counts").get<std::vector<I>>(), torch::kInt64).to(d)};
}
Tensor Targets(const J& c, const Device& d) {
  std::vector<float> rows;
  for (const auto& row : c.at("targets"))
    for (const auto& v : row) rows.push_back(v.get<float>());
  return torch::tensor(rows, torch::kFloat32).reshape({-1, 6}).to(d);
}
void Criterion(const Device& d) {
  const auto fixture = Fixture();
  for (const auto& c : fixture.at("cases")) {
    SCOPED_TRACE(std::string(c.at("fcos").get<bool>() ? "fcos/" : "retina/") +
                 c.at("name").get<std::string>());
    auto x = Raw(c, d);
    bool fcos = c.at("fcos");
    const auto packed = Targets(c, d);
    for (I b = 0; b < 2; ++b) {
      torch::NoGradGuard guard;
      auto gt = packed.index({packed.select(1, 0) == b}).slice(1, 2, 6);
      auto matched = t::reference_math::Match(
          x[3], gt, c.at("counts").get<std::vector<I>>(), fcos, 1.5);
      EXPECT_TRUE(torch::equal(
          matched, torch::tensor(c.at("matches").at(b).get<std::vector<I>>(),
                                 torch::kInt64)
                       .to(d)));
    }
    auto loss = t::dense_detection_loss(
        x, Targets(c, d),
        {.kind = fcos ? t::DenseDetectionCriterion::fcos_tv_train
                      : t::DenseDetectionCriterion::retinanet_tv_train,
         .num_classes = 3});
    auto expected = c.at("loss").get<std::vector<float>>();
    Close(torch::stack({loss.components.at("class"), loss.components.at("box"),
                        loss.components.at("centerness"), loss.total}),
          torch::tensor(expected).to(d));
    loss.total.backward();
    Close(x[0].grad(), Input(c.at("gradient_logits"), x[0].sizes().vec(), d));
    Close(x[1].grad(),
          Input(c.at("gradient_regression"), x[1].sizes().vec(), d));
    if (fcos)
      Close(x[2].grad(),
            Input(c.at("gradient_centerness"), x[2].sizes().vec(), d));
  }
}
void Geometry(const Device& d) {
  torch::NoGradGuard guard;
  const auto fixture = Fixture();
  for (bool fcos : {true, false}) {
    ex::DenseDetectorOptions o;
    o.kind = fcos ? ex::DenseDetectorKind::fcos_tv_train
                  : ex::DenseDetectorKind::retinanet_tv_train;
    o.num_classes = 3;
    ex::DenseDetector model(o);
    model->eval();
    model->to(d);
    for (const auto& c : fixture.at("geometry"))
      if (c.at("fcos").get<bool>() == fcos) {
        auto raw = model->forward(torch::zeros(
            {1, 3, c.at("height").get<I>(), c.at("width").get<I>()},
            torch::TensorOptions().device(d)));
        EXPECT_TRUE(torch::equal(
            raw[4].cpu(), torch::tensor(c.at("counts").get<std::vector<I>>(),
                                        torch::kInt64)));
        auto ids =
            torch::tensor(c.at("indices").get<std::vector<I>>(), torch::kInt64)
                .to(d);
        std::vector<float> expected;
        for (const auto& row : c.at("anchors"))
          for (const auto& v : row) expected.push_back(v.get<float>());
        EXPECT_TRUE(torch::equal(raw[3].index_select(0, ids),
                                 torch::tensor(expected).view({-1, 4}).to(d)));
      }
  }
}
TEST(DenseReference, OfficialCriterionCpu) { Criterion(Device(torch::kCPU)); }
TEST(DenseReference, OfficialGeometryCpu) { Geometry(Device(torch::kCPU)); }
TEST(DenseReference, OfficialCriterionGpu) {
  if (!torch::cuda::is_available()) GTEST_SKIP();
  Criterion(Device(torch::kCUDA, 0));
}
TEST(DenseReference, OfficialGeometryGpu) {
  if (!torch::cuda::is_available()) GTEST_SKIP();
  Geometry(Device(torch::kCUDA, 0));
}
TEST(DenseReference, AnchorLifetimeAndDeviceRoundTripGpu) {
  if (!torch::cuda::is_available()) GTEST_SKIP();
  torch::NoGradGuard guard;
  const Device gpu(torch::kCUDA, 0);
  for (auto kind : {ex::DenseDetectorKind::fcos_tv_train,
                    ex::DenseDetectorKind::retinanet_tv_train}) {
    ex::DenseDetectorOptions options;
    options.kind = kind;
    options.num_classes = 3;
    ex::DenseDetector model(options);
    model->eval();
    const auto parameters = model->named_parameters().size();
    const auto buffers = model->named_buffers().size();
    auto image = torch::zeros({1, 3, 96, 128});
    auto cpu = model->forward(image);
    model->to(gpu);
    auto held = model->forward(image.to(gpu));
    EXPECT_TRUE(torch::equal(held[3].cpu(), cpu[3]));
    EXPECT_TRUE(torch::equal(held[4].cpu(), cpu[4]));
    auto saved = held[3].clone();
    model->forward(torch::zeros({1, 3, 128, 96}, image.options().device(gpu)));
    model->to(torch::kCPU);
    auto returned = model->forward(image);
    EXPECT_TRUE(torch::equal(held[3], saved));
    EXPECT_TRUE(torch::equal(returned[3], cpu[3]));
    EXPECT_TRUE(torch::equal(returned[4], cpu[4]));
    EXPECT_EQ(model->named_parameters().size(), parameters);
    EXPECT_EQ(model->named_buffers().size(), buffers);
  }
}
TEST(DenseReference, NeckInitializationAndOptions) {
  for (bool fcos : {true, false}) {
    ex::DenseDetectorOptions o;
    o.kind = fcos ? ex::DenseDetectorKind::fcos_tv_train
                  : ex::DenseDetectorKind::retinanet_tv_train;
    ex::DenseDetector model(o);
    EXPECT_TRUE(model->options().pyramid.resnet_main_path_first);
    auto backbone = std::dynamic_pointer_cast<models::ResNetImpl>(
        model->named_modules()["backbone.backbone"]);
    ASSERT_TRUE(backbone);
    EXPECT_TRUE(backbone->options().main_path_first);
    I neck = 0;
    for (const auto& child : model->named_modules())
      if (child.key().starts_with("backbone.lateral.") ||
          child.key().starts_with("backbone.smooth.") ||
          child.key() == "backbone.p6" || child.key() == "backbone.p7") {
        if (auto conv = std::dynamic_pointer_cast<torch::nn::Conv2dImpl>(
                child.value())) {
          ++neck;
          EXPECT_EQ(torch::count_nonzero(conv->bias).item<I>(), 0);
          const auto fan = conv->weight.size(1) * conv->weight.size(2) *
                           conv->weight.size(3);
          const double maximum = conv->weight.abs().max().item<double>();
          // uniform_ represents its endpoints in the FP32 parameter dtype.
          const double bound = static_cast<float>(std::sqrt(3. / fan));
          EXPECT_LE(maximum, bound);
          EXPECT_GT(maximum, 1. / std::sqrt(double(fan)));
        }
      }
    EXPECT_EQ(neck, 8);
    o.pyramid.extra_from_p5 = false;
    EXPECT_THROW((void)ex::DenseDetector(o), InvalidArgument);
    o.pyramid.extra_from_p5 = true;
    o.pyramid.channels = 128;
    EXPECT_THROW((void)ex::DenseDetector(o), InvalidArgument);
  }
  ex::DenseDetectorOptions o;
  o.kind = static_cast<ex::DenseDetectorKind>(99);
  EXPECT_THROW((void)ex::DenseDetector(o), InvalidArgument);
}
TEST(DenseReference, ResidualOrderDefaultsAndValidation) {
  EXPECT_FALSE(models::ResNetOptions{}.main_path_first);
  EXPECT_FALSE(ex::PyramidOptions{}.resnet_main_path_first);
  for (auto kind : {ex::DenseDetectorKind::fcos,
                    ex::DenseDetectorKind::retinanet_v1}) {
    ex::DenseDetectorOptions options;
    options.kind = kind;
    ex::DenseDetector model(options);
    auto backbone = std::dynamic_pointer_cast<models::ResNetImpl>(
        model->named_modules()["backbone.backbone"]);
    ASSERT_TRUE(backbone);
    EXPECT_FALSE(backbone->options().main_path_first);
  }
  for (const auto* name : {"swin_tiny_patch4_window7_224", "vit_adapter_tiny"}) {
    ex::PyramidOptions options;
    options.backbone = name;
    options.resnet_main_path_first = true;
    EXPECT_THROW((void)ex::FeaturePyramid(options), InvalidArgument);
  }
}
TEST(DenseReference, RejectsMalformedCountsBudgetsAndPrecision) {
  auto c = Fixture().at("cases").at(1);
  auto x = Raw(c, Device(torch::kCPU));
  auto targets = Targets(c, Device(torch::kCPU));
  t::DenseDetectionLossOptions o;
  o.kind = t::DenseDetectionCriterion::fcos_tv_train;
  o.num_classes = 3;
  o.max_assignment_pairs = 1;
  EXPECT_THROW(t::dense_detection_loss(x, targets, o), ResourceExhausted);
  o.max_assignment_pairs = 10000;
  for (auto counts :
       {std::vector<I>{4, 1, 1, 1, 0}, std::vector<I>{4, 1, 1, 1, 2},
        std::vector<I>{INT64_MAX, 1, 1, 1, 1}}) {
    x[4] = torch::tensor(counts, torch::kInt64);
    EXPECT_THROW(t::dense_detection_loss(x, targets, o), InvalidArgument);
  }
  x = Raw(c, Device(torch::kCPU));
  x[4] = x[4].to(torch::kFloat32);
  EXPECT_THROW(t::dense_detection_loss(x, targets, o), InvalidArgument);
  x = Raw(c, Device(torch::kCPU));
  x[1] = x[1].to(torch::kFloat16);
  EXPECT_THROW(t::dense_detection_loss(x, targets, o), InvalidArgument);
  x = Raw(c, Device(torch::kCPU));
  x[1] = torch::full_like(x[1], -1);
  EXPECT_THROW(t::dense_detection_loss(x, targets, o), InvalidArgument);
}
TEST(DenseReference, DirectPrecisionAndDecoderContracts) {
  ex::DenseDetectorOptions options;
  options.kind = ex::DenseDetectorKind::fcos_tv_train;
  options.num_classes = 3;
  ex::DenseDetector model(options);
  EXPECT_THROW(model->forward(torch::zeros({2, 3, 64, 64}, torch::kFloat16)),
               InvalidArgument);
  {
    training::amp::AutocastGuard guard(torch::kCPU, torch::kBFloat16);
    EXPECT_THROW(model->forward(torch::zeros({2, 3, 64, 64})), InvalidArgument);
  }
  const auto fixture = Fixture();
  for (bool fcos : {true, false}) {
    const auto& c = fixture.at("cases").at(fcos ? 1 : 7);
    const auto raw = Raw(c, Device(torch::kCPU));
    auto a = t::decode_dense_detection(
        raw, {64, 64},
        fcos ? t::DenseDetectionCriterion::fcos_tv_train
             : t::DenseDetectionCriterion::retinanet_tv_train);
    auto b = t::decode_dense_detection(
        raw, {64, 64},
        fcos ? t::DenseDetectionCriterion::fcos
             : t::DenseDetectionCriterion::retinanet_v1);
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      EXPECT_TRUE(torch::equal(a[i].boxes, b[i].boxes));
      EXPECT_TRUE(torch::equal(a[i].scores, b[i].scores));
      EXPECT_TRUE(torch::equal(a[i].classes, b[i].classes));
    }
  }
}
TEST(DenseReference, CatalogAndRecipeIdentity) {
  for (auto name :
       {"fcos_resnet50_fpn_tv_train", "retinanet_resnet50_fpn_tv_train"}) {
    t::RecipeSpec r;
    r.schema_version = 2;
    r.model.architecture = name;
    r.model.task = t::TaskKind::detect;
    r.model.variant = "p5";
    r.model.num_classes = 3;
    r.training.source = "__dense_reference_fixture__";
    auto capability = t::describe_binding(r.model);
    EXPECT_EQ(capability.revision, "torchvision-b7d540b/dense-fp32-train-v2");
    EXPECT_FALSE(capability.reference_qualified);
    EXPECT_FALSE(capability.quality_qualified);
    auto parsed =
        t::parse_recipe(t::recipe_json(r), std::filesystem::current_path());
    EXPECT_EQ(parsed.model.architecture, r.model.architecture);
    auto old = r;
    old.model.architecture =
        std::string(name).substr(0, std::string(name).size() - 9);
    EXPECT_NE(t::recipe_identity(old), t::recipe_identity(r));
    r.precision = training::PrecisionMode::cuda_float16;
    EXPECT_THROW(t::bind_task(r), InvalidArgument);
  }
}
}  // namespace
}  // namespace jyppx::liuding::vision::tests

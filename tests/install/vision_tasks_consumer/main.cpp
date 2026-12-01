// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include <jyppx/liuding/core/device.hpp>
#include <jyppx/liuding/core/runtime.hpp>
#include <jyppx/liuding/foundation/error.hpp>
#include <jyppx/liuding/foundation/sha256.hpp>
#include <jyppx/liuding/foundation/version.hpp>
#include <jyppx/liuding/vision/tasks/training/musgd.hpp>
#include <jyppx/liuding/vision/tasks/training/weight_conversion.hpp>
#include <jyppx/liuding/vision/tasks/workflow/binding.hpp>
#include <jyppx/liuding/vision/tasks/workflow/export.hpp>
#include <jyppx/liuding/vision/tasks/workflow/output.hpp>
#include <jyppx/liuding/vision/tasks/workflow/preflight.hpp>
#include <jyppx/liuding/vision/tasks/workflow/search.hpp>
#include <jyppx/liuding/vision/tasks/workflow/suite.hpp>
#ifdef VISION_CONSUMER_MODELS_YOLO
#include <jyppx/liuding/vision/models/yolo/model.hpp>
#include <jyppx/liuding/vision/models/yolo/yolov5.hpp>
#endif
#ifdef VISION_CONSUMER_MODELS_RCNN
#include <jyppx/liuding/vision/models/rcnn/faster_rcnn.hpp>
#include <jyppx/liuding/vision/models/rcnn/mask_rcnn.hpp>
#include <jyppx/liuding/vision/tasks/mask_rcnn.hpp>
#endif
#ifdef VISION_CONSUMER_ONNX_RUNTIME
#include <jyppx/liuding/deployment/onnx_runtime/typed_session.hpp>
#endif
#include <jyppx/liuding/vision/tasks/data/context.hpp>
#include <jyppx/liuding/vision/tasks/data/opencv_preparation.hpp>
#include <jyppx/liuding/vision/tasks/data/targets.hpp>
#include <jyppx/liuding/vision/tasks/data/yolo_original.hpp>
#include <jyppx/liuding/vision/tasks/tracking/workflow.hpp>
#include <jyppx/liuding/vision/tasks/yolo_detection.hpp>
#ifdef VISION_CONSUMER_MODELS
#include <jyppx/liuding/models/efficientnetv2.hpp>
#endif
#ifdef VISION_CONSUMER_MODELS_VISION
#include <jyppx/liuding/vision/models/extended/detectors.hpp>
#include <jyppx/liuding/vision/models/extended/pyramid.hpp>
#include <jyppx/liuding/vision/models/extended/rtdetr.hpp>
#include <jyppx/liuding/vision/tasks/dense_detection.hpp>
#endif
#include <torch/version.h>

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>
#if defined(USE_ROCM) && TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR == 14
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>
#endif
#ifdef VISION_CONSUMER_NATIVE_GPU
#include <jyppx/liuding/core/device.hpp>
#include <jyppx/liuding/vision/ops/deformable.hpp>
#include <jyppx/liuding/vision/ops/roi.hpp>
#endif
namespace {
class MuSgdMemoryState final : public jyppx::liuding::StateReader,
                               public jyppx::liuding::StateWriter {
 public:
  explicit MuSgdMemoryState(
      const jyppx::liuding::vision::tasks::MuSgdOptimizer& optimizer)
      : descriptor(optimizer.describe_state()) {
    optimizer.save_state(*this);
  }
  const jyppx::liuding::StateManifest& manifest() const noexcept override {
    return descriptor;
  }
  bool contains(std::string_view name) const override {
    return blobs.contains(std::string(name));
  }
  std::span<const std::byte> read_blob(std::string_view name,
                                       std::uint64_t maximum) const override {
    const auto& value = blobs.at(std::string(name));
    if (value.size() > maximum) throw std::runtime_error("state read bound");
    return value;
  }
  void write_blob(std::string_view name,
                  std::span<const std::byte> value) override {
    blobs.emplace(std::string(name),
                  std::vector<std::byte>(value.begin(), value.end()));
  }
  jyppx::liuding::StateManifest descriptor;
  std::map<std::string, std::vector<std::byte>> blobs;
};
}  // namespace
int main() try {
  namespace tasks = jyppx::liuding::vision::tasks;
  std::vector<std::filesystem::path> temporary_exports;
  jyppx::liuding::initialize_runtime();
#ifdef VISION_CONSUMER_MODELS_RCNN
  {
    const auto check_mask_rcnn = [](const torch::Device& device) {
      namespace r = jyppx::liuding::models::rcnn;
      r::MaskRcnnOptions options;
      options.detector.num_classes = 2;
      options.detector.fpn_channels = 8;
      options.detector.representation_size = 16;
      options.detector.rpn_pre_nms_train = 32;
      options.detector.rpn_post_nms_train = 16;
      options.detector.roi_batch_size = 16;
      options.mask_channels = 4;
      r::MaskRcnn model(options);
      model->to(device);
      auto tensor_options = torch::TensorOptions().device(device);
      auto boxes = torch::tensor(
          {{0.f, 0.f, 4.f, 4.f, 40.f, 40.f}, {1.f, 1.f, 8.f, 8.f, 48.f, 48.f}},
          tensor_options);
      auto output =
          model->forward(torch::randn({2, 3, 64, 64}, tensor_options), boxes);
      auto loss = tasks::mask_rcnn_loss(
          output.tensors(),
          {.boxes = boxes, .masks = torch::ones({2, 64, 64}, tensor_options)},
          {.detector = {.num_classes = 2}});
      loss.total.backward();
      auto weight = model->named_parameters()["mask_predictor.weight"];
      if (!weight.grad().defined() ||
          !torch::isfinite(weight.grad()).all().item<bool>())
        throw std::runtime_error("installed Mask R-CNN gradient invalid");
      const auto before = weight.detach().clone();
      torch::optim::SGD optimizer(model->parameters(),
                                  torch::optim::SGDOptions(.001));
      optimizer.step();
      if (torch::equal(before, weight))
        throw std::runtime_error(
            "installed Mask R-CNN mask head did not update");
    };
    check_mask_rcnn(torch::Device(torch::kCPU));
#ifdef VISION_CONSUMER_NATIVE_GPU
    check_mask_rcnn(torch::Device(torch::kCUDA, 0));
#endif
  }
#endif
#ifdef VISION_CONSUMER_MODELS
  {
    const auto check_efficientnet = [](const torch::Device& device) {
      auto model = jyppx::liuding::models::tf_efficientnetv2_s(
          {.num_classes = 3, .activation_recomputation = true});
      if (!model->options().activation_recomputation)
        throw std::runtime_error(
            "installed EfficientNet recomputation option mismatch");
      model->to(device);
      model->train();
      model
          ->forward(torch::randn({2, 3, 32, 32},
                                 torch::TensorOptions().device(device)))
          .square()
          .mean()
          .backward();
      const auto weight = model->named_parameters()["classifier.weight"];
      if (!weight.grad().defined() ||
          !torch::isfinite(weight.grad()).all().item<bool>())
        throw std::runtime_error("installed EfficientNet gradient mismatch");
      const auto before = weight.detach().clone();
      torch::optim::SGD optimizer(model->parameters(),
                                  torch::optim::SGDOptions(.001));
      optimizer.step();
      if (torch::equal(before, weight))
        throw std::runtime_error("installed EfficientNet update missing");
    };
    check_efficientnet(torch::Device(torch::kCPU));
#ifdef VISION_CONSUMER_NATIVE_GPU
    check_efficientnet(torch::Device(torch::kCUDA, 0));
#endif
  }
#endif
#ifdef VISION_CONSUMER_MODELS_VISION
  {
    namespace ex = jyppx::liuding::models::extended;
    for (bool fcos : {true, false}) {
      ex::DenseDetectorOptions options;
      options.kind = fcos ? ex::DenseDetectorKind::fcos_tv_train
                          : ex::DenseDetectorKind::retinanet_tv_train;
      options.num_classes = 3;
      ex::DenseDetector model(options);
      if (!model->options().pyramid.resnet_main_path_first)
        throw std::runtime_error(
            "installed dense reference residual order missing");
      const auto raw = model->forward(torch::randn({2, 3, 64, 64}));
      const auto loss = tasks::dense_detection_loss(
          raw, torch::tensor({0.f, 0.f, 0.f, 0.f, 60.f, 60.f}).view({1, 6}),
          {.kind = fcos ? tasks::DenseDetectionCriterion::fcos_tv_train
                        : tasks::DenseDetectionCriterion::retinanet_tv_train,
           .num_classes = 3});
      loss.total.backward();
      const auto parameter = model->named_parameters()["class_logits.weight"];
      if (!parameter.grad().defined() ||
          !torch::isfinite(parameter.grad()).all().item<bool>())
        throw std::runtime_error("installed dense reference criterion failed");
      const auto before = parameter.detach().clone();
      torch::optim::SGD optimizer(model->parameters(),
                                  torch::optim::SGDOptions(.001));
      optimizer.step();
      if (torch::equal(before, parameter))
        throw std::runtime_error("installed dense reference update missing");
    }
  }
  {
    namespace ex = jyppx::liuding::models::extended;
    const auto check_encoder_recomputation = [](const torch::Device& device) {
      ex::RtDetrOptions options;
      options.backbone = ex::RtDetrBackbone::resnet18_vd;
      options.profile = ex::RtDetrProfile::r18_coco72;
      options.num_classes = 3;
      options.queries = 20;
      options.denoising_queries = 0;
      options.encoder_recomputation = true;
      options.batched_stem_gradient = true;
      ex::RtDetr model(options);
      if (!model->options().encoder_recomputation)
        throw std::runtime_error("installed RT-DETR encoder option mismatch");
      if (!model->options().batched_stem_gradient)
        throw std::runtime_error("installed RT-DETR stem option mismatch");
      model->to(device);
      model->train();
      const auto tensor_options = torch::TensorOptions().device(device);
      const auto output =
          model->forward(torch::randn({2, 3, 64, 64}, tensor_options),
                         torch::empty({0, 6}, tensor_options));
      (output[2].square().mean() + output[3].sum()).backward();
      const auto parameter =
          model->named_parameters()["model.enc_class.weight"];
      if (!parameter.grad().defined() ||
          !torch::isfinite(parameter.grad()).all().item<bool>() ||
          parameter.grad().abs().sum().item<double>() == 0)
        throw std::runtime_error("installed RT-DETR encoder gradient mismatch");
      const auto before = parameter.detach().clone();
      const auto stem =
          model->named_parameters()["model.backbone.stem.0.conv.weight"];
      if (!stem.grad().defined() ||
          !torch::isfinite(stem.grad()).all().item<bool>() ||
          stem.grad().abs().sum().item<double>() == 0)
        throw std::runtime_error("installed RT-DETR stem gradient mismatch");
      const auto stem_before = stem.detach().clone();
      torch::optim::SGD optimizer(model->parameters(),
                                  torch::optim::SGDOptions(.001));
      optimizer.step();
      if (torch::equal(before, parameter))
        throw std::runtime_error("installed RT-DETR encoder update missing");
      if (torch::equal(stem_before, stem))
        throw std::runtime_error("installed RT-DETR stem update missing");
    };
    check_encoder_recomputation(torch::Device(torch::kCPU));
#ifdef VISION_CONSUMER_NATIVE_GPU
    check_encoder_recomputation(torch::Device(torch::kCUDA, 0));
#endif
  }
#endif
  const auto check_yolo_loss = [](torch::Device device) {
    auto values =
        torch::linspace(-2., 3., 6 * 21, torch::kFloat32).view({1, 6, 21});
    values.slice(1, 0, 4).fill_(2);
    auto raw = values.to(device).requires_grad_(true);
    auto targets = torch::tensor({0.f, 1.f, 2.f, 2.f, 30.f, 30.f},
                                 raw.options().requires_grad(false))
                       .view({1, 6});
    const tasks::YoloDetectionOptions options{
        .num_classes = 2, .reg_max = 1, .reference_score_order = true};
    const auto assigned = tasks::assign_yolo_targets(
        tasks::decode_yolo_detection(raw, {32, 32}, options), targets, options);
    if (!assigned.scores.is_contiguous())
      throw std::runtime_error("installed YOLO reference score order missing");
    auto loss = tasks::yolo_detection_loss(raw, targets, {32, 32}, options);
    loss.total.backward();
    if (loss.foreground_anchors == 0 ||
        !torch::isfinite(loss.total).item<bool>() ||
        !torch::isfinite(raw.grad()).all().item<bool>() ||
        raw.grad().abs().sum().item<double>() == 0)
      throw std::runtime_error("installed YOLO loss/gradient mismatch");
    return std::pair{loss.total.detach().cpu(), raw.grad().cpu()};
  };
  const auto cpu_yolo_loss = check_yolo_loss(torch::Device(torch::kCPU));
  const auto check_segmentation_loss = [](torch::Device device,
                                          bool positive_area = false) {
    tasks::YoloTaskOptions options;
    options.task = tasks::TaskKind::instance_segment;
    options.generation26 = options.end_to_end = true;
    options.one_to_many_initial = .8;
    options.mask_channels = 2;
    options.detection.num_classes = 2;
    options.detection.reg_max = 1;
    if (positive_area)
      options.segmentation_loss =
          tasks::SegmentationLossProfile::positive_area_bce_dice;
    auto values = torch::linspace(-1., 2., 8 * 21).view({1, 8, 21});
    values.slice(1, 0, 4).fill_(2);
    std::array<torch::Tensor, 4> raw{
        values.to(device).detach().clone().requires_grad_(true),
        values.to(device).detach().clone().requires_grad_(true),
        torch::linspace(-1., 1., 128)
            .view({1, 2, 8, 8})
            .to(device)
            .requires_grad_(true),
        torch::zeros({1, 2, 8, 8}, torch::TensorOptions().device(device))
            .requires_grad_(true)};
    tasks::TaskTargets target{
        .boxes = torch::tensor({0.f, 1.f, 2.f, 2.f, 30.f, 30.f})
                     .view({1, 6})
                     .to(device),
        .masks = torch::ones({1, 8, 8}, torch::TensorOptions().device(device))};
    if (positive_area)
      target.semantic_labels = torch::ones(
          {1, 8, 8},
          torch::TensorOptions().device(device).dtype(torch::kInt64));
    const auto loss = tasks::yolo_task_loss(raw, target, {32, 32}, options);
    loss.total.backward();
    std::vector<torch::Tensor> result{loss.total.detach().cpu()};
    for (const auto& value : raw) {
      if (!value.grad().defined() ||
          !torch::isfinite(value.grad()).all().item<bool>() ||
          value.grad().abs().sum().item<double>() == 0)
        throw std::runtime_error("installed segmentation adjoint mismatch");
      result.push_back(value.grad().cpu());
    }
    return result;
  };
  const auto cpu_segmentation =
      check_segmentation_loss(torch::Device(torch::kCPU));
  const auto cpu_area_segmentation =
      check_segmentation_loss(torch::Device(torch::kCPU), true);
  const auto check_segmentation_projection = [](torch::Device device) {
    namespace im = jyppx::liuding::data::image;
    im::ImageBatch batch;
    batch.images = torch::zeros(
        {1, 3, 8, 8},
        torch::TensorOptions().device(device).dtype(torch::kUInt8));
    batch.items.resize(1);
    auto annotation = std::make_shared<im::VisionAnnotationRecord>();
    im::VisionObject large, small;
    large.category = 0;
    large.box = im::ImageBox{0, 0, 7, 7};
    large.polygons = {{{0, 0}, {7, 0}, {7, 7}, {0, 7}}};
    small.category = 1;
    small.box = im::ImageBox{2, 2, 5, 5};
    small.polygons = {{{2, 2}, {5, 2}, {5, 5}, {2, 5}}};
    annotation->objects = {small, large};
    batch.items[0].annotation = annotation;
    tasks::YoloTaskOptions options;
    options.task = tasks::TaskKind::instance_segment;
    options.generation26 = true;
    options.segmentation_loss =
        tasks::SegmentationLossProfile::positive_area_bce_dice;
    options.segmentation_targets =
        tasks::SegmentationTargetProjection::opencv_overlap;
    options.segmentation_mask_ratio = 2;
    auto result = tasks::project_task_targets(batch, options);
    if (result.masks.sizes() != torch::IntArrayRef({2, 4, 4}) ||
        result.masks[0].sum().item<int>() != 12 ||
        result.masks[1].sum().item<int>() != 4 ||
        result.boxes[0][1].item<int>() != 0 ||
        result.boxes[1][1].item<int>() != 1 ||
        result.semantic_labels[0][1][1].item<int>() != 1 ||
        annotation->objects[0].category != 1)
      throw std::runtime_error("installed segmentation projection mismatch");
    return std::array{result.boxes.cpu(), result.masks.cpu(),
                      result.semantic_labels.cpu()};
  };
  std::optional<std::array<torch::Tensor, 3>> cpu_projection;
  if (tasks::yolo_opencv_available())
    cpu_projection = check_segmentation_projection(torch::Device(torch::kCPU));
  const auto check_pose_loss = [](torch::Device device) {
    tasks::YoloTaskOptions options;
    options.task = tasks::TaskKind::pose;
    options.generation26 = options.end_to_end = true;
    options.one_to_many_initial = .8;
    options.keypoints = 2;
    options.keypoint_dimensions = 3;
    options.detection.num_classes = 2;
    options.detection.reg_max = 1;
    auto values = torch::linspace(-1., 2., 16 * 21).view({1, 16, 21});
    values.slice(1, 0, 4).fill_(2);
    std::array<torch::Tensor, 2> raw{
        values.to(device).detach().clone().requires_grad_(true),
        values.to(device).detach().clone().requires_grad_(true)};
    tasks::TaskTargets target{
        .boxes = torch::tensor({0.f, 1.f, 2.f, 2.f, 30.f, 30.f})
                     .view({1, 6})
                     .to(device),
        .keypoints = torch::tensor({4.f, 4.f, 1.f, 24.f, 24.f, 2.f})
                         .view({1, 2, 3})
                         .to(device)};
    std::size_t flow_calls = 0;
    const auto loss = tasks::yolo_task_loss(raw, target, {32, 32}, options, 0,
                                            [&](const torch::Tensor& residual) {
                                              ++flow_calls;
                                              return -residual.square().sum(1);
                                            });
    if (flow_calls == 0 || !torch::isfinite(loss.total).item<bool>())
      throw std::runtime_error("installed pose flow/loss mismatch");
    loss.total.backward();
    std::vector<torch::Tensor> result{loss.total.detach().cpu()};
    for (const auto& value : raw) {
      if (!value.grad().defined() ||
          !torch::isfinite(value.grad()).all().item<bool>() ||
          value.grad().abs().sum().item<double>() == 0)
        throw std::runtime_error("installed pose adjoint mismatch");
      result.push_back(value.grad().cpu());
    }
    return result;
  };
  const auto cpu_pose = check_pose_loss(torch::Device(torch::kCPU));
#ifdef VISION_CONSUMER_NATIVE_GPU
  {
    if (!jyppx::liuding::cuda_is_available())
      throw std::runtime_error("native ROIAlign consumer requires a GPU");
    auto image = torch::arange(16, torch::kFloat64)
                     .view({1, 1, 4, 4})
                     .to(torch::Device(torch::kCUDA, 0))
                     .requires_grad_(true);
    auto rois = torch::tensor({{0., 0., 0., 3., 3.}}, image.options());
    auto output = jyppx::liuding::vision_ops::roi_align(
        image, rois, {.output_size = {1, 1}});
    if (output.grad_fn()->name().find("NativeRoi") == std::string::npos ||
        std::abs(output.item<double>() - 7.5) > 1e-10)
      throw std::runtime_error(
          "installed native ROIAlign path/output mismatch");
    output.sum().backward();
    if (std::abs(image.grad().sum().item<double>() - 1.) > 1e-10)
      throw std::runtime_error("installed native ROIAlign gradient mismatch");
    auto value = torch::arange(4, image.options())
                     .view({1, 4, 1, 1})
                     .detach()
                     .requires_grad_(true);
    auto locations = torch::full({1, 1, 1, 1, 1, 2}, .5, image.options())
                         .requires_grad_(true);
    auto weights =
        torch::ones({1, 1, 1, 1, 1}, image.options()).requires_grad_(true);
    const std::array<std::array<std::int64_t, 2>, 1> shapes{{{2, 2}}};
    auto sampled = jyppx::liuding::vision_ops::multiscale_deformable_attention(
        value, shapes, locations, weights);
    if (sampled.grad_fn()->name().find("NativeDeform") == std::string::npos ||
        std::abs(sampled.item<double>() - 1.5) > 1e-10)
      throw std::runtime_error("installed native deformable output mismatch");
    sampled.sum().backward();
    if (!torch::allclose(value.grad(), torch::full_like(value, .25), 0,
                         1e-10) ||
        !torch::allclose(
            locations.grad(),
            torch::tensor({2., 4.}, image.options()).reshape_as(locations), 0,
            1e-10) ||
        std::abs(weights.grad().item<double>() - 1.5) > 1e-10)
      throw std::runtime_error(
          "installed native deformable gradients mismatch");
    const auto gpu_yolo_loss = check_yolo_loss(torch::Device(torch::kCUDA, 0));
    if (!torch::allclose(cpu_yolo_loss.first, gpu_yolo_loss.first, 2e-4,
                         2e-5) ||
        !torch::allclose(cpu_yolo_loss.second, gpu_yolo_loss.second, 2e-4,
                         2e-5))
      throw std::runtime_error("installed native YOLO loss/gradient mismatch");
    const auto gpu_segmentation =
        check_segmentation_loss(torch::Device(torch::kCUDA, 0));
    if (cpu_projection) {
      const auto gpu_projection =
          check_segmentation_projection(torch::Device(torch::kCUDA, 0));
      for (std::size_t i = 0; i < gpu_projection.size(); ++i)
        if (!torch::equal((*cpu_projection)[i], gpu_projection[i]))
          throw std::runtime_error(
              "installed segmentation projection CPU/GPU mismatch");
    }
    const auto gpu_area_segmentation =
        check_segmentation_loss(torch::Device(torch::kCUDA, 0), true);
    for (std::size_t i = 0; i < cpu_segmentation.size(); ++i)
      if (!torch::allclose(cpu_segmentation[i], gpu_segmentation[i], 2e-4,
                           2e-5))
        throw std::runtime_error("installed segmentation CPU/GPU mismatch");
    for (std::size_t i = 0; i < cpu_area_segmentation.size(); ++i)
      if (!torch::allclose(cpu_area_segmentation[i], gpu_area_segmentation[i],
                           2e-4, 2e-5))
        throw std::runtime_error(
            "installed positive-area segmentation CPU/GPU mismatch");
    const auto gpu_pose = check_pose_loss(torch::Device(torch::kCUDA, 0));
    for (std::size_t i = 0; i < cpu_pose.size(); ++i)
      if (!torch::allclose(cpu_pose[i], gpu_pose[i], 2e-4, 2e-5))
        throw std::runtime_error("installed pose CPU/GPU mismatch");
  }
#endif
  {
    namespace im = jyppx::liuding::data::image;
    im::VisionSample sample;
    sample.width = sample.height = 8;
    sample.image = torch::full({3, 8, 8}, 37, torch::kUInt8);
    sample.image_path = "installed-opencv";
    sample.categories = std::make_shared<const std::vector<im::VisionCategory>>(
        std::vector<im::VisionCategory>{{.source_id = 1, .name = "object"}});
    auto annotation = std::make_shared<im::VisionAnnotationRecord>();
    annotation->width = annotation->height = 8;
    annotation->image_path = sample.image_path;
    annotation->objects = {
        {.source_id = 1, .category = 0, .box = im::ImageBox{1, 1, 7, 7}}};
    sample.annotation = std::move(annotation);
    const std::array samples{sample};
    tasks::YoloDataOptions original;
    original.num_classes = 1;
    original.letterbox.canvas = {32, 32};
    original.yolo_original.enabled = true;
    original.yolo_original.training = false;
    original.augmentation.multi_source.total_epochs = 1;
    original.augmentation.multi_source.close_epochs = 0;
    if (tasks::yolo_original_data_identity(original.yolo_original).empty())
      throw std::runtime_error("installed original YOLO identity is empty");
    if (tasks::yolo_opencv_available()) {
      const auto prepared = tasks::prepare_yolo_opencv_geometry(
          samples, {.size = 32, .warp = false});
      const auto color =
          tasks::prepare_yolo_opencv_color(prepared, {.horizontal_flip = true});
      if (color.width != 32 || color.height != 32 ||
          color.annotation->objects.size() != 1 ||
          !torch::all(color.image == 37).item<bool>())
        throw std::runtime_error("installed OpenCV fixed operations failed");
      const std::array keys{im::ImageBatchKey{.id = "installed-original"}};
      const auto batch = tasks::prepare_yolo_batch(samples, keys, original);
      if (batch.images.scalar_type() != torch::kFloat32 ||
          batch.images.sizes() != torch::IntArrayRef({1, 3, 32, 32}))
        throw std::runtime_error("installed original YOLO evaluation failed");
    } else {
      bool rejected = false;
      try {
        static_cast<void>(tasks::prepare_yolo_opencv_geometry(samples, {}));
      } catch (const jyppx::liuding::NotImplemented&) {
        rejected = true;
      }
      if (!rejected)
        throw std::runtime_error("disabled OpenCV backend silently fell back");
      rejected = false;
      try {
        static_cast<void>(tasks::yolo_data_identity(original));
      } catch (const jyppx::liuding::NotImplemented&) {
        rejected = true;
      }
      if (!rejected)
        throw std::runtime_error("disabled original YOLO silently fell back");
    }
  }
  const auto check_musgd = [](const torch::Device& device,
                              tasks::MuSgdMath math) {
    const bool capture = math == tasks::MuSgdMath::bf16_separate;
#if defined(USE_ROCM) && TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR == 14
    const auto old_backend = at::globalContext().blasPreferredBackend();
    const auto old_tf32 = at::globalContext().allowTF32CuBLAS();
    std::unique_ptr<c10::cuda::CUDAStreamGuard> stream;
    if (capture && device.is_cuda()) {
      c10::cuda::getCurrentCUDAStream(device.index()).synchronize();
      stream = std::make_unique<c10::cuda::CUDAStreamGuard>(
          c10::cuda::getStreamFromPool(false, device.index()));
      at::globalContext().setBlasPreferredBackend(at::BlasBackend::Cublas);
      at::globalContext().setAllowTF32CuBLAS(false);
    }
#endif
    auto parameter = torch::ones(
        {2, 2}, torch::TensorOptions().device(device).requires_grad(true));
    parameter.mutable_grad() = torch::ones_like(parameter);
    tasks::MuSgdOptimizer optimizer(
        "installed.musgd",
        {{.group_id = "matrix",
          .parameters = {{"weight", parameter}},
          .options = {.learning_rate = .01, .momentum = .9}}},
        {.sgd = .674, .math = math, .capture_directions = capture});
    optimizer.step();
    if (optimizer.completed_steps() != 1 ||
        torch::equal(parameter, torch::ones_like(parameter)) ||
        !torch::isfinite(parameter).all().item<bool>())
      throw std::runtime_error("installed BF16 MuSGD update failed");
    optimizer.set_learning_rates({.006});
    const MuSgdMemoryState saved(optimizer);
    auto restored_parameter = parameter.detach().clone().requires_grad_(true);
    tasks::MuSgdOptimizer restored(
        "installed.musgd",
        {{.group_id = "matrix",
          .parameters = {{"weight", restored_parameter}},
          .options = {.learning_rate = .01, .momentum = .9}}},
        {.sgd = .674, .math = math, .capture_directions = capture});
    restored.load_state(saved, jyppx::liuding::RestorePolicy::exact_only);
    if (saved.manifest().schema_version != 2 ||
        restored.learning_rates() != optimizer.learning_rates())
      throw std::runtime_error("installed MuSGD learning-rate restore failed");
    parameter.mutable_grad() = torch::full_like(parameter, .2);
    restored_parameter.mutable_grad() = torch::full_like(parameter, .2);
    optimizer.step();
    restored.step();
    if (!torch::equal(parameter, restored_parameter) ||
        MuSgdMemoryState(optimizer).blobs != MuSgdMemoryState(restored).blobs)
      throw std::runtime_error("installed MuSGD continuation differs");
#if defined(USE_ROCM) && TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR == 14
    const bool graph_backend =
        capture && device.is_cuda() &&
        at::globalContext().blasPreferredBackend() == at::BlasBackend::Cublas;
    if (optimizer.direction_graph_replays() != (graph_backend ? 2U : 0U) ||
        restored.direction_graph_replays() != (graph_backend ? 1U : 0U))
      throw std::runtime_error("installed MuSGD graph replay missing");
    at::globalContext().setBlasPreferredBackend(old_backend);
    at::globalContext().setAllowTF32CuBLAS(old_tf32);
#else
    if (optimizer.direction_graph_replays() != 0 ||
        restored.direction_graph_replays() != 0)
      throw std::runtime_error("installed MuSGD backend fallback mismatch");
#endif
  };
  for (const auto math :
       {tasks::MuSgdMath::fp32_native, tasks::MuSgdMath::bf16_batched,
        tasks::MuSgdMath::bf16_separate}) {
    check_musgd(torch::Device(torch::kCPU), math);
#ifdef VISION_CONSUMER_NATIVE_GPU
    check_musgd(torch::Device(torch::kCUDA, 0), math);
#endif
  }
  const auto catalog = tasks::vision_catalog();
#ifdef VISION_CONSUMER_MODELS_VISION
  {
    namespace ex = jyppx::liuding::models::extended;
    ex::RtDetr model(
        ex::RtDetrOptions{.backbone = ex::RtDetrBackbone::resnet18_vd,
                          .num_classes = 3,
                          .profile = ex::RtDetrProfile::r18_coco72,
                          .max_encoder_elements = 67108864});
    if (!model->named_parameters().contains(
            "model.decoder2.self_attention.packed.in_proj_weight") ||
        !model->named_parameters().contains(
            "model.backbone.stem.0.norm.weight"))
      throw std::runtime_error("installed R18 COCO profile topology mismatch");
  }
#endif
#if defined(VISION_CONSUMER_MODELS) || defined(VISION_CONSUMER_MODELS_YOLO) || \
    defined(VISION_CONSUMER_MODELS_RCNN) ||                                    \
    defined(VISION_CONSUMER_MODELS_VISION)
  if (catalog.empty())
    throw std::runtime_error("installed vision model catalog is empty");
#else
  if (!catalog.empty())
    throw std::runtime_error("disabled model packs leaked into the catalog");
#endif
  auto recipe = tasks::load_recipe(
      std::filesystem::path(VISION_INSTALLED_RECIPES) / "yolov8-detect.json");
  auto roundtrip = tasks::parse_recipe(tasks::recipe_json(recipe),
                                       std::filesystem::current_path());
  if (tasks::recipe_identity(recipe) != tasks::recipe_identity(roundtrip))
    throw std::runtime_error("installed recipe roundtrip mismatch");
  {
    auto jpeg = recipe;
    jpeg.jpeg_backend =
        jyppx::liuding::data::image::JpegDecodeBackend::libjpeg_turbo;
    if (jyppx::liuding::data::image::jpeg_decode_backend_available(
            jpeg.jpeg_backend)) {
      const auto restored = tasks::parse_recipe(
          tasks::recipe_json(jpeg), std::filesystem::current_path());
      if (restored.jpeg_backend != jpeg.jpeg_backend ||
          tasks::recipe_identity(jpeg) != tasks::recipe_identity(restored))
        throw std::runtime_error("installed JPEG backend recipe mismatch");
    }
  }
  {
    auto deferred = recipe;
    deferred.data.numeric_on_consumer = true;
    deferred.non_blocking_transfer = true;
    const auto restored = tasks::parse_recipe(tasks::recipe_json(deferred),
                                              std::filesystem::current_path());
    if (!restored.data.numeric_on_consumer || !restored.non_blocking_transfer ||
        tasks::recipe_identity(restored) != tasks::recipe_identity(deferred))
      throw std::runtime_error("installed deferred numeric recipe mismatch");
  }
  recipe.training.limits.max_input_bytes = 600ULL << 20;
  recipe.optimizer.weight_decay_overrides = {{"model.example.weight", .0001}};
  roundtrip = tasks::parse_recipe(tasks::recipe_json(recipe),
                                  std::filesystem::current_path());
  if (roundtrip.training.limits.max_input_bytes != (600ULL << 20) ||
      roundtrip.optimizer.weight_decay_overrides.size() != 1 ||
      tasks::recipe_identity(recipe) != tasks::recipe_identity(roundtrip))
    throw std::runtime_error("installed annotation limits roundtrip mismatch");
  recipe.optimizer.weight_decay_overrides.clear();
  {
    auto yolo = recipe;
    yolo.model.architecture = "yolo26n";
    yolo.validation = yolo.training;
    yolo.validation->format = tasks::DetectionDatasetFormat::coco;
    yolo.full_validation_metrics = true;
    yolo.yolo_detection_validation = true;
    const auto restored = tasks::parse_recipe(tasks::recipe_json(yolo),
                                              std::filesystem::current_path());
    if (!restored.yolo_detection_validation ||
        tasks::recipe_identity(restored) != tasks::recipe_identity(yolo))
      throw std::runtime_error("installed YOLO batched validation mismatch");
  }
  {
    auto rtdetr = recipe;
    rtdetr.schema_version = 2;
    rtdetr.extension.activation_recomputation = true;
    rtdetr.model.architecture = "rtdetr_resnet18_vd_coco72";
    rtdetr.data = {};
    rtdetr.data.rtdetr.enabled = true;
    rtdetr.drop_last_training_batch = true;
    rtdetr.evaluation.clip_boxes = rtdetr.prediction.clip_boxes = false;
    rtdetr.evaluation.confidence = 0;
    rtdetr.evaluation.multi_label = true;
    rtdetr.rtdetr_inference_validation = true;
    rtdetr.save_best_checkpoint = false;
    rtdetr.ema_update_rule =
        tasks::ModelEmaUpdateRule::multiply_add_floating_only;
    rtdetr.rtdetr_training_sizes = {480, 512, 544, 576, 608, 640, 640,
                                    640, 672, 704, 736, 768, 800};
    const auto restored = tasks::parse_recipe(tasks::recipe_json(rtdetr),
                                              std::filesystem::current_path());
    if (!restored.extension.activation_recomputation ||
        !restored.data.rtdetr.enabled || !restored.drop_last_training_batch ||
        !restored.rtdetr_inference_validation ||
        restored.save_best_checkpoint ||
        restored.ema_update_rule != rtdetr.ema_update_rule ||
        restored.evaluation.clip_boxes || restored.prediction.clip_boxes ||
        restored.rtdetr_training_sizes != rtdetr.rtdetr_training_sizes ||
        tasks::recipe_identity(restored) != tasks::recipe_identity(rtdetr))
      throw std::runtime_error(
          "installed RT-DETR data/multiscale profile mismatch");
  }
  {
    auto accumulation_recipe = recipe;
    accumulation_recipe.accumulation_tail =
        jyppx::liuding::training::AccumulationTailPolicy::carry;
    accumulation_recipe.accumulation_reduction =
        jyppx::liuding::training::AccumulationReduction::sum;
    const auto restored =
        tasks::parse_recipe(tasks::recipe_json(accumulation_recipe),
                            std::filesystem::current_path());
    if (restored.accumulation_tail != accumulation_recipe.accumulation_tail ||
        restored.accumulation_reduction !=
            accumulation_recipe.accumulation_reduction ||
        tasks::recipe_identity(restored) !=
            tasks::recipe_identity(accumulation_recipe))
      throw std::runtime_error(
          "installed gradient accumulation roundtrip mismatch");
  }
  auto criterion_recipe = recipe;
  criterion_recipe.model.architecture = "yolo26n";
  criterion_recipe.yolo26_loss =
      tasks::Yolo26LossRecipe{.box_gain = 5.62767,
                              .class_gain = .56099,
                              .dfl_gain = 9.03871,
                              .one_to_one_topk = 8,
                              .fixed_branch_gains = true};
  criterion_recipe.yolo26_loss->max_assignment_pairs = 16777216;
  criterion_recipe.yolo26_loss->candidate_side_policy =
      tasks::YoloCandidateSidePolicy::first_stride_threshold;
  const auto criterion_roundtrip = tasks::parse_recipe(
      tasks::recipe_json(criterion_recipe), std::filesystem::current_path());
  if (!criterion_roundtrip.yolo26_loss ||
      criterion_roundtrip.yolo26_loss->one_to_one_topk != 8 ||
      criterion_roundtrip.yolo26_loss->max_assignment_pairs != 16777216 ||
      criterion_roundtrip.yolo26_loss->candidate_side_policy !=
          tasks::YoloCandidateSidePolicy::first_stride_threshold ||
      tasks::recipe_identity(criterion_recipe) !=
          tasks::recipe_identity(criterion_roundtrip))
    throw std::runtime_error("installed YOLO26 criterion roundtrip mismatch");
#ifdef VISION_CONSUMER_MODELS_YOLO
  {
    tasks::RecipeSpec pose_recipe;
    pose_recipe.training.source = recipe.training.source;
    pose_recipe.schema_version = 2;
    pose_recipe.model.architecture = "yolo26n";
    pose_recipe.model.task = tasks::TaskKind::pose;
    pose_recipe.model.num_classes = 1;
    pose_recipe.model.capture_pose_flow = true;
    const auto restored = tasks::parse_recipe(tasks::recipe_json(pose_recipe),
                                              std::filesystem::current_path());
    if (!restored.model.capture_pose_flow ||
        tasks::recipe_identity(restored) != tasks::recipe_identity(pose_recipe))
      throw std::runtime_error("installed pose flow recipe mismatch");
    for (bool gpu : {false, true}) {
      if (gpu && !jyppx::liuding::cuda_is_available()) continue;
      const torch::Device device(gpu ? torch::kCUDA : torch::kCPU);
#if defined(USE_ROCM) && TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR == 14
      std::optional<c10::cuda::CUDAStream> stream;
      std::unique_ptr<c10::cuda::CUDAStreamGuard> stream_guard;
      if (gpu) {
        c10::cuda::getCurrentCUDAStream().synchronize();
        stream = c10::cuda::getStreamFromPool();
        stream_guard = std::make_unique<c10::cuda::CUDAStreamGuard>(*stream);
      }
#endif
      torch::manual_seed(202612011);
      auto binding = tasks::bind_task(restored);
      binding.model->state().to(device);
      auto model =
          std::dynamic_pointer_cast<jyppx::liuding::models::yolo::ModelImpl>(
              binding.model->state().shared_module());
      if (!model || !model->options().capture_pose_flow)
        throw std::runtime_error("installed pose flow model mismatch");
      model->train();
      const auto tf32 = at::globalContext().allowTF32CuBLAS();
      at::globalContext().setAllowTF32CuBLAS(false);
      auto input = torch::linspace(-1., 1., 34)
                       .view({17, 2})
                       .to(device)
                       .requires_grad_(true);
      model->pose_log_probability(input).sum().backward();
      if (!input.grad().defined() ||
          !torch::isfinite(input.grad()).all().item<bool>())
        throw std::runtime_error("installed pose flow input gradient");
      for (const auto& item : model->named_parameters())
        if (item.key().find("flow_model.") != std::string::npos &&
            (!item.value().grad().defined() ||
             !torch::isfinite(item.value().grad()).all().item<bool>()))
          throw std::runtime_error("installed pose flow parameter gradient");
#if defined(USE_ROCM) && TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR == 14
      if (gpu) {
        stream->synchronize();
        if (model->pose_flow_graph_replays() != 1)
          throw std::runtime_error("installed pose flow graph did not replay");
      }
#endif
      at::globalContext().setAllowTF32CuBLAS(tf32);
    }
  }
  {
    const auto threshold_binding = tasks::bind_task(criterion_roundtrip);
    if (threshold_binding.yolo.detection.assignment_small_side_threshold != 8.)
      throw std::runtime_error(
          "installed YOLO26 candidate policy binding mismatch");
  }
  {
    auto query_recipe = criterion_roundtrip;
    query_recipe.schema_version = 2;
    query_recipe.model.scale_yolo_attention_queries = true;
    const auto restored = tasks::parse_recipe(tasks::recipe_json(query_recipe),
                                              std::filesystem::current_path());
    auto binding = tasks::bind_task(restored);
    auto model =
        std::dynamic_pointer_cast<jyppx::liuding::models::yolo::ModelImpl>(
            binding.model->state().shared_module());
    if (!model || !model->options().scale_attention_queries ||
        !binding.capability.revision.starts_with("native-yolo-graph/v5/") ||
        tasks::recipe_identity(restored) !=
            tasks::recipe_identity(query_recipe))
      throw std::runtime_error("installed YOLO query scaling policy mismatch");
    model->train();
    auto output = model->forward(torch::randn({2, 3, 32, 32}));
    output[0].square().mean().backward();
    const auto weight = model->named_parameters()["model.0.conv.weight"];
    if (!weight.grad().defined() ||
        !torch::isfinite(weight.grad()).all().item<bool>())
      throw std::runtime_error(
          "installed YOLO query scaling backward mismatch");
  }
#endif
  tasks::TrainRequest measured;
  measured.phase_observer = [](std::string_view) {};
  measured.event_observer = [](const jyppx::liuding::training::CallbackEvent&) {
  };
  if (std::string_view(jyppx::liuding::version()) !=
      jyppx::liuding::build_info().framework_version)
    throw std::runtime_error("installed library and header version mismatch");
#ifdef VISION_CONSUMER_ONNX_RUNTIME
  try {
    jyppx::liuding::onnx_runtime::TypedSession session(
        {}, {.hex = std::string(64, '0')});
    throw std::runtime_error("empty typed session model was accepted");
  } catch (const jyppx::liuding::ResourceExhausted&) {
  }
#endif
#if defined(VISION_CONSUMER_MODELS_YOLO) && \
    defined(VISION_CONSUMER_ONNX_EXPORT) && \
    defined(VISION_CONSUMER_ONNX_RUNTIME)
  // One independent path check for installed fusion/export/runtime contracts;
  // it does not qualify upstream architecture, task accuracy or other devices.
  recipe.model.num_classes = 2;
  recipe.data.num_classes = 2;
  recipe.data.letterbox.canvas = {64, 64};
  recipe.epochs = 1;
  recipe.data.augmentation.multi_source.total_epochs = 1;
  recipe.data.augmentation.multi_source.close_epochs = 0;
  torch::manual_seed(9);
  auto binding = tasks::bind_task(recipe);
  binding.model->state().eval();
  const auto directory =
      std::filesystem::current_path() /
      ("bundle-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  temporary_exports.push_back(directory);
  tasks::VisionExportOptions profile;
  profile.fuse = true;
  static_cast<void>(tasks::export_vision(binding, recipe, directory, profile));
  std::ifstream file(directory / "model.onnx",
                     std::ios::binary | std::ios::ate);
  auto count = file.tellg();
  if (count < 1 || count > (64 << 20))
    throw std::runtime_error("installed export model size mismatch");
  std::vector<std::byte> bytes(static_cast<std::size_t>(count));
  file.seekg(0);
  file.read(reinterpret_cast<char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
  if (!file) throw std::runtime_error("installed export model read failed");
  file.close();
  jyppx::liuding::onnx_runtime::TypedSession session(
      bytes, {.hex = jyppx::liuding::sha256_hex(bytes)});
  torch::NoGradGuard guard;
  auto input = torch::rand({1, 3, 64, 64});
  const std::vector<std::int64_t> shape{1, 3, 64, 64};
  const std::array<jyppx::liuding::onnx_runtime::TypedTensorInput, 1> inputs{
      {{"images",
        std::span<const float>(input.const_data_ptr<float>(), input.numel()),
        shape}}};
  auto actual = session.run(inputs);
  auto expected = tasks::raw_tensors(
      binding.model->invoke(jyppx::liuding::nn::Invocation{{input}, {}}).value);
  if (actual.size() != expected.size())
    throw std::runtime_error("installed ONNX output count mismatch");
  double maximum = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    auto& data = std::get<std::vector<float>>(actual[i].values);
    auto tensor =
        torch::from_blob(data.data(), actual[i].shape, torch::kFloat32);
    if (tensor.sizes() != expected[i].sizes() ||
        !torch::allclose(tensor, expected[i], 1e-4, 1e-3))
      throw std::runtime_error("installed fused ONNX/native numeric mismatch");
    maximum =
        (std::max)(maximum, (tensor - expected[i]).abs().max().item<double>());
  }
  std::cout << "installed fused ONNX/native maximum absolute error: " << maximum
            << '\n';
#endif
#if defined(VISION_CONSUMER_MODELS_RCNN) && \
    defined(VISION_CONSUMER_ONNX_EXPORT) && \
    defined(VISION_CONSUMER_ONNX_RUNTIME)
  {
    auto rcnn_recipe = tasks::load_recipe(
        std::filesystem::path(VISION_INSTALLED_RECIPES) / "faster-rcnn.json");
    rcnn_recipe.model.num_classes = 2;
    rcnn_recipe.data.num_classes = 2;
    rcnn_recipe.data.letterbox.canvas = {64, 64};
    rcnn_recipe.epochs = 1;
    rcnn_recipe.data.augmentation.multi_source.total_epochs = 1;
    rcnn_recipe.data.augmentation.multi_source.close_epochs = 0;
    torch::manual_seed(19);
    auto rcnn_binding = tasks::bind_task(rcnn_recipe);
    rcnn_binding.model->state().eval();
    const auto directory =
        std::filesystem::current_path() /
        ("rcnn-bundle-" +
         std::to_string(
             std::chrono::steady_clock::now().time_since_epoch().count()));
    temporary_exports.push_back(directory);
    tasks::VisionExportOptions rcnn_profile;
    rcnn_profile.rcnn_proposals = 16;
    static_cast<void>(tasks::export_vision(rcnn_binding, rcnn_recipe, directory,
                                           rcnn_profile));
    std::ifstream file(directory / "model.onnx",
                       std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    if (size < 1 || size > (256 << 20))
      throw std::runtime_error("installed RCNN export model size mismatch");
    std::vector<std::byte> bytes(static_cast<std::size_t>(size));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    if (!file) throw std::runtime_error("installed RCNN export read failed");
    file.close();
    jyppx::liuding::onnx_runtime::TypedSession session(
        bytes, {.hex = jyppx::liuding::sha256_hex(bytes)});
    torch::NoGradGuard no_grad;
    auto input = torch::rand({1, 3, 64, 64});
    const std::vector<std::int64_t> shape{1, 3, 64, 64};
    const std::array<jyppx::liuding::onnx_runtime::TypedTensorInput, 1> inputs{
        {{"images",
          std::span<const float>(input.const_data_ptr<float>(), input.numel()),
          shape}}};
    auto actual = session.run(inputs);
    if (actual.size() != 4)
      throw std::runtime_error("installed RCNN ONNX output count mismatch");
    auto detector =
        std::dynamic_pointer_cast<jyppx::liuding::models::rcnn::FasterRcnnImpl>(
            rcnn_binding.model->state().shared_module());
    if (!detector)
      throw std::runtime_error("installed RCNN binding type mismatch");
    auto native = detector->forward(input);
    const auto count =
        (std::min)(rcnn_profile.rcnn_proposals, native.proposals.size(0));
    auto& markers = std::get<std::vector<std::int64_t>>(actual[3].values);
    if (markers.size() != 16)
      throw std::runtime_error("installed RCNN valid-row shape mismatch");
    for (std::size_t i = 0; i < markers.size(); ++i)
      if (markers[i] != (static_cast<std::int64_t>(i) < count ? 1 : 0))
        throw std::runtime_error("installed RCNN valid-row identity mismatch");
    const std::array<torch::Tensor, 3> expected{
        native.proposals, native.class_logits, native.box_deltas};
    double maximum = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
      auto& data = std::get<std::vector<float>>(actual[i].values);
      auto tensor =
          torch::from_blob(data.data(), actual[i].shape, torch::kFloat32)
              .slice(0, 0, count);
      auto reference = expected[i].slice(0, 0, count);
      const auto error =
          count ? (tensor - reference).abs().max().item<double>() : 0.;
      if (tensor.sizes() != reference.sizes() ||
          !torch::allclose(tensor, reference, 1e-4, 1e-3))
        throw std::runtime_error(
            "installed RCNN ONNX/native numeric mismatch: output " +
            std::to_string(i) + ", max error " + std::to_string(error));
      maximum = (std::max)(maximum, error);
    }
    std::cout << "installed RCNN ONNX/native maximum absolute error: "
              << maximum << '\n';
  }
#endif
  // Successful probes need no retained export payload. Failed probes exit
  // through the handler below and keep their bundles for diagnosis.
  for (const auto& directory : temporary_exports) {
    if (directory.parent_path() != std::filesystem::current_path())
      throw std::runtime_error("installed export cleanup path mismatch");
    std::filesystem::remove_all(directory);
    if (std::filesystem::exists(directory))
      throw std::runtime_error("installed export cleanup left a bundle");
  }
  std::cout
      << "installed vision headers/catalog/recipe/preview metadata passed: "
      << catalog.size() << '\n';
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}

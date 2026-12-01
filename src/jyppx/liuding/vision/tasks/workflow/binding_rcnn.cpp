// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include "binding_backends.hpp"

#include <jyppx/liuding/vision/models/rcnn/faster_rcnn.hpp>
#include <jyppx/liuding/vision/models/rcnn/mask_rcnn.hpp>
#include <jyppx/liuding/vision/tasks/data/targets.hpp>
#include <jyppx/liuding/vision/tasks/faster_rcnn.hpp>
#include <jyppx/liuding/vision/tasks/mask_rcnn.hpp>
#include <jyppx/liuding/vision/tasks/workflow/binding.hpp>
namespace jyppx::liuding::vision::tasks {
namespace detail {
void catalog_rcnn(std::vector<CapabilityRecord>& entries) {
  entries.push_back({.architecture = "faster_rcnn_resnet50_fpn",
                     .revision = "native-resnet50-fpn-rpn-roialign/v1",
                     .variant = "p5",
                     .component = "models_rcnn"});
  entries.push_back({.architecture = "mask_rcnn_resnet50_fpn",
                     .revision = "native-resnet50-fpn-mask-rcnn/v1",
                     .task = TaskKind::instance_segment,
                     .variant = "p5",
                     .component = "models_rcnn",
                     .output_contract = "native_mask_rcnn/v1"});
}
void bind_rcnn(const RecipeSpec& r, TaskBinding& b,
               const YoloDataOptions& data) {
  if (b.capability.component != "models_rcnn") return;
  if (r.model.architecture == "mask_rcnn_resnet50_fpn") {
    models::rcnn::MaskRcnnOptions o;
    o.detector.num_classes = r.model.num_classes;
    auto model = models::rcnn::MaskRcnn(o);
    b.model = std::make_shared<nn::ModelAdapter>(models::rcnn::adapt(model));
    b.image_mapper = make_rcnn_image_mapper(data);
    b.yolo.task = TaskKind::instance_segment;
    b.yolo.detection.num_classes = r.model.num_classes;
    b.target_mapper = make_task_target_mapper(b.yolo, data);
    b.step =
        make_mask_rcnn_step({.detector = {.num_classes = r.model.num_classes,
                                          .class_weights = r.class_weights}});
    b.decode = [model = model.ptr()](const c10::IValue& value,
                                     std::array<std::int64_t, 2>,
                                     const ResultOptions& options) {
      torch::NoGradGuard guard;
      const auto raw = raw_tensors(value);
      if (raw.size() != 16)
        throw InvalidArgument("Mask R-CNN decode requires sixteen raw tensors");
      auto results =
          decode_faster_rcnn_results(std::span(raw).first(9), options);
      std::vector<Tensor> features(raw.begin() + 12, raw.end());
      const auto tensor_options = features[0].options();
      for (std::size_t i = 0; i < results.size(); ++i) {
        auto& result = results[i];
        const auto count = result.boxes.size(0);
        auto rois = torch::cat(
            {torch::full({count, 1}, static_cast<double>(i), tensor_options),
             result.boxes.to(tensor_options)},
            1);
        auto logits = model->forward_masks(features, rois);
        auto rows = torch::arange(count, tensor_options.dtype(torch::kInt64));
        auto labels = result.classes.to(rows.options()) + 1;
        auto probabilities =
            logits.index({rows, labels}).unsqueeze(1).sigmoid();
        result.masks = paste_mask_rcnn_masks(
            probabilities, result.boxes,
            {result.extent.height, result.extent.width}, options);
        result.task = TaskKind::instance_segment;
        result.decode_revision = "native-mask-rcnn-result/v1";
      }
      return results;
    };
  } else {
    models::rcnn::FasterRcnnOptions o;
    o.num_classes = r.model.num_classes;
    b.model = std::make_shared<nn::ModelAdapter>(
        models::rcnn::create_faster_rcnn_resnet50_fpn(o));
    b.image_mapper = make_rcnn_image_mapper(data);
    b.step = make_faster_rcnn_step(
        {.num_classes = r.model.num_classes, .class_weights = r.class_weights});
    b.decode = [](const c10::IValue& x, std::array<std::int64_t, 2>,
                  const ResultOptions& p) {
      return decode_faster_rcnn_results(raw_tensors(x), p);
    };
  }
}
}  // namespace detail
}  // namespace jyppx::liuding::vision::tasks

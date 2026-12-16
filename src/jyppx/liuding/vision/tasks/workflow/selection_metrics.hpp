// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#ifndef JYPPX_LIUDING_VISION_TASKS_WORKFLOW_SELECTION_METRICS_HPP
#define JYPPX_LIUDING_VISION_TASKS_WORKFLOW_SELECTION_METRICS_HPP

#include <jyppx/liuding/vision/tasks/workflow/recipe.hpp>

#include <string_view>

namespace jyppx::liuding::vision::tasks::detail {
struct SelectionDirection {
  std::string_view metric;
  bool maximize;
};

inline bool has_validation_split(const RecipeSpec& recipe) {
  if (!recipe.extension.training_manifest.empty())
    return !recipe.extension.validation_manifest.empty();
  if (recipe.model.task == TaskKind::classify)
    return !recipe.classification_validation_root.empty();
  return recipe.validation.has_value();
}

inline bool is_reid_placeholder_loss(const RecipeSpec& recipe,
                                     std::string_view metric) {
  return recipe.model.task == TaskKind::reid && metric == "validation.loss";
}

inline bool recommended_selection_maximize(std::string_view metric) {
  return metric != "validation.loss" && metric != "validation.rmse" &&
         metric != "validation.mae" && metric != "validation.absrel";
}

inline SelectionDirection resolve_selection_direction(const RecipeSpec& recipe) {
  if (recipe.selection_metric != "auto")
    return {recipe.selection_metric, recipe.selection_maximize};
  std::string_view metric = "validation.loss";
  if (recipe.full_validation_metrics) {
    switch (recipe.model.task) {
      case TaskKind::classify: metric = "validation.top1"; break;
      case TaskKind::semantic_segment: metric = "validation.miou"; break;
      case TaskKind::depth: metric = "validation.rmse"; break;
      case TaskKind::reid: metric = "validation.rank1"; break;
      case TaskKind::pretrain_simmim: break;
      default: metric = "validation.map"; break;
    }
  }
  return {metric, recommended_selection_maximize(metric)};
}

inline bool selection_metric_available(const RecipeSpec& recipe,
                                       std::string_view metric) {
  if (metric == "validation.loss")
    return !recipe.rtdetr_inference_validation &&
           !is_reid_placeholder_loss(recipe, metric);
  switch (recipe.model.task) {
    case TaskKind::detect:
    case TaskKind::instance_segment:
    case TaskKind::pose:
    case TaskKind::obb:
      return metric == "validation.map" || metric == "validation.ap50";
    case TaskKind::classify:
      return metric == "validation.top1" || metric == "validation.top5";
    case TaskKind::classify_multilabel:
      return metric == "validation.map" || metric == "validation.macro_f1" ||
             metric == "validation.micro_f1";
    case TaskKind::semantic_segment:
      return metric == "validation.miou" ||
             metric == "validation.pixel_accuracy";
    case TaskKind::depth:
      return metric == "validation.mae" || metric == "validation.rmse" ||
             (!recipe.extension.relative_inverse_depth &&
              (metric == "validation.absrel" || metric == "validation.delta1"));
    case TaskKind::reid:
      return metric == "validation.map" || metric == "validation.rank1";
    case TaskKind::pretrain_simmim:
      return false;
  }
  return false;
}
}  // namespace jyppx::liuding::vision::tasks::detail
#endif

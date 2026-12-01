// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0 (the "License");

#include <jyppx/liuding/core/runtime.hpp>
#include <jyppx/liuding/models/models.hpp>

#include <torch/optim.h>

#include <c10/core/InferenceMode.h>
#include <exception>
#include <iostream>
#include <string>

namespace {
void Require(bool condition, const char* operation) {
  if (!condition) throw std::runtime_error(operation);
}
}  // namespace

int main() {
  try {
    jyppx::liuding::initialize_runtime();
    const auto entries = jyppx::liuding::models::list_models();
    Require(entries.size() == 34U, "installed-model-catalog");
    {
      using namespace jyppx::liuding::models;
      ImagePreprocessSpec spec;
      spec.input_size = {224, 224};
      spec.resize = PreprocessResize::shortest_edge_center_crop;
      spec.resize_shorter_side = 256;
      const auto geometry = resolve_image_preprocess_geometry(spec, {300, 500});
      Require(geometry.resized_size[0] == 256 &&
                  geometry.resized_size[1] == 426 && geometry.crop_top == 16 &&
                  geometry.crop_left == 101,
              "installed-weight-preprocess-geometry");
      const auto candidate = available_weights("resnet18").front();
      Require(!candidate.input_spec, "installed-no-inferred-weight-recipe");
      bool missing = false;
      try {
        static_cast<void>(weight_input_spec(candidate));
      } catch (const jyppx::liuding::NotReady&) {
        missing = true;
      }
      Require(missing, "installed-missing-weight-recipe-error");
      Require(DinoV2Options{}.position_antialias,
              "installed-dinov2-timm-position-default");
      Require(!DinoV2Options{}.attention_recomputation,
              "installed-dinov2-attention-recomputation-default-off");
      Require(!EfficientNetV2Options{}.activation_recomputation,
              "installed-efficientnet-recomputation-default-off");
      auto efficientnet = tf_efficientnetv2_s(
          {.num_classes = 3, .activation_recomputation = true});
      Require(efficientnet->options().activation_recomputation,
              "installed-efficientnet-recomputation-option");
      efficientnet->train();
      efficientnet->forward(torch::randn({2, 3, 32, 32}))
          .square()
          .mean()
          .backward();
      const auto weight = efficientnet->named_parameters()["classifier.weight"];
      Require(weight.grad().defined() &&
                  torch::isfinite(weight.grad()).all().item<bool>(),
              "installed-efficientnet-recomputation-gradient");
      const auto before = weight.detach().clone();
      torch::optim::SGD optimizer(efficientnet->parameters(),
                                  torch::optim::SGDOptions(.001));
      optimizer.step();
      Require(!torch::equal(before, weight),
              "installed-efficientnet-recomputation-update");
    }
    {
      using namespace jyppx::liuding::models;
      auto model = create_model("resnet18", {.resnet = {.num_classes = 0}});
      model.state().eval();
      const auto original = model.state().shared_module();
      const auto info = classifier_info(model);
      Require(info.embedding_features == 512 && info.num_classes == 0 &&
                  info.parameter_prefix == "fc",
              "installed-headless-classifier-info");
      reset_classifier(model, 3);
      Require(classifier_info(model).num_classes == 3 &&
                  model.state().shared_module() == original,
              "installed-reset-classifier-info");
      torch::NoGradGuard no_grad;
      const auto images = torch::zeros({1, 3, 35, 67});
      Require(
          model.invoke({.positional = {images}}).value.toTensor().size(1) == 3,
          "installed-reset-classifier-schema");
      reset_classifier(model, 0);
      Require(model.invoke({.positional = {images}}).value.toTensor().size(1) ==
                  512,
              "installed-remove-classifier-schema");
    }
    {
      using namespace jyppx::liuding::models;
      std::size_t feature_count = 0;
      for (const auto& entry : entries)
        if (!entry.features.empty()) ++feature_count;
      Require(feature_count == 33U, "installed-visual-feature-catalog");
      auto features = create_feature_extractor("resnet18", {}, {3, 0});
      features.state().eval();
      torch::NoGradGuard no_grad;
      const auto outputs =
          features.invoke({.positional = {torch::zeros({1, 3, 35, 67})}})
              .value.toTuple();
      Require(outputs->elements()[0].toTensor().sizes() ==
                      torch::IntArrayRef({1, 512, 2, 3}) &&
                  outputs->elements()[1].toTensor().sizes() ==
                      torch::IntArrayRef({1, 64, 9, 17}),
              "installed-resnet-features-and-order");
    }
    {
      using namespace jyppx::liuding::models;
      ModelOptions options;
      options.mobile.width_multiplier = 0.37;
      options.mobile.input_channels = 1;
      const auto spec = model_feature_spec("mobilenet_v3_small", options);
      Require(spec.outputs[0].channels == 192,
              "installed-configured-feature-spec");
      auto features = create_feature_extractor("mobilenet_v3_small", options);
      features.state().eval();
      torch::NoGradGuard no_grad;
      const auto outputs =
          features.invoke({.positional = {torch::zeros({1, 1, 35, 67})}})
              .value.toTuple();
      Require(outputs->elements()[0].toTensor().sizes() ==
                  torch::IntArrayRef({1, 192, 2, 3}),
              "installed-configured-mobile-features");
      const auto fixed = model_feature_spec("vit_tiny_patch16_224");
      options.vit.dynamic_image_size = true;
      const auto dynamic = model_feature_spec("vit_tiny_patch16_224", options);
      Require(
          fixed.input.fixed_size[0] == 224 && dynamic.input.fixed_size[0] == 0,
          "installed-configured-spatial-spec");
    }
    {
      const auto info = jyppx::liuding::models::model_info("dinov3_vits16");
      Require(info.features.size() == 4 && info.features[3].prefix_tokens == 5,
              "installed-feature-metadata");
      auto features = jyppx::liuding::models::create_feature_extractor(
          "dinov3_vits16", {}, {0, 2});
      features.state().eval();
      torch::NoGradGuard no_grad;
      const auto outputs =
          features.invoke({.positional = {torch::zeros({2, 3, 35, 50})}})
              .value.toTuple();
      Require(outputs->elements()[0].toTensor().sizes() ==
                      torch::IntArrayRef({2, 384}) &&
                  outputs->elements()[1].toTensor().sizes() ==
                      torch::IntArrayRef({2, 384, 2, 3}),
              "installed-selected-features");
    }
    for (const auto* name : {"vit_small_patch14_dinov2", "dinov3_vits16"}) {
      using namespace jyppx::liuding::models;
      auto model = create_model(name);
      model.state().eval();
      const DinoIntermediateOptions selection{.block_indices = {8, 2},
                                              .out_indices = {0, 2}};
      const auto spec = model_intermediate_feature_spec(model, selection);
      auto extractor = create_intermediate_feature_extractor(model, selection);
      Require(
          extractor.state().shared_module() == model.state().shared_module() &&
              !extractor.state().is_training() && spec.outputs.size() == 4U &&
              spec.outputs[0].name == "block_8_cls" &&
              spec.outputs[3].name == "block_2_patch_grid",
          "installed-shared-dino-intermediate-metadata");
      const auto v2 = std::string(name) == "vit_small_patch14_dinov2";
      torch::NoGradGuard no_grad;
      const auto outputs =
          extractor
              .invoke({.positional = {torch::zeros(
                           {1, 3, v2 ? 28 : 35, v2 ? 42 : 50})}})
              .value.toTuple();
      Require(outputs->elements().size() == 4U &&
                  outputs->elements()[0].toTensor().sizes() ==
                      torch::IntArrayRef({1, 384}) &&
                  outputs->elements()[1].toTensor().sizes() ==
                      torch::IntArrayRef({1, 384, 2, 3}) &&
                  outputs->elements()[3].toTensor().sizes() ==
                      torch::IntArrayRef({1, 384, 2, 3}),
              "installed-dino-intermediate-forward");
    }
    for (const auto* name : {"convnext_tiny", "convnext_small"}) {
      auto convnext = jyppx::liuding::models::create_model(
          name, {.convnext = {.num_classes = 4}});
      convnext.state().eval();
      Require(convnext.invoke({.positional = {torch::zeros({1, 3, 32, 32})},
                               .keyword = {}})
                      .value.toTensor()
                      .sizes() == torch::IntArrayRef({1, 4}),
              "installed-convnext-adapter");
    }
    for (const auto* name : {"vit_tiny_patch16_224", "vit_small_patch16_224",
                             "vit_base_patch16_224"}) {
      auto vit = jyppx::liuding::models::create_model(
          name, {.vit = {.num_classes = 4, .dynamic_image_size = true}});
      vit.state().eval();
      Require(vit.invoke({.positional = {torch::zeros({1, 3, 16, 32})},
                          .keyword = {}})
                      .value.toTensor()
                      .sizes() == torch::IntArrayRef({1, 4}),
              "installed-vit-adapter");
    }
    auto swin = jyppx::liuding::models::create_model(
        "swin_tiny_patch4_window7_224",
        {.swin = {.num_classes = 4, .dynamic_image_size = true}});
    swin.state().eval();
    Require(swin.invoke({.positional = {torch::zeros({1, 3, 32, 32})},
                         .keyword = {}})
                    .value.toTensor()
                    .sizes() == torch::IntArrayRef({1, 4}),
            "installed-swin-adapter");
    {
      c10::InferenceMode inference;
      swin.invoke({.positional = {torch::zeros({1, 3, 56, 84})}});
    }
    swin.state().train();
    torch::optim::SGD swin_optimizer(swin.state().parameters(),
                                     torch::optim::SGDOptions(.001));
    const auto swin_before =
        swin.state().named_parameters()["head.fc.weight"].clone();
    swin.invoke({.positional = {torch::ones({2, 3, 64, 96})}})
        .value.toTensor()
        .square()
        .mean()
        .backward();
    const auto swin_gradient =
        swin.state().named_parameters()["head.fc.weight"].grad();
    Require(swin_gradient.defined() &&
                torch::isfinite(swin_gradient).all().item<bool>(),
            "installed-swin-inference-warm-training-gradient");
    swin_optimizer.step();
    Require(!torch::equal(swin_before,
                          swin.state().named_parameters()["head.fc.weight"]),
            "installed-swin-inference-warm-training-update");

    auto dense = jyppx::liuding::models::create_model(
        "densenet121", {.densenet = {.num_classes = 4}});
    auto efficient_b0 = jyppx::liuding::models::create_model(
        "efficientnet_b0", {.efficientnet = {.num_classes = 4}});
    auto efficient_b2 = jyppx::liuding::models::create_model(
        "efficientnet_b2", {.efficientnet = {.num_classes = 4}});
    auto efficient_v2 = jyppx::liuding::models::create_model(
        "tf_efficientnetv2_s", {.efficientnet_v2 = {.num_classes = 4}});
    auto resnet = jyppx::liuding::models::create_model(
        "resnet18", {.resnet = {.num_classes = 4}});
    auto resnet34 = jyppx::liuding::models::create_model(
        "resnet34", {.resnet = {.num_classes = 4}});
    auto resnet101 = jyppx::liuding::models::create_model(
        "resnet101", {.resnet = {.num_classes = 4}});
    auto resnext = jyppx::liuding::models::create_model(
        "resnext50_32x4d", {.resnet = {.num_classes = 4}});
    auto mobile_v2 = jyppx::liuding::models::create_model(
        "mobilenetv2_100", {.mobile_v2 = {.num_classes = 4}});
    auto mobile = jyppx::liuding::models::create_model(
        "mobilenet_v3_small", {.mobile = {.num_classes = 4}});
    auto encoder = jyppx::liuding::models::create_model(
        "transformer_encoder", {.transformer = {.model_dimension = 16,
                                                .attention_heads = 4,
                                                .feedforward_dimension = 32,
                                                .layers = 1,
                                                .dropout = 0.0}});
    auto dino =
        jyppx::liuding::models::create_model("vit_small_patch14_dinov2");
    dense.state().eval();
    efficient_b0.state().eval();
    efficient_b2.state().eval();
    efficient_v2.state().eval();
    resnet.state().eval();
    resnet34.state().eval();
    resnet101.state().eval();
    resnext.state().eval();
    mobile_v2.state().eval();
    mobile.state().eval();
    encoder.state().eval();
    dino.state().eval();
    const auto images = torch::zeros({1, 3, 64, 64});
    Require(dense.invoke({.positional = {images}, .keyword = {}})
                    .value.toTensor()
                    .sizes() == torch::IntArrayRef({1, 4}),
            "installed-densenet121-adapter");
    Require(efficient_b0.invoke({.positional = {images}, .keyword = {}})
                    .value.toTensor()
                    .sizes() == torch::IntArrayRef({1, 4}),
            "installed-efficientnet-b0-adapter");
    Require(efficient_b2.invoke({.positional = {images}, .keyword = {}})
                    .value.toTensor()
                    .sizes() == torch::IntArrayRef({1, 4}),
            "installed-efficientnet-b2-adapter");
    Require(efficient_v2.invoke({.positional = {images}, .keyword = {}})
                    .value.toTensor()
                    .sizes() == torch::IntArrayRef({1, 4}),
            "installed-tf-efficientnetv2-s-adapter");
    Require(resnet.invoke({.positional = {images}, .keyword = {}})
                    .value.toTensor()
                    .sizes() == torch::IntArrayRef({1, 4}),
            "installed-resnet-adapter");
    Require(resnet34.invoke({.positional = {images}, .keyword = {}})
                    .value.toTensor()
                    .sizes() == torch::IntArrayRef({1, 4}),
            "installed-resnet34-adapter");
    Require(resnet101.invoke({.positional = {images}, .keyword = {}})
                    .value.toTensor()
                    .sizes() == torch::IntArrayRef({1, 4}),
            "installed-resnet101-adapter");
    Require(resnext.invoke({.positional = {images}, .keyword = {}})
                    .value.toTensor()
                    .sizes() == torch::IntArrayRef({1, 4}),
            "installed-resnext50-adapter");
    Require(mobile_v2.invoke({.positional = {images}, .keyword = {}})
                    .value.toTensor()
                    .sizes() == torch::IntArrayRef({1, 4}),
            "installed-mobilenetv2-adapter");
    Require(mobile.invoke({.positional = {images}, .keyword = {}})
                    .value.toTensor()
                    .sizes() == torch::IntArrayRef({1, 4}),
            "installed-mobile-adapter");
    const auto encoded = encoder.invoke(
        {.positional = {torch::zeros({1, 3, 16})}, .keyword = {}});
    Require(encoded.value.toTensor().sizes() == torch::IntArrayRef({1, 3, 16}),
            "installed-transformer-adapter");
    const auto dino_output = dino.invoke(
        {.positional = {torch::zeros({1, 3, 14, 28})}, .keyword = {}});
    Require(
        dino_output.value.toTensor().sizes() == torch::IntArrayRef({1, 384}),
        "installed-dinov2-adapter");
    jyppx::liuding::models::ResNetOptions reference_order;
    reference_order.num_classes = 4;
    reference_order.main_path_first = true;
    auto reference_resnet = jyppx::liuding::models::resnet18(reference_order);
    reference_resnet->eval();
    Require(reference_resnet->options().main_path_first &&
                reference_resnet->forward(images).sizes() ==
                    torch::IntArrayRef({1, 4}),
            "installed-resnet-main-path-first");
    const auto weights = jyppx::liuding::models::available_weights("resnet18");
    Require(
        weights.size() == 1U &&
            weights.front().availability ==
                jyppx::liuding::models::WeightAvailability::not_provisioned &&
            !weights.front().artifact.has_value(),
        "installed-weight-provenance-status");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

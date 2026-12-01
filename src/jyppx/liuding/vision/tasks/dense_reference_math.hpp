// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#pragma once
// Independent C++ training criterion; no upstream implementation is embedded.
#include <jyppx/liuding/vision/tasks/dense_detection.hpp>

#include <torch/torch.h>

#include <limits>
namespace jyppx::liuding::vision::tasks::reference_math {
using T = torch::Tensor;
using I = std::int64_t;
T Focal(const T& x, const T& expected) {
  auto p = x.sigmoid(), pt = p * expected + (1 - p) * (1 - expected);
  auto ce = torch::nn::functional::binary_cross_entropy_with_logits(
      x, expected,
      torch::nn::functional::BinaryCrossEntropyWithLogitsFuncOptions()
          .reduction(torch::kNone));
  return ce * (1 - pt).pow(2.) * (.25 * expected + .75 * (1 - expected));
}
T Giou(const T& pred, const T& target) {
  auto p = pred.unbind(1), t = target.unbind(1);
  auto x1 = torch::maximum(p[0], t[0]), y1 = torch::maximum(p[1], t[1]);
  auto x2 = torch::minimum(p[2], t[2]), y2 = torch::minimum(p[3], t[3]);
  auto inter = torch::zeros_like(p[0]);
  auto mask = (x2 > x1) & (y2 > y1);
  inter.index_put_({mask}, (x2 - x1).index({mask}) * (y2 - y1).index({mask}));
  auto area1 = (p[2] - p[0]) * (p[3] - p[1]),
       area2 = (t[2] - t[0]) * (t[3] - t[1]);
  auto uni = area1 + area2 - inter, iou = inter / (uni + 1e-7);
  auto xc1 = torch::minimum(p[0], t[0]), yc1 = torch::minimum(p[1], t[1]);
  auto xc2 = torch::maximum(p[2], t[2]), yc2 = torch::maximum(p[3], t[3]);
  auto enclosure = (xc2 - xc1) * (yc2 - yc1);
  return (1 - (iou - (enclosure - uni) / (enclosure + 1e-7))).sum();
}
T Encode(const T& a, const T& gt) {
  auto width = a.select(1, 2) - a.select(1, 0),
       height = a.select(1, 3) - a.select(1, 1);
  auto cx = a.select(1, 0) + .5 * width, cy = a.select(1, 1) + .5 * height;
  auto gw = gt.select(1, 2) - gt.select(1, 0),
       gh = gt.select(1, 3) - gt.select(1, 1);
  auto gx = gt.select(1, 0) + .5 * gw, gy = gt.select(1, 1) + .5 * gh;
  return torch::stack({(gx - cx) / width, (gy - cy) / height,
                       (gw / width).log(), (gh / height).log()},
                      1);
}
T Match(const T& a, const T& gt, const std::vector<I>& counts, bool fcos,
        double radius) {
  auto matches = torch::full({a.size(0)}, -1, a.options().dtype(torch::kInt64));
  if (!gt.size(0)) return matches;
  if (fcos) {
    auto center = (a.slice(1, 0, 2) + a.slice(1, 2, 4)) / 2;
    auto sizes = a.select(1, 2) - a.select(1, 0),
         gc = (gt.slice(1, 0, 2) + gt.slice(1, 2, 4)) / 2;
    auto eligible =
        std::get<0>((center.unsqueeze(1) - gc.unsqueeze(0)).abs().max(2)) <
        radius * sizes.unsqueeze(1);
    auto lo = center.unsqueeze(1) - gt.slice(1, 0, 2).unsqueeze(0),
         hi = gt.slice(1, 2, 4).unsqueeze(0) - center.unsqueeze(1);
    auto distance = torch::cat({lo, hi}, 2);
    eligible = eligible & (std::get<0>(distance.min(2)) > 0);
    auto lower = sizes * 4, upper = sizes * 8;
    lower.slice(0, 0, counts.front()).fill_(0);
    upper.slice(0, upper.size(0) - counts.back())
        .fill_(std::numeric_limits<double>::infinity());
    auto maxd = std::get<0>(distance.max(2));
    eligible =
        eligible & (maxd > lower.unsqueeze(1)) & (maxd < upper.unsqueeze(1));
    auto area = (gt.select(1, 2) - gt.select(1, 0)) *
                (gt.select(1, 3) - gt.select(1, 1));
    auto quality = eligible.to(torch::kFloat32) * (1e8 - area.unsqueeze(0));
    auto best = quality.max(1);
    matches = std::get<1>(best);
    matches.index_put_({std::get<0>(best) < 1e-5}, -1);
    return matches;
  }
  auto lower = torch::maximum(gt.slice(1, 0, 2).unsqueeze(1),
                              a.slice(1, 0, 2).unsqueeze(0));
  auto upper = torch::minimum(gt.slice(1, 2, 4).unsqueeze(1),
                              a.slice(1, 2, 4).unsqueeze(0));
  auto wh = (upper - lower).clamp_min(0),
       inter = wh.select(2, 0) * wh.select(2, 1);
  auto aa =
      (a.select(1, 2) - a.select(1, 0)) * (a.select(1, 3) - a.select(1, 1));
  auto ga =
      (gt.select(1, 2) - gt.select(1, 0)) * (gt.select(1, 3) - gt.select(1, 1));
  auto iou = inter / (ga.unsqueeze(1) + aa.unsqueeze(0) - inter);
  auto best = iou.max(0);
  auto original = std::get<1>(best).clone();
  matches = original.clone();
  auto values = std::get<0>(best);
  matches.index_put_({values < .4}, -1);
  matches.index_put_({(values >= .4) & (values < .5)}, -2);
  auto pergt = std::get<0>(iou.max(1));
  auto ties = (iou == pergt.unsqueeze(1)).nonzero().select(1, 1);
  matches.index_put_({ties}, original.index_select(0, ties));
  return matches;
}

struct Result {
  T total, classification, regression, centerness;
  std::vector<T> matches;
};
Result Loss(std::span<const T> x, const T& targets, bool fcos,
            const DenseDetectionLossOptions& options) {
  I b = x[0].size(0), n = x[0].size(1);
  auto a = x[3], logits = x[0], reg = x[1], ctr = x[2];
  auto count_tensor = x[4].to(torch::kCPU).contiguous();
  const auto* p = count_tensor.const_data_ptr<I>();
  std::vector<I> counts(p, p + count_tensor.numel());
  std::vector<T> matches, boxes, labels, raw_gt, raw_labels;
  for (I i = 0; i < b; ++i) {
    auto rows = targets.index({targets.select(1, 0) == i});
    I size = rows.size(0);
    auto gt = rows.slice(1, 2, 6), label = rows.select(1, 1).to(torch::kInt64);
    if (size && n > options.max_assignment_pairs / size)
      throw ResourceExhausted("Dense assignment pair budget exceeded");
    T m;
    {
      torch::NoGradGuard guard;
      m = Match(a, gt, counts, fcos, options.center_sampling_radius);
    }
    matches.push_back(m);
    raw_gt.push_back(gt);
    raw_labels.push_back(label);
    auto target_boxes = size ? gt.index_select(0, m.clamp_min(0))
                             : torch::zeros({n, 4}, a.options());
    auto target_labels = size ? label.index_select(0, m.clamp_min(0))
                              : torch::zeros({n}, label.options());
    target_labels.index_put_({m < 0}, -1);
    boxes.push_back(target_boxes);
    labels.push_back(target_labels);
  }
  T cls_loss, box_loss, ctr_loss;
  if (fcos) {
    auto gt_boxes = torch::stack(boxes), gt_labels = torch::stack(labels),
         anchors = a.unsqueeze(0).expand({b, n, 4});
    auto fg = gt_labels >= 0;
    I nfg = fg.sum().item<I>();
    double denom = static_cast<double>((std::max)(I{1}, nfg));
    auto expected = torch::zeros_like(logits);
    auto ids = fg.nonzero();
    expected.index_put_(
        {ids.select(1, 0), ids.select(1, 1), gt_labels.index({fg})}, 1.);
    cls_loss = Focal(logits, expected).sum() / denom;
    auto center = .5 * (anchors.slice(2, 0, 2) + anchors.slice(2, 2, 4));
    auto size = (anchors.select(2, 2) - anchors.select(2, 0)).unsqueeze(2);
    auto distances = reg * size;
    auto decoded = torch::cat(
        {center - distances.slice(2, 0, 2), center + distances.slice(2, 2, 4)},
        2);
    box_loss = Giou(decoded.index({fg}), gt_boxes.index({fg})) / denom;
    auto encoded = torch::cat({center - gt_boxes.slice(2, 0, 2),
                               gt_boxes.slice(2, 2, 4) - center},
                              2) /
                   size;
    auto lr = torch::stack({encoded.select(2, 0), encoded.select(2, 2)}, 2),
         tb = torch::stack({encoded.select(2, 1), encoded.select(2, 3)}, 2);
    auto target = ((std::get<0>(lr.min(2)) / std::get<0>(lr.max(2))) *
                   (std::get<0>(tb.min(2)) / std::get<0>(tb.max(2))))
                      .sqrt();
    ctr_loss =
        torch::nn::functional::binary_cross_entropy_with_logits(
            ctr.squeeze(2).index({fg}), target.index({fg}),
            torch::nn::functional::BinaryCrossEntropyWithLogitsFuncOptions()
                .reduction(torch::kSum)) /
        denom;
  } else {
    for (I i = 0; i < b; ++i) {
      auto fg = matches[i] >= 0, ids = fg.nonzero().flatten();
      I nfg = ids.numel();
      auto expected = torch::zeros_like(logits[i]);
      expected.index_put_(
          {ids, raw_labels[i].index_select(0, matches[i].index_select(0, ids))},
          1.);
      auto valid = matches[i] != -2;
      auto denominator =
          torch::full({}, (std::max)(I{1}, nfg), matches[i].options());
      auto cl = Focal(logits[i].index({valid}), expected.index({valid})).sum() /
                denominator;
      auto bb = (reg[i].index_select(0, ids) -
                 Encode(a.index_select(0, ids), boxes[i].index_select(0, ids)))
                    .abs()
                    .sum() /
                static_cast<double>((std::max)(I{1}, nfg));
      cls_loss = i ? cls_loss + cl : cl;
      box_loss = i ? box_loss + bb : bb;
    }
    cls_loss = cls_loss / static_cast<double>(b);
    box_loss = box_loss / static_cast<double>(b);
    ctr_loss = reg.sum() * 0;
  }

  return {cls_loss + box_loss + ctr_loss, cls_loss, box_loss, ctr_loss,
          matches};
}
}  // namespace jyppx::liuding::vision::tasks::reference_math

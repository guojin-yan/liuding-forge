"""Generate development-only fixed official criterion/anchor fixtures."""
import hashlib
import inspect
import json
from pathlib import Path

import torch
import torchvision
from torchvision.models.detection.fcos import FCOS
from torchvision.models.detection.retinanet import RetinaNet
from torchvision.models.detection.image_list import ImageList

PIN = "b7d540b22fab0df4673898fb0aec2fc6954cddac"


def generate():
    from torchvision.version import git_version
    if git_version != PIN:
        raise RuntimeError("This fixture requires the declared torchvision revision")
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(12478)
    result = dict(revision=PIN, torch=torch.__version__, torchvision=torchvision.__version__,
                  sources={}, cases=[], geometry=[])
    for constructor in (FCOS, RetinaNet):
        p = Path(inspect.getfile(constructor))
        result['sources'][p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    patterns = [([], []),
                ([[0, 1, 57, 61, 0], [12, 6, 63, 55, 2]], [[0, 0, 62, 62, 1]]),
                ([], [[2, 2, 60, 61, 2]]),
                ([[0, 0, 48, 48.04, 2], [0, 0, 48, 48, 0], [1, 1, 49, 49, 1]], []),
                ([[31.99999, 31.99999, 32.00001, 32.00001, 0]], []),
                ([[0, 0, 32, 32, 0], [32, 32, 64, 64, 1]], [[1000, 1000, 1012, 1012, 2]])]
    names = ['empty', 'ordinary', 'one_empty', 'area_ties', 'tiny', 'boundary_zero_iou']
    flat = lambda x: x.detach().flatten().tolist()
    for fcos, cls in [(True, FCOS), (False, RetinaNet)]:
        backbone = torch.nn.Identity()
        backbone.out_channels = 256
        model = cls(backbone, num_classes=3)
        grids = [(2, 2), (1, 1), (1, 1), (1, 1), (1, 1)]
        features = [torch.empty(2, 1, h, w) for h, w in grids]
        anchors = model.anchor_generator(ImageList(torch.empty(2, 3, 64, 64), [(64, 64)] * 2), features)
        counts = [h*w*(1 if fcos else 9) for h, w in grids]
        n = sum(counts)
        for name, pattern in zip(names, patterns):
            targets, packed = [], []
            for b, rows in enumerate(pattern):
                targets.append(dict(boxes=torch.tensor([r[:4] for r in rows], dtype=torch.float32).reshape(-1, 4),
                                    labels=torch.tensor([r[4] for r in rows], dtype=torch.int64)))
                packed += [[b, r[4], *r[:4]] for r in rows]
            logits = torch.randn(2, n, 3, generator=rng).requires_grad_()
            reg = (torch.rand(2, n, 4, generator=rng)*4 if fcos else torch.randn(2, n, 4, generator=rng)*.3).requires_grad_()
            ctr = torch.randn(2, n, 1, generator=rng).requires_grad_() if fcos else torch.empty(2, n, 0)
            head = dict(cls_logits=logits, bbox_regression=reg)
            if fcos:
                head['bbox_ctrness'] = ctr
            matched = []
            original = model.head.compute_loss
            def observe(*args):
                matched.extend([x.detach().clone() for x in args[-1]])
                return original(*args)
            model.head.compute_loss = observe
            try:
                loss = model.compute_loss(targets, head, anchors, counts) if fcos else model.compute_loss(targets, head, anchors)
            finally:
                model.head.compute_loss = original
            total = sum(loss.values())
            total.backward()
            result['cases'].append(dict(fcos=fcos, name=name, n=n, anchors=flat(anchors[0]), counts=counts,
                logits=flat(logits), regression=flat(reg), centerness=flat(ctr), targets=packed,
                loss=[float(loss['classification'].detach()), float(loss['bbox_regression'].detach()),
                      float(loss['bbox_ctrness'].detach()) if fcos else 0., float(total.detach())],
                gradient_logits=flat(logits.grad), gradient_regression=flat(reg.grad),
                gradient_centerness=flat(ctr.grad) if fcos else [], matches=[x.tolist() for x in matched]))
        for h, w in [(320, 320), (320, 384), (640, 640)]:
            sizes = [((h+s-1)//s, (w+s-1)//s) for s in [8, 16, 32, 64, 128]]
            features = [torch.empty(1, 1, a, b) for a, b in sizes]
            a = model.anchor_generator(ImageList(torch.empty(1, 3, h, w), [(h, w)]), features)[0]
            counts = [x*y*(1 if fcos else 9) for x, y in sizes]
            indices, offset = [], 0
            for count in counts:
                indices += list(range(offset, offset+(1 if fcos else 9))) + [offset+count//2, offset+count-1]
                offset += count
            result['geometry'].append(dict(fcos=fcos, height=h, width=w, counts=counts, indices=indices,
                                           anchors=a[indices].tolist()))
    return result


if __name__ == '__main__':
    path = Path(__file__).with_name('dense_training.json')
    path.write_text(json.dumps(generate(), separators=(',', ':'))+'\n', encoding='utf-8')

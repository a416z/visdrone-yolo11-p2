"""COCO scoring used by the original VisDrone comparison."""

import contextlib
import io
import statistics

CLASSES = ("pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor")
METRICS = ("AP", "AP50", "AP75", "AP_S", "AR500")


def coco(cleaned, *, by_size=False):
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images = [
        dict(id=index, file_name=item["name"], width=item["width"], height=item["height"])
        for index, item in enumerate(cleaned, 1)
    ]
    keys = METRICS + ("AP_M", "AP_L") if by_size else METRICS
    class_scores = {}
    for category, name in enumerate(CLASSES, 1):
        annotations, detections = [], []
        for image_id, item in enumerate(cleaned, 1):
            for row in item["gt"]:
                if row[5] == category and row[4] == 0:
                    annotations.append(
                        dict(
                            id=len(annotations) + 1,
                            image_id=image_id,
                            category_id=category,
                            bbox=row[:4],
                            area=row[2] * row[3],
                            iscrowd=0,
                        )
                    )
            for row in item["det"]:
                if row[5] == category:
                    detections.append(dict(image_id=image_id, category_id=category, bbox=row[:4], score=row[4]))
        dataset = dict(info={}, images=images, annotations=annotations, categories=[dict(id=category, name=name)])
        with contextlib.redirect_stdout(io.StringIO()):
            gt = COCO()
            gt.dataset = dataset
            gt.createIndex()
            if detections:
                dt = gt.loadRes(detections)
            else:
                dt = COCO()
                dt.dataset = dict(dataset, annotations=[])
                dt.createIndex()
            evaluation = COCOeval(gt, dt, "bbox")
            evaluation.params.maxDets = [500]
            evaluation.params.areaRng = [[0, 1e10], [0, 1024]]
            evaluation.params.areaRngLbl = ["all", "small"]
            if by_size:
                evaluation.params.areaRng.extend([[1024, 9216], [9216, 1e10]])
                evaluation.params.areaRngLbl.extend(["medium", "large"])
            evaluation.evaluate()
            evaluation.accumulate()
        precision = evaluation.eval["precision"]
        recall = evaluation.eval["recall"]
        arrays = (
            precision[:, :, 0, 0, 0],
            precision[0, :, 0, 0, 0],
            precision[5, :, 0, 0, 0],
            precision[:, :, 0, 1, 0],
            recall[:, 0, 0, 0],
        )
        if by_size:
            arrays += (precision[:, :, 0, 2, 0], precision[:, :, 0, 3, 0])
        class_scores[name] = {
            key: float(np.mean(values[values > -1])) if (values > -1).any() else None
            for key, values in zip(keys, arrays)
        }
        class_scores[name]["gt"] = len(annotations)
        class_scores[name]["small_gt"] = sum(row["area"] <= 1024 for row in annotations)
    scores = {}
    for key in keys:
        values = [row[key] for row in class_scores.values() if row[key] is not None]
        scores[key] = statistics.mean(values) if values else None
    return scores, class_scores

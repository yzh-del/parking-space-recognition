"""
评估框架
=======
用 COCO 真值评估每个模型的准确率、精确率、召回率、F1。
"""

import json
import time
from pathlib import Path
from collections import defaultdict
import numpy as np

from .models import MODELS

PROJECT_ROOT = Path(__file__).parent.parent
TEST_DIR = PROJECT_ROOT / "测试集"
GT_FILE = PROJECT_ROOT / "labels" / "ground_truth.json"
REF_FILE = PROJECT_ROOT / "system" / "empty_reference.json"
REF_IMAGE_INDEX = 2  # 用第3张图(6:36 AM)作为参考


def evaluate_model(model, gt_data, image_paths):
    """
    评估单个模型。返回指标字典。
    """
    tp = fp = tn = fn = 0  # occupied=positive, empty=negative
    total = 0
    per_image = []

    for img_path in image_paths:
        img_name = img_path.name
        gt_spots = gt_data.get(img_name, {})
        if not gt_spots:
            continue

        results = model.analyze(img_path)
        img_correct = 0
        img_total = 0

        for r in results:
            sid = r["id"]
            if sid not in gt_spots:
                continue
            pred = r["status"]
            truth = gt_spots[sid]
            img_total += 1

            if pred == "occupied" and truth == "occupied":
                tp += 1
                img_correct += 1
            elif pred == "occupied" and truth == "empty":
                fp += 1
            elif pred == "empty" and truth == "empty":
                tn += 1
                img_correct += 1
            elif pred == "empty" and truth == "occupied":
                fn += 1

        total += img_total
        if img_total > 0:
            per_image.append(img_correct / img_total)

    # 计算指标
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-6)
    avg_img_acc = np.mean(per_image) if per_image else 0

    return {
        "model": model.name,
        "total_samples": total,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "avg_image_accuracy": round(avg_img_acc, 4),
        "images_evaluated": len(per_image),
    }


def run_all(limit: int = None):
    """
    评估所有模型，输出对比报告。
    limit: 限制评估图片数量（None=全部）
    """
    # 加载真值（JSON key 是字符串，转回 int）
    gt_raw = json.loads(GT_FILE.read_text(encoding="utf-8"))
    gt_data = {}
    for img_name, spots in gt_raw.items():
        gt_data[img_name] = {int(k): v for k, v in spots.items()}
    print(f"真值: {len(gt_data)} 张图片, {sum(len(v) for v in gt_data.values())} 条标注")

    # 图片列表（只用有真值的）
    all_images = sorted(TEST_DIR.glob("*.jpg"))
    valid_images = [p for p in all_images if p.name in gt_data]
    if limit:
        valid_images = valid_images[:limit]
    print(f"评估图片: {len(valid_images)} 张")

    # 参考图
    ref_img_path = all_images[REF_IMAGE_INDEX]
    print(f"参考图: {ref_img_path.name}")

    results = []
    for key, ModelClass in MODELS.items():
        print(f"\n{'='*50}")
        print(f"评估: {key}")
        model = ModelClass()

        # 设置参考（NCC和Hist需要）
        model.set_empty_reference(ref_img_path)

        t0 = time.time()
        metrics = evaluate_model(model, gt_data, valid_images)
        elapsed = time.time() - t0

        metrics["inference_time"] = round(elapsed, 1)
        metrics["fps"] = round(len(valid_images) / elapsed, 1) if elapsed > 0 else 0

        results.append(metrics)

        print(f"  准确率: {metrics['accuracy']:.2%}  "
              f"精确率: {metrics['precision']:.2%}  "
              f"召回率: {metrics['recall']:.2%}  "
              f"F1: {metrics['f1']:.2%}")
        print(f"  TP={metrics['tp']} FP={metrics['fp']} "
              f"TN={metrics['tn']} FN={metrics['fn']}")
        print(f"  时间: {elapsed:.1f}s  ({metrics['fps']} FPS)")

    # 打印对比表
    print(f"\n{'='*80}")
    print("模型对比报告")
    print(f"{'='*80}")
    header = f"{'模型':<20} {'准确率':>8} {'精确率':>8} {'召回率':>8} {'F1':>8} {'速度':>8}"
    print(header)
    print("-" * 60)

    best = max(results, key=lambda r: r["f1"])
    for r in results:
        marker = " ★" if r["model"] == best["model"] else ""
        print(f"{r['model']:<20} {r['accuracy']:>7.2%} {r['precision']:>7.2%} "
              f"{r['recall']:>7.2%} {r['f1']:>7.2%} {r['fps']:>6.1f}fps{marker}")

    print(f"\n最优模型: {best['model']} (F1={best['f1']:.2%})")

    # 保存报告
    report = {
        "reference_image": ref_img_path.name,
        "images_evaluated": len(valid_images),
        "models": results,
        "best_model": best["model"],
    }
    report_path = PROJECT_ROOT / "reports" / "model_comparison.json"
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告已保存: {report_path}")

    # Markdown 报告
    md = generate_markdown_report(results, ref_img_path.name, len(valid_images))
    md_path = PROJECT_ROOT / "reports" / "model_comparison.md"
    md_path.write_text(md, encoding="utf-8")
    print(f"Markdown: {md_path}")

    return results


def generate_markdown_report(results, ref_img, n_images):
    md = f"""# 停车场车位识别 —— 模型对比报告

## 实验设置
- **参考图**: {ref_img}
- **评估图片数**: {n_images}
- **车位数量**: 10
- **真值来源**: COCO annotations (PKLot dataset)

## 模型对比

| 模型 | 准确率 | 精确率 | 召回率 | F1 | 速度 |
|------|--------|--------|--------|----|----|
"""
    for r in results:
        md += f"| {r['model']} | {r['accuracy']:.2%} | {r['precision']:.2%} | {r['recall']:.2%} | {r['f1']:.2%} | {r['fps']:.0f} fps |\n"

    best = max(results, key=lambda r: r["f1"])
    md += f"""
## 结论

**最优模型**: {best['model']}
- 准确率: {best['accuracy']:.2%}
- 精确率: {best['precision']:.2%}
- 召回率: {best['recall']:.2%}
- F1: {best['f1']:.2%}

## 混淆矩阵（最优模型）

| | 预测:有车 | 预测:空位 |
|---|---------|---------|
| **实际:有车** | {best['tp']} | {best['fn']} |
| **实际:空位** | {best['fp']} | {best['tn']} |
"""
    return md


if __name__ == "__main__":
    import sys
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    if limit is None:
        # 默认200张（快速评估）
        print("快速评估模式(200张)。全部评估: python -m system.evaluator 0")
        limit = 200
    elif limit == 0:
        limit = None
    run_all(limit)

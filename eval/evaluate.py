"""Evaluate saved PNG predictions using PraNet's Dice/IoU sweep and MAE.

Uses the formulas and aggregation in main.m and Fmeasure_calu.m:
GT > 128, per-image min/max normalization, prediction >= threshold,
then an image mean at each of 256 thresholds followed by mean/max.
MAE is the per-image mean absolute error of the normalized continuous map,
averaged equally across images. Other MATLAB metrics are not included.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image


THRESHOLDS = np.linspace(1.0, 0.0, 256)


def normalized_levels(prediction):
    """Apply main.m's per-image min/max scaling to the 8-bit intensity levels."""
    if prediction.dtype != np.uint8 or prediction.ndim != 2:
        raise ValueError('Predictions must be 8-bit grayscale arrays.')
    levels = np.arange(256, dtype=np.float64) / 255.0
    minimum, maximum = levels[prediction.min()], levels[prediction.max()]
    if maximum > minimum:
        levels = (levels - minimum) * (1.0 / (maximum - minimum))
    else:
        # A constant prediction has no min/max range; treat it as all zeros.
        levels = np.zeros(256, dtype=np.float64)
    return levels


def mean_absolute_error(prediction, mask):
    """Match main.m: mean2(abs(double(logical(gt)) - resmap))."""
    levels = normalized_levels(prediction)
    if prediction.shape != mask.shape or mask.dtype != np.bool_:
        raise ValueError('Ground truth must be a boolean array of the same shape.')
    normalized = levels[prediction]
    return float(np.mean(np.abs(mask.astype(np.float64) - normalized)))


def dice_iou_curve(prediction, mask, thresholds=THRESHOLDS):
    """Count >= threshold pixels by intensity histogram, without resizing."""
    levels = normalized_levels(prediction)
    if prediction.shape != mask.shape or mask.dtype != np.bool_:
        raise ValueError('Ground truth must be a boolean array of the same shape.')

    all_counts = np.bincount(prediction.ravel(), minlength=256)
    foreground_counts = np.bincount(prediction[mask], minlength=256)
    selected = levels[np.newaxis, :] >= np.asarray(thresholds)[:, np.newaxis]
    predicted_count = selected @ all_counts
    intersection = selected @ foreground_counts
    foreground_count = int(mask.sum())

    dice = np.zeros(len(thresholds), dtype=np.float64)
    iou = np.zeros(len(thresholds), dtype=np.float64)
    # Fmeasure_calu.m returns zero for both metrics whenever TP == 0,
    # including the case where prediction and GT are both empty.
    nonzero = intersection > 0
    np.divide(2.0 * intersection, foreground_count + predicted_count,
              out=dice, where=nonzero)
    np.divide(intersection, foreground_count + predicted_count - intersection,
              out=iou, where=nonzero)
    return dice, iou


def load_pair(prediction_path, mask_path):
    with Image.open(prediction_path) as image:
        if image.format != 'PNG' or image.mode != 'L':
            raise ValueError(f'Expected an 8-bit grayscale PNG: {prediction_path}')
        prediction = np.array(image)
    with Image.open(mask_path) as image:
        if image.mode not in ('L', '1'):
            raise ValueError(f'Expected a grayscale or logical mask: {mask_path}')
        values = np.array(image)
        mask = values if values.dtype == np.bool_ else values > 128
    if prediction.shape != mask.shape:
        raise ValueError(f'Prediction/mask dimensions differ: {prediction_path.name}')
    return prediction, mask


def main():
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pred-dir', type=Path,
                        default=project_root / 'results/PraNet/Kvasir')
    parser.add_argument('--mask-dir', type=Path,
                        default=project_root / 'data/TestDataset/Kvasir/masks')
    parser.add_argument('--output', type=Path,
                        default=project_root / 'eval/EvaluateResults/Kvasir_python_result.txt')
    args = parser.parse_args()

    for directory in (args.pred_dir, args.mask_dir):
        if not directory.is_dir():
            raise FileNotFoundError(f'Directory not found: {directory}')
    prediction_names = {path.name for path in args.pred_dir.glob('*.png')}
    mask_names = {path.name for path in args.mask_dir.glob('*.png')}
    if not prediction_names:
        raise ValueError('No prediction PNGs found. Run MyTest.py first.')
    if prediction_names != mask_names:
        raise ValueError(
            'Prediction/mask filenames differ. '
            f'Missing predictions: {sorted(mask_names - prediction_names)[:5]}; '
            f'extra predictions: {sorted(prediction_names - mask_names)[:5]}')

    dice_curves, iou_curves, maes = [], [], []
    for index, name in enumerate(sorted(prediction_names), 1):
        prediction, mask = load_pair(args.pred_dir / name, args.mask_dir / name)
        dice, iou = dice_iou_curve(prediction, mask)
        dice_curves.append(dice)
        iou_curves.append(iou)
        maes.append(mean_absolute_error(prediction, mask))
        if index % 20 == 0 or index == len(prediction_names):
            print(f'Evaluated {index}/{len(prediction_names)} image/mask pairs', flush=True)

    mean_dice_curve = np.mean(dice_curves, axis=0)
    mean_iou_curve = np.mean(iou_curves, axis=0)
    scores = {
        'meanDic': float(mean_dice_curve.mean()),
        'meanIoU': float(mean_iou_curve.mean()),
        'maxDice': float(mean_dice_curve.max()),
        'maxIoU': float(mean_iou_curve.max()),
        'MAE': float(np.mean(maes)),
    }
    score_line = '; '.join(f'{name}:{value:.6f}' for name, value in scores.items())
    report = (
        f'Images: {len(prediction_names)}\n'
        f'Predictions: {args.pred_dir.resolve()}\n'
        f'Ground truth: {args.mask_dir.resolve()}\n'
        'GT > 128; per-image min/max normalization; prediction >= threshold.\n'
        'Thresholds: 256 values from 1 to 0 (inclusive).\n'
        'meanDic/meanIoU: mean across images and thresholds.\n'
        'maxDice/maxIoU: maximum of the image-mean threshold curve.\n'
        'MAE: mean pixelwise absolute error of each continuous normalized map, '
        'then mean across images; no thresholding.\n'
        'Constant prediction maps normalize to zero.\n'
        'Only Dice/IoU/MAE are evaluated; other MATLAB metrics are not included.\n'
        f'{score_line}\n'
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding='utf-8')
    curve_path = args.output.with_name(args.output.stem + '_thresholds.csv')
    with curve_path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['threshold', 'mean_dice', 'mean_iou'])
        writer.writerows(zip(THRESHOLDS, mean_dice_curve, mean_iou_curve))
    print(score_line)
    print(f'Results saved to {args.output}')
    print(f'Threshold curves saved to {curve_path}')


if __name__ == '__main__':
    main()

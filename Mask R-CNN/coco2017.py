import torch
import torchvision
from torchvision import transforms
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.datasets import CocoDetection
from torch.utils.data import DataLoader, Subset
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from pycocotools.coco import COCO
from pycocotools import mask as maskUtils
import os


# === 2.2 Подготовка модели ===
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = maskrcnn_resnet50_fpn(pretrained=True)
model.to(device)
model.eval()



# === 2.3 Загрузка и предобработка изображений ===


data_root = './data/coco'
ann_file = os.path.join(data_root, 'annotations/instances_val2017.json')
img_dir = os.path.join(data_root, 'val2017')

coco = COCO(ann_file)
categories = coco.loadCats(coco.getCatIds())

COCO_INSTANCE_CATEGORY_NAMES = {0: '__background__'}
for cat in categories:
    COCO_INSTANCE_CATEGORY_NAMES[cat['id']] = cat['name']


def get_transform():
    return transforms.Compose([
        transforms.ToTensor()
    ])

def load_image(img_id):
    img_info = coco.loadImgs(img_id)[0]
    img_path = os.path.join(img_dir, img_info['file_name'])
    image = Image.open(img_path).convert('RGB')
    return image, img_info

num_images = 3
img_ids = coco.getImgIds()[:num_images]


# === 2.4 Предсказания и извлечение масок ===

def get_ground_truth_masks(img_id, img_shape):
    ann_ids = coco.getAnnIds(imgIds=img_id)
    anns = coco.loadAnns(ann_ids)
    gt_masks, gt_labels, gt_boxes = [], [], []
    for ann in anns:
        if 'segmentation' in ann:
            try:
                mask = coco.annToMask(ann)
                gt_masks.append(mask)
                gt_labels.append(ann['category_id'])
                gt_boxes.append(ann['bbox'])
            except:
                continue
    return gt_masks, gt_labels, gt_boxes


def run_inference(image, conf_thresh=0.5, mask_thresh=0.5):
    img_tensor = get_transform()(image).to(device)
    with torch.no_grad():
        pred = model([img_tensor])[0]
    keep = pred['scores'] > conf_thresh
    pred = {k: v[keep] for k, v in pred.items()}
    if 'masks' in pred and len(pred['masks']) > 0:
        pred['masks'] = (pred['masks'][:, 0] > mask_thresh).unsqueeze(1)
    return pred


# Вывод основной информации на первом изображении
img_id = img_ids[0]
image, img_info = load_image(img_id)
print(f"\nImage: {img_info['file_name']} ({img_info['width']}x{img_info['height']})")

gt_masks, gt_labels, gt_boxes = get_ground_truth_masks(img_id, (img_info['height'], img_info['width']))
print(f"Ground truth objects: {len(gt_masks)}")

pred = run_inference(image)
print(f"Predicted objects: {len(pred['boxes'])}")

for i in range(len(pred['boxes'])):
    label_id = pred['labels'][i].item()
    score = pred['scores'][i].item()
    print(f"  {COCO_INSTANCE_CATEGORY_NAMES[label_id]}: {score:.3f}")


# === 2.5 Оценка модели и визуализация результатов ===

def compute_metrics(pred_mask, gt_mask):
    tp = np.logical_and(pred_mask, gt_mask).sum()
    fp = np.logical_and(pred_mask, ~gt_mask).sum()
    fn = np.logical_and(~pred_mask, gt_mask).sum()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0
    return iou, precision, recall, fp, fn

def visualize(image, pred, gt_masks, save_path=None):
    img = np.array(image)
    masks, boxes, labels, scores = pred['masks'].cpu().numpy(), pred['boxes'].cpu().numpy(), pred['labels'].cpu().numpy(), pred['scores'].cpu().numpy()
    colors = plt.cm.rainbow(np.linspace(0, 1, len(masks)))[:, :3] * 255
    result = img.copy()
    for i, (mask, box, label, score) in enumerate(zip(masks[:, 0], boxes, labels, scores)):
        color = colors[i].astype(np.uint8)
        overlay = np.zeros_like(result)
        overlay[mask] = color
        result = cv2.addWeighted(result, 1, overlay, 0.5, 0)
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(result, (x1, y1), (x2, y2), color.tolist(), 2)
        cv2.putText(result, f"{COCO_INSTANCE_CATEGORY_NAMES[label]}: {score:.2f}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color.tolist(), 2)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].imshow(result)
    axes[0].set_title('Predictions')
    axes[0].axis('off')
    gt_overlay = img.copy()
    for gt_mask in gt_masks:
        color = np.random.randint(0, 255, 3).tolist()
        overlay = np.zeros_like(gt_overlay)
        overlay[gt_mask > 0] = color
        gt_overlay = cv2.addWeighted(gt_overlay, 1, overlay, 0.5, 0)
    axes[1].imshow(gt_overlay)
    axes[1].set_title('Ground Truth')
    axes[1].axis('off')
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()

os.makedirs('results', exist_ok=True)
all_ious, all_precisions, all_recalls, all_fp, all_fn = [], [], [], [], []

for idx, img_id in enumerate(img_ids):
    image, img_info = load_image(img_id)
    gt_masks, _, _ = get_ground_truth_masks(img_id, (img_info['height'], img_info['width']))
    pred = run_inference(image)
    
    img_ious, img_precisions, img_recalls, img_fp, img_fn = [], [], [], [], []
    
    if len(pred['boxes']) > 0 and len(gt_masks) > 0:
        pred_masks = pred['masks'].cpu().numpy()[:, 0]
        for p_mask in pred_masks:
            best_metrics = (0, 0, 0, 0, 0)
            for g_mask in gt_masks:
                metrics = compute_metrics(p_mask > 0.5, g_mask > 0)
                if metrics[0] > best_metrics[0]:
                    best_metrics = metrics
            if best_metrics[0] > 0:
                img_ious.append(best_metrics[0])
                img_precisions.append(best_metrics[1])
                img_recalls.append(best_metrics[2])
                img_fp.append(best_metrics[3])
                img_fn.append(best_metrics[4])
    
    visualize(image, pred, gt_masks, f'results/result_{idx:03d}.png')
    
    print(f"\n[{idx + 1}/{len(img_ids)}] {img_info['file_name']}")
    print(f"  Objects: GT={len(gt_masks)}, Pred={len(pred['boxes'])}")
    if img_ious:
        print(f"  IoU: {np.mean(img_ious):.4f}, Precision: {np.mean(img_precisions):.4f}, Recall: {np.mean(img_recalls):.4f}")
        print(f"  FP pixels: {np.sum(img_fp)}, FN pixels: {np.sum(img_fn)}")
    else:
        print(f"  No matching objects found")
    
    all_ious.extend(img_ious)
    all_precisions.extend(img_precisions)
    all_recalls.extend(img_recalls)
    all_fp.extend(img_fp)
    all_fn.extend(img_fn)

print(f"\n{'='*50}")
print(f"OVERALL RESULTS (all {len(img_ids)} images):")
print(f"Mean IoU: {np.mean(all_ious):.4f}")
print(f"Mean Precision: {np.mean(all_precisions):.4f}")
print(f"Mean Recall: {np.mean(all_recalls):.4f}")
print(f"Total FP pixels: {np.sum(all_fp)}")
print(f"Total FN pixels: {np.sum(all_fn)}")


# === 2.6 Исследование параметров маски и confidence ===

mask_threshold = 0.5  # переменная mask_threshold
print(f"\n{'='*50}")
print(f"Current mask_threshold = {mask_threshold}")
print(f"{'='*50}")

mask_thresholds = [0.3, 0.5, 0.7]

print(f"\nTesting mask_threshold values: {mask_thresholds}")

for mask_thresh in mask_thresholds:
    print(f"\nmask_threshold = {mask_thresh}")
    thresh_ious, thresh_precisions, thresh_recalls = [], [], []
    
    for idx, img_id in enumerate(img_ids):
        image, img_info = load_image(img_id)
        gt_masks, _, _ = get_ground_truth_masks(img_id, (img_info['height'], img_info['width']))
        pred = run_inference(image, mask_thresh=mask_thresh)
        
        if len(pred['boxes']) > 0 and len(gt_masks) > 0:
            pred_masks = pred['masks'].cpu().numpy()[:, 0]
            for p_mask in pred_masks:
                best_metrics = (0, 0, 0, 0, 0)
                for g_mask in gt_masks:
                    metrics = compute_metrics(p_mask > mask_thresh, g_mask > 0)
                    if metrics[0] > best_metrics[0]:
                        best_metrics = metrics
                if best_metrics[0] > 0:
                    thresh_ious.append(best_metrics[0])
                    thresh_precisions.append(best_metrics[1])
                    thresh_recalls.append(best_metrics[2])
    
    if thresh_ious:
        print(f"  Mean IoU: {np.mean(thresh_ious):.4f}")
        print(f"  Mean Precision: {np.mean(thresh_precisions):.4f}")
        print(f"  Mean Recall: {np.mean(thresh_recalls):.4f}")
        f1 = 2 * np.mean(thresh_precisions) * np.mean(thresh_recalls) / (np.mean(thresh_precisions) + np.mean(thresh_recalls)) if (np.mean(thresh_precisions) + np.mean(thresh_recalls)) > 0 else 0
        print(f"  F1 Score: {f1:.4f}")
    else:
        print(f"  No matching objects found")
 
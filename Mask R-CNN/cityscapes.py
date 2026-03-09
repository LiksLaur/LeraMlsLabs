
import torch
import torchvision
from torchvision import transforms
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torch.utils.data import DataLoader, Dataset
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import os
import glob


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = maskrcnn_resnet50_fpn(pretrained=True)
model.to(device)
model.eval()

CITYSCAPES_INSTANCE_CATEGORY_NAMES = {
    0: '__background__',
    1: 'person',
    2: 'rider',
    3: 'car',
    4: 'truck',
    5: 'bus',
    6: 'train',
    7: 'motorcycle',
    8: 'bicycle'
}
CITYSCAPES_LABELS = {
    'unlabeled': 0, 'ego vehicle': 1, 'rectification border': 2, 'out of roi': 3, 'static': 4,
    'dynamic': 5, 'ground': 6, 'road': 7, 'sidewalk': 8, 'parking': 9, 'rail track': 10,
    'building': 11, 'wall': 12, 'fence': 13, 'guard rail': 14, 'bridge': 15, 'tunnel': 16,
    'pole': 17, 'polegroup': 18, 'traffic light': 19, 'traffic sign': 20, 'vegetation': 21,
    'terrain': 22, 'sky': 23, 'person': 24, 'rider': 25, 'car': 26, 'truck': 27, 'bus': 28,
    'caravan': 29, 'trailer': 30, 'train': 31, 'motorcycle': 32, 'bicycle': 33
}

CITYSCAPES_INSTANCE_CLASSES = [11, 12, 13, 14, 15, 16, 17, 18]  


data_root = './data/cityscapes'
img_dir = os.path.join(data_root, 'img')
label_dir = os.path.join(data_root, 'label')

img_files = sorted(glob.glob(os.path.join(img_dir, '*.png')))

def get_transform():
    return transforms.Compose([
        transforms.ToTensor()
    ])

def load_image(img_path):
    image = Image.open(img_path).convert('RGB')
    img_name = os.path.basename(img_path)
    return image, img_name

def load_label(label_path):
    label = Image.open(label_path).convert('P')
    return np.array(label)

def extract_instance_masks(label_img):
    masks = []
    labels = []
    boxes = []
    for class_id in CITYSCAPES_INSTANCE_CLASSES:
        class_mask = (label_img == class_id).astype(np.uint8)
        if class_mask.sum() == 0:
            continue
        num_labels, labels_conn, stats, centroids = cv2.connectedComponentsWithStats(class_mask, connectivity=8)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < 10: 
                continue
            instance_mask = (labels_conn == i).astype(np.uint8)
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            w = stats[i, cv2.CC_STAT_WIDTH]
            h = stats[i, cv2.CC_STAT_HEIGHT]
            masks.append(instance_mask)
            labels.append(class_id)
            boxes.append([x, y, x + w, y + h])
    return masks, labels, boxes


num_images = 20
img_paths = img_files[:num_images]


def get_ground_truth_masks(img_path):
    img_name = os.path.basename(img_path)
    label_path = os.path.join(label_dir, img_name)
    
    if not os.path.exists(label_path):
        return [], [], []
    
    label_img = load_label(label_path)
    gt_masks, gt_labels, gt_boxes = extract_instance_masks(label_img)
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

img_path = img_paths[0]
image, img_name = load_image(img_path)
print(f"\nImage: {img_name} ({image.size[0]}x{image.size[1]})")

gt_masks, gt_labels, gt_boxes = get_ground_truth_masks(img_path)
print(f"Ground truth objects: {len(gt_masks)}")

pred = run_inference(image)
print(f"Predicted objects: {len(pred['boxes'])}")

for i in range(len(pred['boxes'])):
    label_id = pred['labels'][i].item()
    score = pred['scores'][i].item()
    coco_names = {
        0: '__background__', 1: 'person', 2: 'bicycle', 3: 'car', 4: 'motorcycle',
        5: 'airplane', 6: 'bus', 7: 'train', 8: 'truck', 9: 'boat'
    }
    class_name = coco_names.get(label_id, f'class_{label_id}')
    print(f"  {class_name}: {score:.3f}")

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
    coco_names = {
        0: '__background__', 1: 'person', 2: 'bicycle', 3: 'car', 4: 'motorcycle',
        5: 'airplane', 6: 'bus', 7: 'train', 8: 'truck', 9: 'boat'
    }
    for i, (mask, box, label, score) in enumerate(zip(masks[:, 0], boxes, labels, scores)):
        color = colors[i].astype(np.uint8)
        overlay = np.zeros_like(result)
        overlay[mask] = color
        result = cv2.addWeighted(result, 1, overlay, 0.5, 0)
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(result, (x1, y1), (x2, y2), color.tolist(), 2)
        class_name = coco_names.get(label, f'class_{label}')
        cv2.putText(result, f"{class_name}: {score:.2f}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color.tolist(), 2)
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

for idx, img_path in enumerate(img_paths):
    image, img_name = load_image(img_path)
    gt_masks, _, _ = get_ground_truth_masks(img_path)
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
    visualize(image, pred, gt_masks, f'results/cityscapes_result_{idx:03d}.png')
    print(f"\n[{idx + 1}/{len(img_paths)}] {img_name}")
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
print(f"OVERALL RESULTS (all {len(img_paths)} images):")
print(f"Mean IoU: {np.mean(all_ious):.4f}")
print(f"Mean Precision: {np.mean(all_precisions):.4f}")
print(f"Mean Recall: {np.mean(all_recalls):.4f}")
print(f"Total FP pixels: {np.sum(all_fp)}")
print(f"Total FN pixels: {np.sum(all_fn)}")



mask_threshold = 0.5  

mask_thresholds = [0.3, 0.5, 0.7]

for mask_thresh in mask_thresholds:
    thresh_ious, thresh_precisions, thresh_recalls = [], [], []
    
    for idx, img_path in enumerate(img_paths):
        image, _ = load_image(img_path)
        gt_masks, _, _ = get_ground_truth_masks(img_path)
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
        f1 = 2 * np.mean(thresh_precisions) * np.mean(thresh_recalls) / (np.mean(thresh_precisions) + np.mean(thresh_recalls)) if (np.mean(thresh_precisions) + np.mean(thresh_recalls)) > 0 else 0
        print(f"  F1 Score: {f1:.4f}")
    else:
        print(f"  No matching objects found")

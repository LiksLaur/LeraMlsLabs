import torch
import torchvision
from torchvision import transforms
import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET


model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
model.eval()  
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

from torchvision.datasets import CocoDetection
import os

dataset = CocoDetection(
    root='data/coco/val2017', 
    annFile='data/coco/annotations_trainval2017/annotations/instances_val2017.json'
)

def get_transform():
    return transforms.Compose([transforms.ToTensor()])

def parse_annotation(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    boxes = []

    for obj in root.findall("object"):
        bbox = obj.find("bndbox")
        xmin, ymin, xmax, ymax = (int(bbox.find("xmin").text), int(bbox.find("ymin").text),
                                  int(bbox.find("xmax").text), int(bbox.find("ymax").text))
        boxes.append([xmin, ymin, xmax, ymax])
    return np.array(boxes)

def draw_predictions(image, boxes, labels, scores, color="blue"):
    draw = ImageDraw.Draw(image)
    for box, label, score in zip(boxes, labels, scores):
        xmin, ymin, xmax, ymax = map(int, box)
        draw.rectangle([xmin, ymin, xmax, ymax], outline=color, width=2)
        draw.text((xmin, ymin), f"{label} ({score:.2f})", fill=color)
    return image


def calculate_iou(pred_box, gt_box):
    x1, y1, x2, y2 = pred_box
    x1g, y1g, x2g, y2g = gt_box
    
    xi1 = max(x1, x1g)
    yi1 = max(y1, y1g)
    xi2 = min(x2, x2g)
    yi2 = min(y2, y2g)

    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    box1_area = (x2 - x1) * (y2 - y1)
    box2_area = (x2g - x1g) * (y2g - y1g)

    union_area = box1_area + box2_area - inter_area
    return inter_area / union_area if union_area > 0 else 0


# Выберите N изображений (5) из датасета
image_indices = list(range(5))

# Объявите цикл для проверки
for idx in image_indices:
    # Загрузите изображение и его разметку
    img, target = dataset[idx]
    
    # Примените трансформации
    gt_boxes = np.array([obj['bbox'] for obj in target])  
    gt_labels = np.array([obj['category_id'] for obj in target])
    gt_boxes_xyxy = gt_boxes.copy()
    gt_boxes_xyxy[:, 2:] = gt_boxes[:, :2] + gt_boxes[:, 2:]
    transform = get_transform()
    image_tensor = transform(img).to(device)
    
    # Выполните прямой проход
    with torch.no_grad():
        outputs = model([image_tensor])
    
    # Извлекаем bounding boxes, метки и confidence scores из полученных выходов модели
    pred_boxes = outputs[0]['boxes'].cpu().numpy()
    pred_labels = outputs[0]['labels'].cpu().numpy()
    pred_scores = outputs[0]['scores'].cpu().numpy()
    
    # Установите порог confidence_threshold в эмпирическом значении
    confidence_threshold = 0.4
    
    # Примените фильтр выходных значений на основе заданного порога
    mask = pred_scores >= confidence_threshold
    filtered_pred_boxes = pred_boxes[mask]
    filtered_pred_labels = pred_labels[mask]
    filtered_pred_scores = pred_scores[mask]
    
    # Отрисуйте bounding boxes на изображении с предсказаниями
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    
    img_pred = img.copy()
    if len(filtered_pred_boxes) > 0:
        pred_labels_display = [f'Class {label}' for label in filtered_pred_labels]
        img_pred = draw_predictions(
            img_pred, 
            filtered_pred_boxes, 
            pred_labels_display, 
            filtered_pred_scores,
            color="red"
        )
    
    axes[0].imshow(img_pred)
    axes[0].set_title(f"Predictions (conf > {confidence_threshold})")
    axes[0].axis('off')
    
    # Отрисуйте bounding boxes с реальной разметкой
    img_gt = img.copy()
    if len(gt_boxes) > 0:
        gt_labels_display = [f'Class {label}' for label in gt_labels]
        img_gt = draw_predictions(
            img_gt, 
            gt_boxes_xyxy, 
            gt_labels_display, 
            np.ones(len(gt_labels)), 
            color="green"
        )
    
    axes[1].imshow(img_gt)
    axes[1].set_title("Ground Truth")
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(f'result_image_{idx:03d}.png', dpi=150)
    plt.show()
    
    # Вычислите IoU для выбранных изображений
    print(f"{idx}")
    print(f"{len(gt_boxes)}")
    print(f"{len(filtered_pred_boxes)}")
    
    
    # Подсчитайте количество False Positive и False Negative для выбранных изображений
    true_positives = 0
    
    for pred_idx, pred_box in enumerate(filtered_pred_boxes):
        found_match = False
        
        for gt_box in gt_boxes_xyxy:
            iou = calculate_iou(pred_box, gt_box)
            if iou >= 0.5:
                found_match = True
                break
        
        if found_match:
            true_positives += 1


    false_negatives = len(gt_boxes) - true_positives
    
    print(f"\nMetrics:")
    print(f"True Positives (TP): {true_positives}")
    print(f"False Negatives (FN): {false_negatives}")


# confidence_thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

# for threshold in confidence_thresholds:
#     total_tp = 0
#     total_fp = 0
#     total_fn = 0
    
#     for idx in image_indices:
#         img, target = dataset[idx]
#         gt_boxes = np.array([obj['bbox'] for obj in target])
#         gt_boxes_xyxy = gt_boxes.copy()
#         gt_boxes_xyxy[:, 2:] = gt_boxes[:, :2] + gt_boxes[:, 2:]
        
#         image_tensor = get_transform()(img).to(device)
        
#         with torch.no_grad():
#             outputs = model([image_tensor])
        
#         pred_boxes = outputs[0]['boxes'].cpu().numpy()
#         pred_scores = outputs[0]['scores'].cpu().numpy()
        
#         mask = pred_scores >= threshold
#         filtered_pred_boxes = pred_boxes[mask]
        
#         tp = 0
#         fp = 0
        
#         for pred_box in filtered_pred_boxes:
#             found_match = False
#             for gt_box in gt_boxes_xyxy:
#                 if calculate_iou(pred_box, gt_box) >= 0.5:
#                     found_match = True
#                     break
            
#             if found_match:
#                 tp += 1
#             else:
#                 fp += 1
        
#         fn = len(gt_boxes) - tp
#         total_tp += tp
#         total_fp += fp
#         total_fn += fn
    
#     precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
#     recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
#     f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
#     print(f"Threshold {threshold}: TP={total_tp}, FP={total_fp}, FN={total_fn},Precision={precision:.3f}, Recall={recall:.3f}, F1={f1_score:.3f}")

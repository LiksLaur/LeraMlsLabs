import os
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from ultralytics import YOLO

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

device = 'cuda' if torch.cuda.is_available() else 'cpu'

RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

def print_metrics(csv_path, iteration_name):
    if not os.path.exists(csv_path):
        return None
    
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    last = df.iloc[-1]
    
    metric_map = {
        'metrics/precision(B)': 'Precision',
        'metrics/recall(B)':    'Recall',
        'metrics/mAP50(B)':     'mAP@0.5',
        'metrics/mAP50-95(B)':  'mAP@0.5:0.95',
        'train/box_loss':       'Train Box Loss',
        'train/cls_loss':       'Train Cls Loss',
        'val/box_loss':         'Val Box Loss',
        'val/cls_loss':         'Val Cls Loss',
    }
    
    for col, label in metric_map.items():
        if col in df.columns:
            val = last[col]
            marker = " <-- Целевая метрика" if col == 'metrics/precision(B)' else ""
            print(f"  {label:<20}: {val:.4f}{marker}")
    
    print(f"  Эпох: {int(last['epoch'])} / {len(df)}")
    return df

model = YOLO('yolo11n.pt')

DATA_YAML_PATH = 'data/data.yaml'

for split in ['train', 'val']:
    img_dir = Path(f'data/images/{split}')
    lbl_dir = Path(f'data/labels/{split}')
    if img_dir.exists():
        img_count = len(list(img_dir.glob('*.*')))
        lbl_count = len(list(lbl_dir.glob('*.txt')))
        print(f"  {split}: {img_count} изображений, {lbl_count} аннотаций")

results_v1 = model.train(
    data=DATA_YAML_PATH,
    epochs=4,                      
    imgsz=320,                      
    batch=8,                        
    device=device,
    project='runs/train',
    name='yolo_v1_baseline',
    exist_ok=True,
    pretrained=True,
    optimizer='AdamW',
    lr0=0.001,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3.0,
    box=7.5,
    cls=0.5,
    dfl=1.5,
    val=True,
    plots=True,
    save=True,
    save_period=10,
    verbose=True
)


df_v1 = print_metrics('runs/train/yolo_v1_baseline/results.csv', 'Итерации 1 (baseline)')
results_path = 'runs/train/yolo_v1_baseline/results.csv'

if os.path.exists(results_path):
    results_df = pd.read_csv(results_path)
    
    if 'metrics/precision(B)' in results_df.columns:
        final_precision = results_df['metrics/precision(B)'].iloc[-1]
        print(f"Precision: {final_precision:.4f}")
    
    plt.figure(figsize=(10, 5))
    if 'metrics/precision(B)' in results_df.columns:
        plt.plot(results_df['epoch'], results_df['metrics/precision(B)'], 
                 linewidth=2, color='blue')
        plt.xlabel('Эпоха')
        plt.ylabel('Precision')
        plt.title('Precision по эпохам (Итерация 1)')
        plt.grid(True, alpha=0.3)
        plt.savefig('runs/train/yolo_v1_baseline/precision_v1.png', dpi=150)
        plt.show()
        print("\nГрафик сохранен: runs/train/yolo_v1_baseline/precision_v1.png")


print("\nНачало обучения модели (Итерация 2 - оптимизация Precision)...")

model_v2 = YOLO('yolo11n.pt')

results_v2 = model_v2.train(
    data=DATA_YAML_PATH,
    epochs=4,                      
    imgsz=320,                      
    batch=8,                        
    device=device,
    project='runs/train',
    name='yolo_v2_precision',
    exist_ok=True,
    pretrained=True,
    optimizer='AdamW',
    lr0=0.0005,
    lrf=0.005,
    weight_decay=0.001,
    warmup_epochs=5.0,
    box=7.5,
    cls=0.5,
    dfl=1.5,
    val=True,
    plots=True,
    save=True,
    verbose=True
)



df_v2 = print_metrics('runs/train/yolo_v2_precision/results.csv', 'Итерации 2')

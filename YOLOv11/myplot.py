import os
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
 
 
def plot_metrics_and_loss(
    experiment_names,
    metrics_info,
    loss_info,
    metrics_subplot_layout,
    loss_subplot_layout,
    metrics_figure_size=(15, 10),
    loss_figure_size=(15, 10),
    base_directory=None,
):
    base_directory = base_directory or str(Path(__file__).resolve().parent / 'runs' / 'train')
    # Plot metrics
    plt.figure(figsize=metrics_figure_size)
    for i, (metric_name, title) in enumerate(metrics_info):
        plt.subplot(*metrics_subplot_layout, i + 1)
        plotted_any = False
        for name in experiment_names:
            file_path = os.path.join(base_directory, name, 'results.csv')
            if not os.path.exists(file_path):
                print(f"[WARN] results.csv 不存在，跳过：{file_path}")
                continue
            data = pd.read_csv(file_path)
            matched = [col for col in data.columns if str(col).strip() == metric_name]
            if not matched:
                print(f"[WARN] 列不存在 {metric_name}，跳过：{file_path}")
                continue
            plt.plot(data[matched[0]], label=name)
            plotted_any = True
        plt.xlabel('Epoch')
        plt.title(title)
        if plotted_any:
            plt.legend()
    plt.tight_layout()
    metrics_filename = 'metrics_curves.png'
    plt.savefig(metrics_filename)
    plt.show()
 
    # Plot loss
    plt.figure(figsize=loss_figure_size)
    for i, (loss_name, title) in enumerate(loss_info):
        plt.subplot(*loss_subplot_layout, i + 1)
        plotted_any = False
        for name in experiment_names:
            file_path = os.path.join(base_directory, name, 'results.csv')
            if not os.path.exists(file_path):
                print(f"[WARN] results.csv 不存在，跳过：{file_path}")
                continue
            data = pd.read_csv(file_path)
            matched = [col for col in data.columns if str(col).strip() == loss_name]
            if not matched:
                print(f"[WARN] 列不存在 {loss_name}，跳过：{file_path}")
                continue
            plt.plot(data[matched[0]], label=name)
            plotted_any = True
        plt.xlabel('Epoch')
        plt.title(title)
        if plotted_any:
            plt.legend()
    plt.tight_layout()
    loss_filename = 'loss_curves.png'
    plt.savefig(loss_filename)
    plt.show()
 
    return metrics_filename, loss_filename
 
 
# Metrics to plot
metrics_info = [
    ('metrics/precision(B)', 'Precision'),
    ('metrics/recall(B)', 'Recall'),
    ('metrics/mAP50(B)', 'mAP at IoU=0.5'),
    ('metrics/mAP50-95(B)', 'mAP for IoU Range 0.5-0.95')
]
 
# Loss to plot
loss_info = [
    ('train/box_loss', 'Training Box Loss'),
    ('train/cls_loss', 'Training Classification Loss'),
    ('train/dfl_loss', 'Training DFL Loss'),
    ('val/box_loss', 'Validation Box Loss'),
    ('val/cls_loss', 'Validation Classification Loss'),
    ('val/dfl_loss', 'Validation DFL Loss')
]
 
# Plot the metrics and loss from multiple experiments
metrics_filename, loss_filename = plot_metrics_and_loss(
    experiment_names=['YOLOv11n', 'YOLOv11n-P2', 'YOLOv11n-P2Dynamichead', 'YOLOv11n-P2Dynamichead-MSDA-UioU', 'YOLOv11n-P2Dynamichead-MSDA'],
    metrics_info=metrics_info,
    loss_info=loss_info,
    metrics_subplot_layout=(2, 2),
    loss_subplot_layout=(2, 3)
)


# Dental Radiograph AI run summary

## Counts
- Discovered image or mask files: 44503
- Valid radiograph files: 36315
- Invalid image or mask files: 0
- Extra exact duplicate files: 436

## Task checklist
### classification: complete
- Successful candidates: resnet50, densenet121, efficientnet_b0, efficientnet_b0
- Test cohorts: classification:main
- Verified inference: classification:main
- classification:main: 841 test images, {'macro_f1': 0.6193040316465602, 'accuracy': 0.8347205707491082, 'macro_precision': 0.6816766939621511, 'macro_recall': 0.5931169831008857}
### detection: partial
- Successful candidates: fasterrcnn_mobilenet, retinanet_resnet50, retinanet_resnet50
- Test cohorts: detection:main
- Verified inference: detection:main
- detection:main: 2395 test images, {'map50': 0.2722354122343217, 'map50_95': 0.12949431397723513}
### segmentation: complete
- Successful candidates: unet, unet_plus_plus, deeplabv3plus_compact, unet
- Test cohorts: segmentation:main
- Verified inference: segmentation:main
- segmentation:main: 5523 test images, {'macro_dice': 0.6653162177970576, 'macro_iou': 0.49848228222188323, 'mean_per_image_dice': 0.682440220188648, 'both_empty_images_excluded_from_image_mean': 0, 'mean_boundary_f1_at_2_preprocessed_pixels': 0.49587908468089625}

## Output locations
- reports: /kaggle/working/dental_project/reports
- metadata: /kaggle/working/dental_project/metadata
- datasets: /kaggle/working/dental_project/datasets
- classification: /kaggle/working/dental_project/classification
- detection: /kaggle/working/dental_project/detection
- segmentation: /kaggle/working/dental_project/segmentation
- models: /kaggle/working/dental_project/models
- checkpoints: /kaggle/working/dental_project/checkpoints
- results: /kaggle/working/dental_project/results
- visualizations: /kaggle/working/dental_project/visualizations
- logs: /kaggle/working/dental_project/logs
- configurations: /kaggle/working/dental_project/configurations
- inference: /kaggle/working/dental_project/inference

See final_completion.json for actual model comparisons, limitations, and blocked or failed candidates.

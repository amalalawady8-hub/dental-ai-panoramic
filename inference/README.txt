Install matching torch/torchvision from configurations/environment.json plus Pillow and NumPy. Install pydicom for DICOM input and ultralytics if YOLO was selected.
python inference/predict.py image.jpg --modality OPG --output prediction_output
Optional UI: install streamlit, then run streamlit run inference/demo.py
Keep the inference/ and models/ sibling folders together. Set modality explicitly. Models are evaluated only for the scopes listed in registry.json.

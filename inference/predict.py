"""Predict with selected models for an explicitly declared radiograph type."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from PIL import Image, ImageDraw

from model_runtime import build_model

import importlib.util
from PIL import ImageOps
DICOM_AVAILABLE = importlib.util.find_spec('pydicom') is not None

def gray_image(path):
    path = Path(path)
    if path.suffix.lower() in {".dcm",".dicom"}:
        if not DICOM_AVAILABLE:
            raise ImportError("DICOM requires pydicom and any applicable pixel decoders.")
        import pydicom
        ds = pydicom.dcmread(path)
        if int(getattr(ds,"NumberOfFrames",1)) != 1 or int(getattr(ds,"SamplesPerPixel",1)) != 1:
            raise ValueError("multiframe_or_nonmonochrome_dicom")
        pixels = np.asarray(ds.pixel_array, dtype=np.float32)
        if pixels.ndim != 2 or not np.isfinite(pixels).all():
            raise ValueError("invalid_dicom_pixels")
        pixels = pixels * float(getattr(ds,"RescaleSlope",1)) + float(getattr(ds,"RescaleIntercept",0))
        lo, hi = np.percentile(pixels, (0.5,99.5))
        values = np.clip((pixels-lo)/max(hi-lo,1e-6),0,1)
        if str(getattr(ds,"PhotometricInterpretation",""))=="MONOCHROME1":
            values = 1-values
        return Image.fromarray(np.uint8(values*255+0.5))
    with Image.open(path) as image:
        if getattr(image,"n_frames",1) != 1:
            raise ValueError("multiframe_image_requires_review")
        if image.mode in {"I","F","I;16","I;16B","I;16L"}:
            pixels = np.asarray(image,dtype=np.float32)
            if not np.isfinite(pixels).all():
                raise ValueError("invalid_pixel_values")
            lo,hi = np.percentile(pixels,(0.5,99.5))
            return Image.fromarray(np.uint8(np.clip((pixels-lo)/max(hi-lo,1e-6),0,1)*255+0.5))
        return image.convert("L")

def resize_geometry(w,h,size):
    scale=size/max(w,h)
    nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
    return nw,nh,(size-nw)//2,(size-nh)//2

def resize_image(image,size):
    nw,nh,left,top=resize_geometry(*image.size,size)
    result=Image.new("L",(size,size),0)
    result.paste(image.resize((nw,nh),Image.Resampling.BILINEAR),(left,top))
    return result,(nw,nh,left,top)

def input_tensor(pixels,task):
    tensor=torch.tensor(pixels,dtype=torch.float32).unsqueeze(0)
    if task!="segmentation": tensor=tensor.repeat(3,1,1)
    if task=="classification":
        mean=torch.tensor([.485,.456,.406])[:,None,None]
        std=torch.tensor([.229,.224,.225])[:,None,None]
        tensor=(tensor-mean)/std
    return tensor

ROOT = Path(__file__).resolve().parent
MODALITIES=("OPG","Periapical","Bitewing","Intraoral unspecified")

def preprocess(path,size,task):
    image=gray_image(path)
    resized,geometry=resize_image(image,size)
    data=np.asarray(resized,dtype=np.float32)/255
    return image,input_tensor(data,task),geometry

def validate_input(path,modality):
    if modality not in MODALITIES:
        raise ValueError("Declare an eligible 2D radiograph modality used in the data. CBCT is excluded.")
    if not Path(path).is_file(): raise FileNotFoundError(path)
    if Path(path).suffix.lower() in {".dcm",".dicom"} and DICOM_AVAILABLE:
        import pydicom
        ds=pydicom.dcmread(path,stop_before_pixels=True)
        if str(getattr(ds,"Modality","")).upper()=="CT":
            raise ValueError("CT/CBCT is outside the supported input scope.")

def predict_all(path,modality,output,score_threshold=.30):
    validate_input(path,modality)
    if not 0<=score_threshold<=1: raise ValueError("Score threshold must be within [0,1].")
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    registry=json.loads((ROOT/"registry.json").read_text(encoding="utf-8"))
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report={"declared_modality":modality,"results":{},"status":"research_prototype"}
    for name,setup in registry.items():
        if modality not in setup["modalities"]:
            report["results"][name]={"status":"not_evaluated_for_this_modality"}; continue
        task=setup["task"]; size=setup["size"]; names=setup["classes"]
        image,x,(nw,nh,left,top)=preprocess(path,size,task)
        w,h=image.size
        checkpoint=(ROOT/setup["weights"]).resolve()
        record={"status":"predicted","architecture":setup["architecture"]}
        if setup["architecture"]=="yolo11n":
            from ultralytics import YOLO
            network=YOLO(str(checkpoint))
            canvas,_=resize_image(image,size)
            data=np.repeat(np.asarray(canvas)[...,None],3,axis=2)
            box=network.predict(data,imgsz=size,conf=.001,iou=.60,max_det=100,verbose=False)[0].boxes
            pred={"boxes":box.xyxy,"scores":box.conf,"labels":box.cls.to(torch.int64)+1}
        else:
            state=torch.load(checkpoint,map_location="cpu",weights_only=True)
            network,_=build_model(task,setup["architecture"],len(names),size,False,state)
            network.load_state_dict(state["model"])
            network=network.to(device).eval()
            with torch.inference_mode():
                pred=network([x.to(device)])[0] if task=="detection" else network(x.unsqueeze(0).to(device))[0]
        tag=name.replace(":","_")
        if task=="classification":
            scores=(pred.sigmoid() if setup["multi_label"] else pred.softmax(0)).tolist()
            record["scores"]=dict(zip(names,scores))
            record["predicted_labels"]=(
                [name for name,score in zip(names,scores) if score>=.50] if setup["multi_label"]
                else [names[int(np.argmax(scores))]])
        elif task=="detection":
            overlay=image.convert("RGB"); draw=ImageDraw.Draw(overlay)
            boxes=[]
            for (x1,y1,x2,y2),score,idx in zip(pred["boxes"].tolist(),pred["scores"].tolist(),pred["labels"].tolist()):
                if score<score_threshold or not 1<=idx<=len(names): continue
                x1,x2=[max(0,min(w,(v-left)*w/nw)) for v in (x1,x2)]
                y1,y2=[max(0,min(h,(v-top)*h/nh)) for v in (y1,y2)]
                if x1>=x2 or y1>=y2: continue
                draw.rectangle((x1,y1,x2,y2),outline="orange",width=2)
                draw.text((x1,y1),f"{names[idx-1]} {score:.2f}",fill="orange")
                boxes.append({"class":names[idx-1],"score":score,"xyxy":[x1,y1,x2,y2]})
            artifact=output/f"{tag}_overlay.png"; overlay.save(artifact)
            record.update(boxes=boxes,score_threshold=score_threshold,overlay=artifact.name)
        else:
            masks=[]
            for layer in (pred.sigmoid()>=.5).cpu().numpy():
                cropped=layer[top:top+nh,left:left+nw]
                restored=Image.fromarray(cropped.astype(np.uint8)).resize((w,h),Image.Resampling.NEAREST)
                masks.append(np.asarray(restored,dtype=np.uint8))
            masks=np.stack(masks)
            artifact=output/f"{tag}_masks.npz"
            np.savez_compressed(artifact,masks=masks,classes=np.asarray(names))
            overlay=output/f"{tag}_overlay.png"
            image_rgb=image.convert("RGB")
            image_rgb.paste(Image.blend(image_rgb,Image.new("RGB",image.size,"orange"),.40),
                            mask=Image.fromarray(255*masks.max(0)))
            image_rgb.save(overlay)
            record.update(masks=artifact.name,overlay=overlay.name,threshold=.5,foreground_classes=names)
        report["results"][name]=record
        del network
        if device.type=="cuda": torch.cuda.empty_cache()
    destination=output/"prediction.json"
    destination.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    return report

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("image",type=Path)
    parser.add_argument("--modality",choices=MODALITIES,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--score-threshold",type=float,default=.30)
    args=parser.parse_args()
    print(json.dumps(predict_all(args.image,args.modality,args.output,args.score_threshold),indent=2))

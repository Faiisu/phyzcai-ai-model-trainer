import sys,json,time
from pathlib import Path
from PIL import Image
sys.path.insert(0,'model/subway-cctv-person-detector');sys.path.insert(0,'tools/persondet')
import infer_onnx as I
from common import coco_eval
G=json.load(open('runs/persondet/gt_all.json'));s=I.load('model/subway-cctv-person-detector/onnx/rfdetr-small.onnx',['CPUExecutionProvider']);print(s.get_providers())
dets=[];lat=[]
for im in G['images']:
    img=Image.open(Path('dataset/label-reviewed-dataset/images')/im['file_name']);t=time.time()
    for x0,y0,x1,y1,sc in I.detect(s,img,0.001): dets.append(dict(image_id=im['id'],category_id=1,bbox=[x0,y0,x1-x0,y1-y0],score=sc))
    lat.append(time.time()-t)
r=coco_eval('runs/persondet/gt_all.json',dets);print('ONNX CPU',{k:round(float(v),3) for k,v in r.items()},'cpu ms median',round(1000*sorted(lat)[len(lat)//2],1))

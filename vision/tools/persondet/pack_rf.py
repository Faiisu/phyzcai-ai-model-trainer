import torch,json,sys,time
from pathlib import Path
from PIL import Image
sys.path.insert(0,'tools/persondet')
import rfdetr
src='/home/air-520/.cache/roboflow/models/rf-detr-small.pth';out=Path('model/subway-cctv-person-detector')
c=torch.load(src,map_location='cpu',weights_only=False)
torch.save({'model':c['model'],'args':c['args']},out/'rf-detr-small-weights.pth')
print('slim size MB',(out/'rf-detr-small-weights.pth').stat().st_size/1e6)
m=rfdetr.RFDETRSmall(pretrain_weights=str(out/'rf-detr-small-weights.pth'))
G=json.load(open('runs/persondet/gt_all.json'));IMG=Path('dataset/label-reviewed-dataset/images')
gts={};[gts.setdefault(a['image_id'],[]).append(a) for a in G['annotations']]
def iou(a,b):
    x0=max(a[0],b[0]);y0=max(a[1],b[1]);x1=min(a[0]+a[2],b[0]+b[2]);y1=min(a[1]+a[3],b[1]+b[3]);i=max(0,x1-x0)*max(0,y1-y0);return i/(a[2]*a[3]+b[2]*b[3]-i+1e-9)
from common import coco_eval
dets=[];allp={}
for im in G['images']:
    d=m.predict(Image.open(IMG/im['file_name']).convert('RGB'),threshold=0.001)
    allp[im['id']]=[(s,[b[0],b[1],b[2]-b[0],b[3]-b[1]]) for b,s,cl in zip(d.xyxy.tolist(),d.confidence.tolist(),d.class_id.tolist()) if cl==1]
    dets+= [dict(image_id=im['id'],category_id=1,bbox=b,score=s) for s,b in allp[im['id']]]
r=coco_eval('runs/persondet/gt_all.json',dets);print('slim weights',{k:round(v,3) for k,v in r.items()})
thr=r['thr'];res={}
for t in sorted({round(thr,2),0.3,0.5,0.7}):
    TP=FP=FN=0
    for im in G['images']:
        P=sorted([x for x in allp[im['id']] if x[0]>=t],reverse=True);g=gts.get(im['id'],[]);used=set();tp=0
        for s,b in P:
            best=-1;bi=.5
            for j,a in enumerate(g):
                if j in used: continue
                v=iou(b,a['bbox'])
                if v>=bi: bi=v;best=j
            if best>=0: used.add(best);tp+=1
        TP+=tp;FP+=len(P)-tp;FN+=len(g)-tp
    res[str(t)]=dict(TP=TP,FP=FP,FN=FN,P=round(TP/max(TP+FP,1),3),R=round(TP/(TP+FN),3))
    print(t,res[str(t)])
json.dump(dict(metrics=r,counts=res),open('runs/persondet/rf_small_counts.json','w'),indent=1)
try:
    m.export(output_dir=str(out/'onnx'));print(list((out/'onnx').iterdir()))
except Exception as e: print('export fail',repr(e)[:300])

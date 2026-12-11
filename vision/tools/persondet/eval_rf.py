import sys,json,time,torch,rfdetr
from pathlib import Path
from PIL import Image
sys.path.insert(0,str(Path(__file__).parent))
from common import coco_eval
gt_path,imgdir,out=sys.argv[1:4];names=sys.argv[4:]
G=json.load(open(gt_path));res=json.load(open(out)) if Path(out).exists() else {}
for n in names:
    if n in res: continue
    mod=getattr(rfdetr,n)(); 
    try: mod.optimize_for_inference()
    except Exception as e: print('opt fail',e)
    pid=1  # rfdetr returns COCO category ids (person=1)
    dets=[];lat=[]
    for im in G['images']:
        img=Image.open(Path(imgdir)/im['file_name']).convert('RGB')
        torch.cuda.synchronize();t=time.time();d=mod.predict(img,threshold=0.001);torch.cuda.synchronize();lat.append(time.time()-t)
        for b,s,c in zip(d.xyxy.tolist(),d.confidence.tolist(),d.class_id.tolist()):
            if c==pid: dets.append(dict(image_id=im['id'],category_id=1,bbox=[b[0],b[1],b[2]-b[0],b[3]-b[1]],score=s))
    m=coco_eval(gt_path,dets);m['ms']=1000*sorted(lat[5:])[len(lat[5:])//2]
    m['params_M']=sum(p.numel() for p in mod.model.model.parameters())/1e6 if hasattr(mod,'model') else 0
    res[n]=m;print(n,{k:round(v,3) for k,v in m.items()},flush=True);json.dump(res,open(out,'w'),indent=1)

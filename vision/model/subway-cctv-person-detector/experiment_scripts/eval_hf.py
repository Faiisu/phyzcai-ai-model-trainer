import sys,json,time,torch
from pathlib import Path
from PIL import Image
sys.path.insert(0,str(Path(__file__).parent))
from common import coco_eval
from transformers import AutoImageProcessor,AutoModelForObjectDetection
gt_path,imgdir,out=sys.argv[1:4]; models=sys.argv[4:]
G=json.load(open(gt_path)); res=json.load(open(out)) if Path(out).exists() else {}
for m in models:
    if m in res: continue
    try:
        proc=AutoImageProcessor.from_pretrained(m); mod=AutoModelForObjectDetection.from_pretrained(m).cuda().eval().half()
    except Exception as e: print('FAIL',m,e); continue
    pid=[k for k,v in mod.config.id2label.items() if v=='person'][0]
    dets=[];lat=[]
    for im in G['images']:
        img=Image.open(Path(imgdir)/im['file_name']).convert('RGB')
        inp=proc(images=img,return_tensors='pt').to('cuda'); inp['pixel_values']=inp['pixel_values'].half()
        torch.cuda.synchronize();t=time.time()
        with torch.no_grad(): o=mod(**inp)
        torch.cuda.synchronize();lat.append(time.time()-t)
        r=proc.post_process_object_detection(o,threshold=0.001,target_sizes=[img.size[::-1]])[0]
        for s,l,b in zip(r['scores'].tolist(),r['labels'].tolist(),r['boxes'].tolist()):
            if l==pid: dets.append(dict(image_id=im['id'],category_id=1,bbox=[b[0],b[1],b[2]-b[0],b[3]-b[1]],score=s))
    r=coco_eval(gt_path,dets); r['ms']=1000*sorted(lat[5:])[len(lat[5:])//2]; r['params_M']=sum(p.numel() for p in mod.parameters())/1e6
    res[m]=r; print(m,{k:round(v,3) for k,v in r.items()},flush=True)
    json.dump(res,open(out,'w'),indent=1); del mod; torch.cuda.empty_cache()

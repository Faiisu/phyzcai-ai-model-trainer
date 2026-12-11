import sys,json,time,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from common import coco_eval
from mmdet.apis import init_detector,inference_detector
import mmdet,urllib.request
gt_path,imgdir,out=sys.argv[1:4]; specs=sys.argv[4:]   # cfg|url
G=json.load(open(gt_path)); res=json.load(open(out)) if Path(out).exists() else {}
root=Path(mmdet.__file__).parent/'.mim'/'configs'
for sp in specs:
    cfg,url=sp.split('|'); name=Path(cfg).stem
    if name in res: continue
    w=Path('w')/Path(url).name
    if not w.exists(): urllib.request.urlretrieve(url,w)
    mod=init_detector(str(root/cfg),str(w),device='cuda:0'); mod.cfg.model.test_cfg=None if False else mod.cfg.model.get('test_cfg')
    dets=[];lat=[]
    for im in G['images']:
        p=str(Path(imgdir)/im['file_name'])
        torch.cuda.synchronize();t=time.time()
        r=inference_detector(mod,p).pred_instances
        torch.cuda.synchronize();lat.append(time.time()-t)
        keep=r.labels==0
        for s,b in zip(r.scores[keep].tolist(),r.bboxes[keep].tolist()):
            dets.append(dict(image_id=im['id'],category_id=1,bbox=[b[0],b[1],b[2]-b[0],b[3]-b[1]],score=s))
    m=coco_eval(gt_path,dets); m['ms']=1000*sorted(lat[5:])[len(lat[5:])//2]; m['params_M']=sum(p.numel() for p in mod.parameters())/1e6
    res[name]=m; print(name,{k:round(v,3) for k,v in m.items()},flush=True)
    json.dump(res,open(out,'w'),indent=1); del mod; torch.cuda.empty_cache()

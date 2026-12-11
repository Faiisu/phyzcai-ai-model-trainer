import sys,json,torch,numpy as np
from pathlib import Path
from PIL import Image
from transformers import AutoImageProcessor,AutoModelForObjectDetection
G=json.load(open('runs/persondet/gt_all.json'));Z=json.load(open('runs/persondet/zs_hf.json'));IMG=Path('dataset/label-reviewed-dataset/images')
gts={};[gts.setdefault(a['image_id'],[]).append(a) for a in G['annotations']]
def iou(a,b):
    x0=max(a[0],b[0]);y0=max(a[1],b[1]);x1=min(a[0]+a[2],b[0]+b[2]);y1=min(a[1]+a[3],b[1]+b[3]);i=max(0,x1-x0)*max(0,y1-y0)
    return i/(a[2]*a[3]+b[2]*b[3]-i+1e-9)
for m in sys.argv[1:]:
    thr=Z[m]['thr'];proc=AutoImageProcessor.from_pretrained(m);mod=AutoModelForObjectDetection.from_pretrained(m).cuda().eval().half()
    pid=[k for k,v in mod.config.id2label.items() if v=='person'][0];TP=FP=FN=0;role={'Customer':[0,0],'Employee':[0,0]};fpimgs=[]
    for im in G['images']:
        img=Image.open(IMG/im['file_name']).convert('RGB');inp=proc(images=img,return_tensors='pt').to('cuda');inp['pixel_values']=inp['pixel_values'].half()
        with torch.no_grad(): o=mod(**inp)
        r=proc.post_process_object_detection(o,threshold=thr,target_sizes=[img.size[::-1]])[0]
        P=sorted([(s,[b[0],b[1],b[2]-b[0],b[3]-b[1]]) for s,l,b in zip(r['scores'].tolist(),r['labels'].tolist(),r['boxes'].tolist()) if l==pid],reverse=True)
        g=gts.get(im['id'],[]);used=set();tp=0
        for s,b in P:
            best=-1;bi=.5
            for j,a in enumerate(g):
                if j in used: continue
                v=iou(b,a['bbox'])
                if v>=bi: bi=v;best=j
            if best>=0: used.add(best);tp+=1
        fp=len(P)-tp;fn=len(g)-tp;TP+=tp;FP+=fp;FN+=fn
        for j,a in enumerate(g): role[a['role']][0]+=1;role[a['role']][1]+=(j in used)
        if fp: fpimgs.append((fp,im['file_name']))
    P_=TP/(TP+FP);R_=TP/(TP+FN)
    print(f'{m} thr={thr:.2f} IoU>=0.5: TP={TP} FP={FP} FN={FN} | P={P_:.3f} R={R_:.3f} F1={2*P_*R_/(P_+R_):.3f}')
    print('  recall by role:',{k:f'{v[1]}/{v[0]}={v[1]/v[0]:.3f}' for k,v in role.items()},' images with FP:',len(fpimgs))
    del mod;torch.cuda.empty_cache()

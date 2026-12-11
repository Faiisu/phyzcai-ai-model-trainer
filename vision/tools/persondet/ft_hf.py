import sys,json,time,random,re,argparse,torch,numpy as np
from pathlib import Path
from PIL import Image
sys.path.insert(0,str(Path(__file__).parent))
from common import coco_eval
from transformers import AutoImageProcessor,AutoModelForObjectDetection
ap=argparse.ArgumentParser();ap.add_argument('--model');ap.add_argument('--name');ap.add_argument('--ep',type=int,default=25)
ap.add_argument('--bs',type=int,default=2);ap.add_argument('--acc',type=int,default=4);ap.add_argument('--lr',type=float,default=2e-5)
ap.add_argument('--size',type=int,default=640);a=ap.parse_args()
IMG=Path('dataset/label-reviewed-dataset/images');G=json.load(open('runs/persondet/gt_all.json'))
def fno(n): m=re.search(r'frame_(\d+)',n); return int(m.group(1)) if m else 0
order=sorted(G['images'],key=lambda i:fno(i['file_name']))
val_ids={im['id'] for k,im in enumerate(order) if (k//8)%5==4}
tr=[i for i in G['images'] if i['id'] not in val_ids];va=[i for i in G['images'] if i['id'] in val_ids]
by={};[by.setdefault(x['image_id'],[]).append(x['bbox']) for x in G['annotations']]
print('train',len(tr),'val',len(va),flush=True)
proc=AutoImageProcessor.from_pretrained(a.model,size={'height':a.size,'width':a.size},do_resize=True)
mod=AutoModelForObjectDetection.from_pretrained(a.model).cuda()
if hasattr(mod.config,'gradient_checkpointing'): pass
def load(im,aug):
    img=Image.open(IMG/im['file_name']).convert('RGB');W,H=img.size;bx=[list(b) for b in by.get(im['id'],[])]
    if aug:
        if random.random()<.5: img=img.transpose(Image.FLIP_LEFT_RIGHT);bx=[[W-x-w,y,w,h] for x,y,w,h in bx]
        if random.random()<.5: # vertical flip is valid for overhead/fisheye? skip
            pass
        from torchvision.transforms import ColorJitter
        img=ColorJitter(.3,.3,.3,.02)(img)
        s=random.uniform(.7,1.0) if random.random()<.5 else 1  # random crop
        if s<1:
            cw,ch=int(W*s),int(H*s);x0=random.randint(0,W-cw);y0=random.randint(0,H-ch);img=img.crop((x0,y0,x0+cw,y0+ch))
            nb=[]
            for x,y,w,h in bx:
                X0=max(x,x0)-x0;Y0=max(y,y0)-y0;X1=min(x+w,x0+cw)-x0;Y1=min(y+h,y0+ch)-y0
                if X1-X0>8 and Y1-Y0>8 and (X1-X0)*(Y1-Y0)>.4*w*h: nb.append([X0,Y0,X1-X0,Y1-Y0])
            bx=nb;W,H=cw,ch
    ann=[dict(bbox=b,category_id=0,area=b[2]*b[3],iscrowd=0) for b in bx]
    return img,dict(image_id=im['id'],annotations=ann)
def coll(batch):
    imgs,anns=zip(*[load(i,True) for i in batch]);e=proc(images=list(imgs),annotations=list(anns),return_tensors='pt')
    return e
dl=torch.utils.data.DataLoader(tr,batch_size=a.bs,shuffle=True,collate_fn=coll,num_workers=2,drop_last=True)
bb=[p for n,p in mod.named_parameters() if 'backbone' in n];ot=[p for n,p in mod.named_parameters() if 'backbone' not in n]
opt=torch.optim.AdamW([dict(params=bb,lr=a.lr*.1),dict(params=ot,lr=a.lr)],weight_decay=1e-4)
tot=a.ep*len(dl)//a.acc;sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=[a.lr*.1,a.lr],total_steps=tot+5,pct_start=.1)
scaler=torch.cuda.amp.GradScaler()
def evaluate():
    mod.eval();dets=[]
    for im in va:
        img=Image.open(IMG/im['file_name']).convert('RGB');inp=proc(images=img,return_tensors='pt').to('cuda')
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16): o=mod(pixel_values=inp['pixel_values'])
        o.logits=o.logits.float();o.pred_boxes=o.pred_boxes.float()
        r=proc.post_process_object_detection(o,threshold=0.001,target_sizes=[img.size[::-1]])[0]
        for s,l,b in zip(r['scores'].tolist(),r['labels'].tolist(),r['boxes'].tolist()):
            if l==0: dets.append(dict(image_id=im['id'],category_id=1,bbox=[b[0],b[1],b[2]-b[0],b[3]-b[1]],score=s))
    mod.train();return coco_eval('runs/persondet/gt_all.json',dets,[i['id'] for i in va])
print('zero-shot val',{k:round(v,3) for k,v in evaluate().items()},flush=True)
best=0;hist=[];mod.train();step=0
for ep in range(a.ep):
    t=time.time();L=0
    for i,b in enumerate(dl):
        b={k:(v.cuda() if hasattr(v,'cuda') else v) for k,v in b.items()};b['labels']=[{k:v.cuda() for k,v in l.items()} for l in b['labels']]
        with torch.autocast('cuda',dtype=torch.float16): out=mod(**b)
        loss=out.loss/a.acc;scaler.scale(loss).backward();L+=out.loss.item()
        if (i+1)%a.acc==0:
            scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(mod.parameters(),1.0);scaler.step(opt);scaler.update();opt.zero_grad();sch.step()
    if (ep+1)%3==0 or ep==a.ep-1:
        m=evaluate();m['ep']=ep+1;hist.append(m);print(ep+1,round(L/len(dl),3),{k:round(v,3) for k,v in m.items()},f'{time.time()-t:.0f}s mem={torch.cuda.max_memory_allocated()/1e9:.1f}G',flush=True)
        if m['AP']>best: best=m['AP'];mod.save_pretrained(f'runs/persondet/{a.name}');proc.save_pretrained(f'runs/persondet/{a.name}')
    else: print(ep+1,round(L/len(dl),3),f'{time.time()-t:.0f}s',flush=True)
json.dump(dict(args=vars(a),hist=hist,best_AP=best),open(f'runs/persondet/ft_{a.name}.json','w'),indent=1)

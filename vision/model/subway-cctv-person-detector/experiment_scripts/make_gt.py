import json,sys
from pathlib import Path
D=Path(sys.argv[1]); out=Path(sys.argv[2])
imgs=[];anns=[];aid=1
from PIL import Image
for i,l in enumerate(open(D/'annotations.jsonl')):
    r=json.loads(l); name=Path(r['image']).name
    p=D/'images'/name
    assert p.exists(),p
    imgs.append(dict(id=i+1,file_name=name,width=r['width'],height=r['height']))
    for o in r.get('objects',r.get('annotations',[])):
        if 'xywh' in o: x,y,w,h=o['xywh']
        else: x0,y0,x1,y1=o['bbox_px']; x,y,w,h=x0,y0,x1-x0,y1-y0
        anns.append(dict(id=aid,image_id=i+1,category_id=1,bbox=[x,y,w,h],area=w*h,iscrowd=0,role=o['label']));aid+=1
json.dump(dict(images=imgs,annotations=anns,categories=[dict(id=1,name='person')]),open(out,'w'))
print(len(imgs),len(anns))

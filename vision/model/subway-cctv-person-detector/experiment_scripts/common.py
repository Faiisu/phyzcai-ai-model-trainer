import json,numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import io,contextlib
def coco_eval(gt_path,dets,img_ids=None):
    """dets: list of dict(image_id,category_id=1,bbox xywh,score). returns metrics"""
    with contextlib.redirect_stdout(io.StringIO()):
        gt=COCO(gt_path)
        if not dets: return dict(AP=0,AP50=0,AP75=0,APs=0,APm=0,APl=0,AR100=0,bestF1=0,P=0,R=0,thr=0)
        dt=gt.loadRes(dets); E=COCOeval(gt,dt,'bbox')
        if img_ids is not None: E.params.imgIds=list(img_ids)
        E.evaluate();E.accumulate();E.summarize()
    s=E.stats
    # best-F1 operating point at IoU .5 (area all, maxDet 100)
    p=E.eval['precision'][0,:,0,0,2]; sc=E.eval['scores'][0,:,0,0,2]; rec=E.params.recThrs
    f=2*p*rec/np.maximum(p+rec,1e-9); i=int(np.argmax(f))
    return dict(AP=s[0],AP50=s[1],AP75=s[2],APs=s[3],APm=s[4],APl=s[5],AR100=s[8],bestF1=float(f[i]),P=float(p[i]),R=float(rec[i]),thr=float(sc[i]))

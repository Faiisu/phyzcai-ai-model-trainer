import torch
c=torch.load('/home/air-520/.cache/roboflow/models/rf-detr-small.pth',map_location='cpu',weights_only=False)
print(type(c),list(c.keys()) if isinstance(c,dict) else '')
for k,v in c.items():
    if isinstance(v,dict): print(k,len(v),sum(x.numel() for x in v.values() if hasattr(x,'numel'))/1e6)
print(c.get('args') and {k:getattr(c['args'],k) for k in ['resolution','num_classes','encoder','pretrained_encoder'] if hasattr(c['args'],k)})

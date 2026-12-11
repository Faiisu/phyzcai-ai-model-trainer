import rfdetr
from PIL import Image
m=rfdetr.RFDETRSmall()
cn=m.class_names;print(type(cn),list(cn.items())[:3] if isinstance(cn,dict) else cn[:3])
im=Image.open('dataset/label-reviewed-dataset/images/frame_00069_t0013.795_c1_s3.jpg').convert('RGB')
d=m.predict(im,threshold=0.3);print(d.xyxy[:3],d.confidence[:3],d.class_id[:3],len(d))

import rfdetr
m=rfdetr.RFDETRSmall(pretrain_weights='model/subway-cctv-person-detector/rf-detr-small-weights.pth')
m.export(output_dir='model/subway-cctv-person-detector/onnx')

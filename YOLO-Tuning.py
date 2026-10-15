from ultralytics import YOLO

model = YOLO("yolo26n.pt")

space = {
    # optimization (AdamW)
    "lr0": (1e-4, 5e-3),
    "lrf": (0.01, 1.0),
    "weight_decay": (1e-4, 1e-3),
    # loss balance
    "box": (4.0, 12.0),
    "cls": (0.2, 2.0),
    # augmentation
    "mosaic": (0.3, 1.0),
    "mixup": (0.0, 0.3),
    "scale": (0.2, 0.9),
    "translate": (0.0, 0.3),
    "hsv_s": (0.0, 0.8),
    "hsv_v": (0.0, 0.5),
}

model.tune(
    data="Datasets/V2 - Traffic Signs/data.yaml", epochs=10, iterations=15,
    optimizer="AdamW", imgsz=640, space=space,
    plots=True, save=True, val=False,
)
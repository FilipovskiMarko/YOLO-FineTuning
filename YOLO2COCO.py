import os
import json
import cv2 as cv
from pathlib import Path
import numpy as np

WD = Path("/home/filmar/Projects/ImageContentRecognition/")
IMGS_PATH = WD / Path("Datasets/car/valid/images")
LABELS_PATH = WD / Path("Datasets/car/valid/labels")
output = WD / Path("_annotations.coco.json")



date = "2024-06-16 02:30:32"
id = 0
ann_id = 0

imgs, anno = [], []
for filename in os.listdir(IMGS_PATH):
    name_without_ext, ext = os.path.splitext(filename)

    img = cv.imread(IMGS_PATH/filename)
    h, w, _ = img.shape

    imagedata = {
        "id" :             id,
        "width":            w,
        "height":           h,
        "file_name": filename,
        "date_captured": date
    }

    label = name_without_ext + ".txt"
    category_ids, bboxs = [], []
    with open(LABELS_PATH/label, "r") as file:
        while (line := file.readline()) and line != "":
            line = [float(val) for val in line.split(" ")]

            category_ids.append((line[0]))
            bboxs.append([line[1] * w, line[2] * h, line[3] * w, line[4] * h])
        
    

    imgs.append(imagedata)
    for cat_id, bbox in zip(category_ids, bboxs):
        annotations = {
                "id":       ann_id, 
                "image_id": id,
                "category_id": cat_id,
                "bbox": bbox
            }
        anno.append(annotations)
        ann_id += 1

    id += 1


categories = ['Green Light', 'Red Light', 'Speed Limit 10', 'Speed Limit 100', 'Speed Limit 110', 'Speed Limit 120', 'Speed Limit 20', 'Speed Limit 30', 'Speed Limit 40', 'Speed Limit 50', 'Speed Limit 60', 'Speed Limit 70', 'Speed Limit 80', 'Speed Limit 90', 'Stop']

cats = []
for i, cat in enumerate(categories):
    cats.append({
        "id" : i,
        "name" : cat,
    })

COCO_ANNOTATIONS = {
    "images" : imgs,
    "annotations" : anno,
    "categories" : cats
}


with open(output, "w") as file:
    json.dump(COCO_ANNOTATIONS, file, indent=4)
        





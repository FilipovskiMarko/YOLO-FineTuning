from rfdetr import RFDETRNano
from pathlib import Path

WD = Path("/home/filmar/Projects/ImageContentRecognition/")
DATASET = WD / Path("Datasets/V2 - Traffic Signs")
OUTPUT = WD / Path("runsRF-DETR/train")

model = RFDETRNano()

# Train with custom hyperparameters
model.train(dataset_dir=DATASET, output_dir=OUTPUT, epochs=40, 
            lr=0.00013031035508677237, 
            lr_encoder=0.00027820959348488257, 
            weight_decay=1.9260163880943404e-05, 
            batch_size=1
        )
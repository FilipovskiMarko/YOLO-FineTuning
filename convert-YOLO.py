from ultralytics import YOLO

# Load a model
model = YOLO("YOLO-Results/train_40ep_tune/weights/best.pt")  # load a custom-trained model

# Export the model
model.export(format="ncnn")  # export the model to NCNN format

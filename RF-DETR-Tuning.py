import optuna
from pyparsing import line
from rfdetr import RFDETRNano, RFDETRSmall
from pathlib import Path

def best_val_map(run_dir):
    # read the best val mAP from the run's logs
    # this is a placeholder implementation; you need to implement it based on your logging setup
    log_file = Path(run_dir) / "metrics.csv"
    if not log_file.exists():
        return 0.0
    
    max_mAP = 0.0
    with open(log_file, "r") as f:
        first_line = f.readline()  
        index = first_line.strip().split(",").index("val/mAP_50_95")

        other_lines = f.readlines()
        lines = [line.strip().split(",") for line in other_lines]
        for line in lines:
            if line[index] != "":
                max_mAP = max(max_mAP, float(line[index]))

    return max_mAP

def objective(trial):
    out = f"runsRF-DETR/trial_{trial.number}"
    RFDETRNano().train(
        dataset_dir="Datasets/V2 - Traffic Signs", epochs=10, batch_size="auto", output_dir=out,
        lr_scheduler="cosine",
        aug_config={"RandomBrightnessContrast": {"p": 0.5}, "GaussianBlur": {"p": 0.2}},  # no flip
        lr=trial.suggest_float("lr", 3e-5, 3e-4, log=True),
        lr_encoder=trial.suggest_float("lr_encoder", 1e-5, 3e-4, log=True),
        weight_decay=trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True),
    )
    return best_val_map(out)  # your helper: read best val mAP from the run's logs

optuna.create_study(direction="maximize").optimize(objective, n_trials=15)


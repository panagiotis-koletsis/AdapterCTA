import optuna
import time

from cta_full_pipeline import main
from functions import get_config


def objective(trial):
    config = get_config()
    config["PHASE"] = "VAL"
    config["K"] = trial.suggest_int("K", 3, 15)  # choose a suitable range
    config["COS_SIM_TRHRESHOLD"] = trial.suggest_float(
        "COS_SIM_TRHRESHOLD", 0.85, 1.0
    )

    metrics = main(config)
    return metrics["micro_f1"]


start_time = time.time()

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=30)



end_time = time.time()
print("Total execution time:", end_time - start_time, "seconds")


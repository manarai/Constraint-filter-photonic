import yaml
from pathlib import Path

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def load_schedule(schedule_name, schedules_dir="configs/schedules"):
    path = Path(schedules_dir) / f"{schedule_name}.yaml"
    with open(path, 'r') as f:
        return yaml.safe_load(f)

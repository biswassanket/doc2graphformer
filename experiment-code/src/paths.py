from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
CFGM = CONFIGS
OUTPUTS = ROOT / "outputs"
RUNS = OUTPUTS / "runs"
RESULTS = OUTPUTS / "results"
IMGS = OUTPUTS / "images"
TRAIN_SAMPLES = OUTPUTS / "train_samples"
TEST_SAMPLES = OUTPUTS / "test_samples"
INFERENCE = ROOT / "inference"


def set_paths(data_dir=None, checkpoint_dir=None):
    global DATA, CHECKPOINTS, FUNSD_TRAIN, FUNSD_TEST, XFUND_TRAIN, XFUND_TEST
    DATA = data_dir.resolve() if data_dir else ROOT / "data"
    CHECKPOINTS = checkpoint_dir.resolve() if checkpoint_dir else ROOT / "checkpoints"
    FUNSD_TRAIN = DATA / "FUNSD" / "training_data"
    FUNSD_TEST = DATA / "FUNSD" / "testing_data"
    XFUND_TRAIN = DATA / "XFUND" / "training_data"
    XFUND_TEST = DATA / "XFUND" / "testing_data"


set_paths()

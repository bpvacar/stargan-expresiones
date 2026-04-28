import os

# --- Paths ---
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "celeba")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
SAMPLE_DIR = os.path.join(PROJECT_ROOT, "results", "samples")
EVAL_DIR = os.path.join(PROJECT_ROOT, "results", "evaluation")

# --- Dataset ---
SELECTED_ATTRS = [
    "Smiling",
    "Mouth_Slightly_Open",
    "Narrow_Eyes",
    "Arched_Eyebrows",
    "High_Cheekbones",
]
NUM_DOMAINS = len(SELECTED_ATTRS)
IMAGE_SIZE = 128
CROP_SIZE = 178

# --- Model ---
G_CONV_DIM = 64
D_CONV_DIM = 64
G_NUM_RESBLOCKS = 6

# --- Training ---
BATCH_SIZE = 16
NUM_ITERS = 200000
NUM_ITERS_DECAY = 100000  # start linear LR decay here
N_CRITIC = 1
LR = 1e-4
BETA1 = 0.5
BETA2 = 0.999
LAMBDA_CLS = 1.0
LAMBDA_REC = 10.0
LAMBDA_GP = 10.0
NUM_WORKERS = 0  # MPS requirement

# --- Logging ---
LOG_INTERVAL = 100
SAMPLE_INTERVAL = 5000
CHECKPOINT_INTERVAL = 10000

# --- Evaluation ---
FID_NUM_SAMPLES = 5000

# --- Device ---
def get_device():
    import torch
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

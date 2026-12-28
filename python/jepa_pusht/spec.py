"""Constants shared by training, export and the integer reference."""

IMG_SIZE = 64
ACTION_DIM = 2
ACTION_BLOCK = 5
HORIZON = 5
ACTION_SPAN = ACTION_DIM * ACTION_BLOCK
PLAN_LEN = HORIZON * ACTION_SPAN
TEACHER_LATENT = 192
TEACHER_BYTES = 72_290_721

# Fixed point. One action LSB is 1/8192 of a dataset standard deviation.
ACT_MAX = 32767
ACTION_LIMIT = 32767
ACTION_ONE = 8192
PIXEL_SCALE = 1.0 / 255.0  # q = 2p - 255 in [-255, 255] represents x in [-1, 1]
MULT_BITS = 24
MAX_SHIFT = 62

# LeWM's Push-T planning budget and evaluation protocol.
CEM_SAMPLES = 300
CEM_ELITES = 30
CEM_ITERS = 30
CEM_SEED = 42
EVAL_BUDGET = 50

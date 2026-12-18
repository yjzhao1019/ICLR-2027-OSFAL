from yacs.config import CfgNode as CN

# -----------------------------------------------------------------------------
# Convention about Training / Test specific parameters
# -----------------------------------------------------------------------------
# Whenever an argument can be either used for training or for testing, the
# corresponding name will be post-fixed by a _TRAIN for a training parameter,

# -----------------------------------------------------------------------------
# Config definition
# -----------------------------------------------------------------------------

_C = CN()
# -----------------------------------------------------------------------------
# MODEL
# -----------------------------------------------------------------------------
_C.MODEL = CN()
# Using cuda or cpu for training
_C.MODEL.DEVICE = "cuda"
# ID number of GPU
_C.MODEL.DEVICE_ID = '0'
# Name of backbone
_C.MODEL.NAME = 'transformer'
# Last stride of backbone
_C.MODEL.LAST_STRIDE = 1
# Path to pretrained model of backbone
_C.MODEL.PRETRAIN_PATH = ''

# Use ImageNet pretrained model to initialize backbone or use self trained model to initialize the whole model
# Options: 'imagenet' , 'self' , 'finetune'
_C.MODEL.PRETRAIN_CHOICE = 'imagenet'

# If train with BNNeck, options: 'bnneck' or 'no'
_C.MODEL.NECK = 'bnneck'
# If train loss include center loss, options: 'yes' or 'no'. Loss with center loss has different optimizer configuration
_C.MODEL.IF_WITH_CENTER = 'no'

_C.MODEL.ID_LOSS_TYPE = 'softmax'
_C.MODEL.ID_LOSS_WEIGHT = 1.0
_C.MODEL.TRIPLET_LOSS_WEIGHT = 1.0
_C.MODEL.PCA_LOSS_WEIGHT = 0.0
_C.MODEL.GPD_MOMENTUM = 0.2
_C.MODEL.GAUSS_ALIGN_LOSS_WEIGHT = 0.0
_C.MODEL.GAUSS_ALIGN_WARMUP_EPOCHS = 0
_C.MODEL.GAUSS_ALIGN_GROUP = 'modality'
_C.MODEL.GAUSS_ALIGN_MEAN_METRIC = 'cosine'
_C.MODEL.GAUSS_ALIGN_DIM_NORM = True
_C.MODEL.GAUSS_ALIGN_MEAN_WEIGHT = 1.0
_C.MODEL.GAUSS_ALIGN_VAR_WEIGHT = 1.0
_C.MODEL.GAUSS_ALIGN_MIN_SAMPLES_PER_GROUP = 2
_C.MODEL.FCRL_LOSS_WEIGHT = 0.0
_C.MODEL.FCRL_MODE = 'both'
_C.MODEL.FCRL_LAMBDA_HIGH = 1.0
_C.MODEL.FCRL_HIDDEN_CHANNELS = 64
_C.MODEL.FCRL_WARMUP_EPOCHS = 0
_C.MODEL.FCRL_RAMPUP_EPOCHS = 0
_C.MODEL.FCRL_TEMPERATURE = 0.2
_C.MODEL.FCRL_HIGH_CUTOFF = 0.35
_C.MODEL.FCRL_USE_LEARNABLE_MASK = False
_C.MODEL.FCRL_FEATURE_LAYER = 0
_C.MODEL.FCRL_SAME_VIEW_ONLY = False
_C.MODEL.BACKBONE_VIEW_LOSS_WEIGHT = 0.0
_C.MODEL.BACKBONE_VIEW_LOSS_LAYER = 8
_C.MODEL.BACKBONE_VIEW_LOSS_LAYERS = ()
_C.MODEL.BACKBONE_VIEW_LOSS_TEMPERATURE = 0.20
_C.MODEL.BACKBONE_VIEW_LOSS_WARMUP_EPOCHS = 0
_C.MODEL.BACKBONE_VIEW_LOSS_RAMPUP_EPOCHS = 0
_C.MODEL.BACKBONE_VIEW_ADAPTIVE_LAYER_SELECTION = False
_C.MODEL.BACKBONE_VIEW_ADAPTIVE_EMA_MOMENTUM = 0.99
_C.MODEL.BACKBONE_VIEW_CONSENSUS_ANNEAL_ENABLED = False
_C.MODEL.BACKBONE_VIEW_CONSENSUS_UPDATE_INTERVAL = 20
_C.MODEL.BACKBONE_VIEW_CONSENSUS_EMA_MOMENTUM = 0.90
_C.MODEL.BACKBONE_VIEW_CONSENSUS_MIN_SCALE = 0.0
_C.MODEL.BACKBONE_VIEW_CONSENSUS_START_EPOCH = 1
_C.MODEL.BACKBONE_VIEW_SOFT_LAYER_WEIGHTING = False
_C.MODEL.BACKBONE_VIEW_SOFT_FREEZE_EPOCH = 30
_C.MODEL.BACKBONE_VIEW_TRANSITION_BOUNDARY_SELECTION = False
_C.MODEL.BACKBONE_VIEW_TRANSITION_DYNAMIC_ROUTING = False
_C.MODEL.BACKBONE_VIEW_TRANSITION_TAIL_SUPERVISION = False
_C.MODEL.BACKBONE_VIEW_TRANSITION_FOLDS = 5
_C.MODEL.BACKBONE_VIEW_TRANSITION_PARTITION_SEEDS = (1234, 42, 2026)
_C.MODEL.BACKBONE_VIEW_TRANSITION_MIN_SCORE_EPOCH = 5
_C.MODEL.BACKBONE_VIEW_TRANSITION_STABILITY_EPOCHS = 3
_C.MODEL.BACKBONE_VIEW_TRANSITION_DEADLINE_EPOCH = 30
_C.MODEL.BACKBONE_VIEW_TRANSITION_MACRO_VOTE_FRACTION = 0.80
_C.MODEL.BACKBONE_VIEW_TRANSITION_MODALITY_VOTE_FRACTION = 0.6666666667
_C.MODEL.BACKBONE_VIEW_TRANSITION_MODALITY_TOTAL_FRACTION = 0.80
# Transition Residual Cancellation Module (TRCM). At the selected semantic
# boundary, a zero-initialized full-dimensional gate modulates the native CLS
# residual of the next Transformer block. Its objective asks this residual to
# cancel the stopped Ground/Aerial prototype gap while preserving within-view
# identity geometry already formed at the boundary.
_C.MODEL.TRANSITION_RESIDUAL_GATE_ENABLED = False
_C.MODEL.TRANSITION_RESIDUAL_GATE_BOUNDARY_LAYER = 8
_C.MODEL.TRANSITION_RESIDUAL_GATE_MAX_MODULATION = 0.10
_C.MODEL.TRANSITION_RESIDUAL_PRESERVE_WEIGHT = 1.0
# Progressive View Residual Orthogonal Transport (PVROT).  A single shared
# full-rank skew generator defines inverse Ground/Aerial Cayley trajectories.
# Only native CLS increments from START_LAYER through END_LAYER are rotated;
# patch tokens and residual magnitudes are unchanged.
_C.MODEL.PROGRESSIVE_VIEW_RESIDUAL_TRANSPORT_ENABLED = False
_C.MODEL.PROGRESSIVE_VIEW_RESIDUAL_TRANSPORT_START_LAYER = 9
_C.MODEL.PROGRESSIVE_VIEW_RESIDUAL_TRANSPORT_END_LAYER = 12
_C.MODEL.PROGRESSIVE_VIEW_RESIDUAL_TRANSPORT_LOSS_WEIGHT = 0.0
# Output-level, backbone-agnostic view supervision. This is intentionally
# separate from BACKBONE_VIEW_LOSS, which attaches InfoNCE to a chosen block.
_C.MODEL.CROSS_VIEW_RELATIONAL_LOSS_WEIGHT = 0.0
_C.MODEL.CROSS_VIEW_RELATIONAL_TEMPERATURE = 0.10
_C.MODEL.CROSS_VIEW_RELATIONAL_TOPK = 32
_C.MODEL.CROSS_VIEW_RELATIONAL_MOMENTUM = 0.2
_C.MODEL.CROSS_VIEW_RELATIONAL_CONFIDENCE_MARGIN = 0.05
_C.MODEL.CROSS_VIEW_RELATIONAL_HARDNESS_TEMPERATURE = 0.10
_C.MODEL.CROSS_VIEW_RELATIONAL_WARMUP_EPOCHS = 10
_C.MODEL.CROSS_VIEW_RELATIONAL_RAMPUP_EPOCHS = 10
# Dynamic View-balanced Neighborhood Reconstruction (DVNR).  This is a
# training-only, output-level objective.  Within each known identity and
# modality, an EMA memory constructs separate same-view and cross-view
# reciprocal neighborhoods; no clustering labels or inference branch are
# introduced.
_C.MODEL.DVNR_ENABLED = False
_C.MODEL.DVNR_LOSS_WEIGHT = 0.0
_C.MODEL.DVNR_SAME_VIEW_K = 10
_C.MODEL.DVNR_CROSS_VIEW_K = 10
_C.MODEL.DVNR_TEMPERATURE = 0.10
_C.MODEL.DVNR_LABEL_SMOOTHING = 0.10
_C.MODEL.DVNR_MEMORY_MOMENTUM = 0.90
_C.MODEL.VIEW_TOKEN_ADAPTER_ENABLED = False
_C.MODEL.VIEW_TOKEN_ADAPTER_LAYER = 8
_C.MODEL.VIEW_TOKEN_ADAPTER_RANK = 32
_C.MODEL.VIEW_TOKEN_ADAPTER_MAX_RELATIVE_NORM = 0.10
# Orthogonal view-token disentanglement.  A dedicated token participates in
# every Transformer block, is supervised to predict Ground/Aerial, and its
# final sample-dependent direction is removed from the identity CLS token.
_C.MODEL.VIEW_ORTHOGONAL_TOKEN_ENABLED = False
_C.MODEL.VIEW_ORTHOGONAL_TOKEN_LOSS_WEIGHT = 0.10
_C.MODEL.VIEW_ORTHOGONAL_TOKEN_STOP_GRADIENT = True
# All-layer evidence token supervised by identity retrieval across Ground and
# Aerial within the same spectral modality.  Unlike the orthogonal view token,
# it is never classified by view and never subtracted from CLS.
_C.MODEL.CROSS_VIEW_EVIDENCE_TOKEN_ENABLED = False
_C.MODEL.CROSS_VIEW_EVIDENCE_TOKEN_LOSS_WEIGHT = 0.10
_C.MODEL.CROSS_VIEW_EVIDENCE_TOKEN_MARGIN = 0.20
_C.MODEL.CROSS_VIEW_EVIDENCE_TOKEN_TEMPERATURE = 0.10
# View-conditioned canonical patch pooling.  The module reads detached patch
# tokens after one block and writes one bounded residual into the CLS stream.
_C.MODEL.VIEW_CANONICAL_POOLING_ENABLED = False
_C.MODEL.VIEW_CANONICAL_POOLING_LAYER = 8
_C.MODEL.VIEW_CANONICAL_POOLING_NUM_QUERIES = 4
_C.MODEL.VIEW_CANONICAL_POOLING_RANK = 32
_C.MODEL.VIEW_CANONICAL_POOLING_MAX_RELATIVE_NORM = 0.05
_C.MODEL.VIEW_CANONICAL_POOLING_VIEW_DROPOUT = 0.20
_C.MODEL.VIEW_CANONICAL_POOLING_FINAL_CLS = False
# Zero preserves the legacy scaled-dot-product rule. Positive values use
# cosine attention with the configured fixed temperature.
_C.MODEL.VIEW_CANONICAL_POOLING_ATTENTION_TEMPERATURE = 0.0
# Progressive View-Semantic Sidecar (PVSS). A shared recurrent semantic
# branch reads all ViT blocks and affects retrieval only through a bounded
# final residual; it has no block-specific attachment point.
_C.MODEL.PROGRESSIVE_VIEW_SIDECAR_ENABLED = False
_C.MODEL.PROGRESSIVE_VIEW_SIDECAR_NUM_TOKENS = 4
_C.MODEL.PROGRESSIVE_VIEW_SIDECAR_RANK = 16
_C.MODEL.PROGRESSIVE_VIEW_SIDECAR_MAX_RELATIVE_NORM = 0.05
_C.MODEL.PROGRESSIVE_VIEW_SIDECAR_LOSS_WEIGHT = 0.0
_C.MODEL.PROGRESSIVE_VIEW_SIDECAR_TEMPERATURE = 0.20
_C.MODEL.PROGRESSIVE_VIEW_SIDECAR_WARMUP_EPOCHS = 5
_C.MODEL.PROGRESSIVE_VIEW_SIDECAR_RAMPUP_EPOCHS = 10
# Full-rank View-Conditioned CLS Query Routing (VCQR). One 768-D
# skew-symmetric generator and one state gate are shared by all ViT blocks.
_C.MODEL.VIEW_CLS_QUERY_ROUTING_ENABLED = False
_C.MODEL.VIEW_CLS_QUERY_DROPOUT = 0.20
# Shared all-layer patch reliability.  A single predictor estimates whether a
# patch remains observable and contributes only a centered bias to the CLS row
# of self-attention.  Its outputs are detached from identity losses; a
# synthetic patch-mixing target trains the predictor separately.
_C.MODEL.PATCH_RELIABILITY_ENABLED = False
_C.MODEL.PATCH_RELIABILITY_HIDDEN_DIM = 64
_C.MODEL.PATCH_RELIABILITY_BIAS_STRENGTH = 0.50
_C.MODEL.PATCH_RELIABILITY_LOSS_WEIGHT = 0.10
_C.MODEL.PATCH_RELIABILITY_WARMUP_EPOCHS = 5
_C.MODEL.PATCH_RELIABILITY_RAMPUP_EPOCHS = 10
_C.MODEL.PATCH_RELIABILITY_MIN_OCCLUDED_FRACTION = 0.08
_C.MODEL.PATCH_RELIABILITY_MAX_OCCLUDED_FRACTION = 0.25
# Sample-wise full-dimensional channel reliability.  A coordinate-shared
# predictor reads final CLS/patch statistics, learns a stopped same-modality
# cross-view target, and mean-normalizes its multiplicative CLS gate so the
# zero-initialized head is exactly the legacy descriptor.
_C.MODEL.CHANNEL_RELIABILITY_ENABLED = False
_C.MODEL.CHANNEL_RELIABILITY_HIDDEN_DIM = 32
_C.MODEL.CHANNEL_RELIABILITY_LOSS_WEIGHT = 0.10
_C.MODEL.CHANNEL_RELIABILITY_HARD_NEGATIVES = 5
_C.MODEL.CHANNEL_RELIABILITY_WARMUP_EPOCHS = 5
_C.MODEL.CHANNEL_RELIABILITY_RAMPUP_EPOCHS = 10
# CLS-Innovation Attention (CIA). A shared full-dimensional CLS-to-patch
# predictor removes content already decodable from CLS; a learned scalar gate
# inserts only the residual utility into the native CLS attention logits.
_C.MODEL.CLS_INNOVATION_ATTENTION_ENABLED = False
_C.MODEL.CLS_INNOVATION_HIDDEN_DIM = 64
_C.MODEL.CLS_INNOVATION_BIAS_STRENGTH = 0.50
_C.MODEL.CLS_INNOVATION_LOSS_WEIGHT = 0.10
_C.MODEL.CLS_INNOVATION_CROSS_VIEW_MARGIN = 0.20
_C.MODEL.CLS_INNOVATION_CROSS_VIEW_TEMPERATURE = 0.10
_C.MODEL.CLS_INNOVATION_WARMUP_EPOCHS = 5
_C.MODEL.CLS_INNOVATION_RAMPUP_EPOCHS = 10
# Optional early curriculum: keep CIA active through DECAY_START_EPOCH,
# linearly remove it by DECAY_END_EPOCH, and disable it at inference.  Zero
# values preserve the original always-on behavior.
_C.MODEL.CLS_INNOVATION_DECAY_START_EPOCH = 0
_C.MODEL.CLS_INNOVATION_DECAY_END_EPOCH = 0
_C.MODEL.CLS_INNOVATION_TRAINING_ONLY = False
# Shared full-depth patch-view routing.  A detached weakly supervised probe
# estimates Ground/Aerial evidence for every patch; identity gradients use the
# resulting confidence to route full-dimensional patches through learned
# full-rank Cayley maps before the next Transformer block.
_C.MODEL.PATCH_VIEW_ROUTER_ENABLED = False
_C.MODEL.PATCH_VIEW_ROUTER_VIEW_LOSS_WEIGHT = 0.10
_C.MODEL.PATCH_VIEW_ROUTER_MAX_STRENGTH = 1.0
_C.MODEL.PATCH_VIEW_ROUTER_WARMUP_EPOCHS = 5
_C.MODEL.PATCH_VIEW_ROUTER_RAMPUP_EPOCHS = 10
# Progressive View-Conditioned Coordinate Attention (PVCA).  Current patch
# content plus camera/view metadata predicts a smooth bounded 2-D coordinate
# field in every block.  Coordinate changes become relative attention bias;
# feature channels are never geometrically resampled or rotated.
_C.MODEL.PROGRESSIVE_VIEW_COORDINATE_ATTENTION_ENABLED = False
_C.MODEL.PROGRESSIVE_VIEW_COORDINATE_NUM_CAMERAS = 7
_C.MODEL.PROGRESSIVE_VIEW_COORDINATE_HIDDEN_DIM = 64
_C.MODEL.PROGRESSIVE_VIEW_COORDINATE_MAX_OFFSET = 0.20
_C.MODEL.PROGRESSIVE_VIEW_COORDINATE_MAX_ATTENTION_BIAS = 0.50
_C.MODEL.PROGRESSIVE_VIEW_COORDINATE_GROUND_REFERENCE_WEIGHT = 1.0
_C.MODEL.PROGRESSIVE_VIEW_COORDINATE_REG_LOSS_WEIGHT = 0.01
_C.MODEL.PROGRESSIVE_VIEW_COORDINATE_LAYER_TANGENT_SCALE = 0.01
# Direct final-layer patch-set supervision.  It consumes every patch token and
# adds no inference-time parameters or feature branch.
_C.MODEL.RAW_TOKEN_PARTIAL_ENABLED = False
_C.MODEL.RAW_TOKEN_PARTIAL_LOSS_WEIGHT = 0.10
_C.MODEL.RAW_TOKEN_PARTIAL_MARGIN = 0.20
_C.MODEL.RAW_TOKEN_PARTIAL_TEMPERATURE = 0.10
_C.MODEL.RAW_TOKEN_PARTIAL_DUSTBIN_MASS = 0.35
_C.MODEL.RAW_TOKEN_PARTIAL_DUSTBIN_COST = 0.35
_C.MODEL.RAW_TOKEN_PARTIAL_SINKHORN_EPSILON = 0.07
_C.MODEL.RAW_TOKEN_PARTIAL_SINKHORN_ITERS = 20
_C.MODEL.RAW_TOKEN_PARTIAL_WARMUP_EPOCHS = 10
_C.MODEL.RAW_TOKEN_PARTIAL_RAMPUP_EPOCHS = 10
# Training-only token-to-CLS ranking distillation.  The detached partial-OT
# margin acts as a one-sided teacher for the ordinary CLS distance margin, so
# inference still uses only the standard CLS descriptor.
_C.MODEL.RAW_TOKEN_CLS_DISTILL_WEIGHT = 0.0
_C.MODEL.RAW_TOKEN_CLS_DISTILL_TEMPERATURE = 0.10
_C.MODEL.RAW_TOKEN_CLS_DISTILL_MIN_MARGIN = 0.0
# Weak camera-coordinate transport.  It inverse-warps only the patch-token
# grid using a bounded per-camera similarity transform; semantic channels and
# the CLS token are untouched.
_C.MODEL.CAMERA_TOKEN_TRANSPORT_ENABLED = False
_C.MODEL.CAMERA_TOKEN_TRANSPORT_NUM_CAMERAS = 7
_C.MODEL.CAMERA_TOKEN_TRANSPORT_AERIAL_ONLY = True
_C.MODEL.CAMERA_TOKEN_TRANSPORT_MAX_ANGLE_DEGREES = 12.0
_C.MODEL.CAMERA_TOKEN_TRANSPORT_MAX_LOG_SCALE = 0.10
_C.MODEL.CAMERA_TOKEN_TRANSPORT_MAX_TRANSLATION = 0.10
_C.MODEL.CFOT_ENABLED = False
_C.MODEL.CFOT_LOSS_WEIGHT = 0.0
_C.MODEL.CFOT_USE_SPECTRAL = True
_C.MODEL.CFOT_USE_VIEW = True
_C.MODEL.CFOT_NUM_REFLECTIONS = 4
_C.MODEL.CFOT_ORTHOGONAL_PARAM = 'householder'
_C.MODEL.CFOT_LEARN_REFERENCE_MAPS = False
_C.MODEL.CFOT_CANONICALIZER = 'orthogonal'
_C.MODEL.CFOT_CANONICAL_MLP_HIDDEN_DIM = 384
_C.MODEL.CFOT_CANONICAL_MLP_PRESERVE_NORM = True
_C.MODEL.CFOT_TRANSFORM_MODE = 'factorized'
_C.MODEL.CFOT_VIEW_FIRST = False
_C.MODEL.CFOT_MAP_GRAD_ROUTE = 'all'
_C.MODEL.CFOT_MAP_MAIN_GRAD_SCALE = 1.0
_C.MODEL.CFOT_SPECTRAL_MAIN_GRAD_SCALE = -1.0
_C.MODEL.CFOT_VIEW_MAIN_GRAD_SCALE = -1.0
_C.MODEL.CFOT_PROTOTYPE_MOMENTUM = 0.2
_C.MODEL.CFOT_CONSISTENCY_WEIGHT = 1.0
_C.MODEL.CFOT_CONSISTENCY_GROUP_BY_VIEW = True
_C.MODEL.CFOT_TRANSPORT_WEIGHT = 1.0
_C.MODEL.CFOT_COMMUTATOR_WEIGHT = 0.0
_C.MODEL.CFOT_WARMUP_EPOCHS = 5
_C.MODEL.CFOT_RAMPUP_EPOCHS = 10
_C.MODEL.CFOT_TIR_RESIDUAL_ENABLED = False
_C.MODEL.CFOT_TIR_RESIDUAL_RANK = 32
_C.MODEL.CFOT_TIR_RESIDUAL_SCALE = 1.0
_C.MODEL.CFOT_TIR_RESIDUAL_WEIGHT = 0.1
_C.MODEL.CFOT_TIR_SPECTRAL_ID = 2
_C.MODEL.CFOT_SPECTRAL_RESIDUAL_ENABLED = False
_C.MODEL.CFOT_SPECTRAL_RESIDUAL_RANK = 32
_C.MODEL.CFOT_SPECTRAL_RESIDUAL_SCALE = 1.0
_C.MODEL.CFOT_SPECTRAL_RESIDUAL_WEIGHT = 0.1
_C.MODEL.CFOT_CENTER_ALIGN_ENABLED = False
_C.MODEL.CFOT_CENTER_ALIGN_REF_SPECTRAL_ID = 0
_C.MODEL.CFOT_CENTER_ALIGN_REF_VIEW_ID = 0
_C.MODEL.CFOT_CENTER_ALIGN_MOMENTUM = 0.99
_C.MODEL.CFOT_CENTER_ALIGN_UPDATE_IN_EVAL = False
# Optional controlled adaptation mode: initialize from a completed CFOT state,
# then optimize only the Aerial view-map parameters.
_C.MODEL.CFOT_INIT_CHECKPOINT = ''
_C.MODEL.CFOT_TUNE_VIEW_ONLY = False
_C.MODEL.CFOT_FREEZE_BN_STATS = False
_C.MODEL.CFOT_FREEZE_CENTER_STATS = False
_C.MODEL.CFOT_TIR_RGB_ALIGN_WEIGHT = 0.0
_C.MODEL.CFOT_TIR_NIR_ALIGN_WEIGHT = 0.0
_C.MODEL.CFOT_TIR_HARD_CONTRAST_WEIGHT = 0.0
_C.MODEL.CFOT_TIR_HARD_CONTRAST_MARGIN = 0.2
_C.MODEL.CFOT_TIR_TEACHER_WEIGHT = 0.0
_C.MODEL.CFOT_TIR_TEACHER_TEMPERATURE = 0.07
_C.MODEL.CFOT_CCPC_WEIGHT = 0.0
_C.MODEL.CFOT_CCPC_TAU = 0.07
_C.MODEL.CFOT_CCPC_QUEUE_SIZE = 4096
_C.MODEL.CFOT_CCPC_TOPK_NEG = 32
_C.MODEL.CFOT_CCPC_WARMUP_EPOCHS = 20
_C.MODEL.CFOT_CCPC_RAMPUP_EPOCHS = 20
_C.MODEL.CFOT_CCPC_ANCHOR_SPECTRAL_ID = 2
_C.MODEL.CFOT_CCPC_TARGET_SPECTRAL_ID = 0
_C.MODEL.CFOT_DCCPC_WEIGHT = 0.0
_C.MODEL.CFOT_DCCPC_TAU = 0.07
_C.MODEL.CFOT_DCCPC_QUEUE_SIZE = 4096
_C.MODEL.CFOT_DCCPC_GRAPH_K = 20
_C.MODEL.CFOT_DCCPC_ANCHOR_K = 64
_C.MODEL.CFOT_DCCPC_DIFFUSION_STEPS = 3
_C.MODEL.CFOT_DCCPC_TOPK_NEG = 32
_C.MODEL.CFOT_DCCPC_GRAPH_UPDATE_INTERVAL = 50
_C.MODEL.CFOT_DCCPC_MIN_QUEUE = 512
_C.MODEL.CFOT_DCCPC_WARMUP_EPOCHS = 20
_C.MODEL.CFOT_DCCPC_RAMPUP_EPOCHS = 20
_C.MODEL.CFOT_DCCPC_ANCHOR_SPECTRAL_ID = 2
_C.MODEL.CFOT_DCCPC_TARGET_SPECTRAL_ID = 0
_C.MODEL.CFOT_SMD_WEIGHT = 0.0
_C.MODEL.CFOT_SMD_MODE = 'hybrid'
_C.MODEL.CFOT_SMD_HYBRID_ALPHA = 0.2
_C.MODEL.CFOT_SMD_TAU = 0.07
_C.MODEL.CFOT_SMD_QUEUE_SIZE = 1536
_C.MODEL.CFOT_SMD_GRAPH_K = 20
_C.MODEL.CFOT_SMD_ANCHOR_K = 64
_C.MODEL.CFOT_SMD_DIFFUSION_STEPS = 3
_C.MODEL.CFOT_SMD_MIN_QUEUE = 512
_C.MODEL.CFOT_SMD_WARMUP_EPOCHS = 20
_C.MODEL.CFOT_SMD_RAMPUP_EPOCHS = 20
_C.MODEL.CFOT_EIGC_WEIGHT = 0.0
_C.MODEL.CFOT_EIGC_TAU = 0.07
_C.MODEL.CFOT_EIGC_HYBRID_ALPHA = 0.2
_C.MODEL.CFOT_EIGC_TOPK_NEG = 32
_C.MODEL.CFOT_EIGC_MIN_QUEUE = 512
_C.MODEL.CFOT_EIGC_WARMUP_EPOCHS = 20
_C.MODEL.CFOT_EIGC_RAMPUP_EPOCHS = 20
_C.MODEL.CFOT_EIGC_ENTROPY_BISECTION_STEPS = 20
_C.MODEL.CFOT_IMC_WEIGHT = 0.0
_C.MODEL.CFOT_IMC_TAU = 0.07
_C.MODEL.CFOT_IMC_DIFFUSION_STEPS = 3
_C.MODEL.CFOT_IMC_LEAK_WEIGHT = 1.0
_C.MODEL.CFOT_IMC_ISOMETRY_WEIGHT = 1.0
_C.MODEL.CFOT_SPD_ENABLED = False
_C.MODEL.CFOT_SPD_RANK = 32
_C.MODEL.CFOT_SPD_MAX_LOG_SCALE = 0.5
_C.MODEL.CFOT_SPD_MODE = 'shared'
_C.MODEL.CFOT_TCR_ENABLED = False
_C.MODEL.CFOT_TCR_RANK = 16
_C.MODEL.CFOT_TCR_SCALE = 1.0
_C.MODEL.CFOT_TCR_WEIGHT = 0.0
_C.MODEL.CFOT_TCR_MAX_ANGLE = 0.0
_C.MODEL.CFOT_TCR_GRAD_ROUTE = 'all'
_C.MODEL.CFOT_CIM_WEIGHT = 0.0
_C.MODEL.CFOT_CIM_MARGIN_GAIN = 0.02
_C.MODEL.CFOT_INTERACTION_ENABLED = False
_C.MODEL.CFOT_INTERACTION_RANK = 16
_C.MODEL.CFOT_INTERACTION_SCALE = 1.0
_C.MODEL.CFOT_INTERACTION_WEIGHT = 0.5

_C.MODEL.METRIC_LOSS_TYPE = 'triplet'
# If train with multi-gpu ddp mode, options: 'True', 'False'
_C.MODEL.DIST_TRAIN = False
# If train with soft triplet loss, options: 'True', 'False'
_C.MODEL.NO_MARGIN = False
# If train with label smooth, options: 'on', 'off'
_C.MODEL.IF_LABELSMOOTH = 'on'
# If train with arcface loss, options: 'True', 'False'
_C.MODEL.COS_LAYER = False

# Transformer setting
_C.MODEL.DROP_PATH = 0.1
_C.MODEL.DROP_OUT = 0.0
_C.MODEL.ATT_DROP_RATE = 0.0
_C.MODEL.TRANSFORMER_TYPE = 'None'
_C.MODEL.STRIDE_SIZE = [16, 16]

# JPM Parameter
_C.MODEL.JPM = False
_C.MODEL.SHIFT_NUM = 5
_C.MODEL.SHUFFLE_GROUP = 2
_C.MODEL.DEVIDE_LENGTH = 4
_C.MODEL.RE_ARRANGE = True

# SIE Parameter
_C.MODEL.SIE_COE = 3.0
_C.MODEL.SIE_CAMERA = False
_C.MODEL.SIE_VIEW = False

# _C.MODEL.PRETRAIN_HW_RATIO = 1.0

# -----------------------------------------------------------------------------
# INPUT
# -----------------------------------------------------------------------------
_C.INPUT = CN()
# Size of the image during training
_C.INPUT.SIZE_TRAIN = [256, 128]
# Size of the image during test
_C.INPUT.SIZE_TEST = [256, 128]
# Random probability for image horizontal flip
_C.INPUT.PROB = 0.5
# Random probability for random erasing
_C.INPUT.RE_PROB = 0.5
# Values to be used for image normalization
_C.INPUT.PIXEL_MEAN = [0.485, 0.456, 0.406]
# Values to be used for image normalization
_C.INPUT.PIXEL_STD = [0.229, 0.224, 0.225]
# Value of padding size
_C.INPUT.PADDING = 10

# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------
_C.DATASETS = CN()
# List of the dataset names for training, as present in paths_catalog.py
_C.DATASETS.NAMES = ('MARS')
# Root directory where datasets should be used (and downloaded if not found)
_C.DATASETS.ROOT_DIR = ('../data')
# Ordered modality folder names under each split directory, e.g. train/<modality>/*.jpg
_C.DATASETS.MODALITIES = ('RGB', 'IR', 'Thermal')
# Optional dataset directory name under DATASETS.ROOT_DIR; empty keeps the
# dataset class default for backward compatibility.
_C.DATASETS.DATASET_DIR = ''
# Optional fixed train/internal-validation manifest. Empty keeps the official split.
_C.DATASETS.INTERNAL_PROTOCOL = ''


# -----------------------------------------------------------------------------
# DataLoader
# -----------------------------------------------------------------------------
_C.DATALOADER = CN()
# Number of data loading threads
_C.DATALOADER.NUM_WORKERS = 8
# Sampler for data loading
_C.DATALOADER.SAMPLER = 'PKM'
# Number of instance for one batch
_C.DATALOADER.NUM_INSTANCE = 16

# ---------------------------------------------------------------------------- #
# Solver
# ---------------------------------------------------------------------------- #
_C.SOLVER = CN()
# Name of optimizer
_C.SOLVER.OPTIMIZER_NAME = "Adam"
# Number of max epoches
_C.SOLVER.MAX_EPOCHS = 100
# Base learning rate
_C.SOLVER.BASE_LR = 3e-4
# Whether using larger learning rate for fc layer
_C.SOLVER.LARGE_FC_LR = False
# Factor of learning bias
_C.SOLVER.BIAS_LR_FACTOR = 1
# Factor of learning bias
_C.SOLVER.SEED = 1234
# Momentum
_C.SOLVER.MOMENTUM = 0.9
# Margin of triplet loss
_C.SOLVER.MARGIN = 0.3
# Learning rate of SGD to learn the centers of center loss
_C.SOLVER.CENTER_LR = 0.5
# Balanced weight of center loss
_C.SOLVER.CENTER_LOSS_WEIGHT = 0.0005

# Settings of weight decay
_C.SOLVER.WEIGHT_DECAY = 0.0005
_C.SOLVER.WEIGHT_DECAY_BIAS = 0.0005

# decay rate of learning rate
_C.SOLVER.GAMMA = 0.1
# decay step of learning rate
_C.SOLVER.STEPS = (40, 70)
# warm up factor
_C.SOLVER.WARMUP_FACTOR = 0.01
#  warm up epochs
_C.SOLVER.WARMUP_EPOCHS = 5
# method of warm up, option: 'constant','linear'
_C.SOLVER.WARMUP_METHOD = "linear"

_C.SOLVER.COSINE_MARGIN = 0.5
_C.SOLVER.COSINE_SCALE = 30

# epoch number of saving checkpoints
_C.SOLVER.CHECKPOINT_PERIOD = 10
# iteration of display training log
_C.SOLVER.LOG_PERIOD = 100
# epoch number of validation
_C.SOLVER.EVAL_PERIOD = 10
# Evaluate every epoch strictly after this epoch. Zero preserves legacy behavior.
_C.SOLVER.EVAL_DENSE_AFTER_EPOCH = 0
# Save a standalone model file at every checkpoint epoch.
_C.SOLVER.SAVE_EPOCH_WEIGHTS = True
# Keep independently selected best-mAP and best-Rank-1 model files.
_C.SOLVER.SAVE_BEST_WEIGHTS = False
# Automatically resume from OUTPUT_DIR/checkpoint_last.pth when it exists.
_C.SOLVER.AUTO_RESUME = False
# Explicit full-state checkpoint path. This takes precedence over AUTO_RESUME.
_C.SOLVER.RESUME_PATH = ""
# Number of images per batch
# This is global, so if we have 8 GPUs and IMS_PER_BATCH = 128, each GPU will
# contain 16 images per batch
_C.SOLVER.IMS_PER_BATCH = 64
# Number of local micro-batches whose mean gradient forms one optimizer step.
# Keep this at one for the original training behavior.
_C.SOLVER.GRAD_ACCUM_STEPS = 1

_C.SOLVER.LOSS_TYPE = "base"

# ---------------------------------------------------------------------------- #
# TEST
# ---------------------------------------------------------------------------- #

_C.TEST = CN()
# Number of images per batch during test
_C.TEST.IMS_PER_BATCH = 128
# If test with re-ranking, options: 'True','False'
_C.TEST.RE_RANKING = False
# Path to trained model
_C.TEST.WEIGHT = ""
# Which feature of BNNeck to be used for test, before or after BNNneck, options: 'before' or 'after'
_C.TEST.NECK_FEAT = 'after'
# Whether feature is nomalized before test, if yes, it is equivalent to cosine distance
_C.TEST.FEAT_NORM = 'yes'
# 0 for none top_k evaluation, otherwise will only evaluate top_k results for mAP
_C.TEST.TOP_K_EVAL= 0
# Name for saving the distmat after testing.
_C.TEST.DIST_MAT = "dist_mat.npy"
# Whether calculate the eval score option: 'True', 'False'
_C.TEST.EVAL = False
_C.TEST.EVAL_VIEW_PAIRS = False
# ---------------------------------------------------------------------------- #
# Misc options
# ---------------------------------------------------------------------------- #
# Path to checkpoint and saved log of trained model
_C.OUTPUT_DIR = ""

# Online input-evidence training. Disabled by default; no inference module.
_C.EVIDENCE = CN()
_C.EVIDENCE.ENABLED = False
_C.EVIDENCE.MODE = 'observe'  # observe, random, guided
_C.EVIDENCE.SPLIT_MANIFEST = ''
_C.EVIDENCE.INTERVAL = 1
_C.EVIDENCE.NEGATIVE_CANDIDATES = 32
_C.EVIDENCE.MARGIN = 0.20
_C.EVIDENCE.LOSS_WEIGHT = 0.10
# Stop a resumable shared prefix without shortening the cosine schedule.
_C.SOLVER.STOP_AFTER_EPOCH = 0

import torch
import torch.nn as nn
import torch.nn.functional as F


class CFOTModule(nn.Module):
    """Orthogonal canonicalization runtime with historical checkpoint names.

    The released OSFAL configs select OCSFA: two full-rank Cayley spectral
    maps, RGB as identity reference, detached modality means, and identity
    condition-prototype consistency. View maps and alternative research
    branches are disabled. The class name is retained for exact loading of
    the original author checkpoints.
    """

    def __init__(
        self,
        feature_dim,
        num_classes,
        num_spectral=3,
        num_views=2,
        use_spectral=True,
        use_view=True,
        num_reflections=4,
        orthogonal_param='householder',
        learn_reference_maps=False,
        canonicalizer='orthogonal',
        canonical_mlp_hidden_dim=384,
        canonical_mlp_preserve_norm=True,
        transform_mode='factorized',
        view_first=False,
        map_grad_route='all',
        map_main_grad_scale=1.0,
        spectral_main_grad_scale=-1.0,
        view_main_grad_scale=-1.0,
        prototype_momentum=0.2,
        consistency_weight=1.0,
        consistency_group_by_view=True,
        transport_weight=1.0,
        commutator_weight=0.0,
        tir_residual_enabled=False,
        tir_residual_rank=32,
        tir_residual_scale=1.0,
        tir_residual_weight=0.1,
        tir_spectral_id=2,
        spectral_residual_enabled=False,
        spectral_residual_rank=32,
        spectral_residual_scale=1.0,
        spectral_residual_weight=0.1,
        center_align_enabled=False,
        center_align_ref_spectral_id=0,
        center_align_ref_view_id=0,
        center_align_momentum=0.99,
        center_align_update_in_eval=False,
        tir_rgb_align_weight=0.0,
        tir_nir_align_weight=0.0,
        tir_hard_contrast_weight=0.0,
        tir_hard_contrast_margin=0.2,
        tir_teacher_weight=0.0,
        tir_teacher_temperature=0.07,
        ccpc_weight=0.0,
        ccpc_tau=0.07,
        ccpc_queue_size=4096,
        ccpc_topk_neg=32,
        ccpc_anchor_spectral_id=2,
        ccpc_target_spectral_id=0,
        dccpc_weight=0.0,
        dccpc_tau=0.07,
        dccpc_queue_size=4096,
        dccpc_graph_k=20,
        dccpc_anchor_k=64,
        dccpc_diffusion_steps=3,
        dccpc_topk_neg=32,
        dccpc_graph_update_interval=50,
        dccpc_min_queue=512,
        dccpc_anchor_spectral_id=2,
        dccpc_target_spectral_id=0,
        smd_weight=0.0,
        smd_mode='hybrid',
        smd_hybrid_alpha=0.2,
        smd_tau=0.07,
        smd_queue_size=1536,
        smd_graph_k=20,
        smd_anchor_k=64,
        smd_diffusion_steps=3,
        smd_min_queue=512,
        eigc_weight=0.0,
        eigc_tau=0.07,
        eigc_hybrid_alpha=0.2,
        eigc_topk_neg=32,
        eigc_min_queue=512,
        eigc_entropy_bisection_steps=20,
        imc_weight=0.0,
        imc_tau=0.07,
        imc_diffusion_steps=3,
        imc_leak_weight=1.0,
        imc_isometry_weight=1.0,
        spd_enabled=False,
        spd_rank=32,
        spd_max_log_scale=0.5,
        spd_mode='shared',
        tcr_enabled=False,
        tcr_rank=16,
        tcr_scale=1.0,
        tcr_weight=0.0,
        tcr_max_angle=0.0,
        tcr_grad_route='all',
        cim_weight=0.0,
        cim_margin_gain=0.02,
        interaction_enabled=False,
        interaction_rank=16,
        interaction_scale=1.0,
        interaction_weight=0.5,
        eps=1e-6,
    ):
        super().__init__()
        orthogonal_param = str(orthogonal_param).lower().strip()
        if orthogonal_param not in ('householder', 'cayley'):
            raise ValueError(
                'CFOT_ORTHOGONAL_PARAM must be householder or cayley'
            )
        canonicalizer = str(canonicalizer).lower().strip()
        if canonicalizer not in ('orthogonal', 'residual_mlp'):
            raise ValueError(
                'CFOT_CANONICALIZER must be orthogonal or residual_mlp'
            )
        if canonicalizer == 'residual_mlp' and int(canonical_mlp_hidden_dim) <= 0:
            raise ValueError('CFOT_CANONICAL_MLP_HIDDEN_DIM must be positive')
        if (
            orthogonal_param == 'householder'
            and (num_reflections <= 0 or num_reflections % 2 != 0)
        ):
            raise ValueError('CFOT_NUM_REFLECTIONS must be a positive even integer')
        if tir_residual_enabled and tir_residual_rank <= 0:
            raise ValueError('CFOT_TIR_RESIDUAL_RANK must be positive when enabled')
        if spectral_residual_enabled and spectral_residual_rank <= 0:
            raise ValueError(
                'CFOT_SPECTRAL_RESIDUAL_RANK must be positive when enabled'
            )
        if center_align_enabled:
            center_align_ref_spectral_id = int(center_align_ref_spectral_id)
            center_align_ref_view_id = int(center_align_ref_view_id)
            if not 0 <= center_align_ref_spectral_id < int(num_spectral):
                raise ValueError('CFOT_CENTER_ALIGN_REF_SPECTRAL_ID is out of range')
            if not 0 <= center_align_ref_view_id < int(num_views):
                raise ValueError('CFOT_CENTER_ALIGN_REF_VIEW_ID is out of range')
            if canonicalizer != 'orthogonal' or str(transform_mode).lower().strip() != 'factorized':
                raise ValueError(
                    'center alignment requires factorized orthogonal maps'
                )
            if not use_spectral and not use_view:
                raise ValueError(
                    'center alignment requires at least one enabled factor axis'
                )
            if not 0.0 <= float(center_align_momentum) < 1.0:
                raise ValueError('CFOT_CENTER_ALIGN_MOMENTUM must be in [0, 1)')
        transform_mode = str(transform_mode).lower().strip()
        if transform_mode not in ('factorized', 'joint'):
            raise ValueError('CFOT_TRANSFORM_MODE must be factorized or joint')
        map_grad_route = str(map_grad_route).lower().strip()
        if map_grad_route not in ('all', 'aux_only', 'balanced'):
            raise ValueError(
                'CFOT_MAP_GRAD_ROUTE must be all, aux_only, or balanced'
            )
        map_main_grad_scale = float(map_main_grad_scale)
        if not 0.0 <= map_main_grad_scale <= 1.0:
            raise ValueError('CFOT_MAP_MAIN_GRAD_SCALE must be in [0, 1]')
        if map_grad_route == 'balanced' and not 0.0 < map_main_grad_scale < 1.0:
            raise ValueError(
                'balanced map routing requires CFOT_MAP_MAIN_GRAD_SCALE in (0, 1)'
            )
        spectral_main_grad_scale = float(spectral_main_grad_scale)
        view_main_grad_scale = float(view_main_grad_scale)
        for name, scale in (
            ('CFOT_SPECTRAL_MAIN_GRAD_SCALE', spectral_main_grad_scale),
            ('CFOT_VIEW_MAIN_GRAD_SCALE', view_main_grad_scale),
        ):
            if scale >= 0.0 and not 0.0 <= scale <= 1.0:
                raise ValueError('{} must be -1 or in [0, 1]'.format(name))
        if transform_mode == 'joint' and (
            spectral_main_grad_scale >= 0.0 or view_main_grad_scale >= 0.0
        ):
            raise ValueError(
                'factor-specific main gradient scales require factorized mode'
            )
        if transform_mode == 'joint' and (not use_spectral or not use_view):
            raise ValueError('joint mode requires both spectral and view axes')
        if canonicalizer == 'residual_mlp' and transform_mode != 'factorized':
            raise ValueError('residual_mlp canonicalization requires factorized mode')
        if canonicalizer == 'residual_mlp' and float(transport_weight) > 0:
            raise ValueError('residual_mlp canonicalization does not define inverse transport')
        if canonicalizer == 'residual_mlp' and float(commutator_weight) > 0:
            raise ValueError('residual_mlp uses additive order-independent factors')
        if interaction_enabled and transform_mode != 'factorized':
            raise ValueError('CFOT interaction correction requires factorized mode')
        if interaction_enabled and interaction_rank <= 0:
            raise ValueError('CFOT_INTERACTION_RANK must be positive when enabled')
        smd_mode = str(smd_mode).lower().strip()
        if smd_mode not in ('pure', 'hybrid'):
            raise ValueError('CFOT_SMD_MODE must be pure or hybrid')
        if not 0.0 <= float(smd_hybrid_alpha) <= 1.0:
            raise ValueError('CFOT_SMD_HYBRID_ALPHA must be in [0, 1]')
        if not 0.0 <= float(eigc_hybrid_alpha) <= 1.0:
            raise ValueError('CFOT_EIGC_HYBRID_ALPHA must be in [0, 1]')
        if float(imc_weight) < 0:
            raise ValueError('CFOT_IMC_WEIGHT must be non-negative')
        if float(imc_tau) <= 0:
            raise ValueError('CFOT_IMC_TAU must be positive')
        if int(imc_diffusion_steps) <= 0:
            raise ValueError('CFOT_IMC_DIFFUSION_STEPS must be positive')
        if float(imc_leak_weight) < 0:
            raise ValueError('CFOT_IMC_LEAK_WEIGHT must be non-negative')
        if float(imc_isometry_weight) < 0:
            raise ValueError('CFOT_IMC_ISOMETRY_WEIGHT must be non-negative')
        if spd_enabled and not 0 < int(spd_rank) <= int(feature_dim):
            raise ValueError('CFOT_SPD_RANK must be in [1, feature_dim]')
        if spd_enabled and float(spd_max_log_scale) <= 0:
            raise ValueError('CFOT_SPD_MAX_LOG_SCALE must be positive')
        spd_mode = str(spd_mode).lower().strip()
        if spd_mode not in ('shared', 'spectral_polar'):
            raise ValueError(
                'CFOT_SPD_MODE must be shared or spectral_polar'
            )
        if (
            spd_enabled
            and spd_mode == 'spectral_polar'
            and (not use_spectral or transform_mode != 'factorized')
        ):
            raise ValueError(
                'spectral_polar SPD requires factorized spectral transport'
            )
        if tcr_enabled and not 0 < int(tcr_rank) <= int(feature_dim):
            raise ValueError('CFOT_TCR_RANK must be in [1, feature_dim]')
        if tcr_enabled and float(tcr_scale) <= 0:
            raise ValueError('CFOT_TCR_SCALE must be positive')
        if not 0.0 <= float(tcr_max_angle) < 1.5707963267948966:
            raise ValueError('CFOT_TCR_MAX_ANGLE must be in [0, pi/2)')
        tcr_grad_route = str(tcr_grad_route).lower().strip()
        if tcr_grad_route not in ('all', 'main_only', 'consistency_only'):
            raise ValueError(
                'CFOT_TCR_GRAD_ROUTE must be all, main_only, or consistency_only'
            )
        if float(cim_weight) < 0:
            raise ValueError('CFOT_CIM_WEIGHT must be non-negative')
        if float(cim_margin_gain) < 0:
            raise ValueError('CFOT_CIM_MARGIN_GAIN must be non-negative')
        if float(cim_weight) > 0 and not tcr_enabled:
            raise ValueError('CFOT_CIM_WEIGHT requires CFOT_TCR_ENABLED')

        self.feature_dim = int(feature_dim)
        self.num_classes = int(num_classes)
        self.num_spectral = int(num_spectral)
        self.num_views = int(num_views)
        self.use_spectral = bool(use_spectral)
        self.use_view = bool(use_view)
        self.num_reflections = int(num_reflections)
        self.orthogonal_param = orthogonal_param
        self.learn_reference_maps = bool(learn_reference_maps)
        self.canonicalizer = canonicalizer
        self.canonical_mlp_hidden_dim = int(canonical_mlp_hidden_dim)
        self.canonical_mlp_preserve_norm = bool(canonical_mlp_preserve_norm)
        self.transform_mode = transform_mode
        self.view_first = bool(view_first)
        self.map_grad_route = map_grad_route
        if map_grad_route == 'all':
            map_main_grad_scale = 1.0
            spectral_main_grad_scale = 1.0
            view_main_grad_scale = 1.0
        elif map_grad_route == 'aux_only':
            map_main_grad_scale = 0.0
            spectral_main_grad_scale = 0.0
            view_main_grad_scale = 0.0
        else:
            if spectral_main_grad_scale < 0.0:
                spectral_main_grad_scale = map_main_grad_scale
            if view_main_grad_scale < 0.0:
                view_main_grad_scale = map_main_grad_scale
        self.map_main_grad_scale = map_main_grad_scale
        self.spectral_main_grad_scale = spectral_main_grad_scale
        self.view_main_grad_scale = view_main_grad_scale
        self.prototype_momentum = float(prototype_momentum)
        self.consistency_weight = float(consistency_weight)
        self.consistency_group_by_view = bool(consistency_group_by_view)
        self.transport_weight = float(transport_weight)
        self.commutator_weight = float(commutator_weight)
        self.tir_residual_enabled = bool(tir_residual_enabled)
        self.tir_residual_rank = int(tir_residual_rank)
        self.tir_residual_scale = float(tir_residual_scale)
        self.tir_residual_weight = float(tir_residual_weight)
        self.tir_spectral_id = int(tir_spectral_id)
        self.spectral_residual_enabled = bool(spectral_residual_enabled)
        self.spectral_residual_rank = int(spectral_residual_rank)
        self.spectral_residual_scale = float(spectral_residual_scale)
        self.spectral_residual_weight = float(spectral_residual_weight)
        self.center_align_enabled = bool(center_align_enabled)
        self.center_align_ref_spectral_id = int(center_align_ref_spectral_id)
        self.center_align_ref_view_id = int(center_align_ref_view_id)
        self.center_align_momentum = float(center_align_momentum)
        self.center_align_update_in_eval = bool(center_align_update_in_eval)
        self.tir_rgb_align_weight = float(tir_rgb_align_weight)
        self.tir_nir_align_weight = float(tir_nir_align_weight)
        self.tir_hard_contrast_weight = float(tir_hard_contrast_weight)
        self.tir_hard_contrast_margin = float(tir_hard_contrast_margin)
        self.tir_teacher_weight = float(tir_teacher_weight)
        self.tir_teacher_temperature = float(tir_teacher_temperature)
        self.ccpc_weight = float(ccpc_weight)
        self.ccpc_tau = float(ccpc_tau)
        self.ccpc_queue_size = max(1, int(ccpc_queue_size))
        self.ccpc_topk_neg = max(1, int(ccpc_topk_neg))
        self.ccpc_anchor_spectral_id = int(ccpc_anchor_spectral_id)
        self.ccpc_target_spectral_id = int(ccpc_target_spectral_id)
        self.dccpc_weight = float(dccpc_weight)
        self.dccpc_tau = float(dccpc_tau)
        self.dccpc_queue_size = max(1, int(dccpc_queue_size))
        self.dccpc_graph_k = max(1, int(dccpc_graph_k))
        self.dccpc_anchor_k = max(1, int(dccpc_anchor_k))
        self.dccpc_diffusion_steps = max(1, int(dccpc_diffusion_steps))
        self.dccpc_topk_neg = max(1, int(dccpc_topk_neg))
        self.dccpc_graph_update_interval = max(1, int(dccpc_graph_update_interval))
        self.dccpc_min_queue = max(2, int(dccpc_min_queue))
        self.dccpc_anchor_spectral_id = int(dccpc_anchor_spectral_id)
        self.dccpc_target_spectral_id = int(dccpc_target_spectral_id)
        self.smd_weight = float(smd_weight)
        self.smd_mode = smd_mode
        self.smd_hybrid_alpha = float(smd_hybrid_alpha)
        self.smd_tau = float(smd_tau)
        self.smd_queue_size = max(2, int(smd_queue_size))
        self.smd_graph_k = max(1, int(smd_graph_k))
        self.smd_anchor_k = max(1, int(smd_anchor_k))
        self.smd_diffusion_steps = max(1, int(smd_diffusion_steps))
        self.smd_min_queue = max(2, int(smd_min_queue))
        self.eigc_weight = float(eigc_weight)
        self.eigc_tau = float(eigc_tau)
        self.eigc_hybrid_alpha = float(eigc_hybrid_alpha)
        self.eigc_topk_neg = max(1, int(eigc_topk_neg))
        self.eigc_min_queue = max(2, int(eigc_min_queue))
        self.eigc_entropy_bisection_steps = max(
            1,
            int(eigc_entropy_bisection_steps),
        )
        self.imc_weight = float(imc_weight)
        self.imc_tau = float(imc_tau)
        self.imc_diffusion_steps = int(imc_diffusion_steps)
        self.imc_leak_weight = float(imc_leak_weight)
        self.imc_isometry_weight = float(imc_isometry_weight)
        self.spd_enabled = bool(spd_enabled)
        self.spd_rank = int(spd_rank)
        self.spd_max_log_scale = float(spd_max_log_scale)
        self.spd_mode = spd_mode
        self.tcr_enabled = bool(tcr_enabled)
        self.tcr_rank = int(tcr_rank)
        self.tcr_scale = float(tcr_scale)
        self.tcr_weight = float(tcr_weight)
        self.tcr_max_angle = float(tcr_max_angle)
        self.tcr_grad_route = tcr_grad_route
        self.cim_weight = float(cim_weight)
        self.cim_margin_gain = float(cim_margin_gain)
        self.interaction_enabled = bool(interaction_enabled)
        self.interaction_rank = int(interaction_rank)
        self.interaction_scale = float(interaction_scale)
        self.interaction_weight = float(interaction_weight)
        self.eps = float(eps)

        if self.canonicalizer == 'residual_mlp':
            spectral_map_count = (
                self.num_spectral
                if self.learn_reference_maps
                else self.num_spectral - 1
            )
            view_map_count = (
                self.num_views
                if self.learn_reference_maps
                else self.num_views - 1
            )
            with torch.random.fork_rng(devices=[]):
                spectral_down = torch.empty(
                    spectral_map_count,
                    self.canonical_mlp_hidden_dim,
                    self.feature_dim,
                )
                view_down = torch.empty(
                    view_map_count,
                    self.canonical_mlp_hidden_dim,
                    self.feature_dim,
                )
                for matrix in spectral_down:
                    nn.init.kaiming_uniform_(matrix, a=5 ** 0.5)
                for matrix in view_down:
                    nn.init.kaiming_uniform_(matrix, a=5 ** 0.5)
            self.spectral_mlp_down = nn.Parameter(spectral_down)
            self.spectral_mlp_up = nn.Parameter(torch.zeros(
                spectral_map_count,
                self.feature_dim,
                self.canonical_mlp_hidden_dim,
            ))
            self.view_mlp_down = nn.Parameter(view_down)
            self.view_mlp_up = nn.Parameter(torch.zeros(
                view_map_count,
                self.feature_dim,
                self.canonical_mlp_hidden_dim,
            ))
            self.register_parameter('spectral_vectors', None)
            self.register_parameter('view_vectors', None)
            self.register_parameter('joint_vectors', None)
        else:
            self.register_parameter('spectral_mlp_down', None)
            self.register_parameter('spectral_mlp_up', None)
            self.register_parameter('view_mlp_down', None)
            self.register_parameter('view_mlp_up', None)

        if self.canonicalizer == 'orthogonal' and self.transform_mode == 'factorized':
            spectral_map_count = (
                self.num_spectral
                if self.learn_reference_maps
                else self.num_spectral - 1
            )
            view_map_count = (
                self.num_views
                if self.learn_reference_maps
                else self.num_views - 1
            )
            self.spectral_vectors = nn.Parameter(
                self._identity_orthogonal_init(spectral_map_count)
            )
            self.view_vectors = nn.Parameter(
                self._identity_orthogonal_init(view_map_count)
            )
            self.register_parameter('joint_vectors', None)
        elif self.canonicalizer == 'orthogonal':
            self.register_parameter('spectral_vectors', None)
            self.register_parameter('view_vectors', None)
            joint_map_count = (
                self.num_spectral * self.num_views
                if self.learn_reference_maps
                else self.num_spectral * self.num_views - 1
            )
            self.joint_vectors = nn.Parameter(
                self._identity_orthogonal_init(joint_map_count)
            )

        if self.spd_enabled:
            basis_shape = (
                (self.num_spectral - 1, self.feature_dim, self.spd_rank)
                if self.spd_mode == 'spectral_polar'
                else (self.feature_dim, self.spd_rank)
            )
            scale_shape = (
                (self.num_spectral - 1, self.spd_rank)
                if self.spd_mode == 'spectral_polar'
                else (self.spd_rank,)
            )
            # Keep paired runs identical outside this new factor.
            with torch.random.fork_rng(devices=[]):
                basis = torch.randn(*basis_shape)
                basis = torch.linalg.qr(basis, mode='reduced').Q
            self.spd_basis = nn.Parameter(basis)
            self.spd_raw_log_scales = nn.Parameter(torch.zeros(*scale_shape))
        else:
            self.register_parameter('spd_basis', None)
            self.register_parameter('spd_raw_log_scales', None)

        if self.tcr_enabled:
            # Preserve the global RNG stream so paired control/TCR runs receive
            # identical data augmentation and common-parameter initialization.
            with torch.random.fork_rng(devices=[]):
                self.tcr_norm = nn.LayerNorm(self.feature_dim)
                self.tcr_down = nn.Linear(
                    self.feature_dim,
                    self.tcr_rank,
                    bias=False,
                )
                self.tcr_up = nn.Linear(
                    self.tcr_rank,
                    self.feature_dim,
                    bias=False,
                )
                nn.init.zeros_(self.tcr_up.weight)

        self.register_buffer(
            'spectral_running_means',
            torch.zeros(self.num_spectral, self.feature_dim),
        )
        self.register_buffer(
            'spectral_running_mean_initialized',
            torch.zeros(self.num_spectral),
        )
        self.register_buffer(
            'view_running_means',
            torch.zeros(self.num_views, self.feature_dim),
        )
        self.register_buffer(
            'view_running_mean_initialized',
            torch.zeros(self.num_views),
        )
        self.register_buffer(
            'cell_prototypes',
            torch.zeros(
                self.num_classes,
                self.num_spectral,
                self.num_views,
                self.feature_dim,
            ),
        )
        self.register_buffer(
            'cell_counts',
            torch.zeros(
                self.num_classes,
                self.num_spectral,
                self.num_views,
            ),
        )
        self.register_buffer(
            'ccpc_queue_features',
            torch.zeros(
                max(self.ccpc_queue_size, self.dccpc_queue_size),
                self.feature_dim,
            ),
            persistent=False,
        )
        self.register_buffer(
            'ccpc_queue_labels',
            torch.full(
                (max(self.ccpc_queue_size, self.dccpc_queue_size),),
                -1,
                dtype=torch.long,
            ),
            persistent=False,
        )
        self.register_buffer(
            'ccpc_queue_ptr',
            torch.zeros(1, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            'ccpc_queue_count',
            torch.zeros(1, dtype=torch.long),
            persistent=False,
        )
        dccpc_queue_capacity = max(self.ccpc_queue_size, self.dccpc_queue_size)
        self.ccpc_queue_capacity = dccpc_queue_capacity
        self.register_buffer(
            'dccpc_graph_indices',
            torch.zeros(dccpc_queue_capacity, self.dccpc_graph_k, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            'dccpc_graph_weights',
            torch.zeros(dccpc_queue_capacity, self.dccpc_graph_k),
            persistent=False,
        )
        self.register_buffer(
            'dccpc_node_sigma',
            torch.ones(dccpc_queue_capacity),
            persistent=False,
        )
        self.register_buffer(
            'dccpc_graph_count',
            torch.zeros(1, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            'dccpc_forward_count',
            torch.zeros(1, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            'smd_queue_features',
            torch.zeros(self.smd_queue_size, self.feature_dim),
            persistent=False,
        )
        self.register_buffer(
            'smd_queue_ptr',
            torch.zeros(1, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            'smd_queue_count',
            torch.zeros(1, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            'smd_queue_labels',
            torch.full((self.smd_queue_size,), -1, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            'smd_queue_spectral_ids',
            torch.full((self.smd_queue_size,), -1, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            'smd_queue_view_ids',
            torch.full((self.smd_queue_size,), -1, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            'smd_graph_indices',
            torch.zeros(self.smd_queue_size, self.smd_graph_k, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            'smd_graph_weights',
            torch.zeros(self.smd_queue_size, self.smd_graph_k),
            persistent=False,
        )
        self.register_buffer(
            'smd_node_sigma',
            torch.ones(self.smd_queue_size),
            persistent=False,
        )
        self.last_smd_loss = None
        self.last_eigc_loss = None
        if self.spectral_residual_enabled:
            self.spectral_residual_modules = nn.ModuleList()
            for _ in range(self.num_spectral):
                module = nn.ModuleDict({
                    'norm': nn.LayerNorm(self.feature_dim),
                    'down': nn.Linear(
                        self.feature_dim,
                        self.spectral_residual_rank,
                        bias=False,
                    ),
                    'up': nn.Linear(
                        self.spectral_residual_rank,
                        self.feature_dim,
                        bias=False,
                    ),
                })
                nn.init.zeros_(module['up'].weight)
                self.spectral_residual_modules.append(module)
        if self.tir_residual_enabled:
            self.tir_residual_norm = nn.LayerNorm(self.feature_dim)
            self.tir_residual_down = nn.Linear(
                self.feature_dim,
                self.tir_residual_rank,
                bias=False,
            )
            self.tir_residual_up = nn.Linear(
                self.tir_residual_rank,
                self.feature_dim,
                bias=False,
            )
            nn.init.zeros_(self.tir_residual_up.weight)
        self.interaction_cell_ids = (3, 5)
        if self.interaction_enabled:
            self.interaction_adapters = nn.ModuleList()
            for _ in self.interaction_cell_ids:
                adapter = nn.ModuleDict({
                    'norm': nn.LayerNorm(self.feature_dim),
                    'down': nn.Linear(
                        self.feature_dim,
                        self.interaction_rank,
                        bias=False,
                    ),
                    'up': nn.Linear(
                        self.interaction_rank,
                        self.feature_dim,
                        bias=False,
                    ),
                })
                nn.init.zeros_(adapter['up'].weight)
                self.interaction_adapters.append(adapter)
        self.last_stats = {}

    def _identity_householder_init(self, num_non_reference_domains):
        pair_count = self.num_reflections // 2
        base = torch.randn(
            num_non_reference_domains,
            pair_count,
            self.feature_dim,
        )
        base = F.normalize(base, dim=-1)
        return base.repeat_interleave(2, dim=1)

    def _identity_orthogonal_init(self, num_non_reference_domains):
        if self.orthogonal_param == 'householder':
            return self._identity_householder_init(num_non_reference_domains)
        return torch.zeros(
            num_non_reference_domains,
            self.feature_dim,
            self.feature_dim,
        )

    def _apply_householders(self, features, vectors, inverse=False):
        order = range(self.num_reflections - 1, -1, -1) if inverse else range(
            self.num_reflections
        )
        output = features
        for reflection_index in order:
            direction = F.normalize(
                vectors[reflection_index],
                dim=0,
                eps=self.eps,
            )
            projection = (output * direction).sum(dim=-1, keepdim=True)
            output = output - 2.0 * projection * direction
        return output

    def _cayley_matrix(self, raw_matrix, inverse=False):
        raw_matrix = raw_matrix.float()
        skew = 0.5 * (raw_matrix - raw_matrix.transpose(-1, -2))
        identity = torch.eye(
            self.feature_dim,
            dtype=skew.dtype,
            device=skew.device,
        )
        lhs = identity - skew if inverse else identity + skew
        rhs = identity + skew if inverse else identity - skew
        return torch.linalg.solve(lhs, rhs)

    def _apply_cayley(self, features, raw_matrix, inverse=False):
        source_dtype = features.dtype
        matrix = self._cayley_matrix(raw_matrix, inverse=inverse)
        output = features.float() @ matrix.transpose(-1, -2)
        return output.to(source_dtype)

    def orthogonal_matrix(self, parameters, inverse=False):
        if self.orthogonal_param == 'cayley':
            return self._cayley_matrix(parameters, inverse=inverse)
        identity = torch.eye(
            self.feature_dim,
            dtype=parameters.dtype,
            device=parameters.device,
        )
        # _apply_householders acts on row vectors, so transpose its row-action
        # matrix to expose the corresponding column-vector map.
        return self._apply_householders(
            identity,
            parameters,
            inverse=inverse,
        ).transpose(-1, -2)

    def _orthogonal_graph_anchor(self):
        anchor = None
        for parameter in (
            self.spectral_vectors,
            self.view_vectors,
            self.joint_vectors,
            self.spectral_mlp_down,
            self.spectral_mlp_up,
            self.view_mlp_down,
            self.view_mlp_up,
        ):
            if parameter is None:
                continue
            term = parameter.sum() * 0.0
            anchor = term if anchor is None else anchor + term
        if anchor is None:
            raise RuntimeError('CFOT has no canonical map parameters')
        return anchor

    def _domain_mlp_delta(
        self,
        features,
        domain_ids,
        down_weights,
        up_weights,
        reference_id=0,
        detach_weights=False,
        weight_grad_scale=1.0,
    ):
        scale = 0.0 if detach_weights else weight_grad_scale
        down_weights = self._scale_parameter_gradient(down_weights, scale)
        up_weights = self._scale_parameter_gradient(up_weights, scale)
        normalized = F.layer_norm(features, (self.feature_dim,))
        delta = torch.zeros_like(features)
        for parameter_index in range(down_weights.size(0)):
            domain_id = self._parameter_domain_id(parameter_index, reference_id)
            mask = domain_ids.eq(domain_id)
            if not mask.any():
                continue
            hidden = F.gelu(F.linear(normalized[mask], down_weights[parameter_index]))
            domain_delta = F.linear(
                hidden,
                up_weights[parameter_index],
            ).to(delta.dtype)
            indices = mask.nonzero(as_tuple=False).squeeze(1)
            delta = delta.index_copy(0, indices, domain_delta)
        return delta

    def _apply_residual_mlp_canonicalizer(
        self,
        features,
        spectral_ids,
        view_ids,
        detach_weights=False,
        spectral_grad_scale=1.0,
        view_grad_scale=1.0,
    ):
        delta = torch.zeros_like(features)
        if self.use_spectral:
            delta = delta + self._domain_mlp_delta(
                features,
                spectral_ids,
                self.spectral_mlp_down,
                self.spectral_mlp_up,
                reference_id=self.center_align_ref_spectral_id,
                detach_weights=detach_weights,
                weight_grad_scale=spectral_grad_scale,
            )
        if self.use_view:
            delta = delta + self._domain_mlp_delta(
                features,
                view_ids,
                self.view_mlp_down,
                self.view_mlp_up,
                reference_id=self.center_align_ref_view_id,
                detach_weights=detach_weights,
                weight_grad_scale=view_grad_scale,
            )
        output = features + delta
        if self.canonical_mlp_preserve_norm:
            source_norm = features.norm(dim=1, keepdim=True)
            output = output * (
                source_norm / output.norm(dim=1, keepdim=True).clamp_min(self.eps)
            )
        relative_norm = (
            delta.norm(dim=1)
            / features.detach().norm(dim=1).clamp_min(self.eps)
        ).mean()
        base_direction = F.normalize(features.detach(), dim=1)
        output_direction = F.normalize(output, dim=1)
        cosine = (base_direction * output_direction).sum(dim=1).clamp(-1.0, 1.0)
        sine = (
            output_direction - cosine.unsqueeze(1) * base_direction
        ).norm(dim=1)
        angular_shift = torch.atan2(sine, cosine).mean()
        return output, relative_norm, angular_shift

    def _parameter_domain_id(self, parameter_index, reference_id):
        """Map a compact parameter index to a domain, skipping a fixed reference."""
        parameter_index = int(parameter_index)
        reference_id = int(reference_id)
        if self.learn_reference_maps:
            return parameter_index
        return (
            parameter_index
            if parameter_index < reference_id
            else parameter_index + 1
        )

    def _apply_factor(
        self,
        features,
        domain_ids,
        vectors,
        inverse=False,
        reference_id=0,
    ):
        output = features
        for parameter_index in range(vectors.size(0)):
            domain_id = self._parameter_domain_id(parameter_index, reference_id)
            mask = domain_ids.eq(domain_id)
            if not mask.any():
                continue
            domain_features = output[mask]
            if self.orthogonal_param == 'cayley':
                transformed = self._apply_cayley(
                    domain_features,
                    vectors[parameter_index],
                    inverse=inverse,
                )
            else:
                transformed = self._apply_householders(
                    domain_features,
                    vectors[parameter_index],
                    inverse=inverse,
                )
            indices = mask.nonzero(as_tuple=False).squeeze(1)
            output = output.index_copy(0, indices, transformed)
        return output

    @staticmethod
    def _scale_parameter_gradient(parameter, scale):
        scale = float(scale)
        if scale == 1.0:
            return parameter
        detached = parameter.detach()
        return detached + scale * (parameter - detached)

    @staticmethod
    def _distributed_sum(tensor):
        if (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
        ):
            torch.distributed.all_reduce(
                tensor,
                op=torch.distributed.ReduceOp.SUM,
            )
        return tensor

    @torch.no_grad()
    def _update_axis_running_means(
        self,
        features,
        domain_ids,
        running_means,
        initialized,
        domain_count,
    ):
        detached = features.detach().float()
        for domain_id in range(domain_count):
            mask = domain_ids.eq(domain_id)
            if mask.any():
                total = detached[mask].sum(dim=0)
                count = detached.new_tensor(float(mask.sum().item()))
            else:
                total = detached.new_zeros(self.feature_dim)
                count = detached.new_tensor(0.0)
            self._distributed_sum(total)
            self._distributed_sum(count)
            if float(count.item()) <= 0.0:
                continue
            batch_mean = total / count.clamp_min(1.0)
            if float(initialized[domain_id].item()) < 0.5:
                running_means[domain_id].copy_(batch_mean)
                initialized[domain_id].fill_(1.0)
            else:
                momentum = self.center_align_momentum
                running_means[domain_id].mul_(momentum).add_(
                    batch_mean,
                    alpha=1.0 - momentum,
                )

    @torch.no_grad()
    def _update_center_running_means(self, features, spectral_ids, view_ids):
        if not self.center_align_enabled:
            return
        if self.use_spectral:
            self._update_axis_running_means(
                features,
                spectral_ids,
                self.spectral_running_means,
                self.spectral_running_mean_initialized,
                self.num_spectral,
            )
        if self.use_view:
            self._update_axis_running_means(
                features,
                view_ids,
                self.view_running_means,
                self.view_running_mean_initialized,
                self.num_views,
            )

    @torch.no_grad()
    def update_center_alignment(self, features, spectral_ids, view_ids):
        """Update center-alignment statistics from one logical optimizer batch."""
        self._update_center_running_means(features, spectral_ids, view_ids)

    def _center_alignment_ready(self, initialized, ref_id, domain_id):
        if not self.center_align_enabled:
            return False
        return (
            domain_id != ref_id
            and float(initialized[ref_id].item()) > 0.5
            and float(initialized[domain_id].item()) > 0.5
        )

    def _apply_centered_factor(
        self,
        features,
        domain_ids,
        vectors,
        running_means,
        initialized,
        ref_id,
        inverse=False,
    ):
        output = features
        ref_mean = running_means[ref_id].to(device=features.device)
        for parameter_index in range(vectors.size(0)):
            domain_id = self._parameter_domain_id(parameter_index, ref_id)
            mask = domain_ids.eq(domain_id)
            if not mask.any():
                continue
            domain_features = output[mask]
            if self._center_alignment_ready(initialized, ref_id, domain_id):
                domain_mean = running_means[domain_id].to(device=features.device)
                if inverse:
                    centered = domain_features.float() - domain_mean
                    destination_mean = ref_mean
                else:
                    centered = domain_features.float() - ref_mean
                    destination_mean = domain_mean
                if self.orthogonal_param == 'cayley':
                    transformed = self._apply_cayley(
                        centered,
                        vectors[parameter_index],
                        inverse=inverse,
                    ).float()
                else:
                    transformed = self._apply_householders(
                        centered,
                        vectors[parameter_index],
                        inverse=inverse,
                    ).float()
                transformed = (transformed + destination_mean).to(domain_features.dtype)
            else:
                if self.orthogonal_param == 'cayley':
                    transformed = self._apply_cayley(
                        domain_features,
                        vectors[parameter_index],
                        inverse=inverse,
                    )
                else:
                    transformed = self._apply_householders(
                        domain_features,
                        vectors[parameter_index],
                        inverse=inverse,
                    )
            indices = mask.nonzero(as_tuple=False).squeeze(1)
            output = output.index_copy(0, indices, transformed)
        return output

    def apply_spectral_centered(
        self,
        features,
        spectral_ids,
        inverse=False,
        detach_vectors=False,
        vector_grad_scale=1.0,
    ):
        if self.spectral_vectors is None:
            raise RuntimeError('spectral factors are unavailable in joint mode')
        vectors = self._scale_parameter_gradient(
            self.spectral_vectors,
            0.0 if detach_vectors else vector_grad_scale,
        )
        return self._apply_centered_factor(
            features,
            spectral_ids,
            vectors,
            self.spectral_running_means,
            self.spectral_running_mean_initialized,
            self.center_align_ref_spectral_id,
            inverse=inverse,
        )

    def apply_view_centered(
        self,
        features,
        view_ids,
        inverse=False,
        detach_vectors=False,
        vector_grad_scale=1.0,
    ):
        if self.view_vectors is None:
            raise RuntimeError('view factors are unavailable in joint mode')
        vectors = self._scale_parameter_gradient(
            self.view_vectors,
            0.0 if detach_vectors else vector_grad_scale,
        )
        return self._apply_centered_factor(
            features,
            view_ids,
            vectors,
            self.view_running_means,
            self.view_running_mean_initialized,
            self.center_align_ref_view_id,
            inverse=inverse,
        )

    def apply_spectral(
        self,
        features,
        spectral_ids,
        inverse=False,
        detach_vectors=False,
        vector_grad_scale=1.0,
    ):
        if self.spectral_vectors is None:
            raise RuntimeError('spectral factors are unavailable in joint mode')
        vectors = self._scale_parameter_gradient(
            self.spectral_vectors,
            0.0 if detach_vectors else vector_grad_scale,
        )
        return self._apply_factor(
            features,
            spectral_ids,
            vectors,
            inverse=inverse,
            reference_id=self.center_align_ref_spectral_id,
        )

    def apply_view(
        self,
        features,
        view_ids,
        inverse=False,
        detach_vectors=False,
        vector_grad_scale=1.0,
    ):
        if self.view_vectors is None:
            raise RuntimeError('view factors are unavailable in joint mode')
        vectors = self._scale_parameter_gradient(
            self.view_vectors,
            0.0 if detach_vectors else vector_grad_scale,
        )
        return self._apply_factor(
            features,
            view_ids,
            vectors,
            inverse=inverse,
            reference_id=self.center_align_ref_view_id,
        )

    def apply_joint(
        self,
        features,
        spectral_ids,
        view_ids,
        inverse=False,
        detach_vectors=False,
        vector_grad_scale=1.0,
    ):
        cell_ids = spectral_ids * self.num_views + view_ids
        vectors = self._scale_parameter_gradient(
            self.joint_vectors,
            0.0 if detach_vectors else vector_grad_scale,
        )
        return self._apply_factor(
            features,
            cell_ids,
            vectors,
            inverse=inverse,
        )

    def _apply_tir_residual(self, features, spectral_ids):
        zero = features.new_tensor(0.0)
        mask = spectral_ids.eq(self.tir_spectral_id)
        sample_count = int(mask.sum().item())
        if sample_count == 0:
            return features, zero, zero, 0

        tir_features = features[mask]
        hidden = F.gelu(self.tir_residual_down(self.tir_residual_norm(tir_features)))
        delta = self.tir_residual_scale * self.tir_residual_up(hidden)

        output = features.clone()
        output[mask] = tir_features + delta

        base_norm = tir_features.detach().pow(2).sum(dim=1).clamp_min(self.eps)
        residual_sq = delta.pow(2).sum(dim=1)
        residual_penalty = (residual_sq / base_norm).mean()
        residual_norm = (
            delta.norm(dim=1)
            / tir_features.detach().norm(dim=1).clamp_min(self.eps)
        ).mean()
        return output, residual_penalty, residual_norm, sample_count

    def _apply_spectral_residual(self, features, spectral_ids):
        zero = features.new_tensor(0.0)
        output = features.clone()
        penalties = []
        relative_norms = []
        sample_count = 0
        for spectral_id, module in enumerate(self.spectral_residual_modules):
            mask = spectral_ids.eq(spectral_id)
            count = int(mask.sum().item())
            if count == 0:
                continue
            base = features[mask]
            hidden = F.gelu(module['down'](module['norm'](base)))
            delta = self.spectral_residual_scale * module['up'](hidden)
            output[mask] = base + delta
            base_norm = base.detach().pow(2).sum(dim=1).clamp_min(self.eps)
            penalties.append(delta.pow(2).sum(dim=1) / base_norm)
            relative_norms.append(
                delta.norm(dim=1)
                / base.detach().norm(dim=1).clamp_min(self.eps)
            )
            sample_count += count
        if not penalties:
            return output, zero, zero, 0
        return (
            output,
            torch.cat(penalties).mean(),
            torch.cat(relative_norms).mean(),
            sample_count,
        )

    def _apply_interaction_correction(self, features, spectral_ids, view_ids):
        zero = features.new_tensor(0.0)
        cell_ids = spectral_ids * self.num_views + view_ids
        output = features.clone()
        penalties = []
        relative_norms = []
        sample_count = 0

        for target_cell, adapter in zip(
            self.interaction_cell_ids,
            self.interaction_adapters,
        ):
            mask = cell_ids.eq(target_cell)
            count = int(mask.sum().item())
            if count == 0:
                continue
            cell_features = output[mask]
            hidden = F.gelu(adapter['down'](adapter['norm'](cell_features)))
            delta = self.interaction_scale * adapter['up'](hidden)
            output[mask] = cell_features + delta

            base_sq = cell_features.detach().pow(2).sum(dim=1).clamp_min(self.eps)
            penalties.append(delta.pow(2).sum(dim=1) / base_sq)
            relative_norms.append(
                delta.norm(dim=1)
                / cell_features.detach().norm(dim=1).clamp_min(self.eps)
            )
            sample_count += count

        if not penalties:
            return output, zero, zero, 0
        return (
            output,
            torch.cat(penalties).mean(),
            torch.cat(relative_norms).mean(),
            sample_count,
        )

    def to_canonical(
        self,
        features,
        spectral_ids,
        view_ids,
        return_residual_stats=False,
        detach_orthogonal=False,
        orthogonal_grad_scale=1.0,
        spectral_grad_scale=None,
        view_grad_scale=None,
        update_center_align=False,
    ):
        # Orthogonal mode inverts z = R_s Q_v h. Residual-MLP mode instead
        # learns additive spectral/view chart corrections directly into h.
        if spectral_grad_scale is None:
            spectral_grad_scale = orthogonal_grad_scale
        if view_grad_scale is None:
            view_grad_scale = orthogonal_grad_scale
        output = features
        canonical_mlp_relative_norm = output.new_tensor(0.0)
        canonical_mlp_angular_shift = output.new_tensor(0.0)
        if (
            self.center_align_enabled
            and (
                update_center_align
                or (self.center_align_update_in_eval and not self.training)
            )
        ):
            self._update_center_running_means(output, spectral_ids, view_ids)
        if self.canonicalizer == 'residual_mlp':
            (
                output,
                canonical_mlp_relative_norm,
                canonical_mlp_angular_shift,
            ) = self._apply_residual_mlp_canonicalizer(
                features,
                spectral_ids,
                view_ids,
                detach_weights=detach_orthogonal,
                spectral_grad_scale=spectral_grad_scale,
                view_grad_scale=view_grad_scale,
            )
        elif self.transform_mode == 'joint':
            output = self.apply_joint(
                output,
                spectral_ids,
                view_ids,
                inverse=True,
                detach_vectors=detach_orthogonal,
                vector_grad_scale=orthogonal_grad_scale,
            )
        else:
            def apply_spectral_inverse(value):
                if not self.use_spectral:
                    return value
                if self.center_align_enabled:
                    return self.apply_spectral_centered(
                        value,
                        spectral_ids,
                        inverse=True,
                        detach_vectors=detach_orthogonal,
                        vector_grad_scale=spectral_grad_scale,
                    )
                return self.apply_spectral(
                    value,
                    spectral_ids,
                    inverse=True,
                    detach_vectors=detach_orthogonal,
                    vector_grad_scale=spectral_grad_scale,
                )

            def apply_view_inverse(value):
                if not self.use_view:
                    return value
                if self.center_align_enabled:
                    return self.apply_view_centered(
                        value,
                        view_ids,
                        inverse=True,
                        detach_vectors=detach_orthogonal,
                        vector_grad_scale=view_grad_scale,
                    )
                return self.apply_view(
                    value,
                    view_ids,
                    inverse=True,
                    detach_vectors=detach_orthogonal,
                    vector_grad_scale=view_grad_scale,
                )

            if self.view_first:
                output = apply_view_inverse(output)
                output = apply_spectral_inverse(output)
            else:
                output = apply_spectral_inverse(output)

            if self.spd_enabled and self.spd_mode == 'spectral_polar':
                output, *spd_stats = self.apply_shared_spd(
                    output,
                    spectral_ids=spectral_ids,
                    return_stats=True,
                )

            if not self.view_first:
                output = apply_view_inverse(output)
        if self.spd_enabled and self.spd_mode == 'spectral_polar':
            (
                spd_abs_log_scale,
                spd_max_abs_log_scale,
                spd_min_eigenvalue,
                spd_max_eigenvalue,
                spd_condition,
            ) = spd_stats
        else:
            zero = output.new_tensor(0.0)
            one = output.new_tensor(1.0)
            (
                spd_abs_log_scale,
                spd_max_abs_log_scale,
                spd_min_eigenvalue,
                spd_max_eigenvalue,
                spd_condition,
            ) = (zero, zero, one, one, one)
        residual_penalty = output.new_tensor(0.0)
        residual_norm = output.new_tensor(0.0)
        residual_samples = 0
        if self.spectral_residual_enabled:
            output, residual_penalty, residual_norm, residual_samples = (
                self._apply_spectral_residual(output, spectral_ids)
            )
        elif self.tir_residual_enabled:
            output, residual_penalty, residual_norm, residual_samples = (
                self._apply_tir_residual(output, spectral_ids)
            )
        interaction_penalty = output.new_tensor(0.0)
        interaction_norm = output.new_tensor(0.0)
        interaction_samples = 0
        if self.interaction_enabled:
            (
                output,
                interaction_penalty,
                interaction_norm,
                interaction_samples,
            ) = self._apply_interaction_correction(
                output,
                spectral_ids,
                view_ids,
            )
        if return_residual_stats:
            return (
                output,
                residual_penalty,
                residual_norm,
                residual_samples,
                interaction_penalty,
                interaction_norm,
                interaction_samples,
                spd_abs_log_scale,
                spd_max_abs_log_scale,
                spd_min_eigenvalue,
                spd_max_eigenvalue,
                spd_condition,
                canonical_mlp_relative_norm,
                canonical_mlp_angular_shift,
            )
        return output

    def apply_shared_spd(
        self,
        canonical_features,
        spectral_ids=None,
        return_stats=False,
    ):
        zero = canonical_features.new_tensor(0.0)
        one = canonical_features.new_tensor(1.0)
        if not self.spd_enabled:
            stats = (zero, zero, one, one, one)
            return (canonical_features, *stats) if return_stats else canonical_features

        source_dtype = canonical_features.dtype
        working_features = canonical_features.float()
        if self.spd_mode == 'spectral_polar':
            if spectral_ids is None:
                raise ValueError('spectral_polar SPD requires spectral ids')
            if spectral_ids.shape[0] != canonical_features.shape[0]:
                raise ValueError(
                    'spectral ids must match the feature batch size'
                )
            output = working_features.clone()
            basis = torch.linalg.qr(
                self.spd_basis.float(),
                mode='reduced',
            ).Q
            log_scales = self.spd_max_log_scale * torch.tanh(
                self.spd_raw_log_scales.float() / self.spd_max_log_scale
            )
            for spectral_id in range(1, self.num_spectral):
                mask = spectral_ids == spectral_id
                if not mask.any():
                    continue
                domain_basis = basis[spectral_id - 1]
                domain_delta = log_scales[spectral_id - 1].exp() - 1.0
                domain_features = working_features[mask]
                projected = domain_features @ domain_basis
                output[mask] = (
                    domain_features
                    + (projected * domain_delta) @ domain_basis.t()
                )
        else:
            basis = torch.linalg.qr(
                self.spd_basis.float(),
                mode='reduced',
            ).Q
            log_scales = self.spd_max_log_scale * torch.tanh(
                self.spd_raw_log_scales.float()
            )
            scale_delta = log_scales.exp() - 1.0
            projected = working_features @ basis
            output = working_features + (projected * scale_delta) @ basis.t()
        output = output.to(source_dtype)

        if not return_stats:
            return output
        eigenvalues = log_scales.exp()
        return (
            output,
            log_scales.abs().mean().to(source_dtype),
            log_scales.abs().max().to(source_dtype),
            eigenvalues.min().to(source_dtype),
            eigenvalues.max().to(source_dtype),
            (eigenvalues.max() / eigenvalues.min()).to(source_dtype),
        )

    def apply_tangent_refinement(self, canonical_features, return_stats=False):
        zero = canonical_features.new_tensor(0.0)
        if not self.tcr_enabled:
            stats = (zero, zero, zero, zero, zero)
            return (
                (canonical_features, *stats)
                if return_stats
                else canonical_features
            )

        base_norm = canonical_features.norm(
            dim=1,
            keepdim=True,
        ).clamp_min(self.eps)
        unit_features = canonical_features / base_norm
        hidden = F.gelu(self.tcr_down(self.tcr_norm(unit_features)))
        raw_delta = self.tcr_up(hidden)
        radial_component = (
            raw_delta * unit_features
        ).sum(dim=1, keepdim=True)
        tangent_delta = raw_delta - radial_component * unit_features
        if self.tcr_max_angle > 0:
            raw_tangent_norm = tangent_delta.norm(dim=1, keepdim=True)
            scaled_norm = self.tcr_scale * raw_tangent_norm
            angle_ratio = torch.where(
                raw_tangent_norm > self.eps,
                (
                    self.tcr_max_angle
                    * torch.tanh(scaled_norm)
                    / raw_tangent_norm.clamp_min(self.eps)
                ),
                raw_tangent_norm.new_full(
                    raw_tangent_norm.shape,
                    self.tcr_max_angle * self.tcr_scale,
                ),
            )
            tangent_step = tangent_delta * angle_ratio
            step_angle = tangent_step.norm(dim=1, keepdim=True)
            refined_unit = (
                torch.cos(step_angle) * unit_features
                + torch.sinc(step_angle / torch.pi) * tangent_step
            )
            refined_unit = F.normalize(
                refined_unit,
                dim=1,
                p=2,
                eps=self.eps,
            )
        else:
            refined_unit = F.normalize(
                unit_features + self.tcr_scale * tangent_delta,
                dim=1,
                p=2,
                eps=self.eps,
            )
        output = refined_unit * base_norm

        delta = output - canonical_features
        relative_delta = (
            delta.norm(dim=1) / base_norm.squeeze(1)
        )
        penalty = relative_delta.pow(2).mean()
        cosine = (
            unit_features * refined_unit
        ).sum(dim=1).detach().clamp(-1.0, 1.0)
        sample_angles = torch.acos(cosine)
        angular_shift = sample_angles.mean()
        max_angular_shift = sample_angles.max()
        tangency_error = (
            tangent_delta * unit_features
        ).sum(dim=1).abs().mean()
        if not return_stats:
            return output
        return (
            output,
            penalty,
            relative_delta.mean(),
            angular_shift,
            max_angular_shift,
            tangency_error,
        )

    def _canonical_identity_margin_loss(
        self,
        canonical_features,
        refined_features,
        labels,
        spectral_ids,
        view_ids,
        camera_ids,
    ):
        zero = canonical_features.new_tensor(0.0)
        if self.cim_weight <= 0:
            return zero, zero, zero, zero, zero

        base = F.normalize(canonical_features.detach(), dim=1)
        refined = F.normalize(refined_features, dim=1)
        base_similarity = base @ base.t()
        refined_similarity = refined @ refined.t()

        same_identity = labels.unsqueeze(1).eq(labels.unsqueeze(0))
        if camera_ids is None:
            positive_mask = same_identity & ~torch.eye(
                labels.numel(),
                dtype=torch.bool,
                device=labels.device,
            )
        else:
            positive_mask = same_identity & camera_ids.unsqueeze(1).ne(
                camera_ids.unsqueeze(0)
            )

        different_identity = ~same_identity
        same_spectral = spectral_ids.unsqueeze(1).eq(
            spectral_ids.unsqueeze(0)
        )
        same_view = view_ids.unsqueeze(1).eq(view_ids.unsqueeze(0))
        same_domain_negative = (
            different_identity & same_spectral & same_view
        )
        same_spectral_negative = different_identity & same_spectral
        any_negative = different_identity

        has_domain_negative = same_domain_negative.any(
            dim=1,
            keepdim=True,
        )
        has_spectral_negative = same_spectral_negative.any(
            dim=1,
            keepdim=True,
        )
        negative_mask = torch.where(
            has_domain_negative,
            same_domain_negative,
            torch.where(
                has_spectral_negative,
                same_spectral_negative,
                any_negative,
            ),
        )

        valid = positive_mask.any(dim=1) & negative_mask.any(dim=1)
        if not valid.any():
            return zero, zero, zero, zero, zero

        hardest_positive = base_similarity.masked_fill(
            ~positive_mask,
            2.0,
        ).argmin(dim=1)
        hardest_negative = base_similarity.masked_fill(
            ~negative_mask,
            -2.0,
        ).argmax(dim=1)
        anchor_indices = torch.arange(
            labels.numel(),
            device=labels.device,
        )[valid]
        positive_indices = hardest_positive[valid]
        negative_indices = hardest_negative[valid]

        base_margin = (
            base_similarity[anchor_indices, positive_indices]
            - base_similarity[anchor_indices, negative_indices]
        )
        refined_margin = (
            refined_similarity[anchor_indices, positive_indices]
            - refined_similarity[anchor_indices, negative_indices]
        )
        margin_gain = refined_margin - base_margin
        loss = F.relu(
            self.cim_margin_gain - margin_gain
        ).mean()
        return (
            loss,
            base_margin.mean(),
            refined_margin.detach().mean(),
            margin_gain.detach().mean(),
            canonical_features.new_tensor(float(valid.sum().item())),
        )

    def to_retrieval_space(
        self,
        features,
        spectral_ids,
        view_ids,
        detach_orthogonal=False,
        orthogonal_grad_scale=1.0,
        spectral_grad_scale=None,
        view_grad_scale=None,
    ):
        canonical_features = self.to_canonical(
            features,
            spectral_ids,
            view_ids,
            detach_orthogonal=detach_orthogonal,
            orthogonal_grad_scale=orthogonal_grad_scale,
            spectral_grad_scale=spectral_grad_scale,
            view_grad_scale=view_grad_scale,
        )
        refined_features = self.apply_tangent_refinement(canonical_features)
        if self.spd_enabled and self.spd_mode == 'shared':
            return self.apply_shared_spd(refined_features)
        return refined_features

    def from_canonical(self, features, spectral_ids, view_ids):
        if self.canonicalizer == 'residual_mlp':
            raise RuntimeError('residual_mlp canonicalization has no analytic inverse')
        output = features
        if self.transform_mode == 'joint':
            output = self.apply_joint(
                output,
                spectral_ids,
                view_ids,
                inverse=False,
            )
        else:
            if self.view_first:
                if self.use_spectral:
                    if self.center_align_enabled:
                        output = self.apply_spectral_centered(
                            output,
                            spectral_ids,
                            inverse=False,
                        )
                    else:
                        output = self.apply_spectral(output, spectral_ids, inverse=False)
                if self.use_view:
                    if self.center_align_enabled:
                        output = self.apply_view_centered(
                            output,
                            view_ids,
                            inverse=False,
                        )
                    else:
                        output = self.apply_view(output, view_ids, inverse=False)
            else:
                if self.use_view:
                    if self.center_align_enabled:
                        output = self.apply_view_centered(
                            output,
                            view_ids,
                            inverse=False,
                        )
                    else:
                        output = self.apply_view(output, view_ids, inverse=False)
                if self.use_spectral:
                    if self.center_align_enabled:
                        output = self.apply_spectral_centered(
                            output,
                            spectral_ids,
                            inverse=False,
                        )
                    else:
                        output = self.apply_spectral(output, spectral_ids, inverse=False)
        return output

    def _balanced_cell_centers(self, features, labels, spectral_ids, view_ids):
        keys = (
            labels * (self.num_spectral * self.num_views)
            + spectral_ids * self.num_views
            + view_ids
        )
        unique_keys, inverse = torch.unique(keys, sorted=True, return_inverse=True)
        sums = features.new_zeros(unique_keys.numel(), features.size(1))
        counts = features.new_zeros(unique_keys.numel())
        sums.index_add_(0, inverse, features)
        counts.index_add_(0, inverse, torch.ones_like(inverse, dtype=features.dtype))
        centers = F.normalize(
            sums / counts.clamp_min(1.0).unsqueeze(1),
            dim=1,
        )
        return unique_keys, centers, counts

    def _batch_consistency_loss(
        self,
        canonical_features,
        labels,
        spectral_ids,
        view_ids,
    ):
        normalized = F.normalize(canonical_features, dim=1)
        if self.consistency_group_by_view:
            keys, centers, _ = self._balanced_cell_centers(
                normalized,
                labels,
                spectral_ids,
                view_ids,
            )
            cells_per_identity = self.num_spectral * self.num_views
        else:
            # Pool all observed views before forming one prototype for each
            # identity--spectral cell. The resulting consistency objective
            # therefore contains no explicit view-conditioned comparison.
            keys = labels * self.num_spectral + spectral_ids
            keys, inverse = torch.unique(keys, sorted=True, return_inverse=True)
            sums = normalized.new_zeros(keys.numel(), normalized.size(1))
            counts = normalized.new_zeros(keys.numel())
            sums.index_add_(0, inverse, normalized)
            counts.index_add_(
                0,
                inverse,
                torch.ones_like(inverse, dtype=normalized.dtype),
            )
            centers = F.normalize(
                sums / counts.clamp_min(1.0).unsqueeze(1),
                dim=1,
            )
            cells_per_identity = self.num_spectral

        center_ids = keys // cells_per_identity
        losses = []
        valid_identities = 0
        for identity in torch.unique(center_ids):
            identity_centers = centers[center_ids.eq(identity)]
            if identity_centers.size(0) < 2:
                continue
            identity_center = F.normalize(
                identity_centers.mean(dim=0, keepdim=True),
                dim=1,
            )
            losses.append(
                (1.0 - F.cosine_similarity(identity_centers, identity_center)).mean()
            )
            valid_identities += 1

        if not losses:
            return canonical_features.new_tensor(0.0), 0
        return torch.stack(losses).mean(), valid_identities

    def _tir_cross_spectral_alignment_loss(
        self,
        canonical_features,
        labels,
        spectral_ids,
    ):
        zero = canonical_features.new_tensor(0.0)
        if (
            self.tir_rgb_align_weight <= 0
            and self.tir_nir_align_weight <= 0
        ):
            return zero, zero

        normalized = F.normalize(canonical_features, dim=1)
        keys = labels * self.num_spectral + spectral_ids
        unique_keys, inverse = torch.unique(keys, sorted=True, return_inverse=True)
        sums = normalized.new_zeros(unique_keys.numel(), normalized.size(1))
        counts = normalized.new_zeros(unique_keys.numel())
        sums.index_add_(0, inverse, normalized)
        counts.index_add_(
            0,
            inverse,
            torch.ones_like(inverse, dtype=normalized.dtype),
        )
        centers = F.normalize(
            sums / counts.clamp_min(1.0).unsqueeze(1),
            dim=1,
        )

        center_ids = unique_keys // self.num_spectral
        domain_ids = unique_keys % self.num_spectral
        rgb_losses = []
        nir_losses = []
        for identity in torch.unique(center_ids):
            identity_mask = center_ids.eq(identity)
            identity_centers = centers[identity_mask]
            identity_domains = domain_ids[identity_mask]
            domain_to_center = {
                int(domain.item()): identity_centers[index:index + 1]
                for index, domain in enumerate(identity_domains)
            }
            tir_center = domain_to_center.get(self.tir_spectral_id)
            if tir_center is None:
                continue

            rgb_center = domain_to_center.get(0)
            if rgb_center is not None and self.tir_rgb_align_weight > 0:
                rgb_losses.append(
                    1.0 - F.cosine_similarity(tir_center, rgb_center).mean()
                )

            nir_center = domain_to_center.get(1)
            if nir_center is not None and self.tir_nir_align_weight > 0:
                nir_losses.append(
                    1.0 - F.cosine_similarity(tir_center, nir_center).mean()
                )

        rgb_loss = torch.stack(rgb_losses).mean() if rgb_losses else zero
        nir_loss = torch.stack(nir_losses).mean() if nir_losses else zero
        return rgb_loss, nir_loss

    def _tir_hard_contrast_loss(
        self,
        canonical_features,
        labels,
        spectral_ids,
    ):
        zero = canonical_features.new_tensor(0.0)
        if self.tir_hard_contrast_weight <= 0:
            return zero, zero, zero, zero

        normalized = F.normalize(canonical_features, dim=1)
        tir_mask = spectral_ids.eq(self.tir_spectral_id)
        non_tir_mask = spectral_ids.ne(self.tir_spectral_id)
        tir_indices = tir_mask.nonzero(as_tuple=False).flatten()
        non_tir_indices = non_tir_mask.nonzero(as_tuple=False).flatten()
        if tir_indices.numel() == 0 or non_tir_indices.numel() == 0:
            return zero, zero, zero, zero

        anchors = normalized.index_select(0, tir_indices)
        candidates = normalized.index_select(0, non_tir_indices)
        anchor_labels = labels.index_select(0, tir_indices)
        candidate_labels = labels.index_select(0, non_tir_indices)
        similarity = anchors @ candidates.t()
        same_id = anchor_labels.unsqueeze(1).eq(candidate_labels.unsqueeze(0))
        diff_id = ~same_id
        valid = same_id.any(dim=1) & diff_id.any(dim=1)
        if not valid.any():
            return zero, zero, zero, zero

        pos_sim = similarity.masked_fill(~same_id, 1.0).min(dim=1).values
        neg_sim = similarity.masked_fill(~diff_id, -1.0).max(dim=1).values
        pos_sim = pos_sim[valid]
        neg_sim = neg_sim[valid]
        loss = F.relu(
            self.tir_hard_contrast_margin + neg_sim - pos_sim
        ).mean()
        return (
            loss,
            pos_sim.detach().mean(),
            neg_sim.detach().mean(),
            canonical_features.new_tensor(float(valid.sum().item())),
        )

    def _tir_teacher_distill_loss(
        self,
        canonical_features,
        labels,
        spectral_ids,
    ):
        zero = canonical_features.new_tensor(0.0)
        if self.tir_teacher_weight <= 0:
            return zero, zero

        normalized = F.normalize(canonical_features, dim=1)
        non_tir_mask = spectral_ids.ne(self.tir_spectral_id)
        if not non_tir_mask.any():
            return zero, zero

        teacher_labels = labels[non_tir_mask]
        teacher_features = normalized[non_tir_mask]
        unique_labels, inverse = torch.unique(
            teacher_labels,
            sorted=True,
            return_inverse=True,
        )
        if unique_labels.numel() < 2:
            return zero, zero

        sums = teacher_features.new_zeros(unique_labels.numel(), teacher_features.size(1))
        counts = teacher_features.new_zeros(unique_labels.numel())
        sums.index_add_(0, inverse, teacher_features)
        counts.index_add_(
            0,
            inverse,
            torch.ones_like(inverse, dtype=teacher_features.dtype),
        )
        teacher_prototypes = F.normalize(
            sums / counts.clamp_min(1.0).unsqueeze(1),
            dim=1,
        ).detach()

        tir_mask = spectral_ids.eq(self.tir_spectral_id)
        label_matches = labels.unsqueeze(1).eq(unique_labels.unsqueeze(0))
        valid_tir = tir_mask & label_matches.any(dim=1)
        if not valid_tir.any():
            return zero, zero

        tir_features = normalized[valid_tir]
        matched_positions = label_matches[valid_tir].float().argmax(dim=1)
        target_teacher = teacher_prototypes.index_select(0, matched_positions)
        temperature = max(self.tir_teacher_temperature, self.eps)
        teacher_logits = target_teacher @ teacher_prototypes.t() / temperature
        student_logits = tir_features @ teacher_prototypes.t() / temperature
        target_distribution = F.softmax(teacher_logits.detach(), dim=1)
        loss = F.kl_div(
            F.log_softmax(student_logits, dim=1),
            target_distribution,
            reduction='batchmean',
        ) * (temperature ** 2)
        return loss, canonical_features.new_tensor(float(tir_features.size(0)))

    @torch.no_grad()
    def _update_ccpc_queue(self, canonical_features, labels, spectral_ids):
        if self.ccpc_weight <= 0 and self.dccpc_weight <= 0:
            return
        target_spectral_id = (
            self.dccpc_target_spectral_id
            if self.dccpc_weight > 0
            else self.ccpc_target_spectral_id
        )
        target_mask = spectral_ids.eq(target_spectral_id)
        if not target_mask.any():
            return

        features = F.normalize(canonical_features[target_mask].detach(), dim=1)
        queue_labels = labels[target_mask].detach().long()
        if features.size(0) > self.ccpc_queue_capacity:
            features = features[-self.ccpc_queue_capacity:]
            queue_labels = queue_labels[-self.ccpc_queue_capacity:]

        num_new = int(features.size(0))
        ptr = int(self.ccpc_queue_ptr.item())
        end = ptr + num_new
        if end <= self.ccpc_queue_capacity:
            self.ccpc_queue_features[ptr:end] = features
            self.ccpc_queue_labels[ptr:end] = queue_labels
        else:
            first = self.ccpc_queue_capacity - ptr
            self.ccpc_queue_features[ptr:] = features[:first]
            self.ccpc_queue_labels[ptr:] = queue_labels[:first]
            remain = num_new - first
            self.ccpc_queue_features[:remain] = features[first:]
            self.ccpc_queue_labels[:remain] = queue_labels[first:]

        self.ccpc_queue_ptr[0] = (ptr + num_new) % self.ccpc_queue_capacity
        new_count = min(
            self.ccpc_queue_capacity,
            int(self.ccpc_queue_count.item()) + num_new,
        )
        self.ccpc_queue_count[0] = new_count

    def _ccpc_tir_to_rgb_loss(
        self,
        canonical_features,
        labels,
        spectral_ids,
    ):
        zero = canonical_features.new_tensor(0.0)
        if self.ccpc_weight <= 0:
            return zero, zero, zero, zero

        queue_count = int(self.ccpc_queue_count.item())
        if queue_count <= 0:
            return zero, zero, zero, zero

        anchor_mask = spectral_ids.eq(self.ccpc_anchor_spectral_id)
        if not anchor_mask.any():
            return zero, zero, zero, zero

        anchors = F.normalize(canonical_features[anchor_mask], dim=1)
        anchor_labels = labels[anchor_mask].long()
        queue_features = self.ccpc_queue_features[:queue_count].detach().clone()
        queue_labels = self.ccpc_queue_labels[:queue_count].detach().clone()

        similarity = anchors @ queue_features.t()
        same_id = anchor_labels.unsqueeze(1).eq(queue_labels.unsqueeze(0))
        diff_id = ~same_id
        valid = same_id.any(dim=1) & diff_id.any(dim=1)
        if not valid.any():
            return zero, zero, zero, zero

        similarity = similarity[valid]
        same_id = same_id[valid]
        diff_id = diff_id[valid]
        temperature = max(self.ccpc_tau, self.eps)
        logits = similarity / temperature

        pos_logits = logits.masked_fill(~same_id, float('-inf'))
        neg_logits = logits.masked_fill(~diff_id, float('-inf'))
        pos_lse = torch.logsumexp(pos_logits, dim=1)
        k = min(self.ccpc_topk_neg, neg_logits.size(1))
        hard_neg_logits = neg_logits.topk(k=k, dim=1).values
        denom = torch.logsumexp(
            torch.cat([pos_lse.unsqueeze(1), hard_neg_logits], dim=1),
            dim=1,
        )
        loss = -(pos_lse - denom).mean()

        pos_count = same_id.float().sum(dim=1).clamp_min(1.0)
        pos_sim = (
            similarity.masked_fill(~same_id, 0.0).sum(dim=1) / pos_count
        ).mean()
        hard_neg_sim = hard_neg_logits[:, 0].detach().mean() * temperature
        return (
            loss,
            pos_sim.detach(),
            hard_neg_sim.detach(),
            canonical_features.new_tensor(float(valid.sum().item())),
        )

    @torch.no_grad()
    def _refresh_dccpc_graph(self):
        queue_count = int(self.ccpc_queue_count.item())
        if queue_count < self.dccpc_min_queue:
            return

        features = self.ccpc_queue_features[:queue_count].detach().float()
        similarity = features @ features.t()
        distance = (2.0 - 2.0 * similarity).clamp_min(0.0)
        distance.fill_diagonal_(float('inf'))

        k = min(self.dccpc_graph_k, queue_count - 1)
        knn_distance, knn_indices = distance.topk(k=k, dim=1, largest=False)
        sigma = knn_distance[:, -1].clamp_min(self.eps).sqrt()
        neighbor_sigma = sigma.index_select(
            0,
            knn_indices.reshape(-1),
        ).reshape_as(knn_distance)
        weights = torch.exp(
            -knn_distance / (
                sigma.unsqueeze(1) * neighbor_sigma
            ).clamp_min(self.eps)
        )
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(self.eps)

        self.dccpc_graph_indices[:queue_count, :k] = knn_indices
        self.dccpc_graph_weights[:queue_count, :k] = weights.to(
            self.dccpc_graph_weights.dtype
        )
        if k < self.dccpc_graph_k:
            self.dccpc_graph_indices[:queue_count, k:] = 0
            self.dccpc_graph_weights[:queue_count, k:] = 0.0
        self.dccpc_node_sigma[:queue_count] = sigma.to(self.dccpc_node_sigma.dtype)
        self.dccpc_graph_count[0] = queue_count

    def _maybe_refresh_dccpc_graph(self):
        if self.dccpc_weight <= 0:
            return
        forward_count = int(self.dccpc_forward_count.item())
        graph_count = int(self.dccpc_graph_count.item())
        queue_count = int(self.ccpc_queue_count.item())
        needs_graph = graph_count <= 0 or graph_count > queue_count
        periodic = forward_count % self.dccpc_graph_update_interval == 0
        if needs_graph or periodic:
            self._refresh_dccpc_graph()
        self.dccpc_forward_count[0] = forward_count + 1

    def _sparse_diffuse(self, probabilities, graph_count):
        if self.dccpc_diffusion_steps <= 1:
            return probabilities

        k = min(self.dccpc_graph_k, max(1, graph_count - 1))
        indices = self.dccpc_graph_indices[:graph_count, :k]
        weights = self.dccpc_graph_weights[:graph_count, :k].to(
            probabilities.dtype
        )
        flat_indices = indices.reshape(1, -1).expand(probabilities.size(0), -1)
        for _ in range(self.dccpc_diffusion_steps - 1):
            contributions = probabilities.unsqueeze(2) * weights.unsqueeze(0)
            next_probabilities = probabilities.new_zeros(probabilities.shape)
            next_probabilities.scatter_add_(
                1,
                flat_indices,
                contributions.reshape(probabilities.size(0), -1),
            )
            probabilities = next_probabilities / next_probabilities.sum(
                dim=1,
                keepdim=True,
            ).clamp_min(self.eps)
        return probabilities

    def _dccpc_tir_to_rgb_loss(
        self,
        canonical_features,
        labels,
        spectral_ids,
    ):
        zero = canonical_features.new_tensor(0.0)
        graph_count_tensor = canonical_features.new_tensor(
            float(self.dccpc_graph_count.item())
        )
        if self.dccpc_weight <= 0:
            return zero, zero, zero, zero, graph_count_tensor

        self._maybe_refresh_dccpc_graph()
        graph_count = int(self.dccpc_graph_count.item())
        graph_count_tensor = canonical_features.new_tensor(float(graph_count))
        if graph_count < self.dccpc_min_queue:
            return zero, zero, zero, zero, graph_count_tensor

        anchor_mask = spectral_ids.eq(self.dccpc_anchor_spectral_id)
        if not anchor_mask.any():
            return zero, zero, zero, zero, graph_count_tensor

        anchors = F.normalize(canonical_features[anchor_mask], dim=1).float()
        anchor_labels = labels[anchor_mask].long()
        queue_features = self.ccpc_queue_features[:graph_count].detach().float().clone()
        queue_labels = self.ccpc_queue_labels[:graph_count].detach().clone()

        similarity = anchors @ queue_features.t()
        distance = (2.0 - 2.0 * similarity).clamp_min(0.0)
        anchor_k = min(self.dccpc_anchor_k, graph_count)
        anchor_knn_distance = distance.topk(
            k=anchor_k,
            dim=1,
            largest=False,
        ).values
        anchor_sigma = anchor_knn_distance[:, -1].sqrt().clamp_min(self.eps)
        node_sigma = self.dccpc_node_sigma[:graph_count].detach().float().clone()
        logits = -distance / (
            anchor_sigma.unsqueeze(1) * node_sigma.unsqueeze(0)
        ).clamp_min(self.eps)
        logits = logits / max(self.dccpc_tau, self.eps)
        initial_prob = torch.softmax(logits, dim=1).to(canonical_features.dtype)
        diffusion_prob = self._sparse_diffuse(initial_prob, graph_count)

        same_id = anchor_labels.unsqueeze(1).eq(queue_labels.unsqueeze(0))
        diff_id = ~same_id
        valid = same_id.any(dim=1) & diff_id.any(dim=1)
        if not valid.any():
            return zero, zero, zero, zero, graph_count_tensor

        diffusion_prob = diffusion_prob[valid]
        same_id = same_id[valid]
        diff_id = diff_id[valid]
        pos_mass = diffusion_prob.masked_fill(~same_id, 0.0).sum(dim=1)
        neg_prob = diffusion_prob.masked_fill(~diff_id, 0.0)
        topk_neg = min(self.dccpc_topk_neg, neg_prob.size(1))
        neg_mass = neg_prob.topk(k=topk_neg, dim=1).values.sum(dim=1)
        loss = -torch.log(
            pos_mass.clamp_min(self.eps)
            / (pos_mass + neg_mass).clamp_min(self.eps)
        ).mean()

        return (
            loss,
            pos_mass.detach().mean(),
            neg_mass.detach().mean(),
            canonical_features.new_tensor(float(valid.sum().item())),
            graph_count_tensor,
        )

    @torch.no_grad()
    def _update_smd_queue(
        self,
        canonical_features,
        labels=None,
        spectral_ids=None,
        view_ids=None,
    ):
        if self.smd_weight <= 0 and self.eigc_weight <= 0:
            return

        features = F.normalize(canonical_features.detach(), dim=1)
        metadata = []
        for values in (labels, spectral_ids, view_ids):
            if values is None:
                values = torch.full(
                    (features.size(0),),
                    -1,
                    dtype=torch.long,
                    device=features.device,
                )
            metadata.append(values.detach().long())
        if features.size(0) > self.smd_queue_size:
            features = features[-self.smd_queue_size:]
            metadata = [values[-self.smd_queue_size:] for values in metadata]

        num_new = int(features.size(0))
        ptr = int(self.smd_queue_ptr.item())
        end = ptr + num_new
        if end <= self.smd_queue_size:
            self.smd_queue_features[ptr:end] = features
            self.smd_queue_labels[ptr:end] = metadata[0]
            self.smd_queue_spectral_ids[ptr:end] = metadata[1]
            self.smd_queue_view_ids[ptr:end] = metadata[2]
        else:
            first = self.smd_queue_size - ptr
            self.smd_queue_features[ptr:] = features[:first]
            self.smd_queue_labels[ptr:] = metadata[0][:first]
            self.smd_queue_spectral_ids[ptr:] = metadata[1][:first]
            self.smd_queue_view_ids[ptr:] = metadata[2][:first]
            remain = num_new - first
            self.smd_queue_features[:remain] = features[first:]
            self.smd_queue_labels[:remain] = metadata[0][first:]
            self.smd_queue_spectral_ids[:remain] = metadata[1][first:]
            self.smd_queue_view_ids[:remain] = metadata[2][first:]

        self.smd_queue_ptr[0] = (ptr + num_new) % self.smd_queue_size
        self.smd_queue_count[0] = min(
            self.smd_queue_size,
            int(self.smd_queue_count.item()) + num_new,
        )

    @torch.no_grad()
    def _refresh_smd_graph(self, queue_count):
        tiny = 1e-12
        features = self.smd_queue_features[:queue_count].detach().float()
        similarity = features @ features.t()
        distance = (2.0 - 2.0 * similarity).clamp_min(0.0)
        distance.fill_diagonal_(float('inf'))

        k = min(self.smd_graph_k, queue_count - 1)
        knn_distance, knn_indices = distance.topk(k=k, dim=1, largest=False)
        sigma = knn_distance[:, -1].clamp_min(tiny).sqrt()
        neighbor_sigma = sigma.index_select(
            0,
            knn_indices.reshape(-1),
        ).reshape_as(knn_distance)
        weights = torch.exp(
            -knn_distance / (
                sigma.unsqueeze(1) * neighbor_sigma
            ).clamp_min(tiny)
        )
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(tiny)

        self.smd_graph_indices[:queue_count, :k] = knn_indices
        self.smd_graph_weights[:queue_count, :k] = weights.to(
            self.smd_graph_weights.dtype
        )
        if k < self.smd_graph_k:
            self.smd_graph_indices[:queue_count, k:] = 0
            self.smd_graph_weights[:queue_count, k:] = 0.0
        self.smd_node_sigma[:queue_count] = sigma.to(self.smd_node_sigma.dtype)

    def _smd_sparse_diffuse(self, probabilities, queue_count):
        if self.smd_diffusion_steps <= 1:
            return probabilities

        k = min(self.smd_graph_k, queue_count - 1)
        indices = self.smd_graph_indices[:queue_count, :k]
        weights = self.smd_graph_weights[:queue_count, :k].to(
            probabilities.dtype
        )
        flat_indices = indices.reshape(1, -1).expand(probabilities.size(0), -1)
        for _ in range(self.smd_diffusion_steps - 1):
            contributions = probabilities.unsqueeze(2) * weights.unsqueeze(0)
            next_probabilities = probabilities.new_zeros(probabilities.shape)
            next_probabilities.scatter_add_(
                1,
                flat_indices,
                contributions.reshape(probabilities.size(0), -1),
            )
            probabilities = next_probabilities / next_probabilities.sum(
                dim=1,
                keepdim=True,
            ).clamp_min(1e-12)
        return probabilities

    def _normalize_score_rows(self, scores):
        row_min = scores.min(dim=1, keepdim=True).values
        row_max = scores.max(dim=1, keepdim=True).values
        return (scores - row_min) / (row_max - row_min).clamp_min(1e-12)

    def _synchronized_manifold_distillation_loss(self, canonical_features):
        tiny = 1e-12
        zero = canonical_features.new_tensor(0.0)
        queue_count = int(self.smd_queue_count.item())
        queue_count_tensor = canonical_features.new_tensor(float(queue_count))
        if self.smd_weight <= 0 or queue_count < self.smd_min_queue:
            return zero, zero, zero, zero, queue_count_tensor

        self._refresh_smd_graph(queue_count)
        anchors = F.normalize(canonical_features, dim=1).float()
        queue_features = (
            self.smd_queue_features[:queue_count].detach().float().clone()
        )
        similarity = anchors @ queue_features.t()

        with torch.no_grad():
            detached_similarity = similarity.detach()
            distance = (2.0 - 2.0 * detached_similarity).clamp_min(0.0)
            anchor_k = min(self.smd_anchor_k, queue_count)
            anchor_knn_distance = distance.topk(
                k=anchor_k,
                dim=1,
                largest=False,
            ).values
            anchor_sigma = anchor_knn_distance[:, -1].sqrt().clamp_min(tiny)
            node_sigma = self.smd_node_sigma[:queue_count].detach().float()
            diffusion_logits = -distance / (
                anchor_sigma.unsqueeze(1) * node_sigma.unsqueeze(0)
            ).clamp_min(tiny)
            initial_probabilities = F.softmax(
                diffusion_logits / max(self.smd_tau, tiny),
                dim=1,
            )
            diffusion_probabilities = self._smd_sparse_diffuse(
                initial_probabilities,
                queue_count,
            )
            diffusion_scores = self._normalize_score_rows(
                diffusion_probabilities
            )
            if self.smd_mode == 'hybrid':
                cosine_scores = self._normalize_score_rows(detached_similarity)
                teacher_scores = (
                    (1.0 - self.smd_hybrid_alpha) * cosine_scores
                    + self.smd_hybrid_alpha * diffusion_scores
                )
            else:
                teacher_scores = diffusion_scores
            temperature = max(self.smd_tau, tiny)
            teacher_distribution = F.softmax(
                teacher_scores / temperature,
                dim=1,
            )

        student_log_distribution = F.log_softmax(
            similarity / temperature,
            dim=1,
        )
        loss = F.kl_div(
            student_log_distribution,
            teacher_distribution,
            reduction='batchmean',
        )
        student_distribution = student_log_distribution.detach().exp()
        teacher_entropy = -(
            teacher_distribution
            * teacher_distribution.clamp_min(tiny).log()
        ).sum(dim=1).mean()
        student_entropy = -(
            student_distribution
            * student_distribution.clamp_min(tiny).log()
        ).sum(dim=1).mean()
        distribution_l1 = (
            teacher_distribution - student_distribution
        ).abs().sum(dim=1).mean()
        return (
            loss,
            teacher_entropy,
            student_entropy,
            distribution_l1,
            queue_count_tensor,
        )

    def _eigc_masked_distribution(self, scores, mask):
        masked_scores = scores.masked_fill(~mask, float('-inf'))
        log_probabilities = F.log_softmax(masked_scores, dim=1)
        probabilities = log_probabilities.exp()
        safe_log_probabilities = torch.where(
            mask,
            log_probabilities,
            torch.zeros_like(log_probabilities),
        )
        entropy = -(probabilities * safe_log_probabilities).sum(dim=1)
        return probabilities, log_probabilities, entropy

    @torch.no_grad()
    def _eigc_match_positive_entropy(
        self,
        teacher_scores,
        positive_mask,
        target_entropy,
    ):
        low = teacher_scores.new_full((teacher_scores.size(0),), 1e-3)
        high = teacher_scores.new_full((teacher_scores.size(0),), 100.0)
        for _ in range(self.eigc_entropy_bisection_steps):
            temperature = (low + high) * 0.5
            _, _, entropy = self._eigc_masked_distribution(
                teacher_scores / temperature.unsqueeze(1),
                positive_mask,
            )
            needs_more_entropy = entropy < target_entropy
            low = torch.where(needs_more_entropy, temperature, low)
            high = torch.where(needs_more_entropy, high, temperature)

        temperature = (low + high) * 0.5
        probabilities, _, entropy = self._eigc_masked_distribution(
            teacher_scores / temperature.unsqueeze(1),
            positive_mask,
        )
        return probabilities, entropy, temperature

    def _identity_aware_geodesic_contrast_loss(
        self,
        retrieval_features,
        labels,
        spectral_ids,
        view_ids,
    ):
        zero = retrieval_features.new_tensor(0.0)
        queue_count = int(self.smd_queue_count.item())
        queue_count_tensor = retrieval_features.new_tensor(float(queue_count))
        empty = (
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            queue_count_tensor,
        )
        if self.eigc_weight <= 0 or queue_count < self.eigc_min_queue:
            return empty

        self._refresh_smd_graph(queue_count)
        anchors = F.normalize(retrieval_features, dim=1).float()
        queue_features = (
            self.smd_queue_features[:queue_count].detach().float().clone()
        )
        queue_labels = self.smd_queue_labels[:queue_count].detach()
        queue_spectral_ids = self.smd_queue_spectral_ids[:queue_count].detach()
        queue_view_ids = self.smd_queue_view_ids[:queue_count].detach()
        similarity = anchors @ queue_features.t()

        valid_queue = queue_labels.ge(0)
        same_identity = labels.unsqueeze(1).eq(queue_labels.unsqueeze(0))
        cross_domain = (
            spectral_ids.unsqueeze(1).ne(queue_spectral_ids.unsqueeze(0))
            | view_ids.unsqueeze(1).ne(queue_view_ids.unsqueeze(0))
        )
        positive_mask = valid_queue.unsqueeze(0) & same_identity & cross_domain
        negative_mask = valid_queue.unsqueeze(0) & ~same_identity
        valid_anchors = positive_mask.any(dim=1) & negative_mask.any(dim=1)
        if not valid_anchors.any():
            return empty

        similarity = similarity[valid_anchors]
        positive_mask = positive_mask[valid_anchors]
        negative_mask = negative_mask[valid_anchors]

        with torch.no_grad():
            detached_similarity = similarity.detach()
            distance = (2.0 - 2.0 * detached_similarity).clamp_min(0.0)
            anchor_k = min(self.smd_anchor_k, queue_count)
            anchor_knn_distance = distance.topk(
                k=anchor_k,
                dim=1,
                largest=False,
            ).values
            anchor_sigma = anchor_knn_distance[:, -1].sqrt().clamp_min(1e-12)
            node_sigma = self.smd_node_sigma[:queue_count].detach().float()
            diffusion_logits = -distance / (
                anchor_sigma.unsqueeze(1) * node_sigma.unsqueeze(0)
            ).clamp_min(1e-12)
            initial_probabilities = F.softmax(diffusion_logits, dim=1)
            diffusion_probabilities = self._smd_sparse_diffuse(
                initial_probabilities,
                queue_count,
            )
            teacher_scores = (
                (1.0 - self.eigc_hybrid_alpha)
                * self._normalize_score_rows(detached_similarity)
                + self.eigc_hybrid_alpha
                * self._normalize_score_rows(diffusion_probabilities)
            )

            student_positive_probabilities, _, student_positive_entropy = (
                self._eigc_masked_distribution(
                    detached_similarity / max(self.eigc_tau, 1e-12),
                    positive_mask,
                )
            )
            del student_positive_probabilities
            (
                target_positive_probabilities,
                teacher_positive_entropy,
                matched_temperature,
            ) = self._eigc_match_positive_entropy(
                teacher_scores,
                positive_mask,
                student_positive_entropy,
            )

            negative_k = min(self.eigc_topk_neg, queue_count)
            negative_teacher_scores = teacher_scores.masked_fill(
                ~negative_mask,
                float('-inf'),
            )
            selected_teacher_scores, selected_negative_indices = (
                negative_teacher_scores.topk(k=negative_k, dim=1)
            )
            selected_negative_mask = torch.isfinite(selected_teacher_scores)

        student_logits = similarity / max(self.eigc_tau, 1e-12)
        selected_negative_logits = student_logits.gather(
            1,
            selected_negative_indices,
        ).masked_fill(~selected_negative_mask, float('-inf'))
        denominator = torch.logsumexp(
            torch.cat(
                [
                    student_logits.masked_fill(~positive_mask, float('-inf')),
                    selected_negative_logits,
                ],
                dim=1,
            ),
            dim=1,
        )
        weighted_positive_logit = (
            target_positive_probabilities * student_logits
        ).sum(dim=1)
        loss = (denominator - weighted_positive_logit).mean()

        selected_negative_similarity = similarity.gather(
            1,
            selected_negative_indices,
        ).masked_fill(~selected_negative_mask, float('-inf'))
        positive_similarity = (
            target_positive_probabilities * similarity
        ).sum(dim=1).mean()
        hardest_negative_similarity = selected_negative_similarity.max(
            dim=1
        ).values.mean()
        positive_count = positive_mask.sum(dim=1).float().mean()
        anchor_count = retrieval_features.new_tensor(
            float(valid_anchors.sum().item())
        )
        return (
            loss,
            positive_similarity.detach(),
            hardest_negative_similarity.detach(),
            teacher_positive_entropy.mean().detach(),
            student_positive_entropy.mean().detach(),
            matched_temperature.mean().detach(),
            anchor_count,
            positive_count.detach(),
            queue_count_tensor,
        )

    @torch.no_grad()
    def _update_prototype_bank(
        self,
        raw_features,
        labels,
        spectral_ids,
        view_ids,
    ):
        normalized = F.normalize(raw_features.detach(), dim=1)
        keys, centers, counts = self._balanced_cell_centers(
            normalized,
            labels,
            spectral_ids,
            view_ids,
        )
        cells_per_identity = self.num_spectral * self.num_views
        for index, key in enumerate(keys.tolist()):
            identity = key // cells_per_identity
            remainder = key % cells_per_identity
            spectral_id = remainder // self.num_views
            view_id = remainder % self.num_views

            old_count = self.cell_counts[identity, spectral_id, view_id]
            new_center = centers[index]
            if old_count <= 0:
                updated = new_center
            else:
                old_center = self.cell_prototypes[identity, spectral_id, view_id]
                updated = F.normalize(
                    (1.0 - self.prototype_momentum) * old_center
                    + self.prototype_momentum * new_center,
                    dim=0,
                )
            self.cell_prototypes[identity, spectral_id, view_id] = updated
            self.cell_counts[identity, spectral_id, view_id] += counts[index]

    def _prototype_transport_loss(self, batch_labels):
        if self.canonicalizer == 'residual_mlp':
            zero = self.cell_prototypes.new_tensor(0.0)
            return zero, 0, 0
        losses = []
        observed_cells = 0
        valid_identities = 0

        for identity in torch.unique(batch_labels):
            identity_index = int(identity.item())
            observed = self.cell_counts[identity_index].gt(0)
            cell_indices = observed.nonzero(as_tuple=False)
            if cell_indices.size(0) < 2:
                continue

            prototypes = self.cell_prototypes[identity_index][observed].detach()
            spectral_ids = cell_indices[:, 0]
            view_ids = cell_indices[:, 1]
            canonical_cells = self.to_canonical(
                prototypes,
                spectral_ids,
                view_ids,
            )
            identity_center = F.normalize(
                canonical_cells.mean(dim=0, keepdim=True),
                dim=1,
            )
            predicted = self.from_canonical(
                identity_center.expand_as(prototypes),
                spectral_ids,
                view_ids,
            )
            losses.append(
                (1.0 - F.cosine_similarity(predicted, prototypes)).mean()
            )
            observed_cells += int(cell_indices.size(0))
            valid_identities += 1

        if not losses:
            zero = self.cell_prototypes.new_tensor(0.0)
            return zero, observed_cells, valid_identities
        return torch.stack(losses).mean(), observed_cells, valid_identities

    def _commutator_loss(self, canonical_features, spectral_ids, view_ids):
        if (
            self.commutator_weight <= 0
            or self.canonicalizer == 'residual_mlp'
            or self.transform_mode != 'factorized'
            or not self.use_spectral
            or not self.use_view
        ):
            return canonical_features.new_tensor(0.0)
        anchors = F.normalize(canonical_features.detach(), dim=1)
        spectral_then_view = self.apply_spectral(
            self.apply_view(anchors, view_ids),
            spectral_ids,
        )
        view_then_spectral = self.apply_view(
            self.apply_spectral(anchors, spectral_ids),
            view_ids,
        )
        return (spectral_then_view - view_then_spectral).pow(2).sum(dim=1).mean()

    def _identity_manifold_connectivity_loss(
        self,
        raw_features,
        canonical_features,
        labels,
        spectral_ids,
    ):
        zero = canonical_features.new_tensor(0.0)
        if self.imc_weight <= 0 or canonical_features.size(0) <= 1:
            return zero, zero, zero, zero, zero

        source_dtype = canonical_features.dtype
        canonical = F.normalize(canonical_features.float(), dim=1)
        raw = F.normalize(raw_features.detach().float(), dim=1)
        batch_size = canonical.size(0)
        eye = torch.eye(
            batch_size,
            dtype=torch.bool,
            device=canonical.device,
        )
        same_identity = labels[:, None].eq(labels[None, :])
        same_spectral = spectral_ids[:, None].eq(spectral_ids[None, :])
        cross_spectral_positive = (
            same_identity & ~same_spectral & ~eye
        )
        different_identity = ~same_identity

        similarity = canonical @ canonical.t()
        transition_logits = similarity / self.imc_tau
        transition_logits = transition_logits.masked_fill(
            eye,
            torch.finfo(transition_logits.dtype).min,
        )
        transition = F.softmax(transition_logits, dim=1)
        diffusion = transition
        for _ in range(self.imc_diffusion_steps - 1):
            diffusion = diffusion @ transition

        valid_anchors = cross_spectral_positive.any(dim=1)
        if not valid_anchors.any():
            return zero, zero, zero, zero, zero
        positive_mass = (
            diffusion.masked_fill(~cross_spectral_positive, 0.0).sum(dim=1)
        )
        negative_mass = (
            diffusion.masked_fill(~different_identity, 0.0).sum(dim=1)
        )
        connection_loss = -torch.log(
            positive_mass[valid_anchors].clamp_min(self.eps)
        ).mean()
        leakage_loss = negative_mass[valid_anchors].mean()

        chart_mask = same_identity & same_spectral & ~eye
        valid_charts = chart_mask.any(dim=1)
        isometry_loss = zero.float()
        if valid_charts.any():
            mask_value = torch.finfo(similarity.dtype).min
            teacher_logits = (raw @ raw.t()) / self.imc_tau
            teacher_logits = teacher_logits.masked_fill(
                ~chart_mask,
                mask_value,
            )
            student_logits = (similarity / self.imc_tau).masked_fill(
                ~chart_mask,
                mask_value,
            )
            teacher_probability = F.softmax(
                teacher_logits,
                dim=1,
            ).detach()
            student_log_probability = F.log_softmax(
                student_logits,
                dim=1,
            )
            isometry_loss = F.kl_div(
                student_log_probability[valid_charts],
                teacher_probability[valid_charts],
                reduction='batchmean',
            )

        loss = (
            connection_loss
            + self.imc_leak_weight * leakage_loss
            + self.imc_isometry_weight * isometry_loss
        )
        return (
            loss.to(source_dtype),
            connection_loss.detach().to(source_dtype),
            leakage_loss.detach().to(source_dtype),
            isometry_loss.detach().to(source_dtype),
            valid_anchors.sum().to(source_dtype),
        )

    def forward(
        self,
        raw_features,
        labels,
        spectral_ids,
        view_ids,
        camera_ids=None,
        ccpc_scale=1.0,
        dccpc_scale=1.0,
        smd_scale=1.0,
        eigc_scale=1.0,
        update_center_align=True,
    ):
        auxiliary_raw_features = (
            raw_features.detach()
            if self.map_grad_route in ('aux_only', 'balanced')
            else raw_features
        )
        (
            canonical_features,
            residual_penalty,
            residual_norm,
            residual_samples,
            interaction_penalty,
            interaction_norm,
            interaction_samples,
            spectral_spd_abs_log_scale,
            spectral_spd_max_abs_log_scale,
            spectral_spd_min_eigenvalue,
            spectral_spd_max_eigenvalue,
            spectral_spd_condition,
            canonical_mlp_relative_norm,
            canonical_mlp_angular_shift,
        ) = self.to_canonical(
            auxiliary_raw_features,
            spectral_ids,
            view_ids,
            return_residual_stats=True,
            update_center_align=update_center_align,
        )
        (
            refined_features,
            tcr_penalty,
            tcr_relative_norm,
            tcr_angular_shift,
            tcr_max_angular_shift,
            tcr_tangency_error,
        ) = self.apply_tangent_refinement(
            canonical_features,
            return_stats=True,
        )
        (
            cim_loss,
            cim_base_margin,
            cim_refined_margin,
            cim_margin_gain,
            cim_anchor_count,
        ) = self._canonical_identity_margin_loss(
            canonical_features,
            refined_features,
            labels,
            spectral_ids,
            view_ids,
            camera_ids,
        )
        main_refined_features = refined_features
        if self.tcr_grad_route == 'consistency_only':
            main_refined_features = canonical_features + (
                refined_features - canonical_features
            ).detach()
        if self.spd_enabled and self.spd_mode == 'shared':
            (
                retrieval_features,
                spd_abs_log_scale,
                spd_max_abs_log_scale,
                spd_min_eigenvalue,
                spd_max_eigenvalue,
                spd_condition,
            ) = self.apply_shared_spd(
                main_refined_features,
                return_stats=True,
            )
        else:
            retrieval_features = main_refined_features
            spd_abs_log_scale = spectral_spd_abs_log_scale
            spd_max_abs_log_scale = spectral_spd_max_abs_log_scale
            spd_min_eigenvalue = spectral_spd_min_eigenvalue
            spd_max_eigenvalue = spectral_spd_max_eigenvalue
            spd_condition = spectral_spd_condition
        consistency_features = (
            canonical_features
            if self.tcr_grad_route == 'main_only'
            else refined_features
        )
        consistency_loss, batch_identity_count = self._batch_consistency_loss(
            consistency_features,
            labels,
            spectral_ids,
            view_ids,
        )
        tir_rgb_align_loss, tir_nir_align_loss = (
            self._tir_cross_spectral_alignment_loss(
                refined_features,
                labels,
                spectral_ids,
            )
        )
        (
            tir_hard_contrast_loss,
            tir_hard_pos_sim,
            tir_hard_neg_sim,
            tir_hard_anchor_count,
        ) = self._tir_hard_contrast_loss(
            refined_features,
            labels,
            spectral_ids,
        )
        tir_teacher_loss, tir_teacher_anchor_count = (
            self._tir_teacher_distill_loss(
                refined_features,
                labels,
                spectral_ids,
            )
        )
        (
            ccpc_loss,
            ccpc_pos_sim,
            ccpc_neg_sim,
            ccpc_anchor_count,
        ) = self._ccpc_tir_to_rgb_loss(
            refined_features,
            labels,
            spectral_ids,
        )
        (
            dccpc_loss,
            dccpc_pos_mass,
            dccpc_neg_mass,
            dccpc_anchor_count,
            dccpc_graph_count,
        ) = self._dccpc_tir_to_rgb_loss(
            refined_features,
            labels,
            spectral_ids,
        )
        (
            smd_loss,
            smd_teacher_entropy,
            smd_student_entropy,
            smd_distribution_l1,
            smd_queue_count,
        ) = self._synchronized_manifold_distillation_loss(
            retrieval_features,
        )
        (
            eigc_loss,
            eigc_pos_sim,
            eigc_hard_neg_sim,
            eigc_teacher_pos_entropy,
            eigc_student_pos_entropy,
            eigc_matched_temperature,
            eigc_anchor_count,
            eigc_positive_count,
            eigc_queue_count,
        ) = self._identity_aware_geodesic_contrast_loss(
            retrieval_features,
            labels,
            spectral_ids,
            view_ids,
        )
        (
            imc_loss,
            imc_connection_loss,
            imc_leakage_loss,
            imc_isometry_loss,
            imc_anchor_count,
        ) = self._identity_manifold_connectivity_loss(
            raw_features,
            retrieval_features,
            labels,
            spectral_ids,
        )
        self.last_smd_loss = smd_loss
        self.last_eigc_loss = eigc_loss
        self.last_imc_loss = imc_loss
        self._update_ccpc_queue(
            refined_features,
            labels,
            spectral_ids,
        )
        self._update_smd_queue(
            retrieval_features,
            labels,
            spectral_ids,
            view_ids,
        )
        self._update_prototype_bank(
            raw_features,
            labels,
            spectral_ids,
            view_ids,
        )
        transport_loss, observed_cells, prototype_identity_count = (
            self._prototype_transport_loss(labels)
        )
        commutator_loss = self._commutator_loss(
            canonical_features,
            spectral_ids,
            view_ids,
        )

        total_loss = (
            self.consistency_weight * consistency_loss
            + self.transport_weight * transport_loss
            + self.commutator_weight * commutator_loss
            + (
                self.spectral_residual_weight
                if self.spectral_residual_enabled
                else self.tir_residual_weight
            ) * residual_penalty
            + self.tir_rgb_align_weight * tir_rgb_align_loss
            + self.tir_nir_align_weight * tir_nir_align_loss
            + self.tir_hard_contrast_weight * tir_hard_contrast_loss
            + self.tir_teacher_weight * tir_teacher_loss
            + self.ccpc_weight * float(ccpc_scale) * ccpc_loss
            + self.dccpc_weight * float(dccpc_scale) * dccpc_loss
            + self.smd_weight * float(smd_scale) * smd_loss
            + self.eigc_weight * float(eigc_scale) * eigc_loss
            + self.imc_weight * imc_loss
            + self.interaction_weight * interaction_penalty
            + self.tcr_weight * tcr_penalty
            + self.cim_weight * cim_loss
        )
        self.last_stats = {
            'loss': total_loss.detach(),
            'consistency_loss': consistency_loss.detach(),
            'transport_loss': transport_loss.detach(),
            'commutator_loss': commutator_loss.detach(),
            'tir_residual_penalty': residual_penalty.detach(),
            'tir_residual_norm': residual_norm.detach(),
            'spectral_residual_penalty': residual_penalty.detach(),
            'spectral_residual_norm': residual_norm.detach(),
            'tir_rgb_align_loss': tir_rgb_align_loss.detach(),
            'tir_nir_align_loss': tir_nir_align_loss.detach(),
            'tir_hard_contrast_loss': tir_hard_contrast_loss.detach(),
            'tir_hard_pos_sim': tir_hard_pos_sim.detach(),
            'tir_hard_neg_sim': tir_hard_neg_sim.detach(),
            'tir_teacher_loss': tir_teacher_loss.detach(),
            'ccpc_loss': ccpc_loss.detach(),
            'ccpc_pos_sim': ccpc_pos_sim.detach(),
            'ccpc_neg_sim': ccpc_neg_sim.detach(),
            'ccpc_scale': canonical_features.new_tensor(float(ccpc_scale)),
            'ccpc_queue_count': canonical_features.new_tensor(
                float(self.ccpc_queue_count.item())
            ),
            'dccpc_loss': dccpc_loss.detach(),
            'dccpc_pos_mass': dccpc_pos_mass.detach(),
            'dccpc_neg_mass': dccpc_neg_mass.detach(),
            'dccpc_scale': canonical_features.new_tensor(float(dccpc_scale)),
            'dccpc_graph_count': dccpc_graph_count.detach(),
            'smd_loss': smd_loss.detach(),
            'smd_scale': canonical_features.new_tensor(float(smd_scale)),
            'smd_queue_count': smd_queue_count.detach(),
            'smd_teacher_entropy': smd_teacher_entropy.detach(),
            'smd_student_entropy': smd_student_entropy.detach(),
            'smd_distribution_l1': smd_distribution_l1.detach(),
            'eigc_loss': eigc_loss.detach(),
            'eigc_scale': canonical_features.new_tensor(float(eigc_scale)),
            'eigc_queue_count': eigc_queue_count.detach(),
            'eigc_pos_sim': eigc_pos_sim.detach(),
            'eigc_hard_neg_sim': eigc_hard_neg_sim.detach(),
            'eigc_teacher_pos_entropy': eigc_teacher_pos_entropy.detach(),
            'eigc_student_pos_entropy': eigc_student_pos_entropy.detach(),
            'eigc_matched_temperature': eigc_matched_temperature.detach(),
            'eigc_anchors': eigc_anchor_count.detach(),
            'eigc_positive_count': eigc_positive_count.detach(),
            'imc_loss': imc_loss.detach(),
            'imc_connection_loss': imc_connection_loss.detach(),
            'imc_leakage_loss': imc_leakage_loss.detach(),
            'imc_isometry_loss': imc_isometry_loss.detach(),
            'imc_anchors': imc_anchor_count.detach(),
            'spd_abs_log_scale': spd_abs_log_scale.detach(),
            'spd_max_abs_log_scale': spd_max_abs_log_scale.detach(),
            'spd_min_eigenvalue': spd_min_eigenvalue.detach(),
            'spd_max_eigenvalue': spd_max_eigenvalue.detach(),
            'spd_condition': spd_condition.detach(),
            'tcr_penalty': tcr_penalty.detach(),
            'tcr_relative_norm': tcr_relative_norm.detach(),
            'tcr_angular_shift': tcr_angular_shift.detach(),
            'tcr_max_angular_shift': tcr_max_angular_shift.detach(),
            'tcr_tangency_error': tcr_tangency_error.detach(),
            'cim_loss': cim_loss.detach(),
            'cim_base_margin': cim_base_margin.detach(),
            'cim_refined_margin': cim_refined_margin.detach(),
            'cim_margin_gain': cim_margin_gain.detach(),
            'cim_anchors': cim_anchor_count.detach(),
            'interaction_penalty': interaction_penalty.detach(),
            'interaction_norm': interaction_norm.detach(),
            'canonical_mlp_relative_norm': canonical_mlp_relative_norm.detach(),
            'canonical_mlp_angular_shift': canonical_mlp_angular_shift.detach(),
            'batch_identities': canonical_features.new_tensor(
                float(batch_identity_count)
            ),
            'prototype_identities': canonical_features.new_tensor(
                float(prototype_identity_count)
            ),
            'observed_cells': canonical_features.new_tensor(float(observed_cells)),
            'tir_residual_samples': canonical_features.new_tensor(
                float(residual_samples)
            ),
            'tir_hard_anchors': tir_hard_anchor_count.detach(),
            'tir_teacher_anchors': tir_teacher_anchor_count.detach(),
            'ccpc_anchors': ccpc_anchor_count.detach(),
            'dccpc_anchors': dccpc_anchor_count.detach(),
            'smd_anchors': canonical_features.new_tensor(
                float(canonical_features.size(0))
                if float(smd_queue_count.item()) >= self.smd_min_queue
                else 0.0
            ),
            'interaction_samples': canonical_features.new_tensor(
                float(interaction_samples)
            ),
        }
        if self.map_grad_route in ('aux_only', 'balanced'):
            retrieval_features = self.to_retrieval_space(
                raw_features,
                spectral_ids,
                view_ids,
                orthogonal_grad_scale=self.map_main_grad_scale,
                spectral_grad_scale=self.spectral_main_grad_scale,
                view_grad_scale=self.view_main_grad_scale,
            )
            if self.map_grad_route == 'aux_only':
                # DDP discovers used parameters from forward outputs. The zero
                # anchor exposes the auxiliary-only map graph without leaking a
                # numerical main-loss gradient into R/Q.
                retrieval_features = (
                    retrieval_features
                    + self._orthogonal_graph_anchor().to(retrieval_features.dtype)
                )
        return retrieval_features, total_loss

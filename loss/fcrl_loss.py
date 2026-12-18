import torch
import torch.nn as nn
import torch.nn.functional as F


class FCRLLoss(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels=64,
        mode='both',
        lambda_high=1.0,
        temperature=0.2,
        high_cutoff=0.35,
        use_learnable_mask=False,
        same_view_only=False,
        eps=1e-6,
    ):
        super(FCRLLoss, self).__init__()
        self.mode = mode
        self.lambda_high = lambda_high
        self.temperature = temperature
        self.high_cutoff = high_cutoff
        self.use_learnable_mask = use_learnable_mask
        self.same_view_only = same_view_only
        self.eps = eps
        self.mask_net = None
        if use_learnable_mask:
            self.mask_net = nn.Sequential(
                nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_channels, 1, kernel_size=1),
                nn.Sigmoid(),
            )
        self.register_buffer('_radial_radius', torch.empty(0), persistent=False)
        self._radius_shape = None
        self.last_stats = {}

    def _get_radial_radius(self, height, width, device, dtype):
        if self._radius_shape != (height, width) or self._radial_radius.device != device:
            yy, xx = torch.meshgrid(
                torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype),
                torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype),
                indexing='ij',
            )
            radius = torch.sqrt(xx.pow(2) + yy.pow(2))
            radius = radius / radius.max().clamp_min(self.eps)
            self._radial_radius = radius.view(1, 1, height, width)
            self._radius_shape = (height, width)
        return self._radial_radius.to(device=device, dtype=dtype)

    def _split_frequency(self, amplitude, feat_dtype):
        radius = self._get_radial_radius(
            amplitude.size(-2), amplitude.size(-1), amplitude.device, amplitude.dtype
        )
        if self.use_learnable_mask:
            low_prior = (1.0 - radius).clamp_min(0.0)
            low_mask = self.mask_net(amplitude.to(dtype=feat_dtype)).to(dtype=amplitude.dtype) * low_prior
            high_mask = 1.0 - low_mask
        else:
            high_mask = radius.ge(self.high_cutoff).to(dtype=amplitude.dtype)
            low_mask = 1.0 - high_mask
        return (amplitude * low_mask).flatten(1), (amplitude * high_mask).flatten(1)

    def _contrastive_high_loss(self, high_freq, labels, modalities, views=None):
        high_feat = F.normalize(high_freq, dim=1)
        same_id = labels.view(-1, 1).eq(labels.view(1, -1))
        diff_id = ~same_id
        diff_modality = modalities.view(-1, 1).ne(modalities.view(1, -1))
        eye = torch.eye(labels.numel(), dtype=torch.bool, device=labels.device)

        positive = same_id & diff_modality & ~eye
        if self.same_view_only and views is not None:
            same_view = views.view(-1, 1).eq(views.view(1, -1))
            positive = positive & same_view
        valid_contrast = (positive | diff_id) & ~eye
        valid_anchor = positive.any(dim=1)
        if not valid_anchor.any():
            zero = high_freq.new_tensor(0.0)
            return zero, positive, valid_anchor

        logits = torch.matmul(high_feat, high_feat.t()) / max(self.temperature, self.eps)
        logits = logits - logits.max(dim=1, keepdim=True)[0].detach()
        exp_logits = torch.exp(logits) * valid_contrast.to(dtype=logits.dtype)
        pos_exp = exp_logits * positive.to(dtype=logits.dtype)

        numerator = pos_exp.sum(dim=1).clamp_min(self.eps)
        denominator = exp_logits.sum(dim=1).clamp_min(self.eps)
        loss = -torch.log(numerator / denominator)
        return loss[valid_anchor].mean(), positive, valid_anchor

    def forward(self, feat_map, labels, modalities, views=None):
        if feat_map.size(0) < 2:
            zero = feat_map.new_tensor(0.0)
            self.last_stats = {'high_pos_pairs': zero.detach(), 'high_valid_anchors': zero.detach()}
            return zero

        spectrum = torch.fft.fft2(feat_map.float(), dim=(-2, -1), norm='ortho')
        amplitude = torch.log(torch.abs(spectrum) + self.eps)
        amplitude = torch.fft.fftshift(amplitude, dim=(-2, -1))
        amplitude = (amplitude - amplitude.mean(dim=(1, 2, 3), keepdim=True)) / (
            amplitude.std(dim=(1, 2, 3), keepdim=True) + self.eps
        )

        low_freq, high_freq = self._split_frequency(amplitude, feat_map.dtype)

        same_id = labels.view(-1, 1).eq(labels.view(1, -1))
        diff_modality = modalities.view(-1, 1).ne(modalities.view(1, -1))
        eye = torch.eye(labels.numel(), dtype=torch.bool, device=labels.device)
        low_pairs = same_id & diff_modality & ~eye

        loss_low = feat_map.new_tensor(0.0)
        if low_pairs.any():
            low_feat = F.normalize(low_freq, dim=1)
            low_sim = torch.matmul(low_feat, low_feat.t())
            loss_low = (1.0 - low_sim[low_pairs]).mean()

        loss_high, high_pairs, valid_high_anchors = self._contrastive_high_loss(
            high_freq, labels, modalities, views
        )
        self.last_stats = {
            'high_pos_pairs': high_pairs.sum().detach(),
            'high_valid_anchors': valid_high_anchors.sum().detach(),
            'high_loss': loss_high.detach(),
            'low_pos_pairs': low_pairs.sum().detach(),
            'low_loss': loss_low.detach(),
        }

        if self.mode == 'low':
            return loss_low
        if self.mode == 'high':
            return self.lambda_high * loss_high
        return loss_low + self.lambda_high * loss_high

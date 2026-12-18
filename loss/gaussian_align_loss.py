import torch
import torch.nn.functional as F


def batch_gaussian_align_loss(
    features,
    labels,
    group_ids,
    mean_weight=1.0,
    var_weight=1.0,
    mean_metric='cosine',
    dim_norm=True,
    min_samples_per_group=2,
):
    if features.size(0) < 2:
        return features.new_tensor(0.0)

    if dim_norm:
        features = F.normalize(features, dim=1, p=2)

    mean_loss = features.new_tensor(0.0)
    var_loss = features.new_tensor(0.0)
    valid_pairs = 0

    for label in torch.unique(labels):
        label_mask = labels == label
        label_features = features[label_mask]
        label_groups = group_ids[label_mask]
        unique_groups = torch.unique(label_groups)

        if unique_groups.numel() < 2:
            continue

        group_means = []
        group_vars = []
        for group in unique_groups:
            group_features = label_features[label_groups == group]
            if group_features.size(0) < min_samples_per_group:
                continue
            group_means.append(group_features.mean(dim=0))
            group_vars.append(group_features.var(dim=0, unbiased=False))

        if len(group_means) < 2:
            continue

        for i in range(len(group_means)):
            for j in range(i + 1, len(group_means)):
                if mean_metric == 'cosine':
                    mean_dist = 1.0 - F.cosine_similarity(
                        group_means[i].unsqueeze(0), group_means[j].unsqueeze(0)
                    )[0]
                else:
                    mean_dist = F.pairwise_distance(
                        group_means[i].unsqueeze(0), group_means[j].unsqueeze(0)
                    )[0]
                var_dist = F.pairwise_distance(
                    group_vars[i].unsqueeze(0), group_vars[j].unsqueeze(0)
                )[0]
                mean_loss = mean_loss + mean_dist
                var_loss = var_loss + var_dist
                valid_pairs += 1

    if valid_pairs == 0:
        return features.new_tensor(0.0)

    return mean_weight * mean_loss / valid_pairs + var_weight * var_loss / valid_pairs

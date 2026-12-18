"""Check both paper weights on all six conditions and compare to an optional reference runtime."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--dataset', choices=('1000', '2337'), required=True)
    parser.add_argument('--reference-source', type=Path)
    parser.add_argument('--reference-output', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--training-smoke', action='store_true')
    args = parser.parse_args()
    import torch
    source = args.reference_source or ROOT
    sys.path.insert(0, str(source.resolve()))
    from config import cfg
    from model import make_model
    torch.set_num_threads(4)
    torch.manual_seed(2027)
    config = cfg.clone()
    config.merge_from_file(str(ROOT / f'configs/osfal_whumars{args.dataset}.yml'))
    config.MODEL.PRETRAIN_CHOICE = 'none'
    config.MODEL.DIST_TRAIN = False
    config.MODEL.CFOT_CENTER_ALIGN_UPDATE_IN_EVAL = False
    config.freeze()
    manifest = json.loads((ROOT/'checkpoints/manifest.json').read_text())[args.dataset]
    weight = ROOT/'checkpoints'/manifest['filename']
    checksum = hashlib.sha256()
    with weight.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            checksum.update(block)
    assert checksum.hexdigest() == manifest['sha256']
    state = torch.load(weight, map_location='cpu')
    model = make_model(config, int(state['classifier.weight'].shape[0]), 7, 3)
    mismatch = model.load_state_dict(state, strict=False)
    allowed = {f'adaptive_view_layer_selector.{k}' for k in (
        'last_candidate_index','routing_previous_index','routing_switch_count','routing_last_switch_at_epoch')}
    assert not set(mismatch.missing_keys)-allowed, mismatch
    assert not mismatch.unexpected_keys, mismatch
    model.eval()
    before = {k:v.clone() for k,v in model.named_buffers()}
    images = torch.randn(2, 3, *config.INPUT.SIZE_TEST)
    cameras = torch.tensor([0, 5])
    outputs = []
    with torch.inference_mode():
        for mode in (1, 2, 3):
            features = model(images, camids=cameras, mode=mode)
            assert features.shape == (2,768) and torch.isfinite(features).all()
            outputs.append(features.clone())
    assert all(torch.equal(v, before[k]) for k,v in model.named_buffers())
    combined = torch.stack(outputs)
    report = {'dataset':args.dataset,'epoch':manifest['epoch'],'checkpoint_sha256':checksum.hexdigest(),
              'all_six_conditions_finite':True,'inference_buffers_unchanged':True,
              'compatible_missing_training_buffers':mismatch.missing_keys}
    if args.reference_output:
        reference = torch.load(args.reference_output, map_location='cpu')
        assert torch.allclose(combined, reference, atol=1e-6, rtol=1e-5)
        report['reference_max_abs_error'] = float((combined-reference).abs().max())
    if args.training_smoke:
        # No optimizer step: check gradients without changing the author weight.
        model.train()
        label = torch.tensor([0,0,1,1])
        samples = [torch.randn(4,3,*config.INPUT.SIZE_TEST) for _ in range(3)]
        camids = [torch.tensor([0,5,0,5]) for _ in range(3)]
        # The reference forward also returns its auxiliary DDP loss slot.
        score, features, neck = model(samples,label=label,camids=camids)[:3]
        loss = torch.nn.functional.cross_entropy(score,label.repeat(3))
        for value in (model.last_cfot_loss,model.last_backbone_view_loss):
            if value is not None:
                assert torch.isfinite(value)
                loss = loss + value
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        report['finite_training_gradients'] = True
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        if args.output.suffix == '.pt':
            torch.save(combined,args.output)
        else:
            args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()

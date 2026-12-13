import argparse
import os
from collections import OrderedDict

import torch
import torch.nn as nn
import torch_pruning as tp

from net_stdf import MFVQE


def prune_network(model, pruning_ratio=0.5):
    """Apply dependency-aware L1-norm structured filter pruning to MFVQE."""
    # Example input for dependency graph tracing: (B, (2*radius+1)*C, H, W)
    example_inputs = torch.randn(1, 7, 1080, 1920).cuda()
    model.cuda()

    # L1-norm filter importance
    imp = tp.importance.MagnitudeImportance(p=1)

    # Protect output layers and deformable offset/mask regression head
    ignored_layers = []
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d) and m.out_channels in [1, 3]:
            ignored_layers.append(m)

    if hasattr(model, 'ffnet') and hasattr(model.ffnet, 'offset_mask'):
        ignored_layers.append(model.ffnet.offset_mask)

    pruner = tp.pruner.MagnitudePruner(
        model,
        example_inputs,
        importance=imp,
        iterative_steps=1,
        ch_sparsity=pruning_ratio,
        ignored_layers=ignored_layers,
    )

    base_macs, base_nparams = tp.utils.count_ops_and_params(model, example_inputs)
    print("\n--- BEFORE PRUNING ---")
    print(f"Params: {base_nparams / 1e6:.4f} M")
    print(f"MACs:   {base_macs / 1e9:.4f} G")

    # Execute structured pruning while preserving U-Net skip-connection consistency
    pruner.step()

    new_macs, new_nparams = tp.utils.count_ops_and_params(model, example_inputs)
    print(f"\n--- AFTER PRUNING (Ratio: {pruning_ratio}) ---")
    print(f"Params: {new_nparams / 1e6:.4f} M")
    print(f"MACs:   {new_macs / 1e9:.4f} G")
    print(f"Parameter reduction: {100 * (1 - new_nparams / base_nparams):.2f}%")

    return model


def main():
    parser = argparse.ArgumentParser(description='L1-Norm Structured Filter Pruning for STDF')
    parser.add_argument(
        '--checkpoint', type=str, default='exp/STDF_Original/ckp_290000.pt',
        help='Path to the pre-trained STDF baseline checkpoint.'
    )
    parser.add_argument(
        '--ratio', type=float, default=0.5,
        help='Target channel pruning ratio (default: 0.5).'
    )
    parser.add_argument(
        '--output', type=str, default=None,
        help='Output path for the pruned .pth model (default: model_l1_pruned_<ratio>.pth).'
    )
    args = parser.parse_args()

    opts_dict = {
        'radius': 3,
        'stdf': {'in_nc': 1, 'out_nc': 64, 'nf': 32, 'nb': 3, 'deform_ks': 3},
        'qenet': {'in_nc': 64, 'nf': 48, 'nb': 8, 'out_nc': 1}
    }

    model = MFVQE(opts_dict)
    checkpoint_path = args.checkpoint

    if os.path.exists(checkpoint_path):
        print(f"Loading weights from: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path)
        state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint

        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            new_state_dict[k.replace('module.', '')] = v

        model.load_state_dict(new_state_dict)
        print("Weights loaded. Starting L1-norm structured pruning...")
    else:
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # Prunes STDF U-Net (ffnet) and QE CNN (qenet) while protecting offset_mask and QE out_conv
    model_pruned = prune_network(model, pruning_ratio=args.ratio)

    save_path = args.output if args.output else f'model_l1_pruned_{args.ratio}.pth'
    torch.save(model_pruned, save_path)
    print(f"\nPruned model saved to: {save_path}")


if __name__ == '__main__':
    main()

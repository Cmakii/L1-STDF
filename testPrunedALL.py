import os
import os.path as op
from collections import OrderedDict

import lpips
import numpy as np
import torch
import torch.nn as nn
import yaml
from skimage.metrics import structural_similarity as ssim_metric
from tqdm import tqdm

import dataset
import utils
from net_stdf import MFVQE
from ops.dcn.deform_conv import ModulatedDeformConv


OPT_PATH = 'option_R3_mfqev2_1G.yml'
ORIGINAL_MODEL_PATH = 'exp/STDF_Original/ckp_290000.pt'
PRUNED_MODEL_PATH = 'exp/FINE_0.5_finetuned/ckp_320000_full.pth'


def count_model_flops(model, input_shape, device):
    """Compute GFLOPs using forward hooks."""
    multiply_adds = True
    list_conv2d = []
    list_deformconv = []
    list_linear = []

    def conv2d_hook(self, input, output):
        batch_size, out_channels, out_h, out_w = output.size()
        kernel_ops = self.kernel_size[0] * self.kernel_size[1] * (self.in_channels / self.groups)
        flops = batch_size * out_channels * out_h * out_w * kernel_ops * (2 if multiply_adds else 1)
        if self.bias is not None:
            flops += batch_size * out_channels * out_h * out_w
        list_conv2d.append(flops)

    def deformconv_hook(self, input, output):
        batch_size, out_channels, out_h, out_w = output.size()
        kernel_ops = self.kernel_size[0] * self.kernel_size[1] * (self.in_channels / self.deformable_groups)
        flops = batch_size * out_channels * out_h * out_w * kernel_ops * (2 if multiply_adds else 1)
        if self.bias is not None:
            flops += batch_size * out_channels * out_h * out_w
        list_deformconv.append(flops)

    def linear_hook(self, input, output):
        batch_size = input[0].size(0) if input[0].dim() == 2 else 1
        weight_ops = self.weight.nelement() * (2 if multiply_adds else 1)
        flops = batch_size * weight_ops
        list_linear.append(flops)

    def register_hooks(net):
        children = list(net.children())
        if not children:
            if isinstance(net, nn.Conv2d) or isinstance(net, nn.ConvTranspose2d):
                net.register_forward_hook(conv2d_hook)
            elif isinstance(net, ModulatedDeformConv):
                net.register_forward_hook(deformconv_hook)
            elif isinstance(net, nn.Linear):
                net.register_forward_hook(linear_hook)
            return
        for c in children:
            register_hooks(c)

    register_hooks(model)

    C, H, W = input_shape
    input_tensor = torch.rand(1, C, H, W).to(device)
    model = model.to(device)
    _ = model(input_tensor)

    total_flops = sum(list_conv2d) + sum(list_deformconv) + sum(list_linear)
    return total_flops / 1e9


def load_config():
    if not os.path.exists(OPT_PATH):
        raise FileNotFoundError(f"Config file not found: {OPT_PATH}")
    with open(OPT_PATH, 'r') as fp:
        return yaml.load(fp, Loader=yaml.FullLoader)


def load_original_model(opts_dict, checkpoint_path, device):
    print(f"\n[1/2] Loading Original STDF: {checkpoint_path}")
    model = MFVQE(opts_dict=opts_dict['network'])
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
    if list(state_dict.keys())[0].startswith('module.'):
        new_state_dict = OrderedDict({k.replace('module.', ''): v for k, v in state_dict.items()})
        model.load_state_dict(new_state_dict)
    else:
        model.load_state_dict(state_dict)
    return model.to(device).eval()


def load_pruned_model(model_path, device):
    print(f"\n[2/2] Loading Pruned Model: {model_path}")
    try:
        model = torch.load(model_path, map_location=device, weights_only=False)
    except TypeError:
        model = torch.load(model_path, map_location=device)
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        model = model.module
    return model.to(device).eval()


def evaluate_dataset(model, loader, device, criterion_psnr, lpips_fn, desc, radius):
    metrics_dict = {}
    pbar = tqdm(total=len(loader), ncols=100, desc=desc)

    with torch.no_grad():
        for val_data in loader:
            gt_data = val_data['gt'].to(device)
            lq_data = val_data['lq'].to(device)

            if 'index_vid' in val_data:
                idx = val_data['index_vid']
                index_vid = idx.item() if idx.numel() == 1 else idx[0].item()
                names = val_data['name_vid']
                name_vid = names[0] if isinstance(names, list) else names
            else:
                index_vid = 0
                name_vid = "Unknown"

            if index_vid not in metrics_dict:
                metrics_dict[index_vid] = {
                    'name': str(name_vid),
                    'psnr_in': utils.Counter(), 'psnr_out': utils.Counter(),
                    'ssim_in': utils.Counter(), 'ssim_out': utils.Counter(),
                    'lpips_in': utils.Counter(), 'lpips_out': utils.Counter()
                }

            b, _, c, _, _ = lq_data.shape
            input_data = torch.cat([lq_data[:, :, i, ...] for i in range(c)], dim=1)
            enhanced_data = model(input_data)

            # PSNR
            batch_psnr_out = np.mean([criterion_psnr(enhanced_data[i], gt_data[i]) for i in range(b)])
            batch_psnr_in = np.mean([criterion_psnr(lq_data[i, radius, ...], gt_data[i]) for i in range(b)])

            # SSIM (Y-channel tensors normalized in [0, 1])
            b_ssim_out, b_ssim_in = [], []
            for i in range(b):
                gt_np = gt_data[i].squeeze().cpu().numpy()
                pred_np = enhanced_data[i].squeeze().cpu().numpy()
                in_np = lq_data[i, radius, ...].squeeze().cpu().numpy()

                b_ssim_out.append(ssim_metric(gt_np, pred_np, data_range=1.0))
                b_ssim_in.append(ssim_metric(gt_np, in_np, data_range=1.0))

            batch_ssim_out = np.mean(b_ssim_out)
            batch_ssim_in = np.mean(b_ssim_in)

            # LPIPS (maps Y-channel [0, 1] to 3-channel [-1, 1])
            gt_lpips = (gt_data * 2.0 - 1.0).repeat(1, 3, 1, 1)
            pred_lpips = (enhanced_data * 2.0 - 1.0).repeat(1, 3, 1, 1)
            in_lpips = (lq_data[:, radius, ...] * 2.0 - 1.0).repeat(1, 3, 1, 1)

            batch_lpips_out = lpips_fn(pred_lpips, gt_lpips).mean().item()
            batch_lpips_in = lpips_fn(in_lpips, gt_lpips).mean().item()

            metrics_dict[index_vid]['psnr_out'].accum(volume=batch_psnr_out)
            metrics_dict[index_vid]['psnr_in'].accum(volume=batch_psnr_in)
            metrics_dict[index_vid]['ssim_out'].accum(volume=batch_ssim_out)
            metrics_dict[index_vid]['ssim_in'].accum(volume=batch_ssim_in)
            metrics_dict[index_vid]['lpips_out'].accum(volume=batch_lpips_out)
            metrics_dict[index_vid]['lpips_in'].accum(volume=batch_lpips_in)

            pbar.update()

    pbar.close()

    results = {}
    for idx, data in metrics_dict.items():
        results[idx] = {
            'name': data['name'],
            'psnr_in': data['psnr_in'].get_ave(),
            'psnr_out': data['psnr_out'].get_ave(),
            'ssim_in': data['ssim_in'].get_ave(),
            'ssim_out': data['ssim_out'].get_ave(),
            'lpips_in': data['lpips_in'].get_ave(),
            'lpips_out': data['lpips_out'].get_ave(),
        }
    return results


def generate_metric_report(res_orig, res_pruned, metric_name, is_higher_better=True):
    """Format a comparison table for a given quality metric."""
    msg = f"\n\n{'=' * 20} QUALITY ANALYSIS ({metric_name}) {'=' * 20}\n"
    msg += f"{'Video Name':<25} | {'Input':<10} | {'Original':<10} | {'Pruned':<10} | {'Diff (P - O)':<12}\n"
    msg += f"{'-' * 80}\n"

    tot_in, tot_orig, tot_prun, tot_diff = 0, 0, 0, 0
    num_videos = len(res_orig)

    key_in = f"{metric_name.lower()}_in"
    key_out = f"{metric_name.lower()}_out"

    for idx in res_orig.keys():
        name = res_orig[idx]['name']
        v_in = res_orig[idx][key_in]
        v_orig = res_orig[idx][key_out]
        v_prun = res_pruned[idx][key_out]
        diff = v_prun - v_orig

        tot_in += v_in
        tot_orig += v_orig
        tot_prun += v_prun
        tot_diff += diff

        dec = 3 if metric_name == "PSNR" else 4
        msg += f"{name:<25} | {v_in:<10.{dec}f} | {v_orig:<10.{dec}f} | {v_prun:<10.{dec}f} | {diff:<12.{dec}f}\n"

    msg += f"{'-' * 80}\n"
    dec = 3 if metric_name == "PSNR" else 4
    msg += f"{'GLOBAL AVERAGE':<25} | {tot_in / num_videos:<10.{dec}f} | {tot_orig / num_videos:<10.{dec}f} | {tot_prun / num_videos:<10.{dec}f} | {tot_diff / num_videos:<12.{dec}f}\n"

    return msg


def main():
    opts_dict = load_config()
    model_dir = os.path.dirname(PRUNED_MODEL_PATH)
    log_path = op.join(model_dir, "multi_metric_report.txt")
    log_fp = open(log_path, 'w')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    radius = opts_dict['network']['radius']
    criterion_psnr = utils.PSNR()

    print("Initializing LPIPS (AlexNet backbone)...")
    lpips_fn = lpips.LPIPS(net='alex').to(device)

    test_ds_type = opts_dict['dataset']['test']['type']
    test_ds_cls = getattr(dataset, test_ds_type)
    test_ds = test_ds_cls(opts_dict=opts_dict['dataset']['test'], radius=radius)
    test_loader = utils.create_dataloader(dataset=test_ds, opts_dict=opts_dict, sampler=None, phase='val')

    print(f"\n{'=' * 40}\nSTARTING MULTI-METRIC EVALUATION\n{'=' * 40}")

    model_orig = load_original_model(opts_dict, ORIGINAL_MODEL_PATH, device)
    model_pruned = load_pruned_model(PRUNED_MODEL_PATH, device)

    in_nc = opts_dict['network']['stdf']['in_nc']
    num_input_channels = in_nc * (2 * radius + 1)

    resolutions_to_test = [
        (416, 240),
        (832, 480),
        (1280, 720),
        (1920, 1080),
        (2560, 1600)
    ]

    flops_report = f"\n{'=' * 20} COMPUTATIONAL COST ANALYSIS (GFLOPs) {'=' * 20}\n"
    flops_report += f"{'Resolution':<15} | {'Original':<12} | {'Pruned':<12} | {'Reduction':<12}\n"
    flops_report += f"{'-' * 60}\n"

    for (w, h) in resolutions_to_test:
        flops_o = count_model_flops(model_orig, (num_input_channels, h, w), device)
        flops_p = count_model_flops(model_pruned, (num_input_channels, h, w), device)
        reduction = (1 - flops_p / flops_o) * 100
        res_str = f"{w}x{h}"
        flops_report += f"{res_str:<15} | {flops_o:<12.2f} | {flops_p:<12.2f} | {reduction:<11.2f}%\n"

    params_o = sum(p.numel() for p in model_orig.parameters()) / 1e6
    params_p = sum(p.numel() for p in model_pruned.parameters()) / 1e6
    param_red = (1 - params_p / params_o) * 100

    flops_report += f"{'-' * 60}\n"
    flops_report += f"{'Params (M)':<15} | {params_o:<12.4f} | {params_p:<12.4f} | {param_red:<11.2f}%\n"

    print(flops_report)
    log_fp.write(flops_report)

    res_orig = evaluate_dataset(model_orig, test_loader, device, criterion_psnr, lpips_fn, "Eval Original", radius)
    del model_orig
    torch.cuda.empty_cache()

    res_pruned = evaluate_dataset(model_pruned, test_loader, device, criterion_psnr, lpips_fn, "Eval Pruned", radius)

    report_psnr = generate_metric_report(res_orig, res_pruned, "PSNR")
    report_ssim = generate_metric_report(res_orig, res_pruned, "SSIM")
    report_lpips = generate_metric_report(res_orig, res_pruned, "LPIPS")

    final_report = report_psnr + report_ssim + report_lpips
    print(final_report)
    log_fp.write(final_report)

    log_fp.close()
    print(f"\nFull report saved to: {log_path}")


if __name__ == '__main__':
    main()

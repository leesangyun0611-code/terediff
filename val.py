import os
import argparse
import wandb
import pyiqa
import numpy as np
from PIL import Image 
from tqdm import tqdm
from omegaconf import OmegaConf
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs

import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from accelerate.utils import set_seed
from terediff.utils.common import instantiate_from_config, text_to_image
from terediff.model import ControlLDM, Diffusion
from terediff.sampler import SpacedSampler
import initialize


def get_tile_starts(length, tile_size, overlap):
    if length <= tile_size:
        return [0]
    stride = tile_size - overlap
    if stride <= 0:
        raise ValueError("tile_overlap must be smaller than tile_size")
    starts = list(range(0, length - tile_size + 1, stride))
    if starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


def get_blend_mask(width, height, overlap, box, full_size):
    x0, y0, x1, y1 = box
    full_w, full_h = full_size
    mask = np.ones((height, width, 1), dtype=np.float32)
    ramp = max(1, overlap)

    if x0 > 0:
        n = min(ramp, width)
        mask[:, :n, :] *= np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32).reshape(1, n, 1)
    if x1 < full_w:
        n = min(ramp, width)
        mask[:, width - n:, :] *= np.linspace(1.0, 0.0, n, endpoint=False, dtype=np.float32).reshape(1, n, 1)
    if y0 > 0:
        n = min(ramp, height)
        mask[:n, :, :] *= np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32).reshape(n, 1, 1)
    if y1 < full_h:
        n = min(ramp, height)
        mask[height - n:, :, :] *= np.linspace(1.0, 0.0, n, endpoint=False, dtype=np.float32).reshape(n, 1, 1)

    return np.maximum(mask, 1e-3)


def main(args):


    # set accelerator, seed, device, config
    kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(split_batches=False, kwargs_handlers=[kwargs])
    set_seed(25, device_specific=False)
    device = accelerator.device
    gen = torch.Generator(device)
    cfg = OmegaConf.load(args.config)
    if args.input_dir is not None:
        cfg.dataset.lq_img_path = args.input_dir
    if args.gt_dir is not None:
        cfg.dataset.gt_img_path = args.gt_dir
    if args.output_dir is not None:
        cfg.exp_args.save_val_img_dir = args.output_dir
    if args.sd_path is not None:
        cfg.train.sd_path = args.sd_path
    if args.swinir_path is not None:
        cfg.train.swinir_path = args.swinir_path
    if args.diffbir_ckpt is not None:
        cfg.train.resume = args.diffbir_ckpt
    if args.stage3_ckpt is not None:
        cfg.exp_args.resume_ckpt_dir = args.stage3_ckpt
    if args.testr_ckpt is not None:
        cfg.exp_args.testr_ckpt_dir = args.testr_ckpt
    if args.prompt_style is not None:
        cfg.exp_args.prompt_style = args.prompt_style
    
    # setup logging tool
    if cfg.log_args.log_tool == 'wandb':
        wandb.login(key=cfg.log_args.wandb_key)
        wandb.init(project=cfg.log_args.wandb_proj_name, 
                name='VAL_terediff_stage3_DEMO',
                config=argparse.Namespace(**OmegaConf.to_container(cfg, resolve=True))
        )

    
    # load demo images from demo_imgs/ folder or user-provided input folder
    valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    lq_imgs_path = sorted([
        f"{cfg.dataset.lq_img_path}/{img}"
        for img in os.listdir(cfg.dataset.lq_img_path)
        if img.lower().endswith(valid_exts)
    ])
    if not lq_imgs_path:
        raise FileNotFoundError(f"No input images found in {cfg.dataset.lq_img_path}")

    use_gt = (
        args.gt_dir is not None
        or (
            cfg.dataset.get("gt_img_path") is not None
            and os.path.isdir(cfg.dataset.gt_img_path)
            and len(os.listdir(cfg.dataset.gt_img_path)) > 0
        )
    )
    gt_imgs_path = []
    if use_gt:
        gt_by_stem = {
            os.path.splitext(img)[0]: f"{cfg.dataset.gt_img_path}/{img}"
            for img in os.listdir(cfg.dataset.gt_img_path)
            if img.lower().endswith(valid_exts)
        }
        for lq_img_path in lq_imgs_path:
            stem = os.path.splitext(os.path.basename(lq_img_path))[0]
            gt_imgs_path.append(gt_by_stem.get(stem))
        use_gt = all(path is not None for path in gt_imgs_path)
        if not use_gt and args.gt_dir is not None:
            missing = [
                os.path.basename(lq_imgs_path[i])
                for i, gt_path in enumerate(gt_imgs_path)
                if gt_path is None
            ]
            raise FileNotFoundError(f"Missing matching GT images for: {missing[:10]}")
    if not use_gt:
        gt_imgs_path = [None] * len(lq_imgs_path)

                    
    # load models
    models, _ = initialize.load_model(accelerator, device, args, cfg)
    

    # setup ddpm
    diffusion: Diffusion = instantiate_from_config(cfg.model.diffusion)
    diffusion.to(device)
    sampler = SpacedSampler(diffusion.betas, diffusion.parameterization, rescale_cfg=False)


    # setup model accelerator    
    models = {k: accelerator.prepare(v) for k, v in models.items()}


    # unwrap cldm from accelerator for proper model saving
    pure_cldm: ControlLDM = accelerator.unwrap_model(models['cldm'])


    # SR metrics are optional for convenient one-folder inference.
    run_metrics = args.eval_metrics and use_gt
    if run_metrics:
        metric_psnr = pyiqa.create_metric('psnr', device=device)
        metric_ssim = pyiqa.create_metric('ssimc', device=device)
        metric_lpips = pyiqa.create_metric('lpips', device=device)
        metric_dists = pyiqa.create_metric('dists', device=device)
        metric_niqe = pyiqa.create_metric('niqe', device=device)
        metric_musiq = pyiqa.create_metric('musiq', device=device)
        metric_maniqa = pyiqa.create_metric('maniqa', device=device)
        metric_clipiqa = pyiqa.create_metric('clipiqa', device=device)


    tot_val_psnr=[]
    tot_val_ssim=[]
    tot_val_lpips=[]
    tot_val_dists=[]
    tot_val_niqe=[]
    tot_val_musiq=[]
    tot_val_maniqa=[]
    tot_val_clipiqa=[]
    

    # set seed for identical generation for validation sampling noise
    gen.manual_seed(args.seed)
    
    
    # put model on eval
    for model in models.values():
        if isinstance(model, nn.Module):
            model.eval()


    # For val_gt (range [-1, 1])
    preprocess_gt = T.Compose([
        T.Resize(size=(512, 512), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    # For val_lq (range [0, 1])
    preprocess_lq = T.Compose([
        T.Resize(size=(512, 512), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor()
    ])

    def restore_patch(pil_img):
        val_lq = preprocess_lq(pil_img).unsqueeze(0).to(device)  # 1 3 512 512
        val_bs, _, val_H, val_W = val_lq.shape
        val_prompt = [""]

        with torch.no_grad():
            val_clean = models['swinir'](val_lq)
            val_cond = pure_cldm.prepare_condition(val_clean, val_prompt)

            pure_noise = torch.randn((1, 4, 64, 64), generator=gen, device=device, dtype=torch.float32)

            models['testr'].test_score_threshold = args.ocr_threshold
            ts_model = models['testr']

            val_z, val_ts_results = sampler.val_sample(
                model=models['cldm'],
                device=device,
                steps=args.steps,
                x_size=(val_bs, 4, int(val_H/8), int(val_W/8)),
                cond=val_cond,
                uncond=None,
                cfg_scale=args.cfg_scale,
                x_T=pure_noise,
                progress=accelerator.is_main_process,
                cfg=cfg,
                pure_cldm=pure_cldm,
                ts_model=ts_model,
                val_prompt=val_prompt
            )

            restored_img = torch.clamp((pure_cldm.vae_decode(val_z) + 1) / 2, min=0, max=1)

        lines = []
        lines.append(f"** using OCR prompt w/ {cfg.exp_args.prompt_style}style **\n")
        lines.append("initial input prompt:\n")
        width = 80
        prompt = val_prompt[0]
        for i in range(0, len(prompt), width):
            lines.append(prompt[i:i+width] + "\n")
        lines.append("\n")
        for ts_result in val_ts_results:
            timestep = ts_result['timestep']
            pred_texts = ', '.join(ts_result['pred_texts'])
            lines.append(f"timestep: {timestep:<4} /  pred_texts: {pred_texts}\n")

        restored_img_pil = TF.to_pil_image(restored_img.squeeze().cpu())
        return restored_img, restored_img_pil, lines
    
    for val_batch_idx, (gt_img_path, lq_img_path) in enumerate(tqdm(zip(gt_imgs_path, lq_imgs_path), desc='val', total=len(gt_imgs_path))):
        
        lq_id = os.path.splitext(os.path.basename(lq_img_path))[0]
        gt_id = lq_id
        
        gt_img = Image.open(gt_img_path).convert("RGB") if gt_img_path else None
        lq_img = Image.open(lq_img_path).convert("RGB")
        
        img_save_path = f'{cfg.exp_args.save_val_img_dir}'
        os.makedirs(img_save_path, exist_ok=True)

        use_tiling_for_image = (
            args.use_tiling
            or (
                args.tiling_mode == "auto"
                and (lq_img.size[0] > args.tile_size or lq_img.size[1] > args.tile_size)
            )
        )

        if use_tiling_for_image:
            full_w, full_h = lq_img.size
            tile_size = args.tile_size
            tile_overlap = args.tile_overlap
            xs = get_tile_starts(full_w, tile_size, tile_overlap)
            ys = get_tile_starts(full_h, tile_size, tile_overlap)
            accum = np.zeros((full_h, full_w, 3), dtype=np.float32)
            weights = np.zeros((full_h, full_w, 1), dtype=np.float32)
            all_lines = [
                f"** tiled inference: tile_size={tile_size}, overlap={tile_overlap} **\n",
                f"image_size: {full_w}x{full_h}\n\n",
            ]

            tile_boxes = [
                (x, y, min(x + tile_size, full_w), min(y + tile_size, full_h))
                for y in ys
                for x in xs
            ]
            for tile_idx, box in enumerate(tqdm(tile_boxes, desc=f"tiles:{lq_id}", leave=False)):
                x0, y0, x1, y1 = box
                tile_img = lq_img.crop(box)
                _, restored_tile_pil, lines = restore_patch(tile_img)
                if restored_tile_pil.size != tile_img.size:
                    restored_tile_pil = restored_tile_pil.resize(tile_img.size, Image.Resampling.LANCZOS)

                tile_arr = np.asarray(restored_tile_pil).astype(np.float32) / 255.0
                mask = get_blend_mask(x1 - x0, y1 - y0, tile_overlap, box, lq_img.size)
                accum[y0:y1, x0:x1, :] += tile_arr * mask
                weights[y0:y1, x0:x1, :] += mask

                all_lines.append(f"tile {tile_idx:03d} box=({x0},{y0},{x1},{y1})\n")
                all_lines.extend(lines[-min(len(lines), 4):])
                all_lines.append("\n")

            restored_np = np.clip(accum / np.maximum(weights, 1e-6), 0.0, 1.0)
            restored_img_pil = Image.fromarray((restored_np * 255.0).round().astype(np.uint8))
            img_of_pred_text = text_to_image(all_lines)
            restored_img = TF.to_tensor(restored_img_pil).unsqueeze(0).to(device)
            val_gt = TF.to_tensor(gt_img).unsqueeze(0).to(device) if gt_img is not None else None
        else:
            restored_img, restored_img_pil, lines = restore_patch(lq_img)
            if restored_img_pil.size != lq_img.size:
                restored_img_pil = restored_img_pil.resize(lq_img.size, Image.Resampling.LANCZOS)
                restored_img = TF.to_tensor(restored_img_pil).unsqueeze(0).to(device)
            img_of_pred_text = text_to_image(lines)
            val_gt = TF.to_tensor(gt_img).unsqueeze(0).to(device) if gt_img is not None else None

        # save sampled images
        if cfg.log_args.log_tool is None:
            restored_img_pil.save(f'{img_save_path}/restored_{gt_id}.png')
            img_of_pred_text.save(f'{img_save_path}/pred_texts_{gt_id}.png')
            
            
        # log total psnr, ssim, lpips for val
        if run_metrics:
            gt_for_metric = val_gt
            if gt_for_metric.shape[-2:] != restored_img.shape[-2:]:
                gt_for_metric = TF.to_tensor(gt_img.resize(restored_img_pil.size, Image.Resampling.LANCZOS)).unsqueeze(0).to(device)
            tot_val_psnr.append(torch.mean(metric_psnr(restored_img, gt_for_metric)).item())
            tot_val_ssim.append(torch.mean(metric_ssim(restored_img, gt_for_metric)).item())
            tot_val_lpips.append(torch.mean(metric_lpips(restored_img, gt_for_metric)).item())
            tot_val_dists.append(torch.mean(metric_dists(restored_img, gt_for_metric)).item())
            tot_val_niqe.append(torch.mean(metric_niqe(restored_img, gt_for_metric)).item())
            tot_val_musiq.append(torch.mean(metric_musiq(restored_img, gt_for_metric)).item())
            tot_val_maniqa.append(torch.mean(metric_maniqa(restored_img, gt_for_metric)).item())
            tot_val_clipiqa.append(torch.mean(metric_clipiqa(restored_img, gt_for_metric)).item())
        
    if not run_metrics:
        return

    # average using numpy
    tot_val_psnr = np.array(tot_val_psnr).mean()
    tot_val_ssim = np.array(tot_val_ssim).mean()
    tot_val_lpips = np.array(tot_val_lpips).mean()
    tot_val_dists = np.array(tot_val_dists).mean()
    tot_val_niqe = np.array(tot_val_niqe).mean()
    tot_val_musiq = np.array(tot_val_musiq).mean()
    tot_val_maniqa = np.array(tot_val_maniqa).mean()
    tot_val_clipiqa = np.array(tot_val_clipiqa).mean()


    # log total val metrics 
    if accelerator.is_main_process and cfg.log_args.log_tool == 'wandb':
        wandb.log({
            f'sampling_val_METRIC/tot_val_psnr': tot_val_psnr,
            f'sampling_val_METRIC/tot_val_ssim': tot_val_ssim,
            f'sampling_val_METRIC/tot_val_lpips': tot_val_lpips,
            f'sampling_val_METRIC/tot_val_dists': tot_val_dists,
            f'sampling_val_METRIC/tot_val_niqe': tot_val_niqe,
            f'sampling_val_METRIC/tot_val_musiq': tot_val_musiq,
            f'sampling_val_METRIC/tot_val_maniqa': tot_val_maniqa,
            f'sampling_val_METRIC/tot_val_clipiqa': tot_val_clipiqa,
        })
        


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument('--config_testr', type=str)
    parser.add_argument("--input_dir", type=str, default=None)
    parser.add_argument("--gt_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--sd_path", type=str, default=None)
    parser.add_argument("--swinir_path", type=str, default=None)
    parser.add_argument("--diffbir_ckpt", type=str, default=None)
    parser.add_argument("--stage3_ckpt", type=str, default=None)
    parser.add_argument("--testr_ckpt", type=str, default=None)
    parser.add_argument("--prompt_style", type=str, choices=["CAPTION", "TAG"], default=None)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--cfg_scale", type=float, default=1.0)
    parser.add_argument("--ocr_threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=25)
    parser.add_argument("--eval_metrics", action="store_true")
    parser.add_argument("--use_tiling", action="store_true")
    parser.add_argument("--tiling_mode", type=str, choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--tile_size", type=int, default=512)
    parser.add_argument("--tile_overlap", type=int, default=64)
    args = parser.parse_args()
    if args.tiling_mode == "on":
        args.use_tiling = True
    elif args.tiling_mode == "off":
        args.use_tiling = False
    main(args)

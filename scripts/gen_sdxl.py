"""Generate the Stable Diffusion XL counterpart of every scene, using the same
text prompts that were given to Gemini (the real photo is never used).

- Works through data/prompts_all.csv in its fixed random order, so stopping
  after N images always leaves a random sample of N scenes.
- Resumable: scenes whose output file already exists are skipped.
- Output: <out>/sNNN_sdxl.png, plus <out>/sdxl_log.csv (seed and settings).

Setup (once, in PowerShell):
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
  pip install diffusers transformers accelerate safetensors
Run:
  python scripts/gen_sdxl.py --out "<PROJE_KLASORU>/stable" --limit 200
"""
import argparse, csv, hashlib, os, time

# Model is cached after the first download; don't touch the network at load time
# (set HF_HUB_OFFLINE=0 to allow downloading).
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
from diffusers import AutoencoderKL, StableDiffusionXLPipeline

# SDXL native resolution buckets (about 1 megapixel); short side >= 756.
SIZES = {"portrait": (896, 1152), "landscape": (1152, 896), "square": (1024, 1024)}
NEGATIVE = ("cartoon, illustration, painting, drawing, anime, 3d render, cgi, text, "
            "watermark, logo, signature, frame, border, deformed, blurry")


def seed_of(scene_id):
    return int(hashlib.sha256(scene_id.encode()).hexdigest()[:8], 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="data/prompts_all.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=200, help="first N scenes in the shared order")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=6.0)
    ap.add_argument("--model", default="stabilityai/stable-diffusion-xl-base-1.0")
    ap.add_argument("--lowvram", action="store_true",
                    help="slower, for GPUs with <=8 GB (moves submodels to CPU when idle)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    rows = list(csv.DictReader(open(a.prompts, encoding="utf-8")))[: a.limit]
    todo = [r for r in rows if not os.path.exists(os.path.join(a.out, f"{r['scene_id']}_sdxl.png"))]
    print(f"{len(rows) - len(todo)} already done, {len(todo)} to generate")
    if not todo:
        return

    assert torch.cuda.is_available(), "CUDA GPU not found: install the CUDA build of torch (see top of file)"
    vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        a.model, vae=vae, torch_dtype=torch.float16, variant="fp16", use_safetensors=True)
    if a.lowvram:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    # newer diffusers moved tiling onto the VAE itself
    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    elif hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()
    pipe.set_progress_bar_config(disable=True)

    log_path = os.path.join(a.out, "sdxl_log.csv")
    new_log = not os.path.exists(log_path)
    with open(log_path, "a", newline="", encoding="utf-8") as logf:
        log = csv.writer(logf)
        if new_log:
            log.writerow(["scene_id", "file", "seed", "width", "height", "steps", "guidance", "model", "seconds"])
        for i, r in enumerate(todo, 1):
            sid = r["scene_id"]
            w, h = SIZES[r["orientation"]]
            seed = seed_of(sid)
            t = time.time()
            img = pipe(prompt=r["prompt"], negative_prompt=NEGATIVE, width=w, height=h,
                       num_inference_steps=a.steps, guidance_scale=a.guidance,
                       generator=torch.Generator("cuda").manual_seed(seed)).images[0]
            fn = f"{sid}_sdxl.png"
            img.save(os.path.join(a.out, fn))
            dt = time.time() - t
            log.writerow([sid, fn, seed, w, h, a.steps, a.guidance, a.model, round(dt, 1)])
            logf.flush()
            print(f"[{i}/{len(todo)}] {fn}  {dt:.0f}s")


if __name__ == "__main__":
    main()

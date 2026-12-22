import argparse
import os
import re
import time
from datetime import datetime
from typing import Optional

import torch
from diffusers import AutoPipelineForText2Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

MODEL_PRESETS = {
    "sd-v1-5": "stable-diffusion-v1-5/stable-diffusion-v1-5",
    "sd-turbo": "stabilityai/sd-turbo",
    "tiny-sd": "segmind/tiny-sd",
}

DEFAULT_NEGATIVE_PROMPT = (
    "blurry, low quality, low resolution, deformed, distorted, ugly, watermark, text"
)


def resolve_model_id(model_arg: str) -> str:
    """Resolve a preset alias to a Hugging Face model ID, or return as-is."""
    return MODEL_PRESETS.get(model_arg.lower(), model_arg)


def get_device(requested: str = "auto") -> str:
    """Select execution device ('cuda' or 'cpu')."""
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested, but torch.cuda.is_available() is False.")
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def slugify(text: str, max_len: int = 40) -> str:
    """Create a filesystem-safe slug from a prompt."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return (cleaned[:max_len] or "image").strip("_")


def load_pipeline(model_id: str, device: str) -> AutoPipelineForText2Image:
    """Load a pre-trained Stable Diffusion text-to-image pipeline."""
    dtype = torch.float16 if device == "cuda" else torch.float32
    load_kwargs = {"dtype": dtype}

    if device == "cuda":
        try:
            pipe = AutoPipelineForText2Image.from_pretrained(
                model_id, variant="fp16", **load_kwargs
            )
        except Exception:
            pipe = AutoPipelineForText2Image.from_pretrained(model_id, **load_kwargs)
    else:
        pipe = AutoPipelineForText2Image.from_pretrained(model_id, **load_kwargs)

    pipe = pipe.to(device)

    if device == "cuda":
        pipe.enable_attention_slicing()
        if hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()

    return pipe


def default_params_for_model(model_id: str) -> tuple[int, float]:
    """Return sensible (steps, guidance_scale) defaults for the chosen model."""
    if "turbo" in model_id.lower():
        return 2, 0.0
    return 25, 7.5


def generate_images(
    pipe: AutoPipelineForText2Image,
    prompt: str,
    negative_prompt: Optional[str],
    steps: int,
    guidance_scale: float,
    width: int,
    height: int,
    num_images: int,
    seed: Optional[int],
    device: str,
    output_dir: str,
) -> list[str]:
    """Generate images from a text prompt and save them as PNG files."""
    if width % 8 != 0 or height % 8 != 0:
        raise ValueError(f"Width ({width}) and height ({height}) must be multiples of 8.")

    os.makedirs(output_dir, exist_ok=True)
    actual_seed = seed if seed is not None else torch.randint(0, 2**31 - 1, (1,)).item()
    generator = torch.Generator(device=device).manual_seed(actual_seed)

    kwargs = {
        "prompt": prompt,
        "num_inference_steps": steps,
        "guidance_scale": guidance_scale,
        "width": width,
        "height": height,
        "num_images_per_prompt": num_images,
        "generator": generator,
    }
    if negative_prompt and guidance_scale > 0.0:
        kwargs["negative_prompt"] = negative_prompt

    print(
        f"Generating {num_images} image(s) on {device.upper()} "
        f"(steps={steps}, guidance={guidance_scale}, size={width}x{height}, seed={actual_seed})..."
    )
    start_time = time.time()
    result = pipe(**kwargs)
    elapsed = time.time() - start_time

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prompt_slug = slugify(prompt)
    saved_paths: list[str] = []

    for idx, image in enumerate(result.images, start=1):
        suffix = f"_{idx}" if num_images > 1 else ""
        filename = f"{timestamp}_{prompt_slug}_s{actual_seed}{suffix}.png"
        out_path = os.path.join(output_dir, filename)
        image.save(out_path)
        saved_paths.append(out_path)

    print(f"Done in {elapsed:.2f}s.")
    return saved_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Task-02: Image Generation with Pre-trained Stable Diffusion Models"
    )
    parser.add_argument(
        "-p", "--prompt", type=str, default=None, help="Text prompt to generate an image from."
    )
    parser.add_argument(
        "-n",
        "--negative-prompt",
        type=str,
        default=DEFAULT_NEGATIVE_PROMPT,
        help="Negative prompt describing features to avoid.",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default="sd-v1-5",
        help="Model preset (sd-v1-5, sd-turbo, tiny-sd) or Hugging Face repo ID.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Number of denoising inference steps (default: 25, or 2 for sd-turbo).",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=None,
        help="Classifier-free guidance scale (default: 7.5, or 0.0 for sd-turbo).",
    )
    parser.add_argument("--width", type=int, default=512, help="Output image width (multiple of 8).")
    parser.add_argument("--height", type=int, default=512, help="Output image height (multiple of 8).")
    parser.add_argument(
        "--num-images", type=int, default=1, help="Number of images to generate per prompt."
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility.")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where generated PNG images are saved.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device to run inference on.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prompt = args.prompt
    if not prompt:
        prompt = input("Enter a prompt: ").strip()
    if not prompt:
        raise SystemExit("Error: prompt cannot be empty.")

    model_id = resolve_model_id(args.model)
    device = get_device(args.device)
    default_steps, default_guidance = default_params_for_model(model_id)
    steps = args.steps if args.steps is not None else default_steps
    guidance_scale = (
        args.guidance_scale if args.guidance_scale is not None else default_guidance
    )

    print(f"Loading model '{model_id}' on {device.upper()}...")
    pipe = load_pipeline(model_id, device)

    saved_paths = generate_images(
        pipe=pipe,
        prompt=prompt,
        negative_prompt=args.negative_prompt,
        steps=steps,
        guidance_scale=guidance_scale,
        width=args.width,
        height=args.height,
        num_images=args.num_images,
        seed=args.seed,
        device=device,
        output_dir=args.output_dir,
    )

    print("\n--- Generated Images ---")
    for path in saved_paths:
        print(path)


if __name__ == "__main__":
    main()

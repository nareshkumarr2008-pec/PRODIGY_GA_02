# Task-02: Image Generation with Pre-trained Models

Generate images from text prompts using pre-trained Stable Diffusion models via Hugging Face `diffusers` and PyTorch.

## Features

- Uses pre-trained diffusion pipelines via `AutoPipelineForText2Image`:
  - `sd-v1-5` (`stable-diffusion-v1-5/stable-diffusion-v1-5`, default)
  - `sd-turbo` (`stabilityai/sd-turbo`, fast 1–4 step generation)
  - `tiny-sd` (`segmind/tiny-sd`, lightweight model)
  - Or any custom Hugging Face model ID
- Automatic GPU (`cuda` with `float16`, attention slicing, and VAE slicing for 6 GB VRAM GPUs) with seamless `cpu` fallback
- Interactive prompt mode as well as full CLI options (`--prompt`, `--negative-prompt`, `--steps`, `--guidance-scale`, `--seed`, `--num-images`, `--width`, `--height`)
- Saves generated PNGs to `outputs/`

## Setup

```powershell
cd stable-diffusion-image-generation
.\venv\Scripts\Activate.ps1
```

If setting up from scratch (NVIDIA CUDA GPU):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Usage

### Interactive Mode

```powershell
python generate.py
```

### CLI Mode

```powershell
python generate.py --prompt "A futuristic cyberpunk cityscape at sunset, neon reflections on wet streets, cinematic lighting" --seed 42
```

Fast generation with `sd-turbo`:

```powershell
python generate.py --model sd-turbo --prompt "A watercolor painting of a cozy mountain cabin by a crystal lake" --seed 123
```

Multiple images with custom resolution:

```powershell
python generate.py --prompt "An astronaut riding a horse on Mars, photorealistic" --num-images 2 --steps 30 --width 512 --height 512
```

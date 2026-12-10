# Feature extraction + PCA heatmap inference for CerviCFM
# (self-trained cell DINOv3 ViT-L/16, weights/teacher_checkpoint.pth).
#
# This folder is a standalone project: the bundled `dinov3` package copy, the
# training config (configs/vitl_im1k_lin834.yaml) and the checkpoint are all
# that is needed. Given any image path the script
#
#   1. builds the backbone from the config and loads the "teacher" entry of the
#      checkpoint (same chain as extract_features_benchmark2.py /
#      visualize_heatmaps_7models_2.py),
#   2. runs the classification eval transform (Resize 256 bicubic +
#      CenterCrop 224 + ImageNet normalization) and saves the CLS token
#      feature [feature_dim] together with the 14x14 patch tokens
#      [196, feature_dim],
#   3. renders the PCA heatmap: per-image PCA(3, whiten) of the patch tokens
#      of a second, aspect-preserving 448 pass (same size as the paper
#      figures), mapped with sigmoid(x * 2.0) and placed next to the original
#      image (1:1 the rendering of visualize_heatmaps_7models_2.py /
#      notebooks/pca.ipynb).
#
# Usage (from this folder):
#   python infer_CerviCFM.py                               # bundled example image
#   python infer_CerviCFM.py D:\path\to\any\cell.png        # any image path
#   python infer_CerviCFM.py cell.jpg --output output2      # other output folder
#   python infer_CerviCFM.py cell.jpg --device cpu          # force the device
#   python infer_CerviCFM.py cell.jpg --no-heatmap          # features only
#
# Output (default folder: ./output):
#   <stem>_features.pt       dict: cls_feature [D], patch_features [14*14, D],
#                            feature_dim, patch_grid, input_size, image, model
#   <stem>_cls_feature.npy   the CLS token feature as a numpy array [D]
#   <stem>_heatmap.png       original image | PCA heatmap of the patch tokens
#
# Device: CUDA (default when available) runs the backbone under the bf16
# autocast of the config, i.e. the feature-extraction protocol of the
# benchmark scripts. CPU-only machines are supported as well: the backbone
# is loaded without the cuda-only to_empty(device="cuda") of
# build_model_for_eval and runs in plain fp32.

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image, ImageDraw, ImageFont
from sklearn.decomposition import PCA

# the bundled dinov3 package copy is used no matter where python is started from
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from dinov3.configs import DinoV3SetupArgs, get_cfg_from_args  # noqa: E402
from dinov3.data.transforms import make_classification_eval_transform  # noqa: E402
from dinov3.models import build_model_from_cfg  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("CerviCFM")

MODEL_NAME = "CerviCFM"
DEFAULT_CONFIG = HERE / "configs" / "vitl_im1k_lin834.yaml"
DEFAULT_WEIGHTS = HERE / "weights" / "teacher_checkpoint.pth"
DEFAULT_IMAGE = HERE / "2304179_C000082C_216.jpg"
DEFAULT_OUTPUT = HERE / "output"

IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)

# Visualization spec: the RoPE position encoding accepts any input size, so
# the image keeps its aspect ratio. The heatmap pass runs at a 448 smaller
# edge, the same size as the paper figures in visualize_heatmaps_7models_2.py.
# --vis-size gives a finer patch grid, but small images then get magnified a
# lot and the model (trained on native-resolution 224 crops) starts to treat
# the background next to the cell as cell-like, so the highlighted region
# grows. Measured on the example image (highlighted area / true stained area):
# 0.98 at 448, 1.20 at 672, 1.32 at 896.
VIS_SMALLER_EDGE = 448
VIS_MAX_PATCHES = 4096


def parse_args():
    parser = argparse.ArgumentParser(
        description="CerviCFM single-image inference: features + PCA heatmap")
    parser.add_argument("image", nargs="?", default=str(DEFAULT_IMAGE),
                        help="Path to any image (jpg/png/bmp/tif/...); "
                             f"default: the bundled example {DEFAULT_IMAGE.name}")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG),
                        help="DINOv3 training config of the backbone")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS),
                        help="teacher_checkpoint.pth of CerviCFM")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output folder")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                        help="Device (default: cuda if available, else cpu)")
    parser.add_argument("--no-heatmap", action="store_true", help="Skip the PCA heatmap")
    parser.add_argument("--vis-size", type=int, default=VIS_SMALLER_EDGE,
                        help="Smaller edge of the heatmap pass (multiple of the patch size); "
                             "larger values give a finer patch grid but enlarge the "
                             "highlighted region of small images")
    parser.add_argument("--max-patches", type=int, default=VIS_MAX_PATCHES,
                        help="Patch limit of the heatmap pass for very elongated images")
    return parser.parse_args()


# --------------- model ---------------

def load_backbone(config_path, weights_path, device):
    """Build the ViT-L/16 backbone and load the teacher checkpoint.

    Same loading chain as dinov3.models.build_model_for_eval (build on the
    meta device -> to_empty -> init_model_from_checkpoint_for_evals), but with
    the target device as an argument: the official helper hard-codes
    to_empty(device="cuda") and would not run on CPU-only machines.
    """
    if not Path(weights_path).is_file():
        raise FileNotFoundError(
            f"Weights not found: {weights_path}. Put teacher_checkpoint.pth into "
            f"{DEFAULT_WEIGHTS.parent} or pass --weights.")
    setup_args = DinoV3SetupArgs(config_file=str(config_path), pretrained_weights=str(weights_path))
    cfg = get_cfg_from_args(setup_args, strict=False)
    model, _ = build_model_from_cfg(cfg, only_teacher=True)
    model.to_empty(device=device)

    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    if "teacher" in state_dict:  # consolidated DINOv3 training checkpoint
        state_dict = state_dict["teacher"]
    # remove `module.` / `backbone.` prefixes induced by DDP and the multicrop wrapper
    state_dict = {k.replace("module.", "").replace("backbone.", ""): v for k, v in state_dict.items()}
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    # to_empty() leaves every tensor uninitialized: a missing key would silently
    # stay garbage, so it is a hard error. dino_head.* / ibot_head.* are the
    # usual extra keys of the training checkpoint and are simply ignored.
    if missing:
        raise RuntimeError(f"Backbone weights are missing keys (would stay uninitialized): {missing[:5]}")
    if unexpected:
        logger.info(f"Ignoring extra checkpoint keys (e.g. {unexpected[:3]})")
    logger.info(f"Loaded {len(state_dict) - len(unexpected)} backbone tensors from {weights_path}")
    model.eval()

    # autocast dtype follows the config (dinov3.eval.setup.get_autocast_dtype):
    # bf16 on CUDA, plain fp32 on CPU
    autocast_dtype = torch.bfloat16 if cfg.compute_precision.param_dtype == "bf16" else torch.float32
    return model, autocast_dtype


@torch.no_grad()
def forward_features(model, x, device, autocast_dtype):
    """One forward pass -> {"x_norm_clstoken": [1, D], "x_norm_patchtokens": [1, N, D]}
    on the CPU as float32."""
    x = x.unsqueeze(0).to(device)
    if device == "cuda" and autocast_dtype != torch.float32:
        with torch.autocast(device_type="cuda", dtype=autocast_dtype):
            features = model.forward_features(x)
    else:
        features = model.forward_features(x)
    return {key: features[key].float().cpu() for key in ("x_norm_clstoken", "x_norm_patchtokens")}


# --------------- features ---------------

def extract_features(image, model, device, autocast_dtype, image_path):
    """CLS token feature + patch tokens of the eval transform (224x224)."""
    image_tensor = make_classification_eval_transform()(image)
    features = forward_features(model, image_tensor, device, autocast_dtype)
    patch_size = model.patch_size
    grid = (image_tensor.shape[-2] // patch_size, image_tensor.shape[-1] // patch_size)
    return {
        "image": str(image_path),
        "model": MODEL_NAME,
        "feature_dim": int(features["x_norm_clstoken"].shape[-1]),
        "cls_feature": features["x_norm_clstoken"].squeeze(0),      # [D]
        "patch_features": features["x_norm_patchtokens"].squeeze(0),  # [grid_h * grid_w, D]
        "patch_grid": grid,
        "input_size": tuple(image_tensor.shape[-2:]),
    }


# --------------- PCA heatmap (1:1 visualize_heatmaps_7models_2.py) ---------------

def make_transform(size_hw):
    return transforms.Compose([
        transforms.Resize(size=size_hw, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
    ])


def vis_grid(width, height, patch_size, smaller_edge, max_patches):
    """Patch grid (h_patches, w_patches) of the aspect-preserving resize:
    smaller edge ~smaller_edge, both edges multiples of the patch size.
    Very elongated images are shrunk step by step until they stay below
    max_patches (the attention cost grows quadratically with the patch count)."""
    while True:
        if height <= width:
            h_patches = max(1, smaller_edge // patch_size)
            w_patches = max(1, int((width * smaller_edge) / (height * patch_size)))
        else:
            w_patches = max(1, smaller_edge // patch_size)
            h_patches = max(1, int((height * smaller_edge) / (width * patch_size)))
        if h_patches * w_patches <= max_patches or smaller_edge <= patch_size:
            return h_patches, w_patches
        smaller_edge -= patch_size


def prepare_vis_image(image, patch_size, smaller_edge, max_patches):
    """Keep the aspect ratio: smaller edge ~smaller_edge, both edges multiples
    of the patch size (nothing is cropped). Returns (tensor, (h_patches, w_patches))."""
    h_patches, w_patches = vis_grid(image.width, image.height, patch_size, smaller_edge, max_patches)
    size = (h_patches * patch_size, w_patches * patch_size)
    return make_transform(size)(image), (h_patches, w_patches)


def tokens_to_heatmap(tokens, grid_size, out_size):
    """PCA(3, whiten) of the patch tokens + sigmoid(x * 2.0) color mapping,
    NEAREST resize to out_size."""
    pca = PCA(n_components=3, whiten=True)
    projected = pca.fit_transform(tokens.numpy())
    t = torch.sigmoid(torch.from_numpy(projected).mul(2.0))
    array = (t * 255).byte().numpy().reshape(*grid_size, 3)
    return Image.fromarray(array).resize(out_size, Image.NEAREST)


def load_font(size=20):
    for name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def fit_font(draw, label, font, max_w):
    """Shrink the font once if the label does not fit into max_w pixels."""
    tw = draw.textbbox((0, 0), label, font=font)[2]
    if tw > max_w:
        font = load_font(max(10, int(getattr(font, "size", 20) * max_w / tw)))
    return font


def combine_panels(image, heatmaps, labels, font, gap=6, title_h=34):
    """Original image on the left + one heatmap on the right, both at the
    original image size. Column titles (Original + model name) live in a
    dedicated title row above the panels, never on the images themselves."""
    panel_w, panel_h = image.size
    n = len(heatmaps) + 1
    canvas = Image.new("RGB", (n * panel_w + (n - 1) * gap, title_h + panel_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    # title row: one centered label per column, outside the image area
    for i, title in enumerate(["Original"] + list(labels)):
        x0 = i * (panel_w + gap)
        label_font = fit_font(draw, title, font, panel_w)
        bbox = draw.textbbox((0, 0), title, font=label_font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((x0 + (panel_w - tw) // 2 - bbox[0], (title_h - th) // 2 - bbox[1]),
                  title, fill=(0, 0, 0), font=label_font)
    # panel row below the titles
    canvas.paste(image, (0, title_h))
    x = panel_w + gap
    for hm in heatmaps:
        canvas.paste(hm, (x, title_h))
        x += panel_w + gap
    return canvas


def render_one(image, model, device, autocast_dtype, smaller_edge, max_patches):
    """Run the backbone on one image and build the combined PNG:
    original | PCA heatmap."""
    image_tensor, grid = prepare_vis_image(image, model.patch_size, smaller_edge, max_patches)
    tokens = forward_features(model, image_tensor, device, autocast_dtype)["x_norm_patchtokens"].squeeze(0)
    heatmap = tokens_to_heatmap(tokens, grid, image.size)
    return combine_panels(image, [heatmap], [MODEL_NAME], load_font())


# --------------- main ---------------

def main():
    args = parse_args()
    image_path = Path(args.image)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    image = Image.open(image_path).convert("RGB")
    logger.info(f"Image: {image_path} (size {image.width}x{image.height}, device: {device})")

    model, autocast_dtype = load_backbone(args.config, args.weights, device)
    logger.info(f"Backbone: {MODEL_NAME}, patch size {model.patch_size}, "
                f"autocast {'bf16' if device == 'cuda' and autocast_dtype == torch.bfloat16 else 'off (fp32)'}")

    data = extract_features(image, model, device, autocast_dtype, image_path)
    feature_dim = data["feature_dim"]
    pt_path = output_dir / f"{image_path.stem}_features.pt"
    npy_path = output_dir / f"{image_path.stem}_cls_feature.npy"
    torch.save(data, pt_path)
    np.save(npy_path, data["cls_feature"].numpy())

    logger.info(f"Feature dim: {feature_dim}")
    logger.info(f"CLS feature shape: {tuple(data['cls_feature'].shape)}, "
                f"L2 norm {data['cls_feature'].norm().item():.4f}")
    logger.info(f"Patch features shape: {tuple(data['patch_features'].shape)} "
                f"(grid {data['patch_grid'][0]}x{data['patch_grid'][1]}, input {data['input_size']})")
    logger.info(f"Saved features to {pt_path}")
    logger.info(f"Saved CLS feature to {npy_path}")

    if not args.no_heatmap:
        png_path = output_dir / f"{image_path.stem}_heatmap.png"
        figure = render_one(image, model, device, autocast_dtype, args.vis_size, args.max_patches)
        logger.info(f"PCA heatmap: {args.vis_size} shorter-edge pass, {figure.width}x{figure.height} figure")
        figure.save(png_path)
        logger.info(f"Saved PCA heatmap to {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

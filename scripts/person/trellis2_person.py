"""One photo of a person -> a textured 3-D mesh (GLB) with TRELLIS.2 (microsoft, MIT), on the lab server.

    ATTN_BACKEND=xformers python trellis2_person.py --image <photo> --out <dir> [--seed 1] [--type 1024_cascade]

Run inside `gpu run --mem 30g --gpu <n> -- bash -c '...'` with the env of trellis2_install.sh. Two swaps against the
released pipeline.json, both because the models it names are gated on Hugging Face:
- image encoder: Meta's facebook/dinov3-vitl16-pretrain-lvd1689m (manual approval) -> the same DINOv3 ViT-L/16
  weights published by timm (timm/vit_large_patch16_dinov3.lvd1689m, not gated, DINOv3 licence). The extractor returns
  what TRELLIS.2's DinoV3FeatureExtractor returns: all tokens (CLS, 4 registers, patches) after the last block,
  layer-normed without affine (the model's own final norm is not used).
- background removal: briaai/RMBG-2.0 (gated, non-commercial) -> ZhengPeng7/BiRefNet (MIT, the same architecture).
Writes <out>/person.glb (decimated, 2048 texture), <out>/views.png (four views rendered by TRELLIS.2's own nvdiffrast
renderer, CUDA only) and <out>/input_rgba.png (the cut-out it used).
"""
import argparse
import os

os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "xformers")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402


class TimmDinoV3:
    """Drop-in for trellis2.modules.image_feature_extractor.DinoV3FeatureExtractor with timm's DINOv3 weights."""

    def __init__(self, model_name=None, image_size=512):
        import timm
        from torchvision import transforms
        self.model = timm.create_model("vit_large_patch16_dinov3.lvd1689m", pretrained=True, dynamic_img_size=True)
        self.model.eval()
        self.image_size = image_size
        self.transform = transforms.Compose([transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

    def to(self, device):
        self.model.to(device)

    def cuda(self):
        self.model.cuda()

    def cpu(self):
        self.model.cpu()

    def extract_features(self, image):
        m = self.model
        x = m.patch_embed(image.to(next(m.parameters()).dtype))
        x, rope = m._pos_embed(x)
        x = m.norm_pre(x)
        for blk in m.blocks:
            x = blk(x, rope=rope)
        return F.layer_norm(x, x.shape[-1:])

    @torch.no_grad()
    def __call__(self, image):
        if isinstance(image, list):
            image = [i.resize((self.image_size, self.image_size), Image.LANCZOS) for i in image]
            image = [np.array(i.convert("RGB")).astype(np.float32) / 255 for i in image]
            image = torch.stack([torch.from_numpy(i).permute(2, 0, 1).float() for i in image]).cuda()
        image = self.transform(image).cuda()
        return self.extract_features(image)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--type", default="1024_cascade")
    ap.add_argument("--faces", type=int, default=200000); ap.add_argument("--texture", type=int, default=2048)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    # xformers picks its bundled flash-attention 3 (Hopper only) on Blackwell: "invalid argument". Use the cutlass
    # memory-efficient kernels only.
    from xformers.ops.fmha import cutlass, dispatch
    dispatch._set_use_fa3(False)
    _orig = dispatch._dispatch_fw_priority_list
    dispatch._dispatch_fw_priority_list = lambda inp, ng: [op for op in _orig(inp, ng) if op is cutlass.FwOp] or [cutlass.FwOp]
    from trellis2.modules import image_feature_extractor as ife
    from trellis2.pipelines import rembg as rb
    ife.DinoV3FeatureExtractor = TimmDinoV3
    _B = rb.BiRefNet

    class MitBiRefNet(_B):
        def __init__(self, model_name=None):
            super().__init__("ZhengPeng7/BiRefNet")
            self.model.float()              # its weights load as fp16; TRELLIS.2 feeds float32
    rb.BiRefNet = MitBiRefNet
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    import o_voxel
    pipe = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
    pipe.low_vram = True
    pipe.cuda()
    img = Image.open(a.image)
    rgba = pipe.preprocess_image(img)
    rgba.save(os.path.join(a.out, "input_rgba.png"))
    mesh = pipe.run(rgba, seed=a.seed, pipeline_type=a.type, preprocess_image=False)[0]
    mesh.simplify(16777216)
    try:
        from trellis2.utils import render_utils
        frames = render_utils.render_video(mesh, num_frames=4, resolution=512)
        key = next(k for k in ("shaded", "color", "base_color") if k in frames)
        Image.fromarray(np.concatenate(frames[key], axis=1)).save(os.path.join(a.out, "views.png"))
    except Exception as e:  # preview only
        print("[trellis2] preview failed:", repr(e)[:200])
    glb = o_voxel.postprocess.to_glb(vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords,
                                     attr_layout=mesh.layout, voxel_size=mesh.voxel_size, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                                     decimation_target=a.faces, texture_size=a.texture, remesh=True, remesh_band=1,
                                     remesh_project=0, verbose=True)
    glb.export(os.path.join(a.out, "person.glb"))
    print("[trellis2] wrote", os.path.join(a.out, "person.glb"))


if __name__ == "__main__":
    main()

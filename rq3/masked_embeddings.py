"""Run the frozen encoders with the tokens of a region hidden from every other token.

    python -m rq3.masked_embeddings --model colipri

The input CT is unchanged. A hidden token cannot be read by any other token in any layer, and its own output is
left out of every readout:

* TANGERINE, COLIPRI, DINOv3: hidden tokens are masked as keys in every self-attention;
* CT-CLIP: keys masked in spatial and temporal attention, and tokens set to zero at the input of every positional
  convolution (PEG), the only other operation that mixes tokens;
* Rad-JEPA-3D: Mamba blocks have no attention to mask, so the tokens are removed from the sequence.

Conditions: original, gtv_masked, control_masked (patients with a control), all_gtv_masked. Readouts: global, the
global vector of the encoder over the visible tokens; keep_gtv, keep_both and keep_all_gtv, the mean of the final
tokens outside the primary GTV, outside GTV and control, and outside every GTV.
Run after features.encoder_inputs and rq3.hidden_tokens. The first patients are checked against the unmodified
encoder. Writes outputs/rq3/masked_embeddings/<model>/<patient>.npz.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import pack, rearrange

from core.cohort import cohort
from core.models import ENCODERS
from core.paths import COHORT, DEVELOPMENT, ROOT
from features.encoders import DINOV3_MEAN, DINOV3_STD, final_tokens, global_vector, load_encoder
from rq3.hidden_tokens import OUTPUT as HIDDEN

INPUTS = ROOT / "outputs/encoder_inputs" / DEVELOPMENT
OUTPUT = ROOT / "outputs/rq3/masked_embeddings"
DINOV3_CHUNK = 32


def timm_block(block, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """timm 0.9 ViT Block with a key mask (timm 0.9 Attention takes no mask)."""
    attn = block.attn
    y = block.norm1(x)
    B, N, C = y.shape
    qkv = attn.qkv(y).reshape(B, N, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q, k = attn.q_norm(q), attn.k_norm(k)
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None, None, :])
    y = attn.proj_drop(attn.proj(y.transpose(1, 2).reshape(B, N, C)))
    x = x + block.drop_path1(block.ls1(y))
    return x + block.drop_path2(block.ls2(block.mlp(block.norm2(x))))


def forward_tangerine(model, batch, keep):
    x = model.patch_embed(batch)
    x = torch.cat((model.cls_token.expand(len(x), -1, -1), x), dim=1)
    x = model.pos_drop(x + model.pos_embed)
    full = torch.cat((torch.ones(1, dtype=torch.bool, device=x.device), keep))[None]
    for block in model.blocks:
        x = timm_block(block, x, full)
    tokens = x[0, 1:]
    pooled = tokens[keep].mean(0)
    global_vector = model.fc_norm(torch.cat((x[0, 0], pooled))[None])[0]
    return tokens, global_vector


def forward_radjepa(model, batch, keep):
    if getattr(model, "use_morton", False):
        raise ValueError("Rad-JEPA token order is raster in this checkpoint")
    indices = torch.nonzero(keep).reshape(1, -1)
    kept = model(batch, indices=None if bool(keep.all()) else indices)[0]
    tokens = torch.zeros(len(keep), kept.shape[-1], device=kept.device, dtype=kept.dtype)
    tokens[keep] = kept
    return tokens, kept.mean(0)


def ctclip_transformer(transformer, x, video_shape, attn_bias, keep_rows):
    flat = keep_rows.to(x.dtype)[..., None]
    for peg, self_attn, cross_attn, ff in transformer.layers:
        if peg is not None:
            # Hidden tokens enter the depthwise PEG convolution as zeros (like padding).
            x = peg(x * flat, shape=video_shape) + x
        x = self_attn(x, attn_bias=attn_bias, mask=keep_rows) + x
        x = ff(x) + x
    return transformer.norm_out(x)


def forward_ctclip(model, batch, keep):
    encoder = model["encoder"]
    tokens = encoder.to_patch_emb(batch)
    b, t, h, w, d = tokens.shape
    video_shape = (b, t, h, w)
    keep = keep.reshape(t, h, w)
    x = rearrange(tokens, "b t h w d -> (b t) (h w) d")
    bias = encoder.spatial_rel_pos_bias(h, w, device=x.device)
    x = ctclip_transformer(encoder.enc_spatial_transformer, x, video_shape, bias,
                           keep.reshape(t, h * w))
    x = rearrange(x, "(b t) (h w) d -> (b h w) t d", b=b, h=h, w=w)
    x = ctclip_transformer(encoder.enc_temporal_transformer, x, video_shape, None,
                           keep.permute(1, 2, 0).reshape(h * w, t))
    x = rearrange(x, "(b h w) t d -> b t h w d", b=b, h=h, w=w)
    x, _ = pack([x], "b * d")
    x, _, _ = encoder.vq(x)
    x = rearrange(x, "b (t h w) d -> b t h w d", h=h, w=w)[0]
    weights = keep.to(x.dtype)[..., None]
    counts = weights.sum(0)
    spatial = (x * weights).sum(0) / counts.clamp_min(1)
    if bool((counts == 0).any()):
        raise ValueError("A CT-CLIP spatial position is hidden at every temporal token")
    global_vector = F.normalize(model["projection"](spatial.reshape(1, -1)), dim=-1)[0]
    return x.reshape(-1, d), global_vector


def forward_dinov3(model, batch, keep):
    slices = batch[0, 0][:, None].expand(-1, 3, -1, -1)
    mean = torch.tensor(DINOV3_MEAN, device=batch.device, dtype=batch.dtype).view(1, 3, 1, 1)
    std = torch.tensor(DINOV3_STD, device=batch.device, dtype=batch.dtype).view(1, 3, 1, 1)
    slices = (slices - mean) / std
    prefix = 1 + model.config.num_register_tokens
    keep = keep.reshape(len(slices), -1)
    outputs = []
    for start in range(0, len(slices), DINOV3_CHUNK):
        pixels = slices[start:start + DINOV3_CHUNK].to(model.embeddings.patch_embeddings.weight.dtype)
        hidden = model.embeddings(pixels)
        rope = model.rope_embeddings(pixels)
        visible = torch.cat((torch.ones(len(pixels), prefix, dtype=torch.bool, device=hidden.device),
                             keep[start:start + DINOV3_CHUNK]), dim=1)[:, None, None, :]
        for layer in model.layer:
            hidden = layer(hidden, attention_mask=visible, position_embeddings=rope)
        outputs.append(model.norm(hidden))
    sequence = torch.cat(outputs).float()
    return sequence[:, prefix:].reshape(-1, sequence.shape[-1]), sequence[:, 0].mean(0)


def forward_colipri(model, batch, keep):
    image = model.image_encoder
    backbone = image.backbone
    x = backbone.down_projection(batch)
    B, C, W, H, D = x.shape
    x = rearrange(x, "b c w h d -> b (w h d) c")
    n_registers = 0
    if backbone.register_tokens is not None:
        n_registers = backbone.register_tokens.shape[1]
        x = torch.cat((backbone.register_tokens.expand(B, -1, -1), x), dim=1)
    x, rope, keep_indices = backbone.eva._pos_embed(x)
    if keep_indices is not None:
        raise ValueError("COLIPRI patch dropout is active")
    visible = torch.cat((torch.ones(n_registers, dtype=torch.bool, device=x.device), keep))
    visible = visible[None, None, None, :]
    for block in backbone.eva.blocks:
        if not block.attn.fused_attn:
            raise ValueError("timm Eva non-fused attention mishandles attn_mask")
        x = block(x, rope=rope, attn_mask=visible)
    x = backbone.eva.norm(x)[:, n_registers:]
    x = backbone.up_projection(rearrange(x, "b (w h d) c -> b c w h d", w=W, h=H, d=D))
    embeddings = image.projector(x)
    tokens = image.pooler.to_dense()(embeddings).flatten(2)[0].transpose(0, 1)
    sequence = rearrange(embeddings, "b c x y z -> b (x y z) c")
    global_vector = image.pooler(sequence, attention_mask=keep[None])[0]
    return tokens, global_vector


FORWARD = {"tangerine": forward_tangerine, "radjepa": forward_radjepa, "ctclip": forward_ctclip,
           "dinov3": forward_dinov3, "colipri": forward_colipri}


@torch.no_grad()
def masked_vectors(name: str, model, batch: torch.Tensor, hidden: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Every (condition, readout) vector of one patient, as <condition>__<readout>."""
    gtv, all_gtv, control = hidden["gtv"], hidden["all_gtv"], hidden.get("control")
    conditions = {"original": torch.zeros_like(gtv), "gtv_masked": gtv, "all_gtv_masked": all_gtv}
    readouts = {"keep_gtv": ~gtv, "keep_all_gtv": ~all_gtv}
    if control is not None:
        conditions["control_masked"] = control
        readouts["keep_both"] = ~(gtv | control)
    vectors, done = {}, []
    for condition, mask in conditions.items():
        same = next((result for previous, result in done if torch.equal(previous, mask)), None)
        tokens, vector = same or FORWARD[name](model, batch, ~mask)
        done.append((mask, (tokens, vector)))
        vectors[f"{condition}__global"] = vector.float()
        for readout, keep in readouts.items():
            vectors[f"{condition}__{readout}"] = tokens.float()[keep].mean(0)
    return vectors


def check_unmasked(name: str, model, batch: torch.Tensor) -> None:
    """Without hidden tokens, the masked forward must reproduce the unmodified encoder."""
    reference, _ = final_tokens(name, model, batch)
    vector = torch.from_numpy(global_vector(name, model, batch)).to(batch.device)
    with torch.no_grad():
        tokens, masked = FORWARD[name](model, batch, torch.ones(len(reference), dtype=torch.bool, device=batch.device))
    for a, b in ((tokens.float(), reference.float()), (masked.float(), vector)):
        difference = float((a - b).norm() / b.norm())
        if difference > 1e-3:
            raise ValueError(f"{name}: the unmasked forward differs from the encoder ({difference:.1e})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=ENCODERS, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-patients", type=int, help="first patients only (test runs)")
    parser.add_argument("--verify", type=int, default=3, help="patients checked against the unmodified encoder")
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    args = parser.parse_args()
    device = torch.device(args.device)
    ids = cohort(COHORT).patient_id.head(args.max_patients).tolist()
    output = args.output_root / args.model
    output.mkdir(parents=True, exist_ok=True)
    model = load_encoder(args.model, device)
    for i, patient_id in enumerate(ids, 1):
        path = output / f"{patient_id}.npz"
        if path.exists():
            continue
        volume = np.load(INPUTS / args.model / "original_ct" / f"{patient_id}.npy", allow_pickle=False)
        batch = torch.from_numpy(volume.astype(np.float32)[None, None]).to(device)
        if i <= args.verify:
            check_unmasked(args.model, model, batch)
        with np.load(HIDDEN / args.model / f"{patient_id}.npz") as arrays:
            hidden = {name: torch.from_numpy(arrays[name].reshape(-1)).to(device) for name in arrays.files}
        vectors = {k: v.cpu().numpy() for k, v in masked_vectors(args.model, model, batch, hidden).items()}
        if not all(np.isfinite(v).all() for v in vectors.values()):
            raise ValueError(f"{patient_id}: nonfinite vector")
        temporary = path.with_suffix(".tmp.npz")
        np.savez(temporary, **vectors)
        temporary.replace(path)
        if i % 10 == 0 or i == len(ids):
            print(f"{args.model}: {i}/{len(ids)}", flush=True)


if __name__ == "__main__":
    main()

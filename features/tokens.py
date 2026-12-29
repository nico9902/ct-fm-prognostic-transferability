"""Final spatial tokens of the encoders on the original LUNG1 CTs, averaged to at most 8 x 8 x 8.

    python -m features.tokens --model colipri

Writes outputs/tokens/lung1/<model>/original_ct/ (used by the survival query adapter and by RQ3).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from core.models import ENCODERS
from core.paths import COHORT, DEVELOPMENT, ROOT
from core.cohort import cohort
from features.encoders import (
    colipri_processor, encoder_input, final_tokens, load_encoder, read_ct, save_array, save_manifest,
)

MAX_GRID = 8


def pooled_tokens(name: str, model, batch: torch.Tensor):
    """Tokens averaged to at most MAX_GRID per axis, with the native and the saved grid."""
    tokens, native_grid = final_tokens(name, model, batch)
    grid = tuple(min(v, MAX_GRID) for v in native_grid)
    if grid != native_grid:
        volume = tokens.transpose(0, 1).reshape(1, tokens.shape[-1], *native_grid)
        tokens = F.adaptive_avg_pool3d(volume, grid).flatten(2)[0].transpose(0, 1)
    array = tokens.float().cpu().numpy()
    if not np.isfinite(array).all():
        raise ValueError(f"{name}: nonfinite tokens")
    return array.astype(np.float16), native_grid, grid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=ENCODERS, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-patients", type=int, help="first patients only (test runs)")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/tokens")
    args = parser.parse_args()
    data = cohort(COHORT).head(args.max_patients)
    output = args.output_root / DEVELOPMENT / args.model / "original_ct"
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = load_encoder(args.model, device)
    processor = colipri_processor() if args.model == "colipri" else None
    records = []
    for index, row in enumerate(data.itertuples(), 1):
        path, info = output / f"{row.patient_id}.npy", output / f"{row.patient_id}.json"
        if not info.exists():
            batch = encoder_input(args.model, read_ct(row), device, processor)
            array, native_grid, grid = pooled_tokens(args.model, model, batch)
            save_array(path, array)
            info.write_text(json.dumps({"n_tokens": array.shape[0], "dimension": array.shape[1],
                                        "native_grid": json.dumps(native_grid), "saved_grid": json.dumps(grid)}))
        records.append({"patient_id": row.patient_id, "ct_series_uid": row.ct_series_uid, "token_path": path.name,
                        **json.loads(info.read_text())})
        save_manifest(records, output / "token_manifest.csv")
        print(f"{args.model}: {index}/{len(data)} {row.patient_id}", flush=True)


if __name__ == "__main__":
    main()

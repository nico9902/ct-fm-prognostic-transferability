"""Cache the preprocessed input tensor of each encoder (needed by LoRA, partial fine-tuning and token masking).

    python -m features.encoder_inputs --model colipri
    python -m features.encoder_inputs --model colipri --cohort radiogenomics

Writes outputs/encoder_inputs/<cohort>/<model>/original_ct/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from core.models import ENCODERS
from core.paths import COHORTS, DEVELOPMENT, ROOT
from core.cohort import cohort
from features.encoders import colipri_processor, encoder_input, read_ct, save_array, save_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=ENCODERS, required=True)
    parser.add_argument("--cohort", choices=tuple(COHORTS), default=DEVELOPMENT)
    parser.add_argument("--device", default="cuda:0", help="used by the CT-CLIP resampling only")
    parser.add_argument("--max-patients", type=int, help="first patients only (test runs)")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/encoder_inputs")
    args = parser.parse_args()
    data = cohort(COHORTS[args.cohort]).head(args.max_patients)
    output = args.output_root / args.cohort / args.model / "original_ct"
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.model == "ctclip" else "cpu")
    processor = colipri_processor() if args.model == "colipri" else None
    records = []
    for index, row in enumerate(data.itertuples(), 1):
        path = output / f"{row.patient_id}.npy"
        if not path.exists():
            batch = encoder_input(args.model, read_ct(row, args.cohort), device, processor)
            save_array(path, batch[0, 0].cpu().numpy().astype(np.float16))
        array = np.load(path, allow_pickle=False, mmap_mode="r")
        if array.ndim != 3 or not np.isfinite(array).all():
            raise ValueError(f"Invalid cached CT tensor: {path}")
        records.append({"patient_id": row.patient_id, "ct_series_uid": row.ct_series_uid,
                        "input_path": path.name, "shape": json.dumps(array.shape)})
        save_manifest(records, output / "input_manifest.csv")
        print(f"{args.model}/{args.cohort}: {index}/{len(data)} {row.patient_id}", flush=True)


if __name__ == "__main__":
    main()

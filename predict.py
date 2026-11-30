"""Predict the checkpoint's test year from an annual H5 or a legacy test H5."""
import argparse
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.models.pcsrnet import ModelConfig, PCSRNet
from src.utils.data import (
    DEVICE, H5SelectedWeatherCache, SelectedWeatherDataset, build_master_index, to_device,
)
from src.utils.evaluation import rmse


@torch.inference_mode()
def predict_yield(model, loader):
    model.eval()
    values = []
    for batch in loader:
        batch = to_device(batch)
        output = model(stages_x=batch["stages_x"], stages_m=batch["stages_m"],
                       baseline=batch["baseline"], long_term=batch["long_term"])
        values.append(output["yield"].flatten().cpu().numpy())
    pred = np.concatenate(values) * loader.dataset.yield_std + loader.dataset.yield_mean
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite yield prediction")
    return pred.astype(np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Test H5 for the checkpoint's year")
    parser.add_argument("--checkpoint", type=Path, required=True, help="PCSR-Net .pt file")
    parser.add_argument("--output", type=Path, required=True, help="Per-region predictions CSV")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    settings, stats = checkpoint["args"], checkpoint["stats"]
    country, year = settings["country"], checkpoint["fold"]["test_year"]
    with h5py.File(args.data, "r") as data:
        annual = set(data) == {"train", "test"}
        if annual and set(data["test/year"][:]) != {year}:
            parser.error(f"The annual H5 test group must contain checkpoint year {year}")
    splits = ("test",) if annual else ("train", "val", "test")
    refs = [r for r in build_master_index(args.data, splits=splits)
            if r.year == year]
    cache = H5SelectedWeatherCache(args.data, "baseline_mean_w5", settings["h5_history_prior_path"],
                                   stats["weather_feature_indices"], stats["weather_feature_names"],
                                   load_long_term=True,
                                   splits=splits)
    test = SelectedWeatherDataset(cache, refs, stats=stats)
    model = PCSRNet(ModelConfig.from_checkpoint(checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE).eval()
    loader = DataLoader(test, batch_size=settings["batch_size"])
    pred = predict_yield(model, loader)
    target = test.yield_abs.ravel().astype(np.float64)
    predictions = pd.DataFrame(dict(country=country, adm_id=test.adm_ids, year=year, true=target,
                                    baseline=test.baseline_abs.ravel().astype(np.float64), pred=pred))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    print(f"{country} {year}: {len(predictions)} predictions, RMSE {rmse(pred, target):.5f}: {args.output}")


if __name__ == "__main__":
    main()

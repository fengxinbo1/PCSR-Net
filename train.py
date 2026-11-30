"""Train, validate and test one seed using a single annual train/test H5."""
import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from predict import predict_yield
from src.models.pcsrnet import create_model
from src.utils.data import (
    DEVICE, H5SelectedWeatherCache, SelectedWeatherDataset, build_folds, build_master_index,
    resolve_weather_feature_set, to_device,
)
from src.utils.evaluation import regression_metrics, rmse


# Argentina hyperparameter tuning, trial 0.
DEFAULT_PARAMS = {
    "d_model": 32,
    "batch_size": 128,
    "lr": 0.0004336720537130751,
    "weight_decay": 0.00036226665947286665,
    "tcn_dropout": 0.2736122230173964,
    "repr_dropout": 0.3540390914407701,
    "head_dropout": 0.5404546686067427,
}


def train_year(args, country, params, fold, cache, cache_options):
    year = fold["test_year"]
    fold_seed = args.seed + year * 1009
    torch.manual_seed(fold_seed)
    if any(r.year >= year for split in ("train_refs", "val_refs") for r in fold[split]):
        raise ValueError(f"Training and validation years must precede {year}")
    train = SelectedWeatherDataset(cache, fold["train_refs"])
    val = SelectedWeatherDataset(cache, fold["val_refs"], stats=train.stats)
    model = create_model(input_dim=train.feature_dim, long_term_dim=train.feature_dim, d_model=params["d_model"],
                         tcn_dropout=params["tcn_dropout"], repr_dropout=params["repr_dropout"],
                         head_dropout=params["head_dropout"]).to(DEVICE)
    torch.manual_seed(fold_seed + 1)
    generator = torch.Generator().manual_seed(fold_seed + 1)
    kwargs = dict(batch_size=params["batch_size"])
    train_loader = DataLoader(train, shuffle=True, generator=generator, **kwargs)
    val_loader = DataLoader(val, **kwargs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "best_model.pt"
    best, best_epoch = float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            batch = to_device(batch)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda", dtype=torch.float16):
                output = model(stages_x=batch["stages_x"], stages_m=batch["stages_m"],
                               baseline=batch["baseline"], long_term=batch["long_term"])
                residual = batch["yield"] - batch["baseline"]
                loss = ((output["yield"] - batch["baseline"]) - residual).square().mean()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        val_pred = predict_yield(model, val_loader)
        score = rmse(val_pred, val.yield_abs.ravel())
        if not np.isfinite(score):
            raise ValueError(f"Non-finite validation RMSE at epoch {epoch}")
        print(f"{year} epoch {epoch}: validation RMSE {score:.8f}", flush=True)
        if score < best:
            best, best_epoch = score, epoch
            torch.save(dict(model_config=vars(model.cfg), model_state_dict=model.state_dict(),
                            stats=train.stats, args=dict(country=country, seed=args.seed, batch_size=params["batch_size"],
                                                         model_variant="pcsrnet", h5_history_prior_path=cache_options["baseline_path"]),
                            fold=dict(test_year=year, train_years=fold["train_years"], val_years=fold["val_years"]),
                            selection="best_val", epoch=epoch,
                            val_score=best), checkpoint.with_suffix(".tmp"))
            checkpoint.with_suffix(".tmp").replace(checkpoint)
        if epoch - best_epoch >= 10:
            break
    saved = torch.load(checkpoint, map_location=DEVICE, weights_only=False)
    model.load_state_dict(saved["model_state_dict"])
    test_cache = H5SelectedWeatherCache(args.data, splits=("test",), **cache_options)
    test = SelectedWeatherDataset(test_cache, fold["test_refs"], stats=saved["stats"])
    pred = predict_yield(model, DataLoader(test, **kwargs))
    target = test.yield_abs.ravel().astype(np.float64)
    baseline = test.baseline_abs.ravel().astype(np.float64)
    row = dict(year=year, **regression_metrics(pred, target, baseline))
    samples = pd.DataFrame(dict(country=country, seed=args.seed, year=year, adm_id=test.adm_ids,
                                true=target, baseline=baseline, pred=pred))
    print(f"{year} best epoch {best_epoch}; validation RMSE {best:.6f}; test RMSE {row['rmse_pcsr']:.6f}", flush=True)
    return row, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Annual H5 with train and test groups")
    parser.add_argument("--params", type=Path, help="Override the Argentina defaults with a country best_params.json")
    parser.add_argument("--seed", default=1373158607, type=int)
    parser.add_argument("--epochs", default=60, type=int)
    parser.add_argument("--output", required=True, type=Path, help="Result directory")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Use a positive epoch count")
    with h5py.File(args.data, "r") as data:
        if set(data) != {"train", "test"}:
            parser.error("Annual H5 must contain exactly the train and test groups")
        test_years = np.unique(data["test/year"][:])
        if len(test_years) != 1:
            parser.error("The test group must contain one year")
        year = int(test_years[0])
        if np.any(data["train/year"][:] >= year):
            parser.error(f"Every train year must precede the test year {year}")
        country = str(data.attrs.get("country_code", args.data.stem.split("_", 1)[0])).upper()
    if args.params is None:
        params = DEFAULT_PARAMS
    else:
        chosen = json.loads(args.params.read_text(encoding="utf-8-sig"))
        if chosen["country"].upper() != country:
            parser.error("Country in --params differs from the annual H5")
        params = chosen["params"]
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    refs = build_master_index(args.data)
    fold, = build_folds(refs, [year], val_frac=0.20, seed=42, min_train_years=3)
    _, indices, names = resolve_weather_feature_set("W6-TMEAN-CWB")
    options = dict(baseline_col="baseline_mean_w5", baseline_path="features/history_baselines/baseline_mean_w5",
                   feature_indices=indices, feature_names=names, load_long_term=True)
    cache = H5SelectedWeatherCache(args.data, splits=("train",), **options)
    row, predictions = train_year(args, country, params, fold, cache, options)
    pd.DataFrame([row]).to_csv(args.output / "metrics.csv", index=False)
    predictions.to_csv(args.output / "predictions.csv", index=False)


if __name__ == "__main__":
    main()

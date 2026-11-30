"""Data loading, grouping, temporal folds and training-fold normalization for PCSR-Net."""
from __future__ import annotations
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_FEATURE_NAMES = ["tmean", "tmax", "tmin", "prec", "temp_range", "vpd", "et0", "cwb"]

WEATHER_FEATURE_SETS = {
    "W8": (0, 1, 2, 3, 4, 5, 6, 7),
    "W6": (1, 2, 3, 5, 6, 7),
    "W5": (1, 2, 3, 5, 6),
    "W5-CWB": (1, 2, 3, 5, 7),
    "W6-TMEAN-CWB": (0, 1, 2, 3, 5, 7),
    "W4": (1, 2, 3, 5),
}

def resolve_weather_feature_set(name: str) -> Tuple[str, Tuple[int, ...], Tuple[str, ...]]:
    key = str(name).strip().upper()
    if key not in WEATHER_FEATURE_SETS:
        raise ValueError(f"unknown weather_feature_set={name}; choices={sorted(WEATHER_FEATURE_SETS)}")
    indices = tuple(int(i) for i in WEATHER_FEATURE_SETS[key])
    names = tuple(BASE_FEATURE_NAMES[i] for i in indices)
    return key, indices, names

@dataclass(frozen=True)
class SampleRef:
    split: str
    idx: int
    year: int
    adm_id: str

def decode_one(x: Any) -> str:
    if isinstance(x, (bytes, np.bytes_)):
        return x.decode("utf-8", errors="replace")
    return str(x)

def read_string_array(g: h5py.Group, key: str, n: int) -> List[str]:
    if key not in g:
        return [""] * n
    return [decode_one(x) for x in g[key][:]]

def build_master_index(h5_path: Path,
                       splits: Sequence[str] = ("train", "val", "test")) -> List[SampleRef]:
    refs: List[SampleRef] = []
    with h5py.File(h5_path, "r") as f:
        for split in [s for s in splits if s in f]:
            g = f[split]
            years = np.asarray(g["year"][:], dtype=np.int32)
            adm = read_string_array(g, "adm_id", len(years))
            for idx, year in enumerate(years):
                refs.append(SampleRef(split, idx, int(year), adm[idx]))
    refs.sort(key=lambda r: (r.year, r.split, r.idx))
    return refs

def refs_by_year(refs: Sequence[SampleRef]) -> Dict[int, List[SampleRef]]:
    out: Dict[int, List[SampleRef]] = {}
    for r in refs:
        out.setdefault(int(r.year), []).append(r)
    return out

def stratified_random_val(pool: Sequence[SampleRef], frac: float, seed: int) -> Tuple[List[SampleRef], List[SampleRef]]:
    rng = np.random.default_rng(int(seed))
    groups = refs_by_year(pool)
    train: List[SampleRef] = []
    val: List[SampleRef] = []
    for _, items in sorted(groups.items()):
        idx = np.arange(len(items))
        rng.shuffle(idx)
        if len(items) <= 1:
            n_val = 0
        else:
            n_val = max(1, min(len(items) - 1, int(round(len(items) * float(frac)))))
        val_ids = set(idx[:n_val].tolist())
        for i, item in enumerate(items):
            (val if i in val_ids else train).append(item)
    if not train or not val:
        raise ValueError(f"random validation split failed: train={len(train)}, val={len(val)}")
    return train, val

def build_folds(refs: Sequence[SampleRef], test_years: Sequence[int], val_frac: float, seed: int, min_train_years: int) -> List[Dict[str, Any]]:
    by_year = refs_by_year(refs)
    years = sorted(by_year)
    folds = []
    for k, test_year in enumerate(test_years, start=1):
        if test_year not in by_year:
            raise ValueError(f"test_year={test_year} not in data years={years}")
        hist_years = [y for y in years if y < int(test_year)]
        if len(hist_years) < int(min_train_years):
            raise ValueError(f"not enough historical years for test={test_year}: {hist_years}")
        pool = [r for y in hist_years for r in by_year[y]]
        # Validation split seed depends on the test year, not its position in
        # --test_years, so single-fold and batch-fold runs are identical.
        train_refs, val_refs = stratified_random_val(
            pool, val_frac, int(seed) + int(test_year) * 1009
        )
        folds.append({
            "fold_name": f"f{k:02d}_{int(test_year)}",
            "train_years": sorted({r.year for r in train_refs}),
            "val_years": sorted({r.year for r in val_refs}),
            "test_year": int(test_year),
            "train_refs": train_refs,
            "val_refs": val_refs,
            "test_refs": list(by_year[int(test_year)]),
        })
    return folds

def h5_get_node(root: h5py.Group, path: str):
    node: Any = root
    for part in str(path).strip("/").split("/"):
        if not part:
            continue
        if not isinstance(node, h5py.Group) or part not in node:
            return None
        node = node[part]
    return node

class H5SelectedWeatherCache:
    """Cache only the selected weather variables, with no zero-filled removed channels."""

    def __init__(
        self,
        h5_path: Path,
        baseline_col: str,
        baseline_path: str,
        feature_indices: Sequence[int],
        feature_names: Sequence[str],
        num_stages: int = 4,
        load_long_term: bool = False,
        splits: Sequence[str] = ("train", "val", "test"),
    ):
        self.h5_path = Path(h5_path)
        self.num_stages = int(num_stages)
        self.baseline_col = str(baseline_col)
        self.baseline_path = str(baseline_path)
        self.feature_indices = tuple(int(i) for i in feature_indices)
        self.feature_names = tuple(str(x) for x in feature_names)
        if not self.feature_indices:
            raise ValueError("feature_indices must not be empty")
        if len(self.feature_indices) != len(self.feature_names):
            raise ValueError("feature_indices and feature_names must have equal length")
        if min(self.feature_indices) < 0 or max(self.feature_indices) >= len(BASE_FEATURE_NAMES):
            raise ValueError(f"feature indices must be within [0,{len(BASE_FEATURE_NAMES)-1}]")
        self.feature_dim = len(self.feature_indices)
        self.load_long_term = bool(load_long_term)
        self.splits: Dict[str, Dict[str, Any]] = {}
        t0 = time.time()
        with h5py.File(self.h5_path, "r") as f:
            for split in [s for s in splits if s in f]:
                g = f[split]
                n = int(g["yield"].shape[0])
                sg = g["short_term_stages"]
                stage_x = []
                stage_m = []
                for sidx in range(self.num_stages):
                    x_all = np.asarray(sg[f"stage{sidx}_x"][:], dtype=np.float32)
                    if x_all.shape[-1] <= max(self.feature_indices):
                        raise ValueError(f"stage{sidx}_x has only {x_all.shape[-1]} channels, needs index {max(self.feature_indices)}")
                    x = x_all[..., self.feature_indices]
                    m = np.asarray(sg[f"stage{sidx}_mask"][:], dtype=np.bool_)
                    stage_x.append(x)
                    stage_m.append(m)
                baseline = self._read_baseline_array(g, n).astype(np.float32).reshape(-1, 1)
                rec: Dict[str, Any] = {
                    "n": n,
                    "yield_abs": np.asarray(g["yield"][:], dtype=np.float32).reshape(-1, 1),
                    "baseline_abs": baseline,
                    "stage_x": stage_x,
                    "stage_m": stage_m,
                    "long_term": (np.asarray(g["long_term"][:], dtype=np.float32)[..., self.feature_indices] if self.load_long_term and "long_term" in g else None),
                }
                self.splits[split] = rec
        print(f"[H5_CACHE] loaded splits={list(self.splits)} samples={sum(v['n'] for v in self.splits.values())} in {time.time()-t0:.1f}s")

    def _read_baseline_array(self, g: h5py.Group, n: int) -> np.ndarray:
        candidates = [self.baseline_path, f"features/history_baselines/{self.baseline_col}", self.baseline_col, "features/history_baselines/baseline_mean_w5"]
        seen = set()
        for path in candidates:
            if not path or path in seen:
                continue
            seen.add(path)
            node = h5_get_node(g, path)
            if isinstance(node, h5py.Dataset):
                arr = np.asarray(node[:], dtype=np.float32).reshape(-1)
                if arr.shape[0] == n:
                    return arr
        return np.full(n, np.nan, dtype=np.float32)

class SelectedWeatherDataset(Dataset):
    """Fold-normalized dataset containing only the selected weather variables."""

    def __init__(self, cache: H5SelectedWeatherCache, refs: Sequence[SampleRef], stats: Optional[Dict[str, Any]] = None):
        self.refs = []
        for r in refs:
            if r.split not in cache.splits:
                continue
            rec = cache.splits[r.split]
            y = float(rec["yield_abs"][r.idx, 0])
            b = float(rec["baseline_abs"][r.idx, 0])
            if np.isfinite(y) and np.isfinite(b):
                self.refs.append(r)
        if not self.refs:
            raise ValueError("empty dataset after filtering invalid yield/baseline")

        n = len(self.refs)
        self.num_stages = cache.num_stages
        self.feature_indices = tuple(cache.feature_indices)
        self.feature_names = tuple(cache.feature_names)
        self.feature_dim = int(cache.feature_dim)
        self.yield_abs = np.zeros((n, 1), dtype=np.float32)
        self.baseline_abs = np.zeros((n, 1), dtype=np.float32)
        self.adm_ids = [ref.adm_id for ref in self.refs]

        raw_stage: List[np.ndarray] = []
        raw_mask: List[np.ndarray] = []
        used_splits = {ref.split for ref in self.refs}
        for sidx in range(self.num_stages):
            max_len = max(int(cache.splits[sp]["stage_x"][sidx].shape[1]) for sp in used_splits)
            arr = np.zeros((n, max_len, self.feature_dim), dtype=np.float32)
            msk = np.zeros((n, max_len), dtype=np.bool_)
            for i, ref in enumerate(self.refs):
                sp, j = ref.split, ref.idx
                sx = cache.splits[sp]["stage_x"][sidx][j]
                sm = cache.splits[sp]["stage_m"][sidx][j]
                L = int(sx.shape[0])
                arr[i, :L] = sx
                msk[i, :L] = sm
            raw_stage.append(arr)
            raw_mask.append(msk)

        first_sp = self.refs[0].split
        has_long = cache.splits[first_sp]["long_term"] is not None
        self.long_term = np.zeros((n, 12, self.feature_dim), dtype=np.float32) if has_long else None

        for i, ref in enumerate(self.refs):
            sp, j = ref.split, ref.idx
            rec = cache.splits[sp]
            self.yield_abs[i, 0] = rec["yield_abs"][j, 0]
            self.baseline_abs[i, 0] = rec["baseline_abs"][j, 0]
            if self.long_term is not None:
                self.long_term[i] = rec["long_term"][j]

        if stats is None:
            stats = self._compute_stats(raw_stage, raw_mask)
        self.stats = stats
        self.yield_mean = float(stats["yield_mean"])
        self.yield_std = float(max(stats["yield_std"], 1e-6))
        self.abs_mean = np.asarray(stats["abs_mean"], dtype=np.float32)
        self.abs_std = np.asarray(stats["abs_std"], dtype=np.float32)
        self.long_mean = None if stats.get("long_mean") is None else np.asarray(stats["long_mean"], dtype=np.float32)
        self.long_std = None if stats.get("long_std") is None else np.asarray(stats["long_std"], dtype=np.float32)

        self.target_t = torch.from_numpy(((self.yield_abs - self.yield_mean) / self.yield_std).astype(np.float32))
        self.baseline_t = torch.from_numpy(((self.baseline_abs - self.yield_mean) / self.yield_std).astype(np.float32))
        self.stage_x_t: List[torch.Tensor] = []
        self.stage_m_t: List[torch.Tensor] = []
        for arr, msk in zip(raw_stage, raw_mask):
            valid = msk & np.isfinite(arr).all(axis=-1)
            x = np.zeros_like(arr, dtype=np.float32)
            safe = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            if valid.any():
                x[valid] = (safe[valid] - self.abs_mean) / self.abs_std
            self.stage_x_t.append(torch.from_numpy(x))
            self.stage_m_t.append(torch.from_numpy(valid.astype(np.bool_)))

        if self.long_term is not None:
            lt = (self.long_term - self.long_mean) / self.long_std
            self.long_term_t = torch.from_numpy(np.nan_to_num(lt, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32))
        else:
            self.long_term_t = None
        print(f"[DATASET] n={len(self.refs)}")

    def _compute_stats(self, raw_stage: Sequence[np.ndarray], raw_mask: Sequence[np.ndarray]) -> Dict[str, Any]:
        vals = []
        for arr, msk in zip(raw_stage, raw_mask):
            valid = msk & np.isfinite(arr).all(axis=-1)
            if valid.any():
                vals.append(arr[valid])
        if vals:
            v = np.concatenate(vals, axis=0).astype(np.float64)
            abs_mean = np.nanmean(v, axis=0).astype(np.float32)
            abs_std = (np.nanstd(v, axis=0).astype(np.float32) + 1e-8)
        else:
            abs_mean = np.zeros(self.feature_dim, dtype=np.float32)
            abs_std = np.ones(self.feature_dim, dtype=np.float32)
        out: Dict[str, Any] = {
            "yield_mean": float(np.mean(self.yield_abs)),
            "yield_std": float(np.std(self.yield_abs) + 1e-8),
            "abs_mean": abs_mean,
            "abs_std": abs_std,
            "long_mean": None,
            "long_std": None,
            "weather_feature_indices": list(self.feature_indices),
            "weather_feature_names": list(self.feature_names),
            "weather_feature_dim": int(self.feature_dim),
        }
        if self.long_term is not None:
            out["long_mean"] = np.nanmean(self.long_term, axis=(0, 1)).astype(np.float32)
            out["long_std"] = (np.nanstd(self.long_term, axis=(0, 1)).astype(np.float32) + 1e-8)
            out["long_std"][(~np.isfinite(out["long_std"])) | (out["long_std"] < 1e-8)] = 1.0
        return out

    def __len__(self) -> int:
        return len(self.refs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "stages_x": [x[idx] for x in self.stage_x_t],
            "stages_m": [m[idx] for m in self.stage_m_t],
            "yield": self.target_t[idx],
            "baseline": self.baseline_t[idx],
        }
        if self.long_term_t is not None:
            out["long_term"] = self.long_term_t[idx]
        return out

def to_device(batch: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(batch)
    out["stages_x"] = [t.to(DEVICE, non_blocking=True) for t in batch["stages_x"]]
    out["stages_m"] = [t.to(DEVICE, non_blocking=True) for t in batch["stages_m"]]
    for k in ["yield", "baseline", "long_term"]:
        if k in out:
            out[k] = out[k].to(DEVICE, non_blocking=True)
    return out


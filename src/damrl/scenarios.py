"""Load the wgen synthetic rainfall scenarios as training episodes.

wgen/output/ holds one CSV per climate scenario. Ensemble sizes are already
Gaussian-weighted by scenario likelihood, so uniform sampling over the pooled
years reproduces that weighting.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from damrl.config import REPO_ROOT

WGEN_OUT = REPO_ROOT / "wgen" / "output"
PATTERN = re.compile(r"synthetic_(\d+)y_(.+)_fit\d+\.csv")

# scenarios the agent trains on; +-40 and the warming runs are held back
# entirely so they can serve as out-of-distribution tests
TRAIN_SCENARIOS = [
    "dT0_cc7_dP-30", "dT0_cc7_dP-20", "dT0_cc7_dP-10", "dT0_cc7_dP+0",
    "dT0_cc7_dP+10", "dT0_cc7_dP+20", "dT0_cc7_dP+30",
]
OOD_MEAN_SCENARIOS = ["dT0_cc7_dP-40", "dT0_cc7_dP+40"]
OOD_WARMING_SCENARIOS = ["dT1_cc7_dP+0", "dT2_cc7_dP+0", "dT2_cc7_dP+20"]
EVAL_SCENARIOS = ["dT0_cc7_dP-30", "dT0_cc7_dP+0", "dT0_cc7_dP+30"]
HOLDOUT_FRAC = 0.10


class ScenarioLibrary:
    """All simulated years, pooled, with the scenario each came from."""

    def __init__(self, path: Path = WGEN_OUT, scenarios: list[str] | None = None,
                 split: str = "all", holdout_frac: float = HOLDOUT_FRAC,
                 split_seed: int = 0):
        """Pool the requested scenario CSVs into one array of years.

        Args:
            path: directory holding the synthetic_*y_*.csv files.
            scenarios: scenario tags to keep; all of them when None.
            split: "train" for the first 1-holdout_frac of each scenario's
                years, "test" for the rest, "all" for every year.
            holdout_frac: fraction of each scenario's years reserved for test.
            split_seed: seed for the shuffle that decides the split, so the
                same years land in the same half on every run.

        Raises:
            FileNotFoundError: if the directory holds no scenario files.
            ValueError: if no scenario matches the requested tags.
        """
        files = sorted(Path(path).glob("synthetic_*y_*.csv"))
        if not files:
            raise FileNotFoundError(
                f"no scenario files in {path} - generate them with:\n"
                "  cd wgen && Rscript wgen.R 500 0 7 0 20 1"
            )

        years, tags = [], []
        for f in files:
            m = PATTERN.match(f.name)
            tag = m.group(2) if m else f.stem
            if scenarios and tag not in scenarios:
                continue
            df = pd.read_csv(f)
            wide = df.pivot(index="sim_year", columns="doy", values="rain_mm")
            wide = wide.reindex(columns=range(1, 366), fill_value=0.0)
            arr = wide.to_numpy(dtype="float64")

            if split != "all":
                order = np.random.default_rng(split_seed).permutation(len(arr))
                n_test = max(1, int(round(holdout_frac * len(arr))))
                keep = order[n_test:] if split == "train" else order[:n_test]
                arr = arr[np.sort(keep)]

            years.append(arr)
            tags += [tag] * len(arr)

        if not years:
            raise ValueError(f"no scenarios matched {scenarios}")

        self.rain = np.vstack(years)          # (n_years, 365) mm/day
        self.tags = np.array(tags)
        self.scenarios = sorted(set(tags))

    def __len__(self) -> int:
        """Number of pooled years.

        Returns:
            Count of simulated years across every loaded scenario.
        """
        return len(self.rain)

    def sample(self, rng: np.random.Generator) -> tuple[np.ndarray, str]:
        """Draw one year uniformly from the pool.

        Args:
            rng: generator used to pick the year.

        Returns:
            Tuple of a 365-day rainfall array in mm and its scenario tag.
        """
        i = int(rng.integers(len(self.rain)))
        return self.rain[i], self.tags[i]

    def summary(self) -> str:
        """Describe the loaded pool.

        Returns:
            Multi-line string with year counts and annual rainfall quantiles.
        """
        counts = pd.Series(self.tags).value_counts().sort_index()
        annual = self.rain.sum(axis=1)
        lines = [f"{len(self):,} simulated years across {len(self.scenarios)} scenarios",
                 f"  annual mm: mean {annual.mean():.0f}  "
                 f"p5 {np.percentile(annual, 5):.0f}  p95 {np.percentile(annual, 95):.0f}"]
        lines += [f"  {t:<22} {n:>5} yr" for t, n in counts.items()]
        return "\n".join(lines)

"""Project paths."""

import os
from pathlib import Path

# Directory containing data/raw
PROJ = Path(os.environ.get("FUSION_ROOT", Path(__file__).resolve().parents[2]))

RAW = PROJ / "data/raw"
ERA5_RAW = RAW / "era5"

# ERA5 branch checkpoints
ARTIFACTS = Path(os.environ.get("FUSION_ARTIFACTS", PROJ / "models/checkpoints"))
CLIMAX_CKPT = PROJ / "models/checkpoints/climax/1.40625deg.ckpt"
CLIMAX_VOCAB = PROJ / "external/ClimaX/configs/global_forecast_climax.yaml"

# Cache, radar checkpoints and scores
WORK = Path(os.environ.get("FUSION_WORK", PROJ / "results"))

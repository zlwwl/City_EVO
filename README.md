# City_EVO: Multi-City Traffic Flow Prediction & Planning

## Overview
City_EVO couples spatiotemporal transformers with LLM-assisted planning to deliver traffic-flow forecasts (daily, monthly, yearly) and iterative optimization suggestions for multiple cities.

## Directory Layout
```
City_EVO/
├── config/                # City-level hyperparameters and scenario settings
├── data/                  # Raw features, adjacency matrices, and demand series by city
├── outputs/
│   ├── models/            # Checkpoints, training plots, inference dumps
│   ├── planning/          # LLM planning iterations and generated reports
│   └── visualizations/    # Maps, heatmaps, and supporting scripts/notebooks
├── src/
│   ├── core/              # Shared model & data-processing modules
│   ├── training/          # Trainers and CLI entry points
│   ├── prediction/        # Inference pipeline
│   ├── planning/          # LLM-driven planning workflow
│   ├── spatial_tools/     # POI crawling, adjacency construction, node filtering
│   └── validation/        # Rolling-forecast evaluation scripts
└── logs/, scripts/, docs/ # Logging, automation helpers, and documentation
```

## Quick Start
1. `python -m venv .venv && source .venv/bin/activate`
2. `pip install -r requirements.txt`
3. Place city data under `data/<City>/` (adjacency matrix, node/external features, flow CSV/NPY files).
4. Train: `python src/training/main.py --city London --mode peak`
5. Predict: `python src/prediction/predict.py --city London --node-feature-file data/London/node_feature.csv`
6. Plan: `python src/planning/city_iterate.py --city London --output-dir outputs/planning/London_planning`

## Environment Variables
Set `DASHSCOPE_API_KEY` (preferred) or `OPENAI_API_KEY` before running any scripts in `src/planning/` so LLM-backed steps can authenticate without hardcoded secrets:
```bash
setx DASHSCOPE_API_KEY "your-key"
# or
setx OPENAI_API_KEY "your-key"
```

## Data & Configuration
- `config/city_config.py` centralizes city metadata, scaling factors, and scenario parameters.
- Each city directory stores adjacency data (`adj_matrix.npy`), node/external features, and flow series (daily peak, monthly averages, yearly totals, etc.).
- Raw datasets are hosted externally to keep the repo lightweight; download the latest bundles from [Google Drive](https://drive.google.com/drive/folders/1g5zKz38a5uYoCpjax7tzlHOtj5SSeXpK?usp=drive_link) and drop the city folders under `data/<City>/` following the structure described above.

## Models & Training
- Dual-stream spatiotemporal Transformer with normal-period learning.
- Trainers in `src/training/` log metrics, checkpoints, and plots to `outputs/models/<frequency>/<city>/<mode>/`.

## Prediction & Validation
- `src/prediction/predict.py` performs checkpoint loading, autoregressive inference, and CSV export.
- `src/validation/London_Rolling Forecast.py` showcases rolling evaluation and visualization.

## Planning Toolkit
- `src/planning/` orchestrates OpenAI-powered analysis/iteration pipelines, reusing predictors and city dataloaders.

## Spatial Utilities
- `src/spatial_tools/` includes POI crawler (`osmnx`), adjacency builders (`networkx`, `geopy`), and node filters for ROI selection.

## Outputs
- Commit only representative artifacts under `outputs/` (lightweight CSV summaries, downsampled figures).
- Large raw dumps should stay outside the repo or be regenerated following documented steps.

## Contributing
1. Fork and create feature branches.
2. Add/update tests or notebooks when touching core training/inference logic.
3. Run linting/tests before opening PRs.
4. Document new scripts/modules in this README.

## License
MIT

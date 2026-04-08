"""
Centralised project configuration using Pydantic v2.
All tunable params live here — no more scattered magic values.
"""
from pathlib import Path
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


class PathConfig(BaseModel):
    project_root: Path = Path(__file__).resolve().parents[2]

    @property
    def data_raw(self) -> Path:
        return self.project_root / "data" / "raw"

    @property
    def data_processed(self) -> Path:
        return self.project_root / "data" / "processed"

    @property
    def report_fig(self) -> Path:
        return self.project_root / "reports" / "figures"

    @property
    def report_tab(self) -> Path:
        return self.project_root / "reports" / "tables"

    def make_dirs(self) -> None:
        for p in [self.data_processed, self.report_fig, self.report_tab]:
            p.mkdir(parents=True, exist_ok=True)


class DataConfig(BaseModel):
    open_days_only: bool = True
    split_date: str = "2015-01-01"
    mape_threshold: float = 1e4  # was 1e6 — more realistic for retail sales


class ProphetConfig(BaseModel):
    yearly_seasonality: bool = True
    weekly_seasonality: bool = True
    daily_seasonality: bool = False
    seasonality_mode: str = "multiplicative"   # better for retail (spikes scale with volume)
    changepoint_prior_scale: float = 0.05
    seasonality_prior_scale: float = 10.0
    interval_width: float = 0.95               # confidence interval for output


class LGBMConfig(BaseModel):
    n_estimators: int = 500
    learning_rate: float = 0.05
    num_leaves: int = 63
    min_child_samples: int = 20
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_alpha: float = 0.1
    reg_lambda: float = 1.0
    random_state: int = 42
    n_jobs: int = -1


class EvalConfig(BaseModel):
    rolling_window_days: int = 14
    alert_threshold_pct: float = 20.0          # trigger retraining if rolling error rises >20%


class Settings(BaseSettings):
    paths: PathConfig = Field(default_factory=PathConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    prophet: ProphetConfig = Field(default_factory=ProphetConfig)
    lgbm: LGBMConfig = Field(default_factory=LGBMConfig)
    evaluation: EvalConfig = Field(default_factory=EvalConfig)

    model_config = {"env_prefix": "ROSSMANN_"}


# Singleton — import this everywhere
settings = Settings()
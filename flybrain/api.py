import logging
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints, field_validator
from typing_extensions import Annotated

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_NPZ = PROJECT_ROOT / "data" / "processed" / "brain_weights.npz"
NEURON_INDEX = PROJECT_ROOT / "data" / "processed" / "neuron_index.parquet"
CHANNELS_YAML = PROJECT_ROOT / "config" / "channels.yaml"
WEB_DIR = PROJECT_ROOT / "web"

MISSING_MSG = "Missing brain weights. Run: .venv/Scripts/python scripts/build_brain_weights.py"

log = logging.getLogger(__name__)


class TalkRequest(BaseModel):
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class ChannelInput(BaseModel):
    id: str
    intensity: Literal["low", "med", "high"]


class StimulateRequest(BaseModel):
    channels: list[ChannelInput]

    @field_validator("channels")
    @classmethod
    def _check(cls, v):
        if not v:
            raise ValueError("at least one channel required")
        ids = [c.id for c in v]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate channel ids")
        return v


def _internal_error() -> dict:
    return {"translation": {"channels": [], "unmapped": None}, "reading": None,
            "sim_info": None, "citations": [], "notes": [], "error": "internal error"}


def _load_service():
    if not (WEIGHTS_NPZ.exists() and NEURON_INDEX.exists()):
        raise SystemExit(MISSING_MSG)
    from flybrain.channels import load_config
    from flybrain.models import SimSettings
    from flybrain.service import FlyService
    from flybrain.weights import load_weights

    weights = load_weights(WEIGHTS_NPZ, NEURON_INDEX)
    config = load_config(CHANNELS_YAML, weights.index_of)
    return FlyService(weights, config, SimSettings())


def create_app(service=None) -> FastAPI:
    if service is None:
        service = _load_service()
    app = FastAPI(title="Talk with a fruit fly")

    @app.get("/api/channels")
    def channels():
        return [{"id": c.id, "label": c.label, "emoji": c.emoji, "example": c.example,
                 "note": c.note, "chip_intensity": c.chip_intensity} for c in service.config.channels.values()]

    @app.post("/api/talk")
    def talk(req: TalkRequest):
        try:
            return service.talk(req.message)
        except Exception:
            log.exception("talk failed")
            return _internal_error()

    @app.post("/api/stimulate")
    def stimulate(req: StimulateRequest):
        try:
            return service.stimulate([(c.id, c.intensity) for c in req.channels])
        except Exception:
            log.exception("stimulate failed")
            return _internal_error()

    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app

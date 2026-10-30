import logging
import os
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_NPZ = PROJECT_ROOT / "data" / "processed" / "brain_weights.npz"
NEURON_INDEX = PROJECT_ROOT / "data" / "processed" / "neuron_index.parquet"
CHANNELS_YAML = PROJECT_ROOT / "config" / "channels.yaml"
MEMORY_YAML = PROJECT_ROOT / "config" / "memory.yaml"
DEFAULT_VAULT = PROJECT_ROOT / "fruitflyVault"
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


NATURAL_MSG = "natural mode is not available in the rate model"


class LabRunRequest(BaseModel):
    preset: Literal["naive", "appetitive", "aversive", "extinction", "custom"]
    cs_plus: str
    cs_minus: str | None = None
    signal: Literal["reward", "punishment"] = "reward"
    mode: Literal["optogenetic", "natural"] = "optogenetic"
    pairings: int = 6
    extinction: int = 6
    fly: Literal["fresh", "memory"] = "fresh"

    @field_validator("mode")
    @classmethod
    def _optogenetic_only(cls, v):
        if v == "natural":
            raise ValueError(NATURAL_MSG)
        return v


def _internal_error() -> dict:
    return {"translation": {"channels": [], "unmapped": None, "source": None}, "reading": None,
            "sim_info": None, "citations": [], "notes": [], "error": "internal error", "memories": []}


def _vault_path() -> Path:
    """FLYBRAIN_VAULT (or the default), always absolute so the cwd can't move the vault."""
    return Path(os.environ.get("FLYBRAIN_VAULT") or DEFAULT_VAULT).resolve()


def _build_lab(weights, config, service):
    """The Lab runs the rate model (spec §16)."""
    from flybrain.lab import LabService
    from flybrain.mb_circuit import build_mb_circuit
    from flybrain.memory_config import load_memory_config
    from flybrain.models import SimSettings
    from flybrain.rate_mb import load_rate_params, rate_base, rate_simulator
    from flybrain.vault import Vault

    mb = build_mb_circuit(weights, MEMORY_YAML)
    mcfg = load_memory_config(MEMORY_YAML, mb, receptor_types=weights.cell_types)
    rp = load_rate_params(MEMORY_YAML)
    vault = Vault(_vault_path(), mcfg)
    model_params = {k: getattr(rp, k) for k in ("theta", "g_apl", "b_hz", "w0", "noise_sd", "kc_scale_hz")}
    return LabService(rate_base(mb, mcfg, rp.w0), mcfg, vault, service, config,
                      SimSettings(deadline_s=3600.0), simulate_fn=rate_simulator(mcfg, rp),
                      model_params=model_params)


def _translate_fn():
    """The message translator picked from the environment (see flybrain.translators)."""
    from flybrain import translators
    return translators.make_translator()


def _load_services():
    """(FlyService, LabService | None, lab_error | None) from the real files.

    A Lab that fails to initialise must not take chat down with it."""
    if not (WEIGHTS_NPZ.exists() and NEURON_INDEX.exists()):
        raise SystemExit(MISSING_MSG)
    from flybrain.channels import load_config
    from flybrain.models import SimSettings
    from flybrain.service import FlyService
    from flybrain.weights import load_weights

    weights = load_weights(WEIGHTS_NPZ, NEURON_INDEX)
    config = load_config(CHANNELS_YAML, weights.index_of)
    service = FlyService(weights, config, SimSettings(), translate_fn=_translate_fn())
    try:
        return service, _build_lab(weights, config, service), None
    except Exception as e:
        log.exception("Lab failed to initialise; chat continues without it")
        return service, None, str(e) or type(e).__name__


def create_app(service=None, lab=None, lab_error: str | None = None) -> FastAPI:
    if service is None:
        service, lab, lab_error = _load_services()
    app = FastAPI(title="Talk with a fruit fly")

    def memories_for(text: str) -> list:
        if lab is None:
            return []
        try:
            return lab.memories_for(text)
        except Exception:
            log.exception("memory lookup failed")
            return []

    @app.get("/api/channels")
    def channels():
        return [{"id": c.id, "label": c.label, "emoji": c.emoji, "example": c.example,
                 "note": c.note, "chip_intensity": c.chip_intensity} for c in service.config.channels.values()]

    @app.post("/api/talk")
    def talk(req: TalkRequest):
        try:
            out = service.talk(req.message)
        except Exception:
            log.exception("talk failed")
            return _internal_error()
        return {**out, "memories": memories_for(req.message)}

    @app.post("/api/stimulate")
    def stimulate(req: StimulateRequest):
        try:
            return {**service.stimulate([(c.id, c.intensity) for c in req.channels]), "memories": []}
        except Exception:
            log.exception("stimulate failed")
            return _internal_error()

    if lab is not None:
        _lab_routes(app, lab)
    elif lab_error is not None:
        @app.api_route("/api/lab/{rest:path}", methods=["GET", "POST"])
        def lab_unavailable(rest: str):
            raise HTTPException(503, f"Lab unavailable: {lab_error}")

    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


def _lab_routes(app: FastAPI, lab) -> None:
    from flybrain.protocol import ProtocolRequest, SameWordError

    @app.post("/api/lab/run")
    def lab_run(body: LabRunRequest):
        req = ProtocolRequest(body.preset, body.cs_plus, body.cs_minus, body.signal, body.mode,
                              body.pairings, body.extinction)
        try:
            req.validate()
            return {"job_id": lab.start(req, body.fly)}
        except SameWordError:
            raise HTTPException(409, "pick two different words")
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.get("/api/lab/jobs/{job_id}")
    def lab_job(job_id: str):
        try:
            return lab.job(job_id)
        except KeyError:
            raise HTTPException(404, "unknown job")

    @app.get("/api/lab/memory")
    def lab_memory():
        return lab.memory()

    @app.post("/api/lab/reset")
    def lab_reset():
        return {"archive": lab.reset()}

    @app.get("/api/lab/odor")
    def lab_odor(word: str):
        try:
            return lab.odor(word)
        except ValueError as e:
            raise HTTPException(422, str(e))

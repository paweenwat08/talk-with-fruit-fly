import base64
import binascii
import datetime
import logging
import os
import threading
import time
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_NPZ = PROJECT_ROOT / "data" / "processed" / "brain_weights.npz"
NEURON_INDEX = PROJECT_ROOT / "data" / "processed" / "neuron_index.parquet"
ANNOTATIONS_TSV = PROJECT_ROOT / "data" / "raw" / "flywire_annotations" / "Supplemental_file1_neuron_annotations.tsv"
BRAIN_MAP_BIN = PROJECT_ROOT / "data" / "processed" / "brain_map.bin"
STARTER_DIR = PROJECT_ROOT / "starter"  # the starter fly (scripts/build_starter_fly.py)
CHANNELS_YAML = PROJECT_ROOT / "config" / "channels.yaml"
MEMORY_YAML = PROJECT_ROOT / "config" / "memory.yaml"
FEELINGS_YAML = PROJECT_ROOT / "config" / "feelings.yaml"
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


Setting = Annotated[str, StringConstraints(strip_whitespace=True, max_length=300)]


class SettingsUpdate(BaseModel):
    """Only the fields sent are changed; null or "" deletes one (keys: "Remove key")."""
    model_config = ConfigDict(extra="forbid")

    translator: Literal["auto", "ollama", "local", "openai", "claude", "keyword", ""] | None = None
    ollama_host: Setting | None = None
    ollama_model: Setting | None = None
    local_base_url: Setting | None = None
    local_model: Setting | None = None
    openai_base_url: Setting | None = None
    openai_model: Setting | None = None
    openai_api_key: Setting | None = None
    anthropic_api_key: Setting | None = None

    @field_validator("ollama_host", "openai_base_url")
    @classmethod
    def _http_url(cls, v):
        if v and not v.lower().startswith(("http://", "https://")):
            raise ValueError("must start with http:// or https://")
        return v

    @field_validator("local_base_url")
    @classmethod
    def _local_url(cls, v):
        from flybrain.translators import local_app
        if v and not local_app.is_local(v):
            raise ValueError("must be an app on this computer (http://127.0.0.1:...)")
        return v


class TeachRequest(BaseModel):
    """Teach the fly one word of a chat message; the server works out signal and pairings."""
    model_config = ConfigDict(extra="forbid")

    word: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=30)]  # odor.MAX_LEN
    feeling: Literal["good", "bad"]
    percent: Annotated[int, Field(ge=0, le=100)]


class AnswerItemBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cue: Annotated[str, StringConstraints(max_length=60)]
    answer: Annotated[str, StringConstraints(max_length=60)]
    wrong: Annotated[list[Annotated[str, StringConstraints(max_length=60)]], Field(max_length=10)]


class ImportRequest(BaseModel):
    zip: str = Field(max_length=28_000_000)  # base64 of a .zip; ~20 MB of file


class AnswersTrainRequest(BaseModel):
    """Words are checked by flybrain.answers.parse_items, whose messages reach the page."""
    model_config = ConfigDict(extra="forbid")

    items: Annotated[list[AnswerItemBody], Field(max_length=20)]


class TranslatorTest(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)] =         "here's some sugar water"


def _internal_error() -> dict:
    return {"translation": {"channels": [], "unmapped": None, "source": None}, "reading": None,
            "sim_info": None, "citations": [], "notes": [], "error": "internal error", "memories": [],
            "answer": None, "activity": None}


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
    if vault.seed_from(STARTER_DIR):  # only ever into an empty vault
        log.info("empty vault: loaded the starter fly from %s", STARTER_DIR)
    model_params = {k: getattr(rp, k) for k in ("theta", "g_apl", "b_hz", "w0", "noise_sd", "kc_scale_hz")}
    return LabService(rate_base(mb, mcfg, rp.w0), mcfg, vault, service, config,
                      SimSettings(deadline_s=3600.0), simulate_fn=rate_simulator(mcfg, rp),
                      model_params=model_params, starter_dir=STARTER_DIR)


def _translate_fn():
    """The message translator: settings file over the environment, swappable at run time."""
    from flybrain import settings
    return settings.active_from_settings()


def _load_services():
    """(FlyService, LabService | None, lab_error | None) from the real files.

    A Lab that fails to initialise must not take chat down with it."""
    if not (WEIGHTS_NPZ.exists() and NEURON_INDEX.exists()):
        raise SystemExit(MISSING_MSG)
    from flybrain.channels import load_config
    from flybrain.feelings import load_feelings
    from flybrain.models import SimSettings
    from flybrain.service import FlyService
    from flybrain.weights import load_weights

    weights = load_weights(WEIGHTS_NPZ, NEURON_INDEX)
    config = load_config(CHANNELS_YAML, weights.index_of)
    config.feelings = load_feelings(FEELINGS_YAML, config.channels)
    translate = _translate_fn()
    translate.current()  # pick the translator at startup, as before (auto probes Ollama once)
    service = FlyService(weights, config, SimSettings(), translate_fn=translate)
    try:
        return service, _build_lab(weights, config, service), None
    except Exception as e:
        log.exception("Lab failed to initialise; chat continues without it")
        return service, None, str(e) or type(e).__name__


# Guest mode (FLYBRAIN_GUEST=1, scripts/run_guest.py): for sharing the app with a friend through a
# tunnel. Guests chat and run fresh-fly Lab experiments; they can't see or change settings, and
# can't change, export or replace this fly's memory. Simulations are capped per minute (one PC).
GUEST_BLOCKED = ("/api/settings", "/api/lab/reset", "/api/lab/starter", "/api/lab/import",
                 "/api/lab/export", "/api/lab/teach", "/api/lab/answers/train")
GUEST_LIMITED = ("/api/talk", "/api/stimulate", "/api/lab/run")
GUEST_PER_MINUTE = 12
GUEST_NO = "Not available in guest mode"


LAB_OFF = "The Lab is off on this server"


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def _guest_env() -> bool:
    return _env_flag("FLYBRAIN_GUEST")


def create_app(service=None, lab=None, lab_error: str | None = None, active=None,
               guest: bool | None = None, lab_page: bool | None = None) -> FastAPI:
    """`active`: the ActiveTranslator behind the settings panel (default: the service's own, else
    one built from the settings file). `guest`: guest mode (default: FLYBRAIN_GUEST).
    `lab_page`: False hides the Lab page and refuses every /api/lab route (default: on unless
    FLYBRAIN_NO_LAB), for a hosted server where one experiment would hold the CPU for minutes.
    Chat still uses the fly's trained answers and learned words."""
    from flybrain import settings
    guest = _guest_env() if guest is None else guest
    lab_page = (not _env_flag("FLYBRAIN_NO_LAB")) if lab_page is None else lab_page
    if service is None:
        service, lab, lab_error = _load_services()
    if active is None:
        active = getattr(service, "_translate", None)
        if not isinstance(active, settings.ActiveTranslator):
            active = settings.active_from_settings()
    app = FastAPI(title="Talk with a fruit fly")
    app.state.guest = guest

    @app.get("/api/mode")
    def mode():
        return {"guest": guest, "lab": lab_page}

    if not lab_page:
        @app.middleware("http")
        async def no_lab(request: Request, call_next):
            path = request.url.path
            if path.startswith("/api/lab"):
                return JSONResponse({"detail": LAB_OFF}, status_code=403)
            if path.rstrip("/").endswith("lab.html"):
                return RedirectResponse("/", status_code=302)
            return await call_next(request)

    if guest:
        recent: list = []  # times of recent guest simulations (one PC, one queue)
        recent_lock = threading.Lock()

        @app.middleware("http")
        async def guest_rules(request: Request, call_next):
            path = request.url.path
            if path.startswith(GUEST_BLOCKED):
                return JSONResponse({"detail": GUEST_NO}, status_code=403)
            if request.method == "POST" and path in GUEST_LIMITED:
                now = time.monotonic()
                with recent_lock:
                    recent[:] = [t for t in recent if now - t < 60]
                    if len(recent) >= GUEST_PER_MINUTE:
                        return JSONResponse({"detail": "Too many messages. Wait a minute, then try again."},
                                            status_code=429)
                    recent.append(now)
            return await call_next(request)
    else:
        _settings_routes(app, service, active)  # a guest server has no settings routes at all

    def memories_for(text: str) -> list:
        if lab is None:
            return []
        try:
            return lab.memories_for(text)
        except Exception:
            log.exception("memory lookup failed")
            return []

    def answer_for(text: str):
        if lab is None:
            return None
        try:
            return lab.answer_for(text)
        except Exception:
            log.exception("answer lookup failed")
            return None

    @app.get("/api/brain-map")
    def brain_map_positions():
        """Neuron positions for the brain map (flybrain.brain_map), built once from the annotations."""
        from fastapi.responses import FileResponse
        from flybrain import brain_map
        try:
            path = brain_map.ensure_positions(ANNOTATIONS_TSV, NEURON_INDEX, BRAIN_MAP_BIN)
        except FileNotFoundError:
            raise HTTPException(404, "Run scripts/build_brain_map.py after downloading the FlyWire annotations")
        return FileResponse(path, media_type="application/octet-stream", headers={"Cache-Control": "no-cache"})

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
        return {**out, "memories": memories_for(req.message), "answer": answer_for(req.message)}

    @app.post("/api/stimulate")
    def stimulate(req: StimulateRequest):
        try:
            return {**service.stimulate([(c.id, c.intensity) for c in req.channels]), "memories": [],
                    "answer": None}  # chips carry no words, so no trained cue
        except Exception:
            log.exception("stimulate failed")
            return _internal_error()

    if lab is not None:
        _lab_routes(app, lab)
    elif lab_error is not None:
        @app.api_route("/api/lab/{rest:path}", methods=["GET", "POST"])
        def lab_unavailable(rest: str):
            raise HTTPException(503, f"Lab unavailable: {lab_error}")

    app.mount("/", _RecheckedStatic(directory=WEB_DIR, html=True), name="web")
    return app


class _RecheckedStatic(StaticFiles):
    """Page files the browser must re-check on every load (cheap: unchanged files answer 304),
    so an update never mixes new HTML with an old cached script."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def _lab_routes(app: FastAPI, lab) -> None:
    from flybrain.protocol import ProtocolRequest, SameWordError

    @app.post("/api/lab/run", dependencies=[Depends(_same_origin)])
    def lab_run(body: LabRunRequest, request: Request):
        if request.app.state.guest and body.fly == "memory":
            raise HTTPException(403, GUEST_NO)
        req = ProtocolRequest(body.preset, body.cs_plus, body.cs_minus, body.signal, body.mode,
                              body.pairings, body.extinction)
        try:
            req.validate()
            return {"job_id": lab.start(req, body.fly)}
        except SameWordError:
            raise HTTPException(409, "pick two different words")
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.post("/api/lab/teach", dependencies=[Depends(_same_origin)])
    def lab_teach(body: TeachRequest):
        """A Good/Bad feeling from chat teaches the fly its word, saved to the fly's memory."""
        from flybrain import feelings
        teach = feelings.teaching(body.feeling, body.percent)
        if teach is None:
            raise HTTPException(422, "this feeling is too weak to teach")
        req = ProtocolRequest("custom", body.word, None, teach["signal"], "optogenetic",
                              teach["pairings"], 0)
        try:
            return {"job_id": lab.start(req, "memory")}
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

    @app.post("/api/lab/reset", dependencies=[Depends(_same_origin)])
    def lab_reset():
        return {"archive": lab.reset()}

    @app.post("/api/lab/starter", dependencies=[Depends(_same_origin)])
    def lab_starter():
        try:
            return {"archive": lab.start_from_starter()}
        except FileNotFoundError:
            raise HTTPException(404, "The starter fly isn't in this copy of the project")

    @app.get("/api/lab/export")
    def lab_export():
        name = f"fly-memory-{datetime.date.today().isoformat()}.zip"
        return Response(lab.export_zip(), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @app.post("/api/lab/import", dependencies=[Depends(_same_origin)])
    def lab_import(body: ImportRequest):
        try:
            data = base64.b64decode(body.zip, validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(422, "This isn't a fly memory file.")
        try:
            return {"archive": lab.import_zip(data)}
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.post("/api/lab/answers/train", dependencies=[Depends(_same_origin)])
    def lab_answers_train(body: AnswersTrainRequest):
        try:
            return {"job_id": lab.start_answers([i.model_dump() for i in body.items])}
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.get("/api/lab/answers")
    def lab_answers():
        return lab.answers()

    @app.get("/api/lab/odor")
    def lab_odor(word: str):
        try:
            return lab.odor(word)
        except ValueError as e:
            raise HTTPException(422, str(e))


def _same_origin(request: Request) -> None:
    """Refuse settings changes another website could send from the person's browser: the body must
    be declared JSON (a cross-site JSON request needs a CORS preflight, which this app never grants)
    and an Origin, when sent, must be this server's own."""
    content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type != "application/json":
        raise HTTPException(415, "send JSON (Content-Type: application/json)")
    origin = request.headers.get("origin")
    if origin and urlparse(origin).netloc != request.headers.get("host", ""):
        raise HTTPException(403, "settings can only be changed from this app's own page")


def _settings_routes(app: FastAPI, service, active) -> None:
    """The settings panel. Meant for local use (uvicorn binds 127.0.0.1 by default); API keys go
    into the settings file and are never sent back."""
    import time

    from flybrain import feelings, settings
    from flybrain.stimulus import apply_floors
    from flybrain.translators import local_app, ollama

    presets = [{"name": n, "url": u} for n, u in local_app.PRESETS]

    def view() -> dict:
        saved = settings.load_settings(active.path) if active.path else {}
        return {**settings.public_view(saved, active.base_env), "local_presets": presets,
                "active": active.label}

    @app.get("/api/settings")
    def get_settings():
        return view()

    @app.post("/api/settings", dependencies=[Depends(_same_origin)])
    def post_settings(body: SettingsUpdate):
        if active.path is None:
            raise HTTPException(409, "settings are not saved to a file in this app")
        updates = body.model_dump(exclude_unset=True)

        def change():
            # a saved key belongs to the API it was entered for: a new base URL drops it
            if "openai_base_url" in updates and "openai_api_key" not in updates:
                old = settings.merged_env(settings.load_settings(active.path), active.base_env)
                if (updates["openai_base_url"] or "") != old.get("FLYBRAIN_OPENAI_BASE_URL", ""):
                    updates["openai_api_key"] = None
            settings.save_settings(active.path, updates)
        active.apply(change)
        log.info("settings saved; message translator is now %s", active.label)
        return view()

    @app.get("/api/settings/ollama-models")
    def ollama_models():
        reachable, models = ollama.list_models(active.env(), transport=active.transport, timeout=2.0)
        return {"reachable": reachable, "models": models}

    @app.get("/api/settings/local-models")
    def local_models(base_url: str | None = None):
        """Models of the app at `base_url`; without one, the saved app or the first preset running."""
        if base_url:
            if not local_app.is_local(base_url) or len(base_url) > 300:
                raise HTTPException(422, "base_url must be an app on this computer")
            reachable, models = local_app.list_models(base_url, transport=active.transport)
            return {"reachable": reachable, "models": models, "base_url": base_url}
        env = active.env()
        hit = local_app.find(env, transport=active.transport)
        if hit is None:
            return {"reachable": False, "models": [], "base_url": env.get("FLYBRAIN_LOCAL_BASE_URL") or None}
        return {"reachable": True, "models": hit[1], "base_url": hit[0]}

    @app.post("/api/settings/test", dependencies=[Depends(_same_origin)])
    def test_translator(body: TranslatorTest | None = None):
        text = (body or TranslatorTest()).text
        start = time.perf_counter()
        plan = apply_floors(active(text, service.config), service.config)  # as chat would send it
        return {"source": plan.source,
                "channels": [{"id": c, "intensity": i} for c, i in plan.channels],
                "feelings": feelings.describe(plan, service.config),
                "unmapped": plan.unmapped, "seconds": round(time.perf_counter() - start, 2)}

"""API FastAPI de scoring crédit. Documentation interactive : ``/docs``."""

import json
import logging
import math
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from starlette.background import BackgroundTask

from credit_scoring.api.config import Settings
from credit_scoring.api.model import ScoringModel
from credit_scoring.api.preprocessing import build_row
from credit_scoring.api.schemas import DemandeCredit, Prediction, Sante
from credit_scoring.api.storage import Storage

logger = logging.getLogger("credit_scoring.api")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
LOGGED_PATH = "/predict"
COMMIT_FILE = Path(__file__).with_name("COMMIT")  # écrit par la CI au moment du déploiement
# Champs personnels : écrits dans la base (accès restreint), jamais dans les journaux texte
PRIVATE_FIELDS = {"request", "features", "client_id"}


def _configure_logging() -> None:
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False


def _log_json(event: str, level: int = logging.INFO, **fields) -> None:
    logger.log(level, json.dumps({"event": event, **fields}, ensure_ascii=False, default=str))


def _persist(storage: Storage | None, record: dict) -> None:
    """Exécuté après l'envoi de la réponse : une panne de la base ne bloque pas le client."""
    _log_json("prediction", **{k: v for k, v in record.items() if k not in PRIVATE_FIELDS})
    if storage is None:
        return
    try:
        storage.log(record)
    except Exception as exc:
        _log_json("log_storage_error", logging.ERROR, request_id=record["request_id"], error=type(exc).__name__)


def check_api_key(request: Request, key: str | None = Security(api_key_header)) -> None:
    expected = request.app.state.settings.api_key
    if expected is None:  # possible uniquement en dev/test (voir Settings)
        return
    if key is None or not secrets.compare_digest(key.encode(), expected.get_secret_value().encode()):
        raise HTTPException(401, "Clé d'API absente ou invalide (en-tête X-API-Key)")


def create_app(settings: Settings | None = None, storage: Storage | None = None) -> FastAPI:
    settings = settings or Settings()
    _configure_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Une seule fois, au démarrage : le modèle est ensuite réutilisé par toutes les requêtes
        app.state.model = ScoringModel.load(settings.model_dir)
        app.state.commit = COMMIT_FILE.read_text().strip() if COMMIT_FILE.exists() else "local"
        app.state.storage = storage
        if storage is None and settings.database_url:
            app.state.storage = Storage(settings.database_url.get_secret_value(), settings.db_timeout_s)
        if app.state.storage:
            app.state.storage.open()
        _log_json("startup", model_version=app.state.model.version, storage=app.state.storage is not None)
        yield
        if app.state.storage:
            app.state.storage.close()

    app = FastAPI(
        title="Prêt à dépenser : scoring crédit",
        description="Probabilité de défaut d'un client et décision d'octroi, au seuil optimisé sur le coût métier.",
        version="0.3.0",
        lifespan=lifespan,
    )
    app.state.settings = settings

    @app.middleware("http")
    async def record_call(request: Request, call_next):
        if request.url.path != LOGGED_PATH:
            return await call_next(request)
        start = time.perf_counter()
        request.state.record = record = {"request_id": str(uuid.uuid4())}
        try:
            response = await call_next(request)
        except Exception as exc:  # erreur imprévue : réponse propre pour le client, détail dans les journaux
            logger.exception("erreur interne %s", record["request_id"])
            record["error"] = type(exc).__name__
            response = JSONResponse({"detail": "Erreur interne", "request_id": record["request_id"]}, 500)
        record |= {"status_code": response.status_code, "latency_ms": (time.perf_counter() - start) * 1000}
        response.headers["X-Request-ID"] = record["request_id"]
        response.background = BackgroundTask(_persist, request.app.state.storage, dict(record))
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        # Les valeurs reçues ne sont ni renvoyées ni enregistrées : elles peuvent être personnelles
        errors = [
            {"champ": ".".join(str(p) for p in e["loc"] if p != "body") or "demande", "message": e["msg"]}
            for e in exc.errors()
        ]
        if hasattr(request.state, "record"):
            request.state.record["error"] = "validation : " + ", ".join(sorted({e["champ"] for e in errors}))[:300]
        return JSONResponse({"detail": errors}, 422)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        if hasattr(request.state, "record"):
            request.state.record["error"] = str(exc.detail)
        return JSONResponse({"detail": exc.detail}, exc.status_code, headers=exc.headers)

    @app.post(LOGGED_PATH, response_model=Prediction, dependencies=[Depends(check_api_key)], tags=["scoring"])
    def predict(demande: DemandeCredit, request: Request) -> Prediction:
        """Calcule le score d'un client. Avec un `client_id` connu, son historique de crédit est pris en compte."""
        model: ScoringModel = request.app.state.model
        store: Storage | None = request.app.state.storage
        record = request.state.record
        record |= {"client_id": demande.client_id, "request": demande.model_dump(exclude={"client_id"})}

        history = None
        if demande.client_id is not None:
            if store is None:
                raise HTTPException(503, "Historique client indisponible : aucune base configurée")
            try:
                history = store.client_history(demande.client_id)
            except Exception as exc:
                # Ne pas noter en silence un client connu sans son historique : le score serait différent
                _log_json("history_error", logging.ERROR, request_id=record["request_id"], error=type(exc).__name__)
                raise HTTPException(503, "Historique client momentanément indisponible, réessayez") from exc

        row = build_row(demande, history, model.features)
        start = time.perf_counter()
        proba = model.predict_proba(row)
        inference_ms = (time.perf_counter() - start) * 1000
        decision = model.decision(proba)
        values = dict(zip(model.features, row[0].tolist(), strict=True))
        monitored = {k: values[k] for k in model.monitored_features}
        record |= {
            "has_history": history is not None,
            "features": {k: None if math.isnan(v) else v for k, v in monitored.items()},
            "score": proba,
            "decision": decision,
            "threshold": model.threshold,
            "model_version": model.version,
            "inference_ms": inference_ms,
        }
        return Prediction(
            request_id=record["request_id"],
            client_id=demande.client_id,
            probabilite_defaut=round(proba, 4),
            decision=decision,
            seuil=model.threshold,
            historique_utilise=history is not None,
            version_modele=model.version,
        )

    @app.get("/health", response_model=Sante, tags=["supervision"])
    def health(request: Request) -> Sante:
        """L'API est prête si elle répond : le modèle est chargé avant l'ouverture du service."""
        database = "non configurée"
        if request.app.state.storage:
            try:
                request.app.state.storage.ping()
                database = "ok"
            except Exception:
                database = "indisponible"
        state = request.app.state
        return Sante(statut="ok", commit=state.commit, version_modele=state.model.version, base_de_donnees=database)

    return app

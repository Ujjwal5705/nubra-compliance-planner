"""HTTP service. Every error, ours or FastAPI's, uses {"error": {"type", "message"}}."""

import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from app.errors import PlannerError, ServiceUnavailable
from app.pipeline.orchestrator import Planner
from app.schemas import PlanRequest, PlanResponse
from app.settings import load_settings

log = logging.getLogger("planner")


def error(status: int, type_: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"type": type_, "message": message}})


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    # The service starts even with bad config, so /health answers and /v1/plan can say what is wrong.
    app.state.planner, app.state.startup_error = None, None
    try:
        app.state.planner = Planner.from_settings(load_settings())
    except PlannerError as e:
        app.state.startup_error = e
        log.error("startup: %s", e)
    yield
    if app.state.planner:
        await app.state.planner.gateway.aclose()


app = FastAPI(title="Compliance Planner", lifespan=lifespan)


@app.get("/health")
async def health(request: Request):
    err = request.app.state.startup_error
    return {"status": "degraded" if err else "ok", "detail": str(err) if err else None}


@app.post("/v1/plan", response_model=PlanResponse)
async def plan(body: PlanRequest, request: Request):
    planner: Planner | None = request.app.state.planner
    if planner is None:
        raise request.app.state.startup_error or ServiceUnavailable("Service is not ready")
    result = await planner.run(body.scenario, body.max_cost_usd)
    debug = result.pop("_debug")
    steps = [(c["step"], c["model"], c.get("latency_ms"), c["ok"]) for c in debug["calls"]]
    log.info("request %s cost=%.5f latency=%dms calls=%s verify=%s", debug["request_id"], result["usage"]["cost_usd"],
             result["usage"]["latency_ms"], steps, debug["verify"])
    return result


@app.exception_handler(PlannerError)
async def planner_error(_: Request, e: PlannerError):
    return error(e.status, e.type, str(e))


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, e: RequestValidationError):
    msg = "; ".join(f"{'.'.join(str(p) for p in err['loc'][1:]) or 'body'}: {err['msg']}" for err in e.errors())
    return error(422, "invalid_request", msg)


@app.exception_handler(HTTPException)
async def http_error(_: Request, e: HTTPException):
    return error(e.status_code, "invalid_request" if e.status_code < 500 else "internal_error", str(e.detail))


@app.exception_handler(Exception)
async def unexpected(_: Request, e: Exception):
    log.exception("unexpected error")
    return error(500, "internal_error", "Unexpected server error. See server logs.")

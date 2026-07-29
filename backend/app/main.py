"""SignVox FastAPI application entrypoint.

Run with:
    uvicorn app.main:app --reload --port 8000
"""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.utils.exceptions import SignVoxError
from app.utils.logger import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title="SignVox API",
    description="Indian Sign Language recognition backend: landmarks -> gesture text.",
    version="1.0.0",
)

# Allow the Vite dev server (and any configured frontend origin) to call the API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(SignVoxError)
async def signvox_error_handler(request: Request, exc: SignVoxError) -> JSONResponse:
    """Fallback handler for any SignVoxError not already caught in routes."""
    logger.error("Unhandled SignVoxError on %s: %s", request.url.path, exc)
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def generic_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all so unexpected errors return JSON instead of leaking tracebacks."""
    logger.exception("Unhandled exception on %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


app.include_router(router)

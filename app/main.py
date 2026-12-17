import traceback
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from app.core.models import Base
from app.api.routes import router, engine

@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    yield

app = FastAPI(title="Personalized Learning Assistant API", version="2.0", lifespan=lifespan)
app.include_router(router)

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"error_type": type(exc).__name__, "detail": str(exc), "trace": traceback.format_exc().splitlines()[-3:]}
    )

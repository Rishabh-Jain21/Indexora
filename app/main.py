import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes.conversation_messages import (
    router as conversation_messages_router,
)
from app.api.routes.conversations import router as conversations_router
from app.api.routes.documents import router as documents_router
from app.core.config import settings
from app.core.exceptions import AppException
from app.core.logging_config import setup_logging
from app.db.database import check_database_health, create_tables, engine
from app.db.vector_database import VectorDatabase
from app.services.conversation_manager import ConversationManager
from app.services.gemini_provider import GeminiProvider
from app.services.local_embedding_provider import LocalEmbeddingProvider
from app.web.routes.pages import router as web_router
from app.web.templating import static_dir, templates

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    # Setup logging
    setup_logging()

    # Application startup
    await create_tables()
    app.state.embedding_provider = await asyncio.to_thread(LocalEmbeddingProvider)
    app.state.vector_database = await asyncio.to_thread(VectorDatabase)

    app.state.llm_provider = None

    if settings.gemini_api_key:
        app.state.llm_provider = GeminiProvider(
            api_key=settings.gemini_api_key.get_secret_value(),
            model_name=settings.gemini_model,
        )
    app.state.conversation_manager = ConversationManager()
    yield

    # Application shutdown
    if app.state.llm_provider:
        await app.state.llm_provider.close()

    await engine.dispose()


app = FastAPI(
    title=settings.app_name,
    lifespan=lifespan,
)

app.mount(
    "/static",
    StaticFiles(directory=str(static_dir)),
    name="static",
)


@app.exception_handler(404)
async def not_found_handler(request: Request, exc: HTTPException):
    if request.url.path.startswith("/api/"):
        return JSONResponse(
            status_code=404,
            content={"detail": exc.detail},
        )

    return templates.TemplateResponse(
        request=request,
        name="404.html",
        context={},
        status_code=404,
    )


@app.exception_handler(AppException)
async def app_exception_handler(
    request: Request,
    exc: AppException,
) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.message},
    )


@app.exception_handler(Exception)
async def unexpected_exception_handler(
    request: Request,
    exc: Exception,
):
    logger.exception(
        "Unhandled exception while processing %s %s",
        request.method,
        request.url.path,
    )

    if request.url.path.startswith("/api/"):
        return JSONResponse(
            status_code=500,
            content={"detail": "An unexpected error occurred."},
        )

    return templates.TemplateResponse(
        request=request,
        name="500.html",
        context={"disable_nav_highlight": True},
        status_code=500,
    )


app.include_router(web_router)


app.include_router(
    documents_router,
    prefix="/api/v1",
)

app.include_router(
    conversations_router,
    prefix="/api/v1",
)

app.include_router(
    conversation_messages_router,
    prefix="/api/v1",
)


@app.get("/health")
async def health_check():
    # 1. Database
    database_healthy = await check_database_health()

    # 2. Vector database (synchronous operation)
    vector_db_healthy = await asyncio.to_thread(app.state.vector_database.check_health)

    # 3. Embedding provider
    embedding_healthy = app.state.embedding_provider.check_health()

    # 4. LLM provider (optional)
    llm_healthy = app.state.llm_provider is not None

    # Determine overall application health
    core_components_healthy = all(
        [
            database_healthy,
            vector_db_healthy,
            embedding_healthy,
        ]
    )

    if not core_components_healthy:
        overall_status = "unhealthy"
    elif not llm_healthy:
        overall_status = "degraded"
    else:
        overall_status = "healthy"

    return {
        "status": overall_status,
        "components": {
            "database": "healthy" if database_healthy else "unhealthy",
            "vector_database": "healthy" if vector_db_healthy else "unhealthy",
            "embedding_provider": "healthy" if embedding_healthy else "unhealthy",
            "llm": "configured" if llm_healthy else "not_configured",
        },
    }

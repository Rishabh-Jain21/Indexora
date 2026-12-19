from typing import Annotated

from fastapi import APIRouter, Depends, File, Request, UploadFile
from fastapi.responses import HTMLResponse

from app.core.exceptions import AppException
from app.dependencies import get_document_service
from app.services.document_service import DocumentService
from app.web.templating import templates

router = APIRouter(include_in_schema=False)


@router.get("/", response_class=HTMLResponse)
async def dashboard(
    request: Request,
    document_service: Annotated[
        DocumentService,
        Depends(get_document_service),
    ],
):
    summary = await document_service.get_document_summary()

    recent_documents = await document_service.list_documents(
        offset=0,
        limit=5,
    )

    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "summary": summary,
            "recent_documents": recent_documents,
        },
    )


@router.get("/documents", response_class=HTMLResponse)
async def documents_page(
    request: Request,
    document_service: Annotated[
        DocumentService,
        Depends(get_document_service),
    ],
):
    documents = await document_service.list_documents(
        offset=0,
        limit=100,
    )

    return templates.TemplateResponse(
        request=request,
        name="documents.html",
        context={"documents": documents},
    )


@router.post("/documents/upload", response_class=HTMLResponse)
async def upload_document(
    request: Request,
    file: Annotated[UploadFile, File()],
    document_service: Annotated[
        DocumentService,
        Depends(get_document_service),
    ],
):
    message = None
    error = None

    try:
        await document_service.upload_document(file)
        message = "Document uploaded successfully. You can now process it."

    except AppException as exc:
        error = exc.message

    documents = await document_service.list_documents(
        offset=0,
        limit=100,
    )

    return templates.TemplateResponse(
        request=request,
        name="partials/document_list.html",
        context={
            "documents": documents,
            "message": message,
            "error": error,
        },
    )


@router.post(
    "/documents/{document_id}/process",
    response_class=HTMLResponse,
)
async def process_document(
    request: Request,
    document_id: str,
    document_service: Annotated[
        DocumentService,
        Depends(get_document_service),
    ],
):
    message = None
    error = None

    try:
        await document_service.process_document(document_id)
        message = "Document processed successfully."

    except AppException as exc:
        error = exc.message

    documents = await document_service.list_documents(
        offset=0,
        limit=100,
    )

    return templates.TemplateResponse(
        request=request,
        name="partials/document_list.html",
        context={
            "documents": documents,
            "message": message,
            "error": error,
        },
    )


@router.delete(
    "/documents/{document_id}",
    response_class=HTMLResponse,
)
async def delete_document(
    request: Request,
    document_id: str,
    document_service: Annotated[
        DocumentService,
        Depends(get_document_service),
    ],
):
    message = None
    error = None

    try:
        document = await document_service.get_document(document_id)
        await document_service.delete_document(document)
        message = "Document deleted successfully."

    except AppException as exc:
        error = exc.message

    documents = await document_service.list_documents(
        offset=0,
        limit=100,
    )

    return templates.TemplateResponse(
        request=request,
        name="partials/document_list.html",
        context={
            "documents": documents,
            "message": message,
            "error": error,
        },
    )


@router.get("/ask", response_class=HTMLResponse)
async def qa_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="qa.html",
    )

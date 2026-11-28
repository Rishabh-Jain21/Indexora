from typing import Annotated

from fastapi import APIRouter, Depends, File, Query, Response, UploadFile, status

from app.dependencies import get_document_service
from app.schemas.document import (
    DocumentAnswerResponse,
    DocumentResponse,
    DocumentSearchRequest,
    DocumentSearchResponse,
)
from app.services.document_service import DocumentService

router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)


@router.get("/", response_model=list[DocumentResponse])
async def list_documents(
    service: Annotated[DocumentService, Depends(get_document_service)],
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
):
    return await service.list_documents(
        offset=offset,
        limit=limit,
    )


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: str,
    service: Annotated[DocumentService, Depends(get_document_service)],
):
    return await service.get_document(document_id)


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: Annotated[UploadFile, File()],
    service: Annotated[DocumentService, Depends(get_document_service)],
):
    return await service.upload_document(file)


@router.post(
    "/{document_id}/process",
    response_model=DocumentResponse,
)
async def process_document(
    document_id: str,
    service: Annotated[DocumentService, Depends(get_document_service)],
):

    return await service.process_document(document_id)


@router.post("/search", response_model=DocumentSearchResponse)
async def search_documents(
    payload: DocumentSearchRequest,
    service: Annotated[DocumentService, Depends(get_document_service)],
):
    results = await service.search_documents(
        payload.question,
        payload.n_results,
    )

    return {"results": results}


@router.post("/ask", response_model=DocumentAnswerResponse)
async def ask_question(
    payload: DocumentSearchRequest,
    service: Annotated[DocumentService, Depends(get_document_service)],
):
    return await service.answer_question(
        question=payload.question,
        n_results=payload.n_results,
    )


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_document(
    document_id: str,
    service: Annotated[DocumentService, Depends(get_document_service)],
) -> Response:
    document = await service.get_document(document_id)
    await service.delete_document(document)

    return Response(status_code=status.HTTP_204_NO_CONTENT)

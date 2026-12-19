import json
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.dependencies import get_conversation_service
from app.schemas.conversation import ConversationMessageRequest
from app.services.conversation_service import ConversationService

router = APIRouter(
    prefix="/conversations",
    tags=["Conversation Messages"],
)


@router.post(
    "/{conversation_id}/stream",
    response_class=StreamingResponse,
)
async def stream_conversation_response(
    conversation_id: UUID,
    service: Annotated[
        ConversationService,
        Depends(get_conversation_service),
    ],
    payload: ConversationMessageRequest | None = None,
):
    stream = await service.stream_response(
        conversation_id,
        question=payload.question if payload else None,
    )

    async def event_generator():

        async for event in stream:
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )

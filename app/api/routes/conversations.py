from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status

from app.dependencies import get_conversation_manager
from app.schemas.conversation import (
    Conversation,
    ConversationCreateRequest,
    Message,
)
from app.services.conversation_manager import ConversationManager

router = APIRouter(prefix="/conversations", tags=["Conversations"])


@router.post(
    "",
    response_model=Conversation,
    status_code=status.HTTP_201_CREATED,
)
async def create_conversation(
    payload: ConversationCreateRequest,
    manager: Annotated[
        ConversationManager,
        Depends(get_conversation_manager),
    ],
) -> Conversation:
    conversation = manager.create_conversation(payload.first_message)

    manager.add_message(
        conversation.id,
        Message(
            role="user",
            content=payload.first_message,
        ),
    )

    return conversation


@router.get(
    "",
    response_model=list[Conversation],
)
async def list_conversations(
    manager: Annotated[
        ConversationManager,
        Depends(get_conversation_manager),
    ],
) -> list[Conversation]:
    return manager.list_conversations()


@router.get(
    "/{conversation_id}",
    response_model=Conversation,
)
async def get_conversation(
    conversation_id: UUID,
    manager: Annotated[
        ConversationManager,
        Depends(get_conversation_manager),
    ],
) -> Conversation:
    conversation = manager.get_conversation(conversation_id)

    if conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )

    return conversation


@router.delete(
    "/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_conversation(
    conversation_id: UUID,
    manager: Annotated[
        ConversationManager,
        Depends(get_conversation_manager),
    ],
) -> None:
    deleted = manager.delete_conversation(conversation_id)

    if deleted:
        return

    conversation = manager.get_conversation(conversation_id)

    if conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )

    raise HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail="Cannot delete a conversation while it is processing.",
    )

from datetime import UTC, datetime
from uuid import UUID

import pytest

from app.schemas.conversation import Message
from app.services.conversation_manager import ConversationManager


@pytest.fixture
def conversation_manager() -> ConversationManager:
    return ConversationManager()


def test_create_conversation(conversation_manager):
    conversation = conversation_manager.create_conversation("What is FastAPI?")

    assert isinstance(conversation.id, UUID)
    assert conversation.title == "What is FastAPI?"
    assert conversation.messages == []


def test_get_conversation(conversation_manager):
    created = conversation_manager.create_conversation("What is FastAPI?")

    retrieved = conversation_manager.get_conversation(created.id)

    assert retrieved == created


def test_get_nonexistent_conversation(conversation_manager):
    conversation = conversation_manager.get_conversation(UUID(int=0))

    assert conversation is None


def test_list_conversations(conversation_manager):
    first = conversation_manager.create_conversation("First conversation")
    second = conversation_manager.create_conversation("Second conversation")

    message = Message(
        role="user",
        content="A follow-up question",
        created_at=datetime.now(UTC),
    )
    conversation_manager.add_message(first.id, message)

    conversations = conversation_manager.list_conversations()

    assert conversations[0].id == first.id
    assert conversations[1].id == second.id


def test_delete_conversation(conversation_manager):
    conversation = conversation_manager.create_conversation("What is FastAPI?")

    result = conversation_manager.delete_conversation(conversation.id)

    assert result is True
    assert conversation_manager.get_conversation(conversation.id) is None


def test_delete_nonexistent_conversation(conversation_manager):
    result = conversation_manager.delete_conversation(UUID(int=0))

    assert result is False


def test_add_message(conversation_manager):
    conversation = conversation_manager.create_conversation("What is FastAPI?")

    message = Message(
        role="user",
        content="Explain dependency injection.",
    )

    updated = conversation_manager.add_message(conversation.id, message)

    assert len(updated.messages) == 1
    assert updated.messages[0].content == "Explain dependency injection."


def test_add_message_to_nonexistent_conversation(conversation_manager):
    message = Message(role="user", content="Hello")

    with pytest.raises(ValueError, match="Conversation not found"):
        conversation_manager.add_message(UUID(int=0), message)


def test_generate_title_normalizes_whitespace(conversation_manager):
    conversation = conversation_manager.create_conversation("  What   is   FastAPI?  ")

    assert conversation.title == "What is FastAPI?"


def test_generate_title_truncates_long_messages(conversation_manager):
    question = "What is FastAPI and how does it compare with Flask in production?"

    conversation = conversation_manager.create_conversation(question)

    assert len(conversation.title) == 50
    assert conversation.title.endswith("...")


def test_start_processing(conversation_manager):
    conversation = conversation_manager.create_conversation("What is FastAPI?")

    result = conversation_manager.start_processing(conversation.id)

    assert result is True


def test_start_processing_when_already_active(conversation_manager):
    conversation = conversation_manager.create_conversation("What is FastAPI?")

    first_result = conversation_manager.start_processing(conversation.id)
    second_result = conversation_manager.start_processing(conversation.id)

    assert first_result is True
    assert second_result is False


def test_start_processing_for_nonexistent_conversation(conversation_manager):
    result = conversation_manager.start_processing(UUID(int=0))

    assert result is False


def test_finish_processing(conversation_manager):
    conversation = conversation_manager.create_conversation("What is FastAPI?")

    conversation_manager.start_processing(conversation.id)
    conversation_manager.finish_processing(conversation.id)

    result = conversation_manager.start_processing(conversation.id)

    assert result is True


def test_finish_processing_when_not_active(conversation_manager):
    conversation = conversation_manager.create_conversation("What is FastAPI?")

    # Should not raise an exception.
    conversation_manager.finish_processing(conversation.id)


def test_delete_active_conversation(conversation_manager):
    conversation = conversation_manager.create_conversation("What is FastAPI?")

    conversation_manager.start_processing(conversation.id)

    result = conversation_manager.delete_conversation(conversation.id)

    assert result is False
    assert conversation_manager.get_conversation(conversation.id) is not None


def test_add_message_updates_conversation_timestamp(conversation_manager):
    conversation = conversation_manager.create_conversation("What is FastAPI?")

    message = Message(
        role="user",
        content="Explain dependency injection.",
        created_at=datetime.now(UTC),
    )

    conversation_manager.add_message(conversation.id, message)

    assert conversation.updated_at == message.created_at

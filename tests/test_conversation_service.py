from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import pytest

from app.core.exceptions import (
    ConversationAlreadyProcessingError,
    ConversationNotFoundError,
    LLMUnavailableError,
)
from app.schemas.conversation import Message
from app.services.conversation_manager import ConversationManager
from app.services.conversation_service import ConversationService


@pytest.fixture
def conversation_manager():
    return ConversationManager()


@pytest.fixture
def embedding_provider():
    provider = MagicMock()
    provider.embed = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    return provider


@pytest.fixture
def vector_repository():
    repository = MagicMock()
    repository.search_chunks.return_value = []
    return repository


@pytest.fixture
def llm_provider():
    provider = MagicMock()
    provider.rewrite_question = AsyncMock(return_value="Rewritten question")

    stream_calls = []

    async def mock_stream_answer(
        question: str,
        context: str,
        conversation_history: list[Message],
    ) -> AsyncIterator[str]:
        stream_calls.append(
            {
                "question": question,
                "context": context,
                "conversation_history": conversation_history,
            }
        )

        yield "This is "
        yield "the answer."

    provider.stream_answer.side_effect = mock_stream_answer
    provider.stream_calls = stream_calls

    return provider


@pytest.fixture
def conversation_service(
    conversation_manager,
    embedding_provider,
    vector_repository,
    llm_provider,
):
    return ConversationService(
        conversation_manager,
        embedding_provider,
        vector_repository,
        llm_provider,
    )


@pytest.fixture
def sample_chunks():
    return [
        {
            "text": "FastAPI is a modern Python web framework.",
            "metadata": {
                "filename": "fastapi.pdf",
                "page_number": 2,
                "chunk_index": 0,
            },
            "distance": 0.25,
        },
        {
            "text": "FastAPI supports asynchronous endpoints.",
            "metadata": {
                "filename": "fastapi.pdf",
                "page_number": 3,
                "chunk_index": 1,
            },
            "distance": 0.35,
        },
    ]


# --------------------------------------------------
# _build_context tests
# --------------------------------------------------


def test_build_context_with_chunks(sample_chunks):
    context, sources = ConversationService._build_context(sample_chunks)

    assert "FastAPI is a modern Python web framework." in context
    assert "FastAPI supports asynchronous endpoints." in context

    assert len(sources) == 2
    assert sources[0]["filename"] == "fastapi.pdf"
    assert sources[0]["page_number"] == 2
    assert sources[0]["source_id"] == 1
    assert sources[1]["source_id"] == 2


def test_build_context_with_no_chunks():
    context, sources = ConversationService._build_context([])

    assert context == ""
    assert sources == []


# --------------------------------------------------
# _get_retrieval_query tests
# --------------------------------------------------


@pytest.mark.asyncio
async def test_retrieval_query_without_history(
    conversation_service,
    llm_provider,
):
    question = "What is FastAPI?"

    result = await conversation_service._get_retrieval_query(
        question,
        [],
    )

    assert result == question
    llm_provider.rewrite_question.assert_not_called()


@pytest.mark.asyncio
async def test_retrieval_query_with_history(
    conversation_service,
    llm_provider,
):
    history = [
        Message(role="user", content="What is FastAPI?"),
        Message(role="assistant", content="It is a Python web framework."),
    ]

    result = await conversation_service._get_retrieval_query(
        "What are its advantages?",
        history,
    )

    assert result == "Rewritten question"

    llm_provider.rewrite_question.assert_awaited_once_with(
        question="What are its advantages?",
        conversation_history=history,
    )


@pytest.mark.asyncio
async def test_retrieval_query_with_history_and_no_llm(
    conversation_manager,
    embedding_provider,
    vector_repository,
):
    service = ConversationService(
        conversation_manager,
        embedding_provider,
        vector_repository,
        None,
    )

    history = [
        Message(role="user", content="What is FastAPI?"),
    ]

    with pytest.raises(LLMUnavailableError):
        await service._get_retrieval_query(
            "What are its advantages?",
            history,
        )


# --------------------------------------------------
# _retrieve_chunks tests
# --------------------------------------------------


@pytest.mark.asyncio
async def test_retrieve_chunks(
    conversation_service,
    embedding_provider,
    vector_repository,
    sample_chunks,
):
    vector_repository.search_chunks.return_value = sample_chunks

    result = await conversation_service._retrieve_chunks(
        "What is FastAPI?",
        n_results=3,
    )

    embedding_provider.embed.assert_awaited_once_with(["What is FastAPI?"])

    vector_repository.search_chunks.assert_called_once_with(
        [0.1, 0.2, 0.3],
        3,
    )

    assert result == sample_chunks


# --------------------------------------------------
# prepare_response tests
# --------------------------------------------------


@pytest.mark.asyncio
async def test_prepare_response(
    conversation_service,
    vector_repository,
    sample_chunks,
):
    vector_repository.search_chunks.return_value = sample_chunks

    context, sources = await conversation_service.prepare_response(
        question="What is FastAPI?",
        conversation_history=[],
        n_results=5,
    )

    assert "FastAPI is a modern Python web framework." in context
    assert len(sources) == 2
    assert sources[0]["filename"] == "fastapi.pdf"


# --------------------------------------------------
# stream_response tests
# --------------------------------------------------


@pytest.mark.asyncio
async def test_stream_response(
    conversation_service,
    conversation_manager,
    vector_repository,
    llm_provider,
    sample_chunks,
):
    vector_repository.search_chunks.return_value = sample_chunks

    conversation = conversation_manager.create_conversation("What is FastAPI?")

    conversation_manager.add_message(
        conversation.id,
        Message(
            role="user",
            content="What is FastAPI?",
        ),
    )

    stream = await conversation_service.stream_response(
        conversation.id,
    )

    events = [event async for event in stream]

    assert events[0]["type"] == "sources"
    assert len(events[0]["sources"]) == 2

    token_events = [event["content"] for event in events if event["type"] == "token"]

    assert token_events == ["This is ", "the answer."]

    updated_conversation = conversation_manager.get_conversation(conversation.id)

    assert updated_conversation.messages[-1].role == "assistant"
    assert updated_conversation.messages[-1].content == "This is the answer."
    assert len(updated_conversation.messages[-1].sources) == 2

    assert conversation.id not in conversation_manager._active_conversations


@pytest.mark.asyncio
async def test_stream_response_with_follow_up(
    conversation_service,
    conversation_manager,
    vector_repository,
    llm_provider,
    sample_chunks,
):
    vector_repository.search_chunks.return_value = sample_chunks

    conversation = conversation_manager.create_conversation("What is FastAPI?")

    previous_messages = [
        Message(role="user", content="What is FastAPI?"),
        Message(role="assistant", content="A Python web framework."),
    ]

    for message in previous_messages:
        conversation_manager.add_message(conversation.id, message)

    stream = await conversation_service.stream_response(
        conversation_id=conversation.id,
        question="What are its advantages?",
    )

    events = [event async for event in stream]

    assert any(event["type"] == "token" for event in events)

    llm_provider.rewrite_question.assert_awaited_once()

    rewrite_call = llm_provider.rewrite_question.await_args

    assert rewrite_call.kwargs["question"] == "What are its advantages?"
    assert len(rewrite_call.kwargs["conversation_history"]) == 2

    assert llm_provider.stream_answer.call_count == 1

    # Verify the original question and history reach the answer generator.
    assert len(llm_provider.stream_calls) == 1

    answer_call = llm_provider.stream_calls[0]

    assert answer_call["question"] == "What are its advantages?"
    assert len(answer_call["conversation_history"]) == 2

    updated_conversation = conversation_manager.get_conversation(conversation.id)

    assert updated_conversation.messages[-2].content == "What are its advantages?"
    assert updated_conversation.messages[-1].role == "assistant"


@pytest.mark.asyncio
async def test_stream_response_without_relevant_chunks(
    conversation_service,
    conversation_manager,
    vector_repository,
    llm_provider,
):
    vector_repository.search_chunks.return_value = []

    conversation = conversation_manager.create_conversation("What is FastAPI?")

    conversation_manager.add_message(
        conversation.id,
        Message(role="user", content="What is FastAPI?"),
    )

    stream = await conversation_service.stream_response(
        conversation.id,
    )

    events = [event async for event in stream]

    assert events[0] == {
        "type": "sources",
        "sources": [],
    }

    assert events[1]["type"] == "token"
    assert "couldn't find relevant information" in events[1]["content"]

    llm_provider.stream_answer.assert_not_called()

    updated_conversation = conversation_manager.get_conversation(conversation.id)

    assert updated_conversation.messages[-1].role == "assistant"


@pytest.mark.asyncio
async def test_stream_response_without_llm_provider(
    conversation_manager,
    embedding_provider,
    vector_repository,
):
    service = ConversationService(
        conversation_manager,
        embedding_provider,
        vector_repository,
        None,
    )

    conversation = conversation_manager.create_conversation("What is FastAPI?")

    conversation_manager.add_message(
        conversation.id,
        Message(role="user", content="What is FastAPI?"),
    )

    stream = await service.stream_response(conversation.id)

    events = [event async for event in stream]

    assert events[0]["type"] == "error"
    assert "no LLM provider" not in events[0]["message"]
    assert events[-1]["message"] == (
        "Something went wrong while generating your answer. Please try again."
    )
    assert conversation.id not in conversation_manager._active_conversations


@pytest.mark.asyncio
async def test_stream_response_when_conversation_does_not_exist(
    conversation_service,
):
    with pytest.raises(ConversationNotFoundError):
        await conversation_service.stream_response(UUID(int=0))


@pytest.mark.asyncio
async def test_stream_response_when_already_processing(
    conversation_service,
    conversation_manager,
):
    conversation = conversation_manager.create_conversation("What is FastAPI?")

    conversation_manager.start_processing(conversation.id)

    with pytest.raises(ConversationAlreadyProcessingError):
        await conversation_service.stream_response(conversation.id)

    conversation_manager.finish_processing(conversation.id)


@pytest.mark.asyncio
async def test_stream_response_releases_lock_after_llm_error(
    conversation_service,
    conversation_manager,
    vector_repository,
    llm_provider,
    sample_chunks,
):
    vector_repository.search_chunks.return_value = sample_chunks

    async def failing_stream(
        question: str,
        context: str,
        conversation_history: list[Message],
    ) -> AsyncIterator[str]:
        yield "Partial answer"
        raise RuntimeError("LLM generation failed")

    llm_provider.stream_answer.side_effect = failing_stream

    conversation = conversation_manager.create_conversation("What is FastAPI?")

    conversation_manager.add_message(
        conversation.id,
        Message(role="user", content="What is FastAPI?"),
    )

    stream = await conversation_service.stream_response(
        conversation.id,
    )

    events = [event async for event in stream]

    assert any(event["type"] == "token" for event in events)
    assert events[-1]["type"] == "error"

    assert conversation.id not in conversation_manager._active_conversations

    updated_conversation = conversation_manager.get_conversation(conversation.id)

    # An incomplete assistant response must not be saved.
    assert all(message.role != "assistant" for message in updated_conversation.messages)


@pytest.mark.asyncio
async def test_stream_response_releases_lock_after_empty_question(
    conversation_service,
    conversation_manager,
):
    conversation = conversation_manager.create_conversation("What is FastAPI?")

    conversation_manager.add_message(
        conversation.id,
        Message(role="user", content="What is FastAPI?"),
    )

    stream = await conversation_service.stream_response(
        conversation_id=conversation.id,
        question="   ",
    )

    events = [event async for event in stream]

    assert events[-1]["type"] == "error"
    assert events[-1]["message"] == (
        "Something went wrong while generating your answer. Please try again."
    )
    assert conversation.id not in conversation_manager._active_conversations


@pytest.mark.asyncio
async def test_stream_response_removes_first_question_on_failure(
    conversation_service,
    conversation_manager,
    vector_repository,
    llm_provider,
    sample_chunks,
):
    vector_repository.search_chunks.return_value = sample_chunks

    async def failing_stream(*args, **kwargs):
        raise RuntimeError("LLM generation failed")
        yield

    llm_provider.stream_answer.side_effect = failing_stream

    conversation = conversation_manager.create_conversation("What is FastAPI?")

    conversation_manager.add_message(
        conversation.id,
        Message(role="user", content="What is FastAPI?"),
    )

    stream = await conversation_service.stream_response(conversation.id)
    events = [event async for event in stream]

    assert events[-1]["type"] == "error"

    updated_conversation = conversation_manager.get_conversation(conversation.id)

    assert updated_conversation.messages == []
    assert conversation.id not in conversation_manager._active_conversations


@pytest.mark.asyncio
async def test_stream_response_removes_failed_follow_up(
    conversation_service,
    conversation_manager,
    vector_repository,
    llm_provider,
    sample_chunks,
):
    vector_repository.search_chunks.return_value = sample_chunks

    async def failing_stream(*args, **kwargs):
        raise RuntimeError("LLM generation failed")
        yield

    llm_provider.stream_answer.side_effect = failing_stream

    conversation = conversation_manager.create_conversation("What is FastAPI?")

    previous_messages = [
        Message(role="user", content="What is FastAPI?"),
        Message(role="assistant", content="A Python web framework."),
    ]

    for message in previous_messages:
        conversation_manager.add_message(conversation.id, message)

    stream = await conversation_service.stream_response(
        conversation.id,
        question="What are its advantages?",
    )

    events = [event async for event in stream]

    assert events[-1]["type"] == "error"

    updated_conversation = conversation_manager.get_conversation(conversation.id)

    assert len(updated_conversation.messages) == 2
    assert updated_conversation.messages[0].content == "What is FastAPI?"
    assert updated_conversation.messages[1].content == "A Python web framework."

    assert conversation.id not in conversation_manager._active_conversations


def test_get_recent_history_keeps_all_messages_when_under_limit():
    messages = [
        Message(role="user", content="Question 1"),
        Message(role="assistant", content="Answer 1"),
        Message(role="user", content="Question 2"),
    ]

    result = ConversationService._get_recent_history(messages)

    assert result == messages


def test_get_recent_history_returns_latest_ten_messages():
    messages = [Message(role="user", content=f"Message {i}") for i in range(15)]

    result = ConversationService._get_recent_history(messages)

    assert len(result) == 10
    assert result == messages[-10:]


def test_get_recent_history_does_not_modify_original_history():
    messages = [Message(role="user", content=f"Message {i}") for i in range(15)]

    original_messages = messages.copy()

    ConversationService._get_recent_history(messages)

    assert messages == original_messages
    assert len(messages) == 15

import logging
from collections.abc import AsyncIterator
from uuid import UUID

from starlette.concurrency import run_in_threadpool

from app.core.exceptions import (
    ConversationAlreadyProcessingError,
    ConversationNotFoundError,
    LLMUnavailableError,
)
from app.repositories.vector_repository import VectorRepository
from app.schemas.conversation import Message
from app.services.conversation_manager import ConversationManager
from app.services.embedding_service import EmbeddingProvider
from app.services.llm_service import LLMProvider

logger = logging.getLogger(__name__)


class ConversationService:
    def __init__(
        self,
        conversation_manager: ConversationManager,
        embedding_provider: EmbeddingProvider,
        vector_repository: VectorRepository,
        llm_provider: LLMProvider | None,
    ):
        self.conversation_manager = conversation_manager
        self.embedding_provider = embedding_provider
        self.vector_repository = vector_repository
        self.llm_provider = llm_provider

    @staticmethod
    def _build_context(chunks: list[dict]) -> tuple[str, list[dict]]:
        context_parts = []
        sources = []

        for index, chunk in enumerate(chunks, start=1):
            metadata = chunk["metadata"]

            source = {
                "source_id": index,
                "filename": metadata["filename"],
                "page_number": metadata["page_number"],
                "chunk_index": metadata["chunk_index"],
                "distance": chunk["distance"],
            }

            sources.append(source)

            context_parts.append(
                f"[Source {index}]\n"
                f"Filename: {source['filename']}\n"
                f"Page: {source['page_number']}\n"
                f"Content:\n{chunk['text']}"
            )

        return "\n\n".join(context_parts), sources

    @staticmethod
    def _get_recent_history(
        conversation_history: list[Message],
        limit: int = 10,
    ) -> list[Message]:
        return conversation_history[-limit:]

    async def _get_retrieval_query(
        self,
        question: str,
        conversation_history: list[Message],
    ) -> str:
        if not conversation_history:
            return question

        if self.llm_provider is None:
            raise LLMUnavailableError(
                "Question answering is unavailable because no LLM provider is configured."
            )

        return await self.llm_provider.rewrite_question(
            question=question,
            conversation_history=conversation_history,
        )

    async def _retrieve_chunks(
        self,
        query: str,
        n_results: int = 5,
    ) -> list[dict]:
        embeddings = await self.embedding_provider.embed([query])

        return await run_in_threadpool(
            self.vector_repository.search_chunks,
            embeddings[0],
            n_results,
        )

    async def prepare_response(
        self,
        question: str,
        conversation_history: list[Message],
        n_results: int = 5,
    ) -> tuple[str, list[dict]]:
        retrieval_query = await self._get_retrieval_query(
            question,
            conversation_history,
        )

        chunks = await self._retrieve_chunks(
            retrieval_query,
            n_results,
        )

        return self._build_context(chunks)

    async def stream_response(
        self,
        conversation_id: UUID,
        question: str | None = None,
        n_results: int = 5,
    ) -> AsyncIterator[dict]:
        if not self.conversation_manager.start_processing(conversation_id):
            if self.conversation_manager.get_conversation(conversation_id) is None:
                raise ConversationNotFoundError("Conversation not found.")

            raise ConversationAlreadyProcessingError(
                "This conversation is already processing another question."
            )

        async def generate() -> AsyncIterator[dict]:
            user_message_added = False

            try:
                conversation = self.conversation_manager.get_conversation(
                    conversation_id
                )

                if conversation is None:
                    raise ConversationNotFoundError("Conversation not found.")

                if question is not None:
                    current_question = question.strip()

                    if not current_question:
                        raise ValueError("Question cannot be empty.")

                    self.conversation_manager.add_message(
                        conversation_id,
                        Message(role="user", content=current_question),
                    )

                if not conversation.messages:
                    raise ValueError("Conversation has no messages.")

                last_message = conversation.messages[-1]

                if last_message.role != "user":
                    raise ValueError("No unanswered user question found.")

                current_question = last_message.content
                user_message_added = True

                conversation_history = self._get_recent_history(
                    list(conversation.messages[:-1])
                )

                llm_provider = self.llm_provider

                if llm_provider is None:
                    raise LLMUnavailableError(
                        "Question answering is unavailable because no LLM provider is configured."
                    )

                context, sources = await self.prepare_response(
                    question=current_question,
                    conversation_history=conversation_history,
                    n_results=n_results,
                )

                yield {
                    "type": "sources",
                    "sources": sources,
                }

                answer_parts = []

                if not sources:
                    answer = (
                        "I couldn't find relevant information "
                        "in the uploaded documents."
                    )

                    answer_parts.append(answer)

                    yield {
                        "type": "token",
                        "content": answer,
                    }

                else:
                    async for chunk in llm_provider.stream_answer(
                        question=current_question,
                        context=context,
                        conversation_history=conversation_history,
                    ):
                        answer_parts.append(chunk)

                        yield {
                            "type": "token",
                            "content": chunk,
                        }

                self.conversation_manager.add_message(
                    conversation_id,
                    Message(
                        role="assistant",
                        content="".join(answer_parts),
                        sources=sources,
                    ),
                )

            except Exception:
                logger.exception(
                    "Error generating response for conversation %s",
                    conversation_id,
                )

                if user_message_added:
                    self.conversation_manager.remove_last_message(conversation_id)

                yield {
                    "type": "error",
                    "message": (
                        "Something went wrong while generating your answer. "
                        "Please try again."
                    ),
                }

            finally:
                self.conversation_manager.finish_processing(conversation_id)

        return generate()

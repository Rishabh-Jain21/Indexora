from uuid import UUID, uuid4

from app.schemas.conversation import Conversation, Message


class ConversationManager:
    def __init__(self) -> None:
        self._conversations: dict[UUID, Conversation] = {}
        self._active_conversations: set[UUID] = set()

    def create_conversation(self, first_message: str) -> Conversation:
        conversation_id = uuid4()

        conversation = Conversation(
            id=conversation_id,
            title=self._generate_title(first_message),
        )

        self._conversations[conversation_id] = conversation

        return conversation

    def get_conversation(self, conversation_id: UUID) -> Conversation | None:
        return self._conversations.get(conversation_id)

    def list_conversations(self) -> list[Conversation]:
        return sorted(
            self._conversations.values(),
            key=lambda conversation: conversation.updated_at,
            reverse=True,
        )

    def delete_conversation(self, conversation_id: UUID) -> bool:
        if conversation_id in self._active_conversations:
            return False

        return self._conversations.pop(conversation_id, None) is not None

    def add_message(self, conversation_id: UUID, message: Message) -> Conversation:
        conversation = self._conversations.get(conversation_id)

        if conversation is None:
            raise ValueError("Conversation not found.")

        conversation.messages.append(message)
        conversation.updated_at = message.created_at

        return conversation

    def start_processing(self, conversation_id: UUID) -> bool:
        if conversation_id not in self._conversations:
            return False

        if conversation_id in self._active_conversations:
            return False

        self._active_conversations.add(conversation_id)
        return True

    def finish_processing(self, conversation_id: UUID) -> None:
        self._active_conversations.discard(conversation_id)

    @staticmethod
    def _generate_title(first_message: str) -> str:
        title = " ".join(first_message.split())

        if len(title) > 50:
            return f"{title[:47]}..."

        return title

    def remove_last_message(
        self,
        conversation_id: UUID,
    ) -> Message | None:
        conversation = self._conversations.get(conversation_id)

        if conversation is None or not conversation.messages:
            return None

        message = conversation.messages[-1]
        conversation.messages.pop()
        return message

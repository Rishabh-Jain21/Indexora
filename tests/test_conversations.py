import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.dependencies import get_conversation_manager
from app.main import app
from app.services.conversation_manager import ConversationManager


@pytest.fixture
def conversation_manager():
    return ConversationManager()


@pytest_asyncio.fixture
async def client(conversation_manager):
    app.dependency_overrides[get_conversation_manager] = lambda: conversation_manager

    transport = ASGITransport(
        app=app,
        raise_app_exceptions=False,
    )

    async with AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as test_client:
        yield test_client

    app.dependency_overrides.pop(get_conversation_manager, None)


# --------------------------------------------------
# Create conversation
# --------------------------------------------------


@pytest.mark.asyncio
async def test_create_conversation(client):
    response = await client.post(
        "/api/v1/conversations",
        json={"first_message": "What is Retrieval-Augmented Generation?"},
    )

    assert response.status_code == 201

    data = response.json()

    assert data["id"] is not None
    assert data["title"] == "What is Retrieval-Augmented Generation?"
    assert len(data["messages"]) == 1
    assert data["messages"][0]["role"] == "user"
    assert data["messages"][0]["content"] == ("What is Retrieval-Augmented Generation?")


@pytest.mark.asyncio
async def test_create_conversation_rejects_empty_message(client):
    response = await client.post(
        "/api/v1/conversations",
        json={"first_message": ""},
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_create_conversation_rejects_missing_message(client):
    response = await client.post(
        "/api/v1/conversations",
        json={},
    )

    assert response.status_code == 422


# --------------------------------------------------
# List conversations
# --------------------------------------------------


@pytest.mark.asyncio
async def test_list_conversations_empty(client):
    response = await client.get("/api/v1/conversations")

    assert response.status_code == 200
    assert response.json() == []


@pytest.mark.asyncio
async def test_list_conversations(client):
    await client.post(
        "/api/v1/conversations",
        json={"first_message": "What is Python?"},
    )

    await client.post(
        "/api/v1/conversations",
        json={"first_message": "What is FastAPI?"},
    )

    response = await client.get("/api/v1/conversations")

    assert response.status_code == 200

    data = response.json()

    assert len(data) == 2
    assert data[0]["title"] == "What is FastAPI?"
    assert data[1]["title"] == "What is Python?"


# --------------------------------------------------
# Get conversation
# --------------------------------------------------


@pytest.mark.asyncio
async def test_get_conversation(client):
    create_response = await client.post(
        "/api/v1/conversations",
        json={"first_message": "What is Python?"},
    )

    conversation_id = create_response.json()["id"]

    response = await client.get(f"/api/v1/conversations/{conversation_id}")

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == conversation_id
    assert data["title"] == "What is Python?"
    assert len(data["messages"]) == 1
    assert data["messages"][0]["content"] == "What is Python?"


@pytest.mark.asyncio
async def test_get_conversation_not_found(client):
    response = await client.get(
        "/api/v1/conversations/00000000-0000-0000-0000-000000000000"
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Conversation not found."}


@pytest.mark.asyncio
async def test_get_conversation_invalid_uuid(client):
    response = await client.get("/api/v1/conversations/invalid-uuid")

    assert response.status_code == 422


# --------------------------------------------------
# Delete conversation
# --------------------------------------------------


@pytest.mark.asyncio
async def test_delete_conversation(client):
    create_response = await client.post(
        "/api/v1/conversations",
        json={"first_message": "What is Python?"},
    )

    conversation_id = create_response.json()["id"]

    response = await client.delete(f"/api/v1/conversations/{conversation_id}")

    assert response.status_code == 204
    assert response.content == b""

    get_response = await client.get(f"/api/v1/conversations/{conversation_id}")

    assert get_response.status_code == 404


@pytest.mark.asyncio
async def test_delete_conversation_not_found(client):
    response = await client.delete(
        "/api/v1/conversations/00000000-0000-0000-0000-000000000000"
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Conversation not found."}

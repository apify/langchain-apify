from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.documents import Document
from pydantic import SecretStr

from langchain_apify._client import ApifyToolsClient
from langchain_apify._constants import _RAG_MAX_RESULTS_CAP
from langchain_apify._retrievers import ApifySearchRetriever

RAG_ITEMS: list[dict] = [
    {
        'crawledUrl': 'https://example.com/1',
        'text': 'Page 1 content',
        'metadata': {'title': 'Page 1'},
    },
    {
        'crawledUrl': 'https://example.com/2',
        'text': 'Page 2 content',
        'metadata': {'title': 'Page 2'},
    },
]


def _make_retriever(mock_client: MagicMock, **kwargs: Any) -> ApifySearchRetriever:
    """Instantiate a retriever with a mocked ApifyToolsClient."""
    with patch.object(ApifyToolsClient, '__init__', return_value=None):
        retriever = ApifySearchRetriever(apify_token=SecretStr('dummy-token'), **kwargs)
    retriever._client = mock_client
    return retriever


# ---------------------------------------------------------------------------
# __init__
# ---------------------------------------------------------------------------


def test_missing_token_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('APIFY_API_TOKEN', raising=False)
    monkeypatch.delenv('APIFY_TOKEN', raising=False)
    with pytest.raises(ValueError, match='APIFY_TOKEN'):
        ApifySearchRetriever()


def test_init_with_explicit_token() -> None:
    with patch.object(ApifyToolsClient, '__init__', return_value=None):
        retriever = ApifySearchRetriever(apify_token=SecretStr('my-token'))
        assert retriever.max_results == 5
        assert retriever.timeout_secs == 300


def test_init_custom_params() -> None:
    with patch.object(ApifyToolsClient, '__init__', return_value=None):
        retriever = ApifySearchRetriever(apify_token=SecretStr('t'), max_results=3, timeout_secs=60)
        assert retriever.max_results == 3
        assert retriever.timeout_secs == 60


def test_deprecated_apify_api_token_alias_warns() -> None:
    # ``apify_api_token`` is a runtime alias handled by a model validator, not a
    # declared field.
    with patch.object(ApifyToolsClient, '__init__', return_value=None):
        with pytest.warns(DeprecationWarning, match='apify_api_token'):
            retriever = ApifySearchRetriever(apify_api_token=SecretStr('legacy-token'))
        assert retriever.apify_token == SecretStr('legacy-token')


# ---------------------------------------------------------------------------
# Sync retrieval
# ---------------------------------------------------------------------------


def test_sync_returns_documents() -> None:
    mock_client = MagicMock(spec=ApifyToolsClient)
    mock_client.rag_web_search.return_value = ({}, RAG_ITEMS)
    retriever = _make_retriever(mock_client, max_results=5)

    docs = retriever._get_relevant_documents('test query')

    assert len(docs) == 2
    assert all(isinstance(d, Document) for d in docs)
    assert docs[0].page_content == 'Page 1 content'
    assert docs[0].metadata['source'] == 'https://example.com/1'
    assert docs[0].metadata['title'] == 'Page 1'
    assert docs[1].page_content == 'Page 2 content'
    assert docs[1].metadata['source'] == 'https://example.com/2'


def test_sync_calls_helper_with_correct_args() -> None:
    mock_client = MagicMock(spec=ApifyToolsClient)
    mock_client.rag_web_search.return_value = ({}, [])
    retriever = _make_retriever(mock_client, max_results=3, timeout_secs=60)

    retriever._get_relevant_documents('my search')

    mock_client.rag_web_search.assert_called_once_with(
        'my search',
        max_results=3,
        timeout_secs=60,
    )


def test_max_results_clamped_to_actor_cap() -> None:
    # The rag-web-browser Actor rejects maxResults > 100; a larger value must be
    # clamped down rather than passed through and rejected at runtime.
    mock_client = MagicMock(spec=ApifyToolsClient)
    mock_client.rag_web_search.return_value = ({}, [])
    retriever = _make_retriever(mock_client, max_results=_RAG_MAX_RESULTS_CAP + 50)

    retriever._get_relevant_documents('big query')

    _, kwargs = mock_client.rag_web_search.call_args
    assert kwargs['max_results'] == _RAG_MAX_RESULTS_CAP


def test_sync_empty_results() -> None:
    mock_client = MagicMock(spec=ApifyToolsClient)
    mock_client.rag_web_search.return_value = ({}, [])
    retriever = _make_retriever(mock_client)

    docs = retriever._get_relevant_documents('test')

    assert docs == []


def test_sync_helper_failure_propagates() -> None:
    mock_client = MagicMock(spec=ApifyToolsClient)
    mock_client.rag_web_search.side_effect = RuntimeError(
        'Actor run run-bad ended with status FAILED.',
    )
    retriever = _make_retriever(mock_client)

    with pytest.raises(RuntimeError, match='FAILED'):
        retriever._get_relevant_documents('test')


# ---------------------------------------------------------------------------
# Async retrieval
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_returns_documents() -> None:
    """Async path awaits the async client instead of running the sync one in a thread."""
    mock_client = MagicMock(spec=ApifyToolsClient)
    mock_client.arag_web_search = AsyncMock(return_value=({}, RAG_ITEMS))
    retriever = _make_retriever(mock_client, max_results=5)

    docs = await retriever._aget_relevant_documents('test query')

    mock_client.rag_web_search.assert_not_called()

    assert len(docs) == 2
    assert all(isinstance(d, Document) for d in docs)
    assert docs[0].page_content == 'Page 1 content'
    assert docs[0].metadata['source'] == 'https://example.com/1'


@pytest.mark.asyncio
async def test_async_calls_helper_with_correct_args() -> None:
    mock_client = MagicMock(spec=ApifyToolsClient)
    mock_client.arag_web_search = AsyncMock(return_value=({}, []))
    retriever = _make_retriever(mock_client, max_results=3, timeout_secs=60)

    await retriever._aget_relevant_documents('my search')

    mock_client.arag_web_search.assert_awaited_once_with(
        'my search',
        max_results=3,
        timeout_secs=60,
    )


@pytest.mark.asyncio
async def test_async_empty_results() -> None:
    mock_client = MagicMock(spec=ApifyToolsClient)
    mock_client.arag_web_search = AsyncMock(return_value=({}, []))
    retriever = _make_retriever(mock_client)

    docs = await retriever._aget_relevant_documents('test')

    assert docs == []


@pytest.mark.asyncio
async def test_async_helper_failure_propagates() -> None:
    mock_client = MagicMock(spec=ApifyToolsClient)
    mock_client.arag_web_search = AsyncMock(
        side_effect=RuntimeError('Actor run run-bad ended with status FAILED.'),
    )
    retriever = _make_retriever(mock_client)

    with pytest.raises(RuntimeError, match='FAILED'):
        await retriever._aget_relevant_documents('test')


# ---------------------------------------------------------------------------
# _items_to_documents edge cases
# ---------------------------------------------------------------------------


def test_items_to_documents_uses_url_fallback() -> None:
    items = [{'url': 'https://fallback.com', 'text': 'content', 'metadata': {'title': 'T'}}]

    docs = ApifySearchRetriever._items_to_documents(items)

    assert docs[0].metadata['source'] == 'https://fallback.com'


def test_items_to_documents_uses_metadata_url_fallback() -> None:
    """apify/rag-web-browser nests the page URL under metadata.url."""
    items = [
        {
            'metadata': {'url': 'https://nested.example.com', 'title': 'Nested'},
            'text': 'content',
        },
    ]

    docs = ApifySearchRetriever._items_to_documents(items)

    assert docs[0].metadata['source'] == 'https://nested.example.com'
    assert docs[0].metadata['title'] == 'Nested'


def test_items_to_documents_metadata_url_wins_over_crawled_url() -> None:
    """Regression: when both are present, metadata.url must win over crawledUrl."""
    items = [
        {
            'metadata': {'url': 'https://meta.example.com', 'title': 'T'},
            'crawledUrl': 'https://crawled.example.com',
            'text': 'content',
        },
    ]

    docs = ApifySearchRetriever._items_to_documents(items)

    assert docs[0].metadata['source'] == 'https://meta.example.com'


def test_items_to_documents_metadata_url_wins_over_top_level_url() -> None:
    items = [
        {
            'metadata': {'url': 'https://meta.example.com'},
            'url': 'https://top.example.com',
            'text': 'content',
        },
    ]

    docs = ApifySearchRetriever._items_to_documents(items)

    assert docs[0].metadata['source'] == 'https://meta.example.com'


def test_items_to_documents_uses_markdown_fallback() -> None:
    items = [{'crawledUrl': 'https://example.com', 'markdown': '# MD content', 'metadata': {'title': 'T'}}]

    docs = ApifySearchRetriever._items_to_documents(items)

    assert docs[0].page_content == '# MD content'


def test_items_to_documents_missing_metadata() -> None:
    items = [{'crawledUrl': 'https://example.com', 'text': 'content'}]

    docs = ApifySearchRetriever._items_to_documents(items)

    assert docs[0].metadata['title'] == ''
    assert docs[0].metadata['source'] == 'https://example.com'


def test_items_to_documents_non_dict_metadata() -> None:
    items = [{'crawledUrl': 'https://example.com', 'text': 'content', 'metadata': 'not-a-dict'}]

    docs = ApifySearchRetriever._items_to_documents(items)

    assert docs[0].metadata['title'] == ''

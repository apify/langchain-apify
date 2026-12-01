"""How `ApifyActorsTool` runs an Actor: the run's final status is checked, and the Actor's log isn't streamed."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from apify_client import ApifyClientAsync
from langchain_core.tools import ToolException

from langchain_apify import ApifyActorsTool
from tests.unit_tests.conftest import FAILED_RUN, SAMPLE_ITEMS, SUCCEEDED_RUN, make_items_page, make_run

if TYPE_CHECKING:
    from collections.abc import Iterator

    from apify_client._models import Run


@pytest.fixture
def clients() -> Iterator[tuple[MagicMock, MagicMock]]:
    """Mocks of the sync and async Apify clients that `ApifyActorsTool` creates."""
    sync_client, async_client = MagicMock(), MagicMock()
    sync_client.run.return_value.dataset.return_value.list_items.return_value = make_items_page(SAMPLE_ITEMS)
    async_client.actor.return_value.call = AsyncMock()
    async_client.run.return_value.dataset.return_value.list_items = AsyncMock(
        return_value=make_items_page(SAMPLE_ITEMS)
    )
    build = {'actorDefinition': {'input': {'type': 'object', 'properties': {}}}}
    with (
        patch(
            'langchain_apify._tools.actors._create_apify_client',
            side_effect=lambda cls, _token: async_client if cls is ApifyClientAsync else sync_client,
        ),
        patch('langchain_apify._tools.actors._get_actor_latest_build', return_value=build),
    ):
        yield sync_client, async_client


def _tool() -> ApifyActorsTool:
    return ApifyActorsTool('apify/hello-world', apify_token='dummy-token', mark_output_untrusted=False)


async def _run(tool: ApifyActorsTool, clients: tuple[MagicMock, MagicMock], run: Run, *, is_async: bool) -> object:
    sync_client, async_client = clients
    if is_async:
        async_client.actor.return_value.call.return_value = run
        return await tool.ainvoke({'run_input': {}})
    sync_client.actor.return_value.call.return_value = run
    return tool.invoke({'run_input': {}})


@pytest.mark.parametrize('is_async', [False, True], ids=['sync', 'async'])
async def test_a_succeeded_run_returns_the_dataset_items(
    clients: tuple[MagicMock, MagicMock], *, is_async: bool
) -> None:
    assert await _run(_tool(), clients, SUCCEEDED_RUN, is_async=is_async) == SAMPLE_ITEMS


@pytest.mark.parametrize('is_async', [False, True], ids=['sync', 'async'])
@pytest.mark.parametrize('status', ['FAILED', 'ABORTED', 'TIMED-OUT'])
async def test_a_run_that_did_not_succeed_raises(
    clients: tuple[MagicMock, MagicMock], status: str, *, is_async: bool
) -> None:
    """A run that didn't succeed raises instead of returning whatever it wrote to its dataset."""
    run = make_run(id='run-bad', status=status, statusMessage='Out of memory')

    with pytest.raises(ToolException, match=f'run-bad ended with status {status}. Out of memory'):
        await _run(_tool(), clients, run, is_async=is_async)

    client = clients[1] if is_async else clients[0]
    client.run.return_value.dataset.assert_not_called()


@pytest.mark.parametrize('is_async', [False, True], ids=['sync', 'async'])
async def test_handle_tool_error_returns_the_failure_to_the_agent(
    clients: tuple[MagicMock, MagicMock], *, is_async: bool
) -> None:
    """The failure is a `ToolException`, so LangChain's `handle_tool_error` can turn it into a message."""
    tool = _tool()
    tool.handle_tool_error = True

    result = await _run(tool, clients, FAILED_RUN, is_async=is_async)

    assert result == f'Actor run {FAILED_RUN.id} ended with status FAILED.'


@pytest.mark.parametrize('is_async', [False, True], ids=['sync', 'async'])
async def test_the_actor_log_is_not_streamed(clients: tuple[MagicMock, MagicMock], *, is_async: bool) -> None:
    """apify-client streams the run's log to a logger unless `logger=None` is passed."""
    await _run(_tool(), clients, SUCCEEDED_RUN, is_async=is_async)

    client = clients[1] if is_async else clients[0]
    assert client.actor.return_value.call.call_args.kwargs['logger'] is None

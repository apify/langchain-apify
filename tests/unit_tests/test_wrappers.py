"""``ApifyWrapper`` has to hand apify-client the right timeout argument.

apify-client 3.x takes the run timeout as a ``timedelta`` under ``run_timeout``, and has a separate ``timeout``
argument that bounds the HTTP request instead of the run. Passing seconds, or passing the value under the wrong
name, fails silently: the call still succeeds and the run just is not bounded the way the caller asked. The same
goes for the charge limit, which apify-client takes as a `Decimal` under `max_total_charge_usd`.
"""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.documents import Document

from langchain_apify import ApifyDatasetLoader, ApifyWrapper
from langchain_apify._utils import _run_timeout
from tests.unit_tests.conftest import SUCCEEDED_RUN, make_run

if TYPE_CHECKING:
    from collections.abc import Iterator

_TIMEOUT_CASES = [(300, timedelta(seconds=300)), (None, None)]


def _noop_mapping(item: dict) -> Document:
    return Document(page_content=item.get('text', ''))


@pytest.fixture
def wrapper() -> Iterator[tuple[ApifyWrapper, MagicMock, MagicMock]]:
    """An ``ApifyWrapper`` whose sync and async Apify clients are mocks."""
    sync_client, async_client = MagicMock(), MagicMock()
    sync_client.actor.return_value.call.return_value = SUCCEEDED_RUN
    sync_client.task.return_value.call.return_value = SUCCEEDED_RUN
    async_client.actor.return_value.call = AsyncMock(return_value=SUCCEEDED_RUN)
    async_client.task.return_value.call = AsyncMock(return_value=SUCCEEDED_RUN)

    # The validator creates the sync client first, then the async one.
    with patch('langchain_apify._wrappers._create_apify_client', side_effect=[sync_client, async_client]):
        yield ApifyWrapper(apify_token='test-token'), sync_client, async_client


def _assert_run_timeout(call_mock: MagicMock, expected: timedelta | None) -> None:
    kwargs = call_mock.call_args.kwargs
    assert kwargs['run_timeout'] == expected
    # `timeout` would cap the HTTP request instead of the run.
    assert 'timeout' not in kwargs


@pytest.mark.parametrize(('timeout_secs', 'expected'), _TIMEOUT_CASES)
def test_call_actor_passes_run_timeout(
    wrapper: tuple[ApifyWrapper, MagicMock, MagicMock],
    timeout_secs: int | None,
    expected: timedelta | None,
) -> None:
    apify_wrapper, sync_client, _ = wrapper
    apify_wrapper.call_actor(
        actor_id='apify/hello-world',
        run_input={},
        dataset_mapping_function=_noop_mapping,
        timeout_secs=timeout_secs,
    )
    _assert_run_timeout(sync_client.actor.return_value.call, expected)


@pytest.mark.parametrize(('timeout_secs', 'expected'), _TIMEOUT_CASES)
async def test_acall_actor_passes_run_timeout(
    wrapper: tuple[ApifyWrapper, MagicMock, MagicMock],
    timeout_secs: int | None,
    expected: timedelta | None,
) -> None:
    apify_wrapper, _, async_client = wrapper
    await apify_wrapper.acall_actor(
        actor_id='apify/hello-world',
        run_input={},
        dataset_mapping_function=_noop_mapping,
        timeout_secs=timeout_secs,
    )
    _assert_run_timeout(async_client.actor.return_value.call, expected)


@pytest.mark.parametrize(('timeout_secs', 'expected'), _TIMEOUT_CASES)
def test_call_actor_task_passes_run_timeout(
    wrapper: tuple[ApifyWrapper, MagicMock, MagicMock],
    timeout_secs: int | None,
    expected: timedelta | None,
) -> None:
    apify_wrapper, sync_client, _ = wrapper
    apify_wrapper.call_actor_task(
        task_id='user/my-task',
        task_input={},
        dataset_mapping_function=_noop_mapping,
        timeout_secs=timeout_secs,
    )
    _assert_run_timeout(sync_client.task.return_value.call, expected)


@pytest.mark.parametrize(('timeout_secs', 'expected'), _TIMEOUT_CASES)
async def test_acall_actor_task_passes_run_timeout(
    wrapper: tuple[ApifyWrapper, MagicMock, MagicMock],
    timeout_secs: int | None,
    expected: timedelta | None,
) -> None:
    apify_wrapper, _, async_client = wrapper
    await apify_wrapper.acall_actor_task(
        task_id='user/my-task',
        task_input={},
        dataset_mapping_function=_noop_mapping,
        timeout_secs=timeout_secs,
    )
    _assert_run_timeout(async_client.task.return_value.call, expected)


@pytest.mark.parametrize(('timeout_secs', 'expected'), _TIMEOUT_CASES)
def test_run_timeout_converts_seconds(timeout_secs: int | None, expected: timedelta | None) -> None:
    assert _run_timeout(timeout_secs) == expected


_CHARGE_LIMIT_CASES = [
    pytest.param(1.5, Decimal('1.5'), id='limit'),
    pytest.param(None, None, id='no limit'),
]


@pytest.mark.parametrize(('max_total_charge_usd', 'expected'), _CHARGE_LIMIT_CASES)
def test_call_actor_passes_the_charge_limit(
    wrapper: tuple[ApifyWrapper, MagicMock, MagicMock],
    max_total_charge_usd: float | None,
    expected: Decimal | None,
) -> None:
    """`call_actor` hands its charge limit to the run as an exact `Decimal`."""
    apify_wrapper, sync_client, _ = wrapper
    apify_wrapper.call_actor(
        actor_id='apify/hello-world',
        run_input={},
        dataset_mapping_function=_noop_mapping,
        max_total_charge_usd=max_total_charge_usd,
    )
    assert sync_client.actor.return_value.call.call_args.kwargs['max_total_charge_usd'] == expected


@pytest.mark.parametrize(('max_total_charge_usd', 'expected'), _CHARGE_LIMIT_CASES)
async def test_acall_actor_passes_the_charge_limit(
    wrapper: tuple[ApifyWrapper, MagicMock, MagicMock],
    max_total_charge_usd: float | None,
    expected: Decimal | None,
) -> None:
    """`acall_actor` hands its charge limit to the run as an exact `Decimal`."""
    apify_wrapper, _, async_client = wrapper
    await apify_wrapper.acall_actor(
        actor_id='apify/hello-world',
        run_input={},
        dataset_mapping_function=_noop_mapping,
        max_total_charge_usd=max_total_charge_usd,
    )
    assert async_client.actor.return_value.call.call_args.kwargs['max_total_charge_usd'] == expected


@pytest.mark.parametrize(('max_total_charge_usd', 'expected'), _CHARGE_LIMIT_CASES)
def test_call_actor_task_passes_the_charge_limit(
    wrapper: tuple[ApifyWrapper, MagicMock, MagicMock],
    max_total_charge_usd: float | None,
    expected: Decimal | None,
) -> None:
    """`call_actor_task` hands its charge limit to the run as an exact `Decimal`."""
    apify_wrapper, sync_client, _ = wrapper
    apify_wrapper.call_actor_task(
        task_id='user/my-task',
        task_input={},
        dataset_mapping_function=_noop_mapping,
        max_total_charge_usd=max_total_charge_usd,
    )
    assert sync_client.task.return_value.call.call_args.kwargs['max_total_charge_usd'] == expected


@pytest.mark.parametrize(('max_total_charge_usd', 'expected'), _CHARGE_LIMIT_CASES)
async def test_acall_actor_task_passes_the_charge_limit(
    wrapper: tuple[ApifyWrapper, MagicMock, MagicMock],
    max_total_charge_usd: float | None,
    expected: Decimal | None,
) -> None:
    """`acall_actor_task` hands its charge limit to the run as an exact `Decimal`."""
    apify_wrapper, _, async_client = wrapper
    await apify_wrapper.acall_actor_task(
        task_id='user/my-task',
        task_input={},
        dataset_mapping_function=_noop_mapping,
        max_total_charge_usd=max_total_charge_usd,
    )
    assert async_client.task.return_value.call.call_args.kwargs['max_total_charge_usd'] == expected


@pytest.mark.parametrize('value', [0, -1, float('nan'), float('inf')], ids=['zero', 'negative', 'nan', 'inf'])
def test_call_actor_rejects_an_invalid_charge_limit(
    wrapper: tuple[ApifyWrapper, MagicMock, MagicMock], value: float
) -> None:
    """An invalid limit fails before the run is started."""
    apify_wrapper, sync_client, _ = wrapper

    with pytest.raises(ValueError, match='max_total_charge_usd'):
        apify_wrapper.call_actor(
            actor_id='apify/hello-world',
            run_input={},
            dataset_mapping_function=_noop_mapping,
            max_total_charge_usd=value,
        )
    sync_client.actor.return_value.call.assert_not_called()


def test_call_actor_does_not_stream_the_actor_log(wrapper: tuple[ApifyWrapper, MagicMock, MagicMock]) -> None:
    """apify-client streams the run's log to a logger unless `logger=None` is passed."""
    apify_wrapper, sync_client, _ = wrapper
    apify_wrapper.call_actor(actor_id='apify/hello-world', run_input={}, dataset_mapping_function=_noop_mapping)
    assert sync_client.actor.return_value.call.call_args.kwargs['logger'] is None


async def test_acall_actor_does_not_stream_the_actor_log(wrapper: tuple[ApifyWrapper, MagicMock, MagicMock]) -> None:
    """apify-client streams the run's log to a logger unless `logger=None` is passed."""
    apify_wrapper, _, async_client = wrapper
    await apify_wrapper.acall_actor(actor_id='apify/hello-world', run_input={}, dataset_mapping_function=_noop_mapping)
    assert async_client.actor.return_value.call.call_args.kwargs['logger'] is None


_METHODS = [
    pytest.param('call_actor', 'actor', {'actor_id': 'apify/hello-world', 'run_input': {}}, id='call_actor'),
    pytest.param('acall_actor', 'actor', {'actor_id': 'apify/hello-world', 'run_input': {}}, id='acall_actor'),
    pytest.param('call_actor_task', 'task', {'task_id': 'user/my-task', 'task_input': {}}, id='call_actor_task'),
    pytest.param('acall_actor_task', 'task', {'task_id': 'user/my-task', 'task_input': {}}, id='acall_actor_task'),
]


async def _call(apify_wrapper: ApifyWrapper, method: str, kwargs: dict) -> ApifyDatasetLoader:
    result = getattr(apify_wrapper, method)(dataset_mapping_function=_noop_mapping, **kwargs)
    return await result if method.startswith('a') else result


@pytest.mark.parametrize(('method', 'resource', 'kwargs'), _METHODS)
@pytest.mark.parametrize('status', ['FAILED', 'ABORTED', 'TIMED-OUT'])
async def test_a_run_that_did_not_succeed_raises(
    wrapper: tuple[ApifyWrapper, MagicMock, MagicMock], method: str, resource: str, kwargs: dict, status: str
) -> None:
    """A run that didn't succeed raises instead of returning a loader over whatever it wrote to its dataset."""
    apify_wrapper, sync_client, async_client = wrapper
    client = async_client if method.startswith('a') else sync_client
    getattr(client, resource).return_value.call.return_value = make_run(
        id='run-bad', status=status, statusMessage='Out of memory'
    )

    with pytest.raises(RuntimeError, match=f'run-bad ended with status {status}. Out of memory'):
        await _call(apify_wrapper, method, kwargs)


@pytest.mark.parametrize(('method', 'resource', 'kwargs'), _METHODS)
async def test_a_succeeded_run_returns_a_loader_over_its_dataset(
    wrapper: tuple[ApifyWrapper, MagicMock, MagicMock], method: str, resource: str, kwargs: dict
) -> None:
    apify_wrapper, sync_client, async_client = wrapper
    client = async_client if method.startswith('a') else sync_client

    loader = await _call(apify_wrapper, method, kwargs)

    getattr(client, resource).return_value.call.assert_called_once()
    assert isinstance(loader, ApifyDatasetLoader)
    assert loader.dataset_id == SUCCEEDED_RUN.default_dataset_id

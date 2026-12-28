"""Legacy dynamic-actor tool.

:class:`ApifyActorsTool` builds its argument schema and description at
construction time from a single Apify Actor's build, then runs that Actor.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from apify_client import ApifyClient, ApifyClientAsync
from langchain_core.tools import BaseTool, ToolException
from pydantic import BaseModel, Field, PrivateAttr, SecretStr, create_model

from langchain_apify._client import _TRANSPORT_EXCEPTIONS, _check_run_status
from langchain_apify._error_messages import _ERROR_APIFY_TOKEN_ENV_VAR_NOT_SET
from langchain_apify._tools.base import _mark_untrusted
from langchain_apify._utils import (
    _MAX_DESCRIPTION_LEN,
    _actor_id_to_tool_name,
    _charge_limit,
    _create_apify_client,
    _get_actor_latest_build,
    _prune_actor_input_schema,
    _resolve_apify_token,
    _resolve_deprecated_token,
)

if TYPE_CHECKING:
    from apify_client._models import Run
    from langchain_core.callbacks import (
        AsyncCallbackManagerForToolRun,
        CallbackManagerForToolRun,
    )


class ApifyActorsTool(BaseTool):
    """Tool that runs Apify Actors.

    To use, you should have the environment variable ``APIFY_TOKEN`` set
    with your API key, or pass ``apify_token`` as a named parameter to the
    constructor.

    For details, see https://docs.apify.com/integrations/langchain

    The tool returns the Actor's dataset items as JSON wrapped in untrusted
    content markers, or as a list with ``mark_output_untrusted=False``.

    When the run fails, the tool returns the error message as its result, so
    an agent can react to it. Set ``handle_tool_error=False`` to raise a
    ``ToolException`` instead.

    Example:
        .. code-block:: python

            from langchain.agents import create_agent
            from langchain_apify import ApifyActorsTool
            from langchain_openai import ChatOpenAI

            tool = ApifyActorsTool(actor_id="apify/rag-web-browser")
            # Use the tool directly to call the Apify Actor
            result = tool.invoke(
                input={"run_input": {"query": "what is Apify?", "maxResults": 3}}
            )

            # Use the tool with an agent
            model = ChatOpenAI(model="gpt-6-luna")
            agent = create_agent(model, [tool])

            for chunk in agent.stream(
                {"messages": [("human", "search for what is Apify?")]},
                stream_mode="values"
            ):
                chunk["messages"][-1].pretty_print()
    """

    # Like the dedicated tools: a failed run comes back to the agent as the tool result instead of stopping it.
    # Narrower than `BaseTool`'s, whose type uses `ToolExceptionHandlerOutput`, missing from older langchain-core.
    handle_tool_error: bool | str | Callable[[ToolException], str] | None = True  # ty: ignore[incompatible-mutable-override]

    _apify_client: ApifyClient = PrivateAttr()
    # Created on the first async run, so sync-only use never opens a second HTTP client.
    _apify_client_async: ApifyClientAsync | None = PrivateAttr(default=None)
    _apify_token: str = PrivateAttr()
    _actor_id: str = PrivateAttr()
    _max_total_charge_usd: float | None = PrivateAttr(default=None)
    _mark_output_untrusted: bool = PrivateAttr(default=True)

    def __init__(
        self,
        actor_id: str,
        apify_token: str | SecretStr | None = None,
        *args: Any,
        max_total_charge_usd: float | None = None,
        mark_output_untrusted: bool = True,
        **kwargs: Any,
    ) -> None:
        """Initialize the tool with an Apify Actor.

        Args:
            actor_id (str): Actor name from Apify store to run.
            apify_token (Optional[str]): Apify API token.
            apify_api_token: Deprecated alias for ``apify_token``.
            *args: Additional arguments.
            max_total_charge_usd (Optional[float]): Maximum total cost in USD of each Actor run, or
                ``None`` for no limit. A limit below the Actor's own minimum makes the run fail.
            mark_output_untrusted (bool): Return the dataset items as JSON wrapped in untrusted content
                markers, so the agent treats scraped content as data. On by default; set ``False`` to get
                the items as a list.
            **kwargs: Additional keyword arguments.

        Raises:
            ValueError: If the ``APIFY_TOKEN`` environment variable is not set
        """
        # Fail on an invalid limit now rather than when the first run starts.
        _charge_limit(max_total_charge_usd)
        if 'apify_api_token' in kwargs:
            apify_token = _resolve_deprecated_token(apify_token, kwargs.pop('apify_api_token'))

        _raw_token: str | None = (
            apify_token.get_secret_value()
            if isinstance(apify_token, SecretStr)
            else apify_token or _resolve_apify_token()
        )
        if not _raw_token:
            msg = _ERROR_APIFY_TOKEN_ENV_VAR_NOT_SET
            raise ValueError(msg)

        apify_client = _create_apify_client(ApifyClient, _raw_token)
        build = _get_actor_latest_build(apify_client, actor_id)

        kwargs.update(
            {
                'name': _actor_id_to_tool_name(actor_id),
                'description': self._create_description(build),
                'args_schema': self._build_tool_args_schema_model(build, actor_id),
            },
        )

        super().__init__(*args, **kwargs)

        self._apify_client = apify_client
        self._apify_token = _raw_token
        self._actor_id = actor_id
        self._max_total_charge_usd = max_total_charge_usd
        self._mark_output_untrusted = mark_output_untrusted

    def _run(
        self,
        run_input: str | dict,
        _: CallbackManagerForToolRun | None = None,
    ) -> list[dict] | str:
        """Use the Apify Actor.

        Args:
            run_input (Union[str, dict]): JSON input for the Actor.

        Returns:
            list[dict] | str: The output dataset as JSON wrapped in untrusted content markers, or as a list
                with ``mark_output_untrusted=False``.
        """
        return self._output(self._run_actor(self._input_dict(run_input)))

    async def _arun(
        self,
        run_input: str | dict,
        _: AsyncCallbackManagerForToolRun | None = None,
    ) -> list[dict] | str:
        """Use the Apify Actor on the async Apify client.

        Args:
            run_input (Union[str, dict]): JSON input for the Actor.

        Returns:
            list[dict] | str: The output dataset as JSON wrapped in untrusted content markers, or as a list
                with ``mark_output_untrusted=False``.
        """
        return self._output(await self._arun_actor(self._input_dict(run_input)))

    def _output(self, items: list[dict]) -> list[dict] | str:
        if not self._mark_output_untrusted:
            return items
        return _mark_untrusted(json.dumps(items, default=str, ensure_ascii=False), f'apify:{self._actor_id}')

    @staticmethod
    def _input_dict(run_input: str | dict) -> dict:
        input_dict = json.loads(run_input) if isinstance(run_input, str) else run_input
        # retrieve if nested, just in case
        return input_dict.get('run_input', input_dict)

    @staticmethod
    def _create_description(build: dict) -> str:
        """Create a description for the tool from an Actor build.

        Args:
            build (dict): The Actor build, as returned by ``_get_actor_latest_build``.

        Returns:
            str: The description.
        """
        # The build is a pydantic dump, so a field the API left out is present as `None`.
        actor_description = (build.get('actorDefinition') or {}).get('description') or ''
        if len(actor_description) > _MAX_DESCRIPTION_LEN:
            actor_description = actor_description[:_MAX_DESCRIPTION_LEN] + '...(TRUNCATED, TOO LONG)'
        return actor_description

    @staticmethod
    def _build_tool_args_schema_model(build: dict, actor_id: str) -> type[BaseModel]:
        """Build a tool class for an agent that runs the Apify Actor.

        Args:
            build (dict): The Actor build, as returned by ``_get_actor_latest_build``.
            actor_id (str): Actor name from Apify store to run (used for error messages).

        Returns:
            type[BaseModel]: The tool input model class for the Apify Actor.

        Raises:
            ValueError: If the input schema is not found in the Actor build.
        """
        if not (actor_input := (build.get('actorDefinition') or {}).get('input')):
            msg = f'Input schema not found in the Actor build for Actor: {actor_id}'
            raise ValueError(msg)

        properties, required = _prune_actor_input_schema(actor_input)
        properties = {'run_input': properties}

        description = (
            'JSON encoded as a string with input schema '
            '(STRICTLY FOLLOW JSON FORMAT AND SCHEMA):\n\n'
            f'{json.dumps(properties, separators=(",", ":"))}'
            '\nIF THE TOOL INPUT SCHEMA SUPPORTS IT LIMIT THE NUMBER OF RESULTS'
        )
        if required:
            description += '\n\nRequired fields:\n' + '\n'.join(required)

        return create_model(
            'ApifyActorsToolInput',
            run_input=(str | dict, Field(..., description=description)),
        )

    def _run_actor(self, run_input: dict) -> list[dict]:
        """Run an Apify Actor and return the output dataset.

        Args:
            run_input: dict, JSON input for the Actor

        Returns:
            list[dict]: The output dataset

        Raises:
            ToolException: If the Apify API call fails, no run details are returned, or the run finished with any
                status other than ``SUCCEEDED``.
        """
        try:
            details = self._apify_client.actor(actor_id=self._actor_id).call(**self._call_kwargs(run_input))
            run = self._apify_client.run(run_id=self._finished_run(details).id)
            return run.dataset().list_items(clean=True).items
        except _TRANSPORT_EXCEPTIONS as exc:
            raise self._call_failed(exc) from exc

    async def _arun_actor(self, run_input: dict) -> list[dict]:
        """Async version of :meth:`_run_actor`, on ``ApifyClientAsync``."""
        if self._apify_client_async is None:
            self._apify_client_async = _create_apify_client(ApifyClientAsync, self._apify_token)
        try:
            details = await self._apify_client_async.actor(actor_id=self._actor_id).call(**self._call_kwargs(run_input))
            run = self._apify_client_async.run(run_id=self._finished_run(details).id)
            return (await run.dataset().list_items(clean=True)).items
        except _TRANSPORT_EXCEPTIONS as exc:
            raise self._call_failed(exc) from exc

    # Every failure is a ToolException, the exception LangChain's `handle_tool_error` turns into a message.
    def _finished_run(self, run: Run | None) -> Run:
        if run is None:
            msg = f'Actor {self._actor_id} call returned no run details.'
            raise ToolException(msg)
        try:
            _check_run_status(run)
        except RuntimeError as exc:
            raise ToolException(str(exc)) from exc
        return run

    def _call_failed(self, exc: Exception) -> ToolException:
        return ToolException(f'Apify Actor call failed for {self._actor_id}: {exc}')

    def _call_kwargs(self, run_input: dict) -> dict:
        # `logger=None` stops apify-client from streaming the Actor's log to the caller's console.
        call_kwargs: dict = {'run_input': run_input, 'logger': None}
        if self._max_total_charge_usd is not None:
            call_kwargs['max_total_charge_usd'] = _charge_limit(self._max_total_charge_usd)
        return call_kwargs

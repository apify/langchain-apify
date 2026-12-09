from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import impit
from apify_client import ApifyClient, ApifyClientAsync
from apify_client.errors import ApifyClientError
from pydantic import SecretStr

from langchain_apify._constants import (
    _DEFAULT_CRAWLER_TYPE,
    _DEFAULT_DATASET_ITEMS_LIMIT,
    _DEFAULT_ECOMMERCE_MAX_RESULTS,
    _DEFAULT_GOOGLE_MAPS_MAX_RESULTS,
    _DEFAULT_GOOGLE_MAX_RESULTS,
    _DEFAULT_LINKEDIN_SEARCH_MAX_RESULTS,
    _DEFAULT_MAX_CRAWL_DEPTH,
    _DEFAULT_MAX_CRAWL_PAGES,
    _DEFAULT_RAG_MAX_RESULTS,
    _DEFAULT_RUN_TIMEOUT_SECS,
    _DEFAULT_SCRAPE_TIMEOUT_SECS,
    _DEFAULT_SOCIAL_RESULTS_LIMIT,
    _DEFAULT_SOCIAL_TIMEOUT_SECS,
    _DEFAULT_YOUTUBE_MAX_RESULTS,
)
from langchain_apify._error_messages import (
    _ERROR_ACTOR_RUN_FAILED,
    _ERROR_APIFY_TOKEN_ENV_VAR_NOT_SET,
    _ERROR_SCRAPE_EMPTY,
)
from langchain_apify._types import CrawlerType  # noqa: TC001  # runtime-needed: pydantic-free annotation
from langchain_apify._utils import (
    _charge_limit,
    _create_apify_client,
    _extract_content,
    _resolve_apify_token,
    _resolve_deprecated_token,
    _run_timeout,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    # apify-client 3.x exports its response models only from this private module.
    from apify_client._models import Run

# Transport errors caught when calling Apify; anything else propagates.
_TRANSPORT_EXCEPTIONS = (ApifyClientError, impit.HTTPError)

# Apify run status indicating a successful finish.
_RUN_STATUS_SUCCEEDED = 'SUCCEEDED'

# Actor IDs - search & crawling.
_WEBSITE_CONTENT_CRAWLER_ACTOR_ID = 'apify/website-content-crawler'
_GOOGLE_SEARCH_ACTOR_ID = 'apify/google-search-scraper'
_RAG_WEB_BROWSER_ACTOR_ID = 'apify/rag-web-browser'
_GOOGLE_MAPS_ACTOR_ID = 'compass/crawler-google-places'
_YOUTUBE_SCRAPER_ACTOR_ID = 'streamers/youtube-scraper'
_ECOMMERCE_SCRAPER_ACTOR_ID = 'apify/e-commerce-scraping-tool'

# Actor IDs - social media.
_INSTAGRAM_ACTOR_ID = 'apify/instagram-scraper'
_LINKEDIN_POSTS_ACTOR_ID = 'apimaestro/linkedin-profile-posts'
_LINKEDIN_SEARCH_ACTOR_ID = 'harvestapi/linkedin-profile-search'
_LINKEDIN_DETAIL_ACTOR_ID = 'apimaestro/linkedin-profile-detail'
_TWITTER_ACTOR_ID = 'apidojo/twitter-scraper-lite'
_TIKTOK_ACTOR_ID = 'clockworks/tiktok-scraper'
_FACEBOOK_ACTOR_ID = 'apify/facebook-posts-scraper'

# Accepted parameter values validated client-side before a run.
_YOUTUBE_SEARCH_TYPES = ('search', 'video', 'channel')
_ECOMMERCE_URL_TYPES = ('product', 'category')

# Instagram search_type -> Actor resultsType mapping.
_INSTAGRAM_RESULTS_TYPE_MAP = {
    'user': 'posts',
    'hashtag': 'posts',
    'post': 'posts',
    'comments': 'comments',
}


def _organic_results(items: list[dict]) -> list[dict]:
    """Flatten Google search result pages into ``title``/``url``/``description`` results."""
    return [
        {
            'title': organic.get('title', ''),
            'url': organic.get('url', ''),
            'description': organic.get('description', ''),
        }
        for item in items
        for organic in item.get('organicResults', [])
    ]


def _scraped_content(url: str, items: list[dict]) -> tuple[str, str]:
    """Return a scraped page's content and whether it came from ``markdown`` or ``text``.

    Raises:
        RuntimeError: If the crawl returned no page or no content.
    """
    if not items:
        msg = _ERROR_SCRAPE_EMPTY.format(url=url)
        raise RuntimeError(msg)

    markdown = items[0].get('markdown') or ''
    content = _extract_content(items[0])
    if not content:
        msg = _ERROR_SCRAPE_EMPTY.format(url=url)
        raise RuntimeError(msg)
    return content, 'markdown' if markdown else 'text'


def _check_run_status(run: Run) -> None:
    """Raise if the run did not succeed.

    Raises:
        RuntimeError: With the run ID, its status and the platform's status message.
    """
    status = run.status
    if status != _RUN_STATUS_SUCCEEDED:
        msg = _ERROR_ACTOR_RUN_FAILED.format(run_id=run.id, status=status)
        if status_message := run.status_message:
            msg = f'{msg} {status_message}'
        raise RuntimeError(msg)


@dataclass(frozen=True)
class _ActorCall:
    """One Actor run built by a ``*_call`` method, for :meth:`ApifyToolsClient.run_call` or ``arun_call``."""

    actor_id: str
    run_input: dict
    timeout_secs: int
    dataset_items_limit: int
    # Turns the dataset items into the method's result; without it, the items are returned as they are.
    postprocess: Callable[[list[dict]], list[dict]] | None = None


class ApifyToolsClient:
    """Internal helper that wraps ``ApifyClient`` for the tools layer.

    One convenience method per tool operation, built by a ``*_call`` method and
    run by :meth:`run_call` (blocking) or :meth:`arun_call` (on ``ApifyClientAsync``).
    The core methods have ``a``-prefixed async versions.

    Args:
        apify_token: Apify API token. Falls back to the ``APIFY_TOKEN``
            environment variable (or ``APIFY_API_TOKEN`` for backwards
            compatibility) when *None*.
        max_total_charge_usd: Maximum total cost in USD of each Actor or task
            run this client starts, or *None* for no limit. A limit below the
            Actor's own minimum makes the run fail.

    Raises:
        ValueError: If no token is provided and the env var is not set.
    """

    def __init__(
        self,
        apify_token: SecretStr | str | None = None,
        *,
        apify_api_token: SecretStr | str | None = None,
        max_total_charge_usd: float | None = None,
    ) -> None:
        apify_token = _resolve_deprecated_token(apify_token, apify_api_token)
        # Fail on an invalid limit now rather than when the first run starts.
        _charge_limit(max_total_charge_usd)

        if isinstance(apify_token, SecretStr):
            _token: str | None = apify_token.get_secret_value()
        else:
            _token = apify_token or _resolve_apify_token()

        if not _token:
            msg = _ERROR_APIFY_TOKEN_ENV_VAR_NOT_SET
            raise ValueError(msg)
        self._client = _create_apify_client(ApifyClient, _token)
        self._token = _token
        self._async_client: ApifyClientAsync | None = None
        self._max_total_charge_usd = max_total_charge_usd

    @property
    def _aclient(self) -> ApifyClientAsync:
        # Created on the first async call, so sync-only use never opens a second HTTP client.
        if self._async_client is None:
            self._async_client = _create_apify_client(ApifyClientAsync, self._token)
        return self._async_client

    def _actor_call_kwargs(self, run_input: dict | None, timeout_secs: int, memory_mbytes: int | None) -> dict:
        call_kwargs: dict = {'run_input': run_input, 'run_timeout': _run_timeout(timeout_secs), 'logger': None}
        if memory_mbytes is not None:
            call_kwargs['memory_mbytes'] = memory_mbytes
        if self._max_total_charge_usd is not None:
            call_kwargs['max_total_charge_usd'] = _charge_limit(self._max_total_charge_usd)
        return call_kwargs

    def _task_call_kwargs(self, task_input: dict | None, timeout_secs: int, memory_mbytes: int | None) -> dict:
        call_kwargs: dict = {'task_input': task_input, 'run_timeout': _run_timeout(timeout_secs)}
        if memory_mbytes is not None:
            call_kwargs['memory_mbytes'] = memory_mbytes
        if self._max_total_charge_usd is not None:
            call_kwargs['max_total_charge_usd'] = _charge_limit(self._max_total_charge_usd)
        return call_kwargs

    @staticmethod
    def _finished_run(run: Run | None, caller: str) -> Run:
        if run is None:
            msg = f'{caller} call returned no run details.'
            raise RuntimeError(msg)
        _check_run_status(run)
        return run

    def run_actor(
        self,
        actor_id: str,
        run_input: dict | None = None,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
        memory_mbytes: int | None = None,
    ) -> Run:
        """Start an Actor and block until it finishes.

        Args:
            actor_id: Actor ID or name (e.g. ``"apify/python-example"``).
            run_input: JSON-serialisable input for the Actor.
            timeout_secs: Maximum time to wait for the run to finish.
            memory_mbytes: Memory limit for the run, or *None* for Actor default.

        Returns:
            The ``Run`` returned by the Apify API.

        Raises:
            RuntimeError: If the run does not finish with status ``SUCCEEDED``.
        """
        try:
            run = self._client.actor(actor_id).call(**self._actor_call_kwargs(run_input, timeout_secs, memory_mbytes))
        except _TRANSPORT_EXCEPTIONS as exc:
            msg = f'Apify Actor call failed for {actor_id}: {exc}'
            raise RuntimeError(msg) from exc
        return self._finished_run(run, f'Actor {actor_id}')

    async def arun_actor(
        self,
        actor_id: str,
        run_input: dict | None = None,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
        memory_mbytes: int | None = None,
    ) -> Run:
        """Async version of :meth:`run_actor`, on ``ApifyClientAsync``."""
        try:
            run = await self._aclient.actor(actor_id).call(
                **self._actor_call_kwargs(run_input, timeout_secs, memory_mbytes)
            )
        except _TRANSPORT_EXCEPTIONS as exc:
            msg = f'Apify Actor call failed for {actor_id}: {exc}'
            raise RuntimeError(msg) from exc
        return self._finished_run(run, f'Actor {actor_id}')

    def get_dataset_items(
        self, dataset_id: str, limit: int = _DEFAULT_DATASET_ITEMS_LIMIT, offset: int = 0
    ) -> list[dict]:
        """Fetch items from an existing dataset.

        Args:
            dataset_id: Apify dataset ID.
            limit: Maximum number of items to return.
            offset: Number of items to skip from the start.

        Returns:
            List of dataset item dicts (may be empty).
        """
        try:
            return self._client.dataset(dataset_id).list_items(limit=limit, offset=offset, clean=True).items
        except _TRANSPORT_EXCEPTIONS as exc:
            msg = f'Apify dataset fetch failed for {dataset_id}: {exc}'
            raise RuntimeError(msg) from exc

    async def aget_dataset_items(
        self, dataset_id: str, limit: int = _DEFAULT_DATASET_ITEMS_LIMIT, offset: int = 0
    ) -> list[dict]:
        """Async version of :meth:`get_dataset_items`, on ``ApifyClientAsync``."""
        try:
            page = await self._aclient.dataset(dataset_id).list_items(limit=limit, offset=offset, clean=True)
        except _TRANSPORT_EXCEPTIONS as exc:
            msg = f'Apify dataset fetch failed for {dataset_id}: {exc}'
            raise RuntimeError(msg) from exc
        return page.items

    def run_actor_and_get_items(
        self,
        actor_id: str,
        run_input: dict | None = None,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
        memory_mbytes: int | None = None,
        dataset_items_limit: int = _DEFAULT_DATASET_ITEMS_LIMIT,
    ) -> tuple[Run, list[dict]]:
        """Run an Actor, then fetch items from its default dataset.

        Args:
            actor_id: Actor ID or name.
            run_input: JSON-serialisable input for the Actor.
            timeout_secs: Maximum time to wait for the run to finish.
            memory_mbytes: Memory limit for the run, or *None* for Actor default.
            dataset_items_limit: Maximum number of dataset items to return.

        Returns:
            A ``(run_details, items)`` tuple.

        Raises:
            RuntimeError: If the run does not finish with status ``SUCCEEDED``.
        """
        run = self.run_actor(actor_id, run_input, timeout_secs, memory_mbytes)
        items = self.get_dataset_items(run.default_dataset_id, dataset_items_limit)
        return run, items

    async def arun_actor_and_get_items(
        self,
        actor_id: str,
        run_input: dict | None = None,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
        memory_mbytes: int | None = None,
        dataset_items_limit: int = _DEFAULT_DATASET_ITEMS_LIMIT,
    ) -> tuple[Run, list[dict]]:
        """Async version of :meth:`run_actor_and_get_items`, on ``ApifyClientAsync``."""
        run = await self.arun_actor(actor_id, run_input, timeout_secs, memory_mbytes)
        items = await self.aget_dataset_items(run.default_dataset_id, dataset_items_limit)
        return run, items

    def run_call(self, call: _ActorCall) -> tuple[Run, list[dict]]:
        """Run an Actor call built by a ``*_call`` method and block until it finishes.

        Args:
            call: The Actor call to run.

        Returns:
            A ``(run_details, items)`` tuple, with the items post-processed as the call specifies.

        Raises:
            RuntimeError: If the run does not finish with status ``SUCCEEDED``.
        """
        run, items = self.run_actor_and_get_items(
            call.actor_id,
            run_input=call.run_input,
            timeout_secs=call.timeout_secs,
            dataset_items_limit=call.dataset_items_limit,
        )
        return run, call.postprocess(items) if call.postprocess else items

    async def arun_call(self, call: _ActorCall) -> tuple[Run, list[dict]]:
        """Async version of :meth:`run_call`, on ``ApifyClientAsync``."""
        run, items = await self.arun_actor_and_get_items(
            call.actor_id,
            run_input=call.run_input,
            timeout_secs=call.timeout_secs,
            dataset_items_limit=call.dataset_items_limit,
        )
        return run, call.postprocess(items) if call.postprocess else items

    def run_task(
        self,
        task_id: str,
        task_input: dict | None = None,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
        memory_mbytes: int | None = None,
    ) -> Run:
        """Start a saved Actor task and block until it finishes.

        Args:
            task_id: Task ID or name (e.g. ``"user/my-task"``).
            task_input: JSON-serialisable input that overrides the task's
                pre-saved input.
            timeout_secs: Maximum time to wait for the run to finish.
            memory_mbytes: Memory limit for the run, or *None* for task default.

        Returns:
            The ``Run`` returned by the Apify API.

        Raises:
            RuntimeError: If the run does not finish with status ``SUCCEEDED``.
        """
        try:
            run = self._client.task(task_id).call(**self._task_call_kwargs(task_input, timeout_secs, memory_mbytes))
        except _TRANSPORT_EXCEPTIONS as exc:
            msg = f'Apify task call failed for {task_id}: {exc}'
            raise RuntimeError(msg) from exc
        return self._finished_run(run, f'Task {task_id}')

    async def arun_task(
        self,
        task_id: str,
        task_input: dict | None = None,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
        memory_mbytes: int | None = None,
    ) -> Run:
        """Async version of :meth:`run_task`, on ``ApifyClientAsync``."""
        try:
            run = await self._aclient.task(task_id).call(
                **self._task_call_kwargs(task_input, timeout_secs, memory_mbytes)
            )
        except _TRANSPORT_EXCEPTIONS as exc:
            msg = f'Apify task call failed for {task_id}: {exc}'
            raise RuntimeError(msg) from exc
        return self._finished_run(run, f'Task {task_id}')

    def run_task_and_get_items(
        self,
        task_id: str,
        task_input: dict | None = None,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
        memory_mbytes: int | None = None,
        dataset_items_limit: int = _DEFAULT_DATASET_ITEMS_LIMIT,
    ) -> tuple[Run, list[dict]]:
        """Run a saved Actor task, then fetch items from its default dataset.

        Args:
            task_id: Task ID or name.
            task_input: JSON-serialisable input that overrides the task's
                pre-saved input.
            timeout_secs: Maximum time to wait for the run to finish.
            memory_mbytes: Memory limit for the run, or *None* for task default.
            dataset_items_limit: Maximum number of dataset items to return.

        Returns:
            A ``(run_details, items)`` tuple.

        Raises:
            RuntimeError: If the run does not finish with status ``SUCCEEDED``.
        """
        run = self.run_task(task_id, task_input, timeout_secs, memory_mbytes)
        items = self.get_dataset_items(run.default_dataset_id, dataset_items_limit)
        return run, items

    async def arun_task_and_get_items(
        self,
        task_id: str,
        task_input: dict | None = None,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
        memory_mbytes: int | None = None,
        dataset_items_limit: int = _DEFAULT_DATASET_ITEMS_LIMIT,
    ) -> tuple[Run, list[dict]]:
        """Async version of :meth:`run_task_and_get_items`, on ``ApifyClientAsync``."""
        run = await self.arun_task(task_id, task_input, timeout_secs, memory_mbytes)
        items = await self.aget_dataset_items(run.default_dataset_id, dataset_items_limit)
        return run, items

    def scrape_url_with_metadata(
        self, url: str, timeout_secs: int = _DEFAULT_SCRAPE_TIMEOUT_SECS
    ) -> tuple[Run, list[dict], str, str]:
        """Scrape a single URL and return run/items/content metadata.

        Uses ``apify/website-content-crawler`` with ``maxCrawlPages=1``.

        Args:
            url: The URL to scrape.
            timeout_secs: Maximum time to wait for the crawl to finish.

        Returns:
            Tuple: ``(run, items, content, content_source)`` where
            ``content_source`` is ``"markdown"`` or ``"text"``.

        Raises:
            RuntimeError: If the Actor run fails or no content is extracted.
        """
        run, items = self.run_call(self.scrape_url_call(url, timeout_secs))
        return run, items, *_scraped_content(url, items)

    async def ascrape_url_with_metadata(
        self, url: str, timeout_secs: int = _DEFAULT_SCRAPE_TIMEOUT_SECS
    ) -> tuple[Run, list[dict], str, str]:
        """Async version of :meth:`scrape_url_with_metadata`, on ``ApifyClientAsync``."""
        run, items = await self.arun_call(self.scrape_url_call(url, timeout_secs))
        return run, items, *_scraped_content(url, items)

    def scrape_url_call(self, url: str, timeout_secs: int = _DEFAULT_SCRAPE_TIMEOUT_SECS) -> _ActorCall:
        """Build the ``apify/website-content-crawler`` call that scrapes a single URL.

        Args:
            url: The URL to scrape.
            timeout_secs: Maximum time to wait for the crawl to finish.

        Returns:
            The Actor call to run with :meth:`run_call` or :meth:`arun_call`.
        """
        return _ActorCall(
            _WEBSITE_CONTENT_CRAWLER_ACTOR_ID,
            run_input={'startUrls': [{'url': url}], 'maxCrawlPages': 1},
            timeout_secs=timeout_secs,
            dataset_items_limit=1,
        )

    def scrape_url(self, url: str, timeout_secs: int = _DEFAULT_SCRAPE_TIMEOUT_SECS) -> str:
        """Scrape a single URL and return only the page content.

        Thin public wrapper over :meth:`scrape_url_with_metadata` for callers
        that don't need the run/items metadata.
        """
        _, _, content, _ = self.scrape_url_with_metadata(url=url, timeout_secs=timeout_secs)
        return content

    def instagram_scrape_call(
        self,
        search_type: str,
        search_query: str,
        max_results: int = _DEFAULT_SOCIAL_RESULTS_LIMIT,
        only_posts_newer_than: str | None = None,
        timeout_secs: int = _DEFAULT_SOCIAL_TIMEOUT_SECS,
    ) -> _ActorCall:
        """Scrape Instagram via ``apify/instagram-scraper``.

        Args:
            search_type: One of ``"user"``, ``"hashtag"``, ``"post"``, ``"comments"``.
            search_query: Username, hashtag, or Instagram URL depending on
                ``search_type``.
            max_results: Maximum number of items to return.
            only_posts_newer_than: Optional date filter. Accepts ``YYYY-MM-DD``,
                ISO-8601, or relative (e.g. ``"1 day"``, ``"2 months"``).
            timeout_secs: Maximum time to wait for the run to finish.

        Returns:
            The Actor call to run with :meth:`run_call` or :meth:`arun_call`.

        Raises:
            ValueError: If ``search_type`` is not recognised.
        """
        results_type = _INSTAGRAM_RESULTS_TYPE_MAP.get(search_type)
        if results_type is None:
            msg = (
                f'Unsupported Instagram search_type {search_type!r}. '
                f'Expected one of: {sorted(_INSTAGRAM_RESULTS_TYPE_MAP)}.'
            )
            raise ValueError(msg)

        direct_url = self._build_instagram_url(search_type, search_query)
        run_input: dict = {
            'directUrls': [direct_url],
            'resultsType': results_type,
            'resultsLimit': max_results,
        }
        if only_posts_newer_than is not None:
            run_input['onlyPostsNewerThan'] = only_posts_newer_than
        return _ActorCall(
            _INSTAGRAM_ACTOR_ID,
            run_input=run_input,
            timeout_secs=timeout_secs,
            dataset_items_limit=max_results,
        )

    def instagram_scrape(
        self,
        search_type: str,
        search_query: str,
        max_results: int = _DEFAULT_SOCIAL_RESULTS_LIMIT,
        only_posts_newer_than: str | None = None,
        timeout_secs: int = _DEFAULT_SOCIAL_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Run :meth:`instagram_scrape_call` and return a ``(run_details, items)`` tuple."""
        return self.run_call(
            self.instagram_scrape_call(
                search_type=search_type,
                search_query=search_query,
                max_results=max_results,
                only_posts_newer_than=only_posts_newer_than,
                timeout_secs=timeout_secs,
            )
        )

    async def ainstagram_scrape(
        self,
        search_type: str,
        search_query: str,
        max_results: int = _DEFAULT_SOCIAL_RESULTS_LIMIT,
        only_posts_newer_than: str | None = None,
        timeout_secs: int = _DEFAULT_SOCIAL_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Async version of :meth:`instagram_scrape`, on ``ApifyClientAsync``."""
        return await self.arun_call(
            self.instagram_scrape_call(
                search_type=search_type,
                search_query=search_query,
                max_results=max_results,
                only_posts_newer_than=only_posts_newer_than,
                timeout_secs=timeout_secs,
            )
        )

    def google_search_call(
        self,
        query: str,
        max_results: int = _DEFAULT_GOOGLE_MAX_RESULTS,
        country_code: str | None = None,
        language_code: str | None = None,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
    ) -> _ActorCall:
        """Run a Google search and return structured results.

        Uses ``apify/google-search-scraper`` with a single query.

        Args:
            query: Search query string.
            max_results: Maximum number of results to return.
            country_code: Two-letter country code for localised results.
            language_code: Two-letter language code.
            timeout_secs: Maximum time to wait for the run to finish.

        Returns:
            The Actor call to run with :meth:`run_call` or :meth:`arun_call`. Each result it
            returns has ``title``, ``url``, and ``description`` keys.
        """
        # apify/google-search-scraper has no resultsPerPage input; result count
        # is driven by maxPagesPerQuery (~10 results/page). Request enough pages
        # to cover max_results, then slice the flattened results below.
        run_input: dict = {
            'queries': query,
            'maxPagesPerQuery': max(1, (max_results + 9) // 10),
        }
        if country_code is not None:
            run_input['countryCode'] = country_code
        if language_code is not None:
            run_input['languageCode'] = language_code

        return _ActorCall(
            _GOOGLE_SEARCH_ACTOR_ID,
            run_input=run_input,
            timeout_secs=timeout_secs,
            dataset_items_limit=max_results,
            postprocess=lambda items: _organic_results(items)[:max_results],
        )

    def google_search(
        self,
        query: str,
        max_results: int = _DEFAULT_GOOGLE_MAX_RESULTS,
        country_code: str | None = None,
        language_code: str | None = None,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Run :meth:`google_search_call` and return a ``(run_details, results)`` tuple."""
        return self.run_call(
            self.google_search_call(
                query=query,
                max_results=max_results,
                country_code=country_code,
                language_code=language_code,
                timeout_secs=timeout_secs,
            )
        )

    async def agoogle_search(
        self,
        query: str,
        max_results: int = _DEFAULT_GOOGLE_MAX_RESULTS,
        country_code: str | None = None,
        language_code: str | None = None,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Async version of :meth:`google_search`, on ``ApifyClientAsync``."""
        return await self.arun_call(
            self.google_search_call(
                query=query,
                max_results=max_results,
                country_code=country_code,
                language_code=language_code,
                timeout_secs=timeout_secs,
            )
        )

    def rag_web_search_call(
        self,
        query: str,
        max_results: int = _DEFAULT_RAG_MAX_RESULTS,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
    ) -> _ActorCall:
        """Search the web and return crawled page content for RAG.

        Uses ``apify/rag-web-browser``.

        Args:
            query: Search query string.
            max_results: Maximum number of results to return.
            timeout_secs: Maximum time to wait for the run to finish.

        Returns:
            The Actor call to run with :meth:`run_call` or :meth:`arun_call`.
        """
        run_input: dict = {
            'query': query,
            'maxResults': max_results,
        }
        return _ActorCall(
            _RAG_WEB_BROWSER_ACTOR_ID,
            run_input=run_input,
            timeout_secs=timeout_secs,
            dataset_items_limit=max_results,
        )

    def rag_web_search(
        self,
        query: str,
        max_results: int = _DEFAULT_RAG_MAX_RESULTS,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Run :meth:`rag_web_search_call` and return a ``(run_details, items)`` tuple."""
        return self.run_call(self.rag_web_search_call(query=query, max_results=max_results, timeout_secs=timeout_secs))

    async def arag_web_search(
        self,
        query: str,
        max_results: int = _DEFAULT_RAG_MAX_RESULTS,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Async version of :meth:`rag_web_search`, on ``ApifyClientAsync``."""
        return await self.arun_call(
            self.rag_web_search_call(query=query, max_results=max_results, timeout_secs=timeout_secs)
        )

    def linkedin_profile_posts_call(
        self,
        profile_url: str,
        max_results: int = _DEFAULT_SOCIAL_RESULTS_LIMIT,
        timeout_secs: int = _DEFAULT_SOCIAL_TIMEOUT_SECS,
    ) -> _ActorCall:
        """Scrape LinkedIn profile posts via ``apimaestro/linkedin-profile-posts``.

        Args:
            profile_url: LinkedIn profile URL or username.
            max_results: Maximum number of posts to return.
            timeout_secs: Maximum time to wait for the run to finish.

        Returns:
            The Actor call to run with :meth:`run_call` or :meth:`arun_call`.
        """
        run_input: dict = {
            'username': profile_url,
            'total_posts': max_results,
        }
        return _ActorCall(
            _LINKEDIN_POSTS_ACTOR_ID,
            run_input=run_input,
            timeout_secs=timeout_secs,
            dataset_items_limit=max_results,
        )

    def linkedin_profile_posts(
        self,
        profile_url: str,
        max_results: int = _DEFAULT_SOCIAL_RESULTS_LIMIT,
        timeout_secs: int = _DEFAULT_SOCIAL_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Run :meth:`linkedin_profile_posts_call` and return a ``(run_details, items)`` tuple."""
        return self.run_call(
            self.linkedin_profile_posts_call(
                profile_url=profile_url, max_results=max_results, timeout_secs=timeout_secs
            )
        )

    async def alinkedin_profile_posts(
        self,
        profile_url: str,
        max_results: int = _DEFAULT_SOCIAL_RESULTS_LIMIT,
        timeout_secs: int = _DEFAULT_SOCIAL_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Async version of :meth:`linkedin_profile_posts`, on ``ApifyClientAsync``."""
        return await self.arun_call(
            self.linkedin_profile_posts_call(
                profile_url=profile_url, max_results=max_results, timeout_secs=timeout_secs
            )
        )

    def linkedin_profile_search_call(
        self,
        query: str,
        max_results: int = _DEFAULT_LINKEDIN_SEARCH_MAX_RESULTS,
        timeout_secs: int = _DEFAULT_SOCIAL_TIMEOUT_SECS,
    ) -> _ActorCall:
        """Search LinkedIn profiles via ``harvestapi/linkedin-profile-search``.

        Args:
            query: Search keywords (e.g., name, title, company).
            max_results: Maximum number of profiles to return.
            timeout_secs: Maximum time to wait for the run to finish.

        Returns:
            The Actor call to run with :meth:`run_call` or :meth:`arun_call`.
        """
        run_input: dict = {
            'searchQuery': query,
            'maxItems': max_results,
        }
        return _ActorCall(
            _LINKEDIN_SEARCH_ACTOR_ID,
            run_input=run_input,
            timeout_secs=timeout_secs,
            dataset_items_limit=max_results,
        )

    def linkedin_profile_search(
        self,
        query: str,
        max_results: int = _DEFAULT_LINKEDIN_SEARCH_MAX_RESULTS,
        timeout_secs: int = _DEFAULT_SOCIAL_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Run :meth:`linkedin_profile_search_call` and return a ``(run_details, items)`` tuple."""
        return self.run_call(
            self.linkedin_profile_search_call(query=query, max_results=max_results, timeout_secs=timeout_secs)
        )

    async def alinkedin_profile_search(
        self,
        query: str,
        max_results: int = _DEFAULT_LINKEDIN_SEARCH_MAX_RESULTS,
        timeout_secs: int = _DEFAULT_SOCIAL_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Async version of :meth:`linkedin_profile_search`, on ``ApifyClientAsync``."""
        return await self.arun_call(
            self.linkedin_profile_search_call(query=query, max_results=max_results, timeout_secs=timeout_secs)
        )

    def google_maps_search_call(
        self,
        query: str,
        max_results: int = _DEFAULT_GOOGLE_MAPS_MAX_RESULTS,
        language: str | None = None,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
    ) -> _ActorCall:
        """Search Google Maps places, reviews, and business details.

        Uses ``compass/crawler-google-places``.

        Args:
            query: Search query string (e.g. ``"coffee shops in Berlin"``).
            max_results: Maximum number of places to return.
            language: Optional ISO language code for results (e.g. ``"en"``).
            timeout_secs: Maximum time to wait for the run to finish.

        Returns:
            The Actor call to run with :meth:`run_call` or :meth:`arun_call`.
        """
        run_input: dict = {
            'searchStringsArray': [query],
            'maxCrawledPlacesPerSearch': max_results,
        }
        if language is not None:
            run_input['language'] = language

        return _ActorCall(
            _GOOGLE_MAPS_ACTOR_ID,
            run_input=run_input,
            timeout_secs=timeout_secs,
            dataset_items_limit=max_results,
        )

    def google_maps_search(
        self,
        query: str,
        max_results: int = _DEFAULT_GOOGLE_MAPS_MAX_RESULTS,
        language: str | None = None,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Run :meth:`google_maps_search_call` and return a ``(run_details, items)`` tuple."""
        return self.run_call(
            self.google_maps_search_call(
                query=query, max_results=max_results, language=language, timeout_secs=timeout_secs
            )
        )

    async def agoogle_maps_search(
        self,
        query: str,
        max_results: int = _DEFAULT_GOOGLE_MAPS_MAX_RESULTS,
        language: str | None = None,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Async version of :meth:`google_maps_search`, on ``ApifyClientAsync``."""
        return await self.arun_call(
            self.google_maps_search_call(
                query=query, max_results=max_results, language=language, timeout_secs=timeout_secs
            )
        )

    def linkedin_profile_detail_call(
        self,
        profile_url: str,
        *,
        include_email: bool = False,
        timeout_secs: int = _DEFAULT_SOCIAL_TIMEOUT_SECS,
    ) -> _ActorCall:
        """Fetch a LinkedIn profile via ``apimaestro/linkedin-profile-detail``.

        Args:
            profile_url: LinkedIn profile URL or username.
            include_email: If True, attempt to include the profile email when
                available.
            timeout_secs: Maximum time to wait for the run to finish.

        Returns:
            The Actor call to run with :meth:`run_call` or :meth:`arun_call`.
        """
        run_input: dict = {
            'username': profile_url,
            'includeEmail': include_email,
        }
        return _ActorCall(
            _LINKEDIN_DETAIL_ACTOR_ID,
            run_input=run_input,
            timeout_secs=timeout_secs,
            dataset_items_limit=1,
        )

    def linkedin_profile_detail(
        self,
        profile_url: str,
        *,
        include_email: bool = False,
        timeout_secs: int = _DEFAULT_SOCIAL_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Run :meth:`linkedin_profile_detail_call` and return a ``(run_details, items)`` tuple."""
        return self.run_call(
            self.linkedin_profile_detail_call(
                profile_url=profile_url, include_email=include_email, timeout_secs=timeout_secs
            )
        )

    async def alinkedin_profile_detail(
        self,
        profile_url: str,
        *,
        include_email: bool = False,
        timeout_secs: int = _DEFAULT_SOCIAL_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Async version of :meth:`linkedin_profile_detail`, on ``ApifyClientAsync``."""
        return await self.arun_call(
            self.linkedin_profile_detail_call(
                profile_url=profile_url, include_email=include_email, timeout_secs=timeout_secs
            )
        )

    def twitter_scrape_call(
        self,
        search_query: str,
        *,
        search_mode: str = 'search',
        max_results: int = _DEFAULT_SOCIAL_RESULTS_LIMIT,
        start: str | None = None,
        end: str | None = None,
        sort: str | None = None,
        timeout_secs: int = _DEFAULT_SOCIAL_TIMEOUT_SECS,
    ) -> _ActorCall:
        """Scrape Twitter/X via ``apidojo/twitter-scraper-lite``.

        Args:
            search_query: Search term, username, or tweet URL.
            search_mode: One of ``"search"``, ``"user"``, ``"replies"``.
            max_results: Maximum number of tweets to return.
            start: Optional ISO-8601 start date; only return tweets newer
                than this date.
            end: Optional ISO-8601 end date; only return tweets older than
                this date.
            sort: Optional sort order. One of ``"Latest"`` or ``"Top"``.
            timeout_secs: Maximum time to wait for the run to finish.

        Returns:
            The Actor call to run with :meth:`run_call` or :meth:`arun_call`.

        Raises:
            ValueError: If ``search_mode`` is not recognised.
        """
        run_input: dict = {'maxItems': max_results}
        if search_mode == 'search':
            run_input['searchTerms'] = [search_query]
        elif search_mode == 'user':
            run_input['twitterHandles'] = [search_query.removeprefix('@')]
        elif search_mode == 'replies':
            run_input['startUrls'] = [search_query]
        else:
            msg = f"Unsupported Twitter search_mode {search_mode!r}. Expected one of: ['search', 'user', 'replies']."
            raise ValueError(msg)
        if start is not None:
            run_input['start'] = start
        if end is not None:
            run_input['end'] = end
        if sort is not None:
            run_input['sort'] = sort
        return _ActorCall(
            _TWITTER_ACTOR_ID,
            run_input=run_input,
            timeout_secs=timeout_secs,
            dataset_items_limit=max_results,
        )

    def twitter_scrape(
        self,
        search_query: str,
        *,
        search_mode: str = 'search',
        max_results: int = _DEFAULT_SOCIAL_RESULTS_LIMIT,
        start: str | None = None,
        end: str | None = None,
        sort: str | None = None,
        timeout_secs: int = _DEFAULT_SOCIAL_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Run :meth:`twitter_scrape_call` and return a ``(run_details, items)`` tuple."""
        return self.run_call(
            self.twitter_scrape_call(
                search_query=search_query,
                search_mode=search_mode,
                max_results=max_results,
                start=start,
                end=end,
                sort=sort,
                timeout_secs=timeout_secs,
            )
        )

    async def atwitter_scrape(
        self,
        search_query: str,
        *,
        search_mode: str = 'search',
        max_results: int = _DEFAULT_SOCIAL_RESULTS_LIMIT,
        start: str | None = None,
        end: str | None = None,
        sort: str | None = None,
        timeout_secs: int = _DEFAULT_SOCIAL_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Async version of :meth:`twitter_scrape`, on ``ApifyClientAsync``."""
        return await self.arun_call(
            self.twitter_scrape_call(
                search_query=search_query,
                search_mode=search_mode,
                max_results=max_results,
                start=start,
                end=end,
                sort=sort,
                timeout_secs=timeout_secs,
            )
        )

    def tiktok_scrape_call(
        self,
        search_query: str,
        search_type: str = 'search',
        max_results: int = _DEFAULT_SOCIAL_RESULTS_LIMIT,
        timeout_secs: int = _DEFAULT_SOCIAL_TIMEOUT_SECS,
    ) -> _ActorCall:
        """Scrape TikTok via ``clockworks/tiktok-scraper``.

        Args:
            search_query: Username, hashtag, search keyword, or TikTok post URL.
            search_type: One of ``"search"``, ``"user"``, ``"hashtag"``, ``"post"``.
            max_results: Maximum number of items to return.
            timeout_secs: Maximum time to wait for the run to finish.

        Returns:
            The Actor call to run with :meth:`run_call` or :meth:`arun_call`.

        Raises:
            ValueError: If ``search_type`` is not recognised.
        """
        run_input: dict = {'resultsPerPage': max_results}
        if search_type == 'search':
            run_input['searchQueries'] = [search_query]
        elif search_type == 'user':
            run_input['profiles'] = [search_query.removeprefix('@')]
        elif search_type == 'hashtag':
            run_input['hashtags'] = [search_query.removeprefix('#')]
        elif search_type == 'post':
            run_input['postURLs'] = [search_query]
        else:
            msg = (
                f'Unsupported TikTok search_type {search_type!r}. '
                "Expected one of: ['search', 'user', 'hashtag', 'post']."
            )
            raise ValueError(msg)
        return _ActorCall(
            _TIKTOK_ACTOR_ID,
            run_input=run_input,
            timeout_secs=timeout_secs,
            dataset_items_limit=max_results,
        )

    def tiktok_scrape(
        self,
        search_query: str,
        search_type: str = 'search',
        max_results: int = _DEFAULT_SOCIAL_RESULTS_LIMIT,
        timeout_secs: int = _DEFAULT_SOCIAL_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Run :meth:`tiktok_scrape_call` and return a ``(run_details, items)`` tuple."""
        return self.run_call(
            self.tiktok_scrape_call(
                search_query=search_query, search_type=search_type, max_results=max_results, timeout_secs=timeout_secs
            )
        )

    async def atiktok_scrape(
        self,
        search_query: str,
        search_type: str = 'search',
        max_results: int = _DEFAULT_SOCIAL_RESULTS_LIMIT,
        timeout_secs: int = _DEFAULT_SOCIAL_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Async version of :meth:`tiktok_scrape`, on ``ApifyClientAsync``."""
        return await self.arun_call(
            self.tiktok_scrape_call(
                search_query=search_query, search_type=search_type, max_results=max_results, timeout_secs=timeout_secs
            )
        )

    def facebook_posts_scrape_call(
        self,
        page_url: str,
        max_results: int = _DEFAULT_SOCIAL_RESULTS_LIMIT,
        only_posts_newer_than: str | None = None,
        only_posts_older_than: str | None = None,
        timeout_secs: int = _DEFAULT_SOCIAL_TIMEOUT_SECS,
    ) -> _ActorCall:
        """Scrape Facebook page posts via ``apify/facebook-posts-scraper``.

        Args:
            page_url: Facebook page URL.
            max_results: Maximum number of posts to return.
            only_posts_newer_than: Optional date filter. Accepts ``YYYY-MM-DD``,
                ISO-8601, or relative (e.g. ``"1 day"``, ``"2 months"``).
            only_posts_older_than: Optional date filter. Accepts ``YYYY-MM-DD``,
                ISO-8601, or relative (e.g. ``"1 day"``, ``"2 months"``).
            timeout_secs: Maximum time to wait for the run to finish.

        Returns:
            The Actor call to run with :meth:`run_call` or :meth:`arun_call`.
        """
        run_input: dict = {
            'startUrls': [{'url': page_url}],
            'resultsLimit': max_results,
        }
        if only_posts_newer_than is not None:
            run_input['onlyPostsNewerThan'] = only_posts_newer_than
        if only_posts_older_than is not None:
            run_input['onlyPostsOlderThan'] = only_posts_older_than
        return _ActorCall(
            _FACEBOOK_ACTOR_ID,
            run_input=run_input,
            timeout_secs=timeout_secs,
            dataset_items_limit=max_results,
        )

    def facebook_posts_scrape(
        self,
        page_url: str,
        max_results: int = _DEFAULT_SOCIAL_RESULTS_LIMIT,
        only_posts_newer_than: str | None = None,
        only_posts_older_than: str | None = None,
        timeout_secs: int = _DEFAULT_SOCIAL_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Run :meth:`facebook_posts_scrape_call` and return a ``(run_details, items)`` tuple."""
        return self.run_call(
            self.facebook_posts_scrape_call(
                page_url=page_url,
                max_results=max_results,
                only_posts_newer_than=only_posts_newer_than,
                only_posts_older_than=only_posts_older_than,
                timeout_secs=timeout_secs,
            )
        )

    async def afacebook_posts_scrape(
        self,
        page_url: str,
        max_results: int = _DEFAULT_SOCIAL_RESULTS_LIMIT,
        only_posts_newer_than: str | None = None,
        only_posts_older_than: str | None = None,
        timeout_secs: int = _DEFAULT_SOCIAL_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Async version of :meth:`facebook_posts_scrape`, on ``ApifyClientAsync``."""
        return await self.arun_call(
            self.facebook_posts_scrape_call(
                page_url=page_url,
                max_results=max_results,
                only_posts_newer_than=only_posts_newer_than,
                only_posts_older_than=only_posts_older_than,
                timeout_secs=timeout_secs,
            )
        )

    @staticmethod
    def _build_instagram_url(search_type: str, search_query: str) -> str:
        """Build an Instagram URL from a username/hashtag/URL based on search type."""
        if search_query.startswith(('http://', 'https://')):
            return search_query
        if search_type == 'hashtag':
            tag = search_query.removeprefix('#')
            return f'https://www.instagram.com/explore/tags/{tag}/'
        if search_type == 'user':
            handle = search_query.removeprefix('@')
            return f'https://www.instagram.com/{handle}/'
        # post/comments expect a URL; if a bare ID is given, build a /p/ URL
        return f'https://www.instagram.com/p/{search_query}/'

    def youtube_scrape_call(
        self,
        search_query: str,
        search_type: str = 'search',
        max_results: int = _DEFAULT_YOUTUBE_MAX_RESULTS,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
    ) -> _ActorCall:
        """Scrape YouTube videos, channels, or search results.

        Uses ``streamers/youtube-scraper``.

        Args:
            search_query: Keyword for ``search`` mode, or a video/channel URL
                for ``video``/``channel`` modes.
            search_type: One of ``"search"``, ``"video"``, ``"channel"``.
            max_results: Maximum number of items to return.
            timeout_secs: Maximum time to wait for the run to finish.

        Returns:
            The Actor call to run with :meth:`run_call` or :meth:`arun_call`.

        Raises:
            ValueError: If ``search_type`` is not a supported value.
        """
        if search_type not in _YOUTUBE_SEARCH_TYPES:
            msg = f'Invalid search_type {search_type!r}; expected one of {_YOUTUBE_SEARCH_TYPES}.'
            raise ValueError(msg)

        run_input: dict = {'maxResults': max_results}
        if search_type == 'search':
            run_input['searchQueries'] = [search_query]
        else:
            run_input['startUrls'] = [{'url': search_query}]

        return _ActorCall(
            _YOUTUBE_SCRAPER_ACTOR_ID,
            run_input=run_input,
            timeout_secs=timeout_secs,
            dataset_items_limit=max_results,
        )

    def youtube_scrape(
        self,
        search_query: str,
        search_type: str = 'search',
        max_results: int = _DEFAULT_YOUTUBE_MAX_RESULTS,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Run :meth:`youtube_scrape_call` and return a ``(run_details, items)`` tuple."""
        return self.run_call(
            self.youtube_scrape_call(
                search_query=search_query, search_type=search_type, max_results=max_results, timeout_secs=timeout_secs
            )
        )

    async def ayoutube_scrape(
        self,
        search_query: str,
        search_type: str = 'search',
        max_results: int = _DEFAULT_YOUTUBE_MAX_RESULTS,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Async version of :meth:`youtube_scrape`, on ``ApifyClientAsync``."""
        return await self.arun_call(
            self.youtube_scrape_call(
                search_query=search_query, search_type=search_type, max_results=max_results, timeout_secs=timeout_secs
            )
        )

    def ecommerce_scrape_call(
        self,
        url: str,
        url_type: str = 'product',
        max_results: int = _DEFAULT_ECOMMERCE_MAX_RESULTS,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
    ) -> _ActorCall:
        """Extract product data from an e-commerce URL.

        Uses ``apify/e-commerce-scraping-tool``. ``url_type`` selects which
        Actor input field the URL is sent as: ``"product"`` -> ``detailsUrls``
        (a single product-detail page), ``"category"`` -> ``listingUrls``
        (a category / listing page that the Actor will expand into product
        results).

        Args:
            url: Product-detail or category / listing URL to scrape.
            url_type: One of ``"product"`` or ``"category"``.
            max_results: Maximum number of products to return.
            timeout_secs: Maximum time to wait for the run to finish.

        Returns:
            The Actor call to run with :meth:`run_call` or :meth:`arun_call`.

        Raises:
            ValueError: If ``url_type`` is not a supported value.
        """
        if url_type not in _ECOMMERCE_URL_TYPES:
            msg = f'Invalid url_type {url_type!r}; expected one of {_ECOMMERCE_URL_TYPES}.'
            raise ValueError(msg)

        input_key = 'detailsUrls' if url_type == 'product' else 'listingUrls'
        run_input: dict = {
            input_key: [{'url': url}],
            'maxProductResults': max_results,
        }
        return _ActorCall(
            _ECOMMERCE_SCRAPER_ACTOR_ID,
            run_input=run_input,
            timeout_secs=timeout_secs,
            dataset_items_limit=max_results,
        )

    def ecommerce_scrape(
        self,
        url: str,
        url_type: str = 'product',
        max_results: int = _DEFAULT_ECOMMERCE_MAX_RESULTS,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Run :meth:`ecommerce_scrape_call` and return a ``(run_details, items)`` tuple."""
        return self.run_call(
            self.ecommerce_scrape_call(url=url, url_type=url_type, max_results=max_results, timeout_secs=timeout_secs)
        )

    async def aecommerce_scrape(
        self,
        url: str,
        url_type: str = 'product',
        max_results: int = _DEFAULT_ECOMMERCE_MAX_RESULTS,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Async version of :meth:`ecommerce_scrape`, on ``ApifyClientAsync``."""
        return await self.arun_call(
            self.ecommerce_scrape_call(url=url, url_type=url_type, max_results=max_results, timeout_secs=timeout_secs)
        )

    def crawl_website_call(
        self,
        url: str,
        max_crawl_pages: int = _DEFAULT_MAX_CRAWL_PAGES,
        max_crawl_depth: int = _DEFAULT_MAX_CRAWL_DEPTH,
        crawler_type: CrawlerType = _DEFAULT_CRAWLER_TYPE,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
    ) -> _ActorCall:
        """Crawl a website and return page content.

        Uses ``apify/website-content-crawler``.

        Args:
            url: Seed URL to start crawling from.
            max_crawl_pages: Maximum number of pages to crawl.
            max_crawl_depth: Maximum link-follow depth from the seed URL.
            crawler_type: Crawler engine (e.g. ``"cheerio"``, ``"playwright:firefox"``).
            timeout_secs: Maximum time to wait for the run to finish.

        Returns:
            The Actor call to run with :meth:`run_call` or :meth:`arun_call`.
        """
        run_input: dict = {
            'startUrls': [{'url': url}],
            'maxCrawlPages': max_crawl_pages,
            'maxCrawlDepth': max_crawl_depth,
            'crawlerType': crawler_type,
        }
        return _ActorCall(
            _WEBSITE_CONTENT_CRAWLER_ACTOR_ID,
            run_input=run_input,
            timeout_secs=timeout_secs,
            dataset_items_limit=max_crawl_pages,
        )

    def crawl_website(
        self,
        url: str,
        max_crawl_pages: int = _DEFAULT_MAX_CRAWL_PAGES,
        max_crawl_depth: int = _DEFAULT_MAX_CRAWL_DEPTH,
        crawler_type: CrawlerType = _DEFAULT_CRAWLER_TYPE,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Run :meth:`crawl_website_call` and return a ``(run_details, items)`` tuple."""
        return self.run_call(
            self.crawl_website_call(
                url=url,
                max_crawl_pages=max_crawl_pages,
                max_crawl_depth=max_crawl_depth,
                crawler_type=crawler_type,
                timeout_secs=timeout_secs,
            )
        )

    async def acrawl_website(
        self,
        url: str,
        max_crawl_pages: int = _DEFAULT_MAX_CRAWL_PAGES,
        max_crawl_depth: int = _DEFAULT_MAX_CRAWL_DEPTH,
        crawler_type: CrawlerType = _DEFAULT_CRAWLER_TYPE,
        timeout_secs: int = _DEFAULT_RUN_TIMEOUT_SECS,
    ) -> tuple[Run, list[dict]]:
        """Async version of :meth:`crawl_website`, on ``ApifyClientAsync``."""
        return await self.arun_call(
            self.crawl_website_call(
                url=url,
                max_crawl_pages=max_crawl_pages,
                max_crawl_depth=max_crawl_depth,
                crawler_type=crawler_type,
                timeout_secs=timeout_secs,
            )
        )

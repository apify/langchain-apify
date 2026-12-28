"""Social-media Actor tools and their input schemas.

Each tool wraps a single Apify social-media Actor behind a simplified,
LLM-friendly interface returning the standard JSON envelope.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.tools import ArgsSchema
from pydantic import BaseModel, Field

from langchain_apify._client import (
    _FACEBOOK_ACTOR_ID,
    _INSTAGRAM_ACTOR_ID,
    _LINKEDIN_DETAIL_ACTOR_ID,
    _LINKEDIN_POSTS_ACTOR_ID,
    _LINKEDIN_SEARCH_ACTOR_ID,
    _TIKTOK_ACTOR_ID,
    _TWITTER_ACTOR_ID,
)
from langchain_apify._constants import (
    _DEFAULT_LINKEDIN_SEARCH_MAX_RESULTS,
    _DEFAULT_SOCIAL_RESULTS_LIMIT,
    _MAX_ITEMS_CAP,
)
from langchain_apify._error_messages import _NOTICE_TWITTER_DEMO
from langchain_apify._tools.base import _ApifyGenericTool, _ClientCall
from langchain_apify._types import (  # runtime-needed: pydantic Field annotations
    InstagramSearchType,
    TikTokSearchType,
    TwitterSearchMode,
    TwitterSort,
)

if TYPE_CHECKING:
    from langchain_core.tools import BaseTool


def _has_demo_items(items: list[dict]) -> bool:
    """Return True if the Twitter Actor returned demo placeholder items.

    The ``apidojo/twitter-scraper-lite`` Actor emits ``{"demo": true}`` items
    instead of real tweets when run on the Apify free plan. Real tweets never
    carry a truthy ``demo`` field.
    """
    return any(isinstance(item, dict) and item.get('demo') is True for item in items)


# ---------------------------------------------------------------------------
# Input schemas
# ---------------------------------------------------------------------------


class ApifyInstagramScraperInput(BaseModel):
    """Input schema for :class:`ApifyInstagramScraperTool`."""

    search_type: InstagramSearchType = Field(
        description=(
            'Type of data to scrape: "user" for a profile\'s posts, "hashtag" '
            'for posts under a tag, "post" for a single post, "comments" for '
            'comments on a post.'
        ),
    )
    search_query: str = Field(
        description=(
            'Username, hashtag, or a full Instagram URL including the scheme '
            '(e.g. https://www.instagram.com/p/ABC123/). For "comments" you must '
            'pass a full post URL.'
        ),
    )
    max_results: int = Field(
        default=_DEFAULT_SOCIAL_RESULTS_LIMIT,
        description=f'Maximum number of items to return (clamped to {_MAX_ITEMS_CAP} max).',
    )
    only_posts_newer_than: str | None = Field(
        default=None,
        description=(
            'Optional date filter. Accepts YYYY-MM-DD, ISO-8601, or relative '
            'values like "1 day", "2 months", "3 years".'
        ),
    )


class ApifyLinkedInProfilePostsInput(BaseModel):
    """Input schema for :class:`ApifyLinkedInProfilePostsTool`."""

    profile_url: str = Field(
        description='LinkedIn profile URL or username (e.g. "satyanadella" or "linkedin.com/in/satyanadella").',
    )
    max_results: int = Field(
        default=_DEFAULT_SOCIAL_RESULTS_LIMIT,
        description=f'Maximum number of posts to return (clamped to {_MAX_ITEMS_CAP} max).',
    )


class ApifyLinkedInProfileSearchInput(BaseModel):
    """Input schema for :class:`ApifyLinkedInProfileSearchTool`."""

    query: str = Field(description='Search keywords (e.g. name, title, company).')
    max_results: int = Field(
        default=_DEFAULT_LINKEDIN_SEARCH_MAX_RESULTS,
        description=f'Maximum number of profiles to return (clamped to {_MAX_ITEMS_CAP} max).',
    )


class ApifyLinkedInProfileDetailInput(BaseModel):
    """Input schema for :class:`ApifyLinkedInProfileDetailTool`."""

    profile_url: str = Field(
        description='LinkedIn profile URL, username, or URN (e.g. "neal-mohan").',
    )
    include_email: bool = Field(
        default=False,
        description='If True, attempt to include the profile email when available.',
    )


class ApifyTwitterScraperInput(BaseModel):
    """Input schema for :class:`ApifyTwitterScraperTool`."""

    search_query: str = Field(description='Search term, Twitter handle, or tweet URL.')
    search_mode: TwitterSearchMode = Field(
        default='search',
        description=(
            'Scraping mode: "search" for keyword search, "user" for a handle\'s '
            'tweets, "replies" for a tweet URL\'s replies.'
        ),
    )
    max_results: int = Field(
        default=_DEFAULT_SOCIAL_RESULTS_LIMIT,
        description=f'Maximum number of tweets to return (clamped to {_MAX_ITEMS_CAP} max).',
    )
    start: str | None = Field(
        default=None,
        description='Optional start date - only return tweets newer than this date.',
    )
    end: str | None = Field(
        default=None,
        description='Optional end date - only return tweets older than this date.',
    )
    sort: TwitterSort | None = Field(
        default=None,
        description='Optional sort order: "Latest" for most recent first, "Top" for most popular.',
    )


class ApifyTikTokScraperInput(BaseModel):
    """Input schema for :class:`ApifyTikTokScraperTool`."""

    search_query: str = Field(description='Username, hashtag, search keyword, or TikTok post URL.')
    search_type: TikTokSearchType = Field(
        default='search',
        description=(
            'Type of content to scrape: "search" for keyword search, "user" for '
            'a profile\'s videos, "hashtag" for videos under a tag, "post" for a '
            'specific TikTok post URL.'
        ),
    )
    max_results: int = Field(
        default=_DEFAULT_SOCIAL_RESULTS_LIMIT,
        description=f'Maximum number of items to return (clamped to {_MAX_ITEMS_CAP} max).',
    )


class ApifyFacebookPostsScraperInput(BaseModel):
    """Input schema for :class:`ApifyFacebookPostsScraperTool`."""

    page_url: str = Field(description='Facebook page URL to scrape (public pages only).')
    max_results: int = Field(
        default=_DEFAULT_SOCIAL_RESULTS_LIMIT,
        description=f'Maximum number of posts to return (clamped to {_MAX_ITEMS_CAP} max).',
    )
    only_posts_newer_than: str | None = Field(
        default=None,
        description=(
            'Optional date filter. Accepts YYYY-MM-DD, ISO-8601, or relative '
            'values like "1 day", "2 months", "3 years".'
        ),
    )
    only_posts_older_than: str | None = Field(
        default=None,
        description=(
            'Optional date filter. Accepts YYYY-MM-DD, ISO-8601, or relative '
            'values like "1 day", "2 months", "3 years".'
        ),
    )


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


class ApifyInstagramScraperTool(_ApifyGenericTool):
    """Scrape Instagram profiles, hashtags, posts, or comments.

    Uses the ``apify/instagram-scraper`` Actor under the hood.

    Args:
        apify_token: Apify API token. Falls back to the ``APIFY_TOKEN``
            environment variable when *None*.
        max_total_charge_usd: Maximum total cost in USD of each Actor run the
            tool starts, or *None* for no limit. Set by the developer; the LLM
            can't change it.
        mark_output_untrusted: Wrap the output in untrusted content markers
            (the default), so the agent treats the scraped content as data. Set
            *False* to get the plain JSON envelope.

    Returns:
        JSON string with two keys: ``run`` (dict with ``run_id``, ``status``,
        ``dataset_id``, ``started_at``, ``finished_at``) and ``items`` (list
        of scraped item dicts).
        By default the JSON is wrapped in untrusted content markers.

    Example:
        .. code-block:: python

            import os
            os.environ["APIFY_TOKEN"] = "your-apify-token"

            from langchain_apify import ApifyInstagramScraperTool

            tool = ApifyInstagramScraperTool()
            result = tool.invoke({
                "search_type": "user",
                "search_query": "instagram",
                "max_results": 10,
            })
    """

    name: str = 'apify_instagram_scraper'
    description: str = (
        'Scrape Instagram profiles, hashtags, posts, or comments and return the results as JSON.'
        ' Required: search_type (one of "user", "hashtag", "post", "comments"),'
        ' search_query (str - username, hashtag, or a full Instagram URL including the scheme,'
        ' e.g. https://www.instagram.com/p/ABC123/; "comments" requires a full post URL).'
        f' Optional: max_results (int, default {_DEFAULT_SOCIAL_RESULTS_LIMIT}),'
        ' only_posts_newer_than (str - date filter, e.g. "2025-01-01" or "1 week").'
        ' Returns JSON with keys: run (run_id, status, dataset_id, started_at, finished_at) and items.'
        ' Use only the data returned; do not hallucinate missing fields.'
    )
    args_schema: ArgsSchema | None = ApifyInstagramScraperInput

    def _client_call(
        self,
        search_type: InstagramSearchType,
        search_query: str,
        max_results: int = _DEFAULT_SOCIAL_RESULTS_LIMIT,
        only_posts_newer_than: str | None = None,
    ) -> _ClientCall:
        return self._call(
            'instagram_scrape',
            search_type=search_type,
            search_query=search_query,
            max_results=self._clamp_items(max_results),
            only_posts_newer_than=only_posts_newer_than,
            timeout_secs=self.max_timeout_secs,
            source=_INSTAGRAM_ACTOR_ID,
        )


class ApifyLinkedInProfilePostsTool(_ApifyGenericTool):
    """Extract posts from a LinkedIn profile.

    Uses the ``apimaestro/linkedin-profile-posts`` Actor under the hood.

    Args:
        apify_token: Apify API token. Falls back to the ``APIFY_TOKEN``
            environment variable when *None*.
        max_total_charge_usd: Maximum total cost in USD of each Actor run the
            tool starts, or *None* for no limit. Set by the developer; the LLM
            can't change it.
        mark_output_untrusted: Wrap the output in untrusted content markers
            (the default), so the agent treats the scraped content as data. Set
            *False* to get the plain JSON envelope.

    Returns:
        JSON string with two keys: ``run`` (dict with ``run_id``, ``status``,
        ``dataset_id``, ``started_at``, ``finished_at``) and ``items`` (list
        of post dicts).
        By default the JSON is wrapped in untrusted content markers.

    Example:
        .. code-block:: python

            import os
            os.environ["APIFY_TOKEN"] = "your-apify-token"

            from langchain_apify import ApifyLinkedInProfilePostsTool

            tool = ApifyLinkedInProfilePostsTool()
            result = tool.invoke({
                "profile_url": "https://www.linkedin.com/in/satyanadella",
                "max_results": 10,
            })
    """

    name: str = 'apify_linkedin_profile_posts'
    description: str = (
        'Extract posts from a LinkedIn profile and return them as JSON.'
        ' Required: profile_url (str - LinkedIn profile URL or username, e.g. "satyanadella").'
        f' Optional: max_results (int, default {_DEFAULT_SOCIAL_RESULTS_LIMIT}).'
        ' Returns JSON with keys: run (run_id, status, dataset_id, started_at, finished_at) and items.'
        ' Use only the data returned; do not hallucinate missing fields.'
    )
    args_schema: ArgsSchema | None = ApifyLinkedInProfilePostsInput

    def _client_call(
        self,
        profile_url: str,
        max_results: int = _DEFAULT_SOCIAL_RESULTS_LIMIT,
    ) -> _ClientCall:
        return self._call(
            'linkedin_profile_posts',
            profile_url=profile_url,
            max_results=self._clamp_items(max_results),
            timeout_secs=self.max_timeout_secs,
            source=_LINKEDIN_POSTS_ACTOR_ID,
        )


class ApifyLinkedInProfileSearchTool(_ApifyGenericTool):
    """Search for LinkedIn profiles by keyword or criteria.

    Uses the ``harvestapi/linkedin-profile-search`` Actor under the hood.

    Args:
        apify_token: Apify API token. Falls back to the ``APIFY_TOKEN``
            environment variable when *None*.
        max_total_charge_usd: Maximum total cost in USD of each Actor run the
            tool starts, or *None* for no limit. Set by the developer; the LLM
            can't change it.
        mark_output_untrusted: Wrap the output in untrusted content markers
            (the default), so the agent treats the scraped content as data. Set
            *False* to get the plain JSON envelope.

    Returns:
        JSON string with two keys: ``run`` (dict with ``run_id``, ``status``,
        ``dataset_id``, ``started_at``, ``finished_at``) and ``items`` (list
        of profile dicts).
        By default the JSON is wrapped in untrusted content markers.

    Example:
        .. code-block:: python

            import os
            os.environ["APIFY_TOKEN"] = "your-apify-token"

            from langchain_apify import ApifyLinkedInProfileSearchTool

            tool = ApifyLinkedInProfileSearchTool()
            result = tool.invoke({
                "query": "Founder",
                "max_results": 10,
            })
    """

    name: str = 'apify_linkedin_profile_search'
    description: str = (
        'Search for LinkedIn profiles by keyword (name, title, company) and return matching profiles as JSON.'
        ' Required: query (str - search keywords).'
        f' Optional: max_results (int, default {_DEFAULT_LINKEDIN_SEARCH_MAX_RESULTS}).'
        ' Returns JSON with keys: run (run_id, status, dataset_id, started_at, finished_at) and items.'
        ' Use only the data returned; do not hallucinate missing fields.'
    )
    args_schema: ArgsSchema | None = ApifyLinkedInProfileSearchInput

    def _client_call(
        self,
        query: str,
        max_results: int = _DEFAULT_LINKEDIN_SEARCH_MAX_RESULTS,
    ) -> _ClientCall:
        return self._call(
            'linkedin_profile_search',
            query=query,
            max_results=self._clamp_items(max_results),
            timeout_secs=self.max_timeout_secs,
            source=_LINKEDIN_SEARCH_ACTOR_ID,
        )


class ApifyLinkedInProfileDetailTool(_ApifyGenericTool):
    """Retrieve detailed information from a specific LinkedIn profile.

    Uses the ``apimaestro/linkedin-profile-detail`` Actor under the hood.

    Args:
        apify_token: Apify API token. Falls back to the ``APIFY_TOKEN``
            environment variable when *None*.
        max_total_charge_usd: Maximum total cost in USD of each Actor run the
            tool starts, or *None* for no limit. Set by the developer; the LLM
            can't change it.
        mark_output_untrusted: Wrap the output in untrusted content markers
            (the default), so the agent treats the scraped content as data. Set
            *False* to get the plain JSON envelope.

    Returns:
        JSON string with two keys: ``run`` (dict with ``run_id``, ``status``,
        ``dataset_id``, ``started_at``, ``finished_at``) and ``items`` (typically
        a single-element list with the profile dict).
        By default the JSON is wrapped in untrusted content markers.

    Example:
        .. code-block:: python

            import os
            os.environ["APIFY_TOKEN"] = "your-apify-token"

            from langchain_apify import ApifyLinkedInProfileDetailTool

            tool = ApifyLinkedInProfileDetailTool()
            result = tool.invoke({
                "profile_url": "https://www.linkedin.com/in/neal-mohan",
            })
    """

    name: str = 'apify_linkedin_profile_detail'
    description: str = (
        'Retrieve detailed information from a specific LinkedIn profile and return it as JSON.'
        ' Required: profile_url (str - LinkedIn profile URL, username, or URN, e.g. "neal-mohan").'
        ' Optional: include_email (bool, default False - include profile email if available).'
        ' Returns JSON with keys: run (run_id, status, dataset_id, started_at, finished_at) and items.'
        ' Use only the data returned; do not hallucinate missing fields.'
    )
    args_schema: ArgsSchema | None = ApifyLinkedInProfileDetailInput

    def _client_call(
        self,
        profile_url: str,
        *,
        include_email: bool = False,
    ) -> _ClientCall:
        return self._call(
            'linkedin_profile_detail',
            profile_url=profile_url,
            include_email=include_email,
            timeout_secs=self.max_timeout_secs,
            source=_LINKEDIN_DETAIL_ACTOR_ID,
        )


class ApifyTwitterScraperTool(_ApifyGenericTool):
    """Scrape tweets, profiles, or replies from Twitter/X.

    Uses the ``apidojo/twitter-scraper-lite`` Actor under the hood.

    Args:
        apify_token: Apify API token. Falls back to the ``APIFY_TOKEN``
            environment variable when *None*.
        max_total_charge_usd: Maximum total cost in USD of each Actor run the
            tool starts, or *None* for no limit. Set by the developer; the LLM
            can't change it.
        mark_output_untrusted: Wrap the output in untrusted content markers
            (the default), so the agent treats the scraped content as data. Set
            *False* to get the plain JSON envelope.

    Returns:
        JSON string with two keys: ``run`` (dict with ``run_id``, ``status``,
        ``dataset_id``, ``started_at``, ``finished_at``) and ``items`` (list
        of tweet dicts).
        By default the JSON is wrapped in untrusted content markers.

    Example:
        .. code-block:: python

            import os
            os.environ["APIFY_TOKEN"] = "your-apify-token"

            from langchain_apify import ApifyTwitterScraperTool

            tool = ApifyTwitterScraperTool()
            result = tool.invoke({
                "search_query": "apify",
                "search_mode": "search",
                "max_results": 20,
            })
    """

    name: str = 'apify_twitter_scraper'
    description: str = (
        'Scrape tweets from Twitter/X by search term, user handle, or tweet URL and return them as JSON.'
        ' Required: search_query (str - search term, handle, or tweet URL).'
        ' Optional: search_mode (one of "search", "user", "replies"; default "search"),'
        f' max_results (int, default {_DEFAULT_SOCIAL_RESULTS_LIMIT}),'
        ' start (str - ISO date, only return tweets newer than this date),'
        ' end (str - ISO date, only return tweets older than this date),'
        ' sort (one of "Latest", "Top" - sort order for results).'
        ' Returns JSON with keys: run (run_id, status, dataset_id, started_at, finished_at) and items.'
        ' Use only the data returned; do not hallucinate missing fields.'
    )
    args_schema: ArgsSchema | None = ApifyTwitterScraperInput

    def _client_call(
        self,
        search_query: str,
        *,
        search_mode: TwitterSearchMode = 'search',
        max_results: int = _DEFAULT_SOCIAL_RESULTS_LIMIT,
        start: str | None = None,
        end: str | None = None,
        sort: TwitterSort | None = None,
    ) -> _ClientCall:
        return self._call(
            'twitter_scrape',
            search_query=search_query,
            search_mode=search_mode,
            max_results=self._clamp_items(max_results),
            start=start,
            end=end,
            sort=sort,
            timeout_secs=self.max_timeout_secs,
            source=_TWITTER_ACTOR_ID,
        )

    def _format_result(self, result: tuple) -> str:
        run, items = result
        notice = _NOTICE_TWITTER_DEMO if _has_demo_items(items) else None
        return self._envelope(run, items, notice=notice)


class ApifyTikTokScraperTool(_ApifyGenericTool):
    """Scrape TikTok videos, profiles, or hashtag content.

    Uses the ``clockworks/tiktok-scraper`` Actor under the hood.

    Args:
        apify_token: Apify API token. Falls back to the ``APIFY_TOKEN``
            environment variable when *None*.
        max_total_charge_usd: Maximum total cost in USD of each Actor run the
            tool starts, or *None* for no limit. Set by the developer; the LLM
            can't change it.
        mark_output_untrusted: Wrap the output in untrusted content markers
            (the default), so the agent treats the scraped content as data. Set
            *False* to get the plain JSON envelope.

    Returns:
        JSON string with two keys: ``run`` (dict with ``run_id``, ``status``,
        ``dataset_id``, ``started_at``, ``finished_at``) and ``items`` (list
        of TikTok item dicts).
        By default the JSON is wrapped in untrusted content markers.

    Example:
        .. code-block:: python

            import os
            os.environ["APIFY_TOKEN"] = "your-apify-token"

            from langchain_apify import ApifyTikTokScraperTool

            tool = ApifyTikTokScraperTool()
            result = tool.invoke({
                "search_query": "cooking",
                "search_type": "search",
                "max_results": 20,
            })
    """

    name: str = 'apify_tiktok_scraper'
    description: str = (
        'Scrape TikTok by search keyword, profile, hashtag, or post URL and return the results as JSON.'
        ' Required: search_query (str - keyword, username, hashtag, or TikTok post URL).'
        ' Optional: search_type (one of "search", "user", "hashtag", "post"; default "search"),'
        f' max_results (int, default {_DEFAULT_SOCIAL_RESULTS_LIMIT}).'
        ' Returns JSON with keys: run (run_id, status, dataset_id, started_at, finished_at) and items.'
        ' Use only the data returned; do not hallucinate missing fields.'
    )
    args_schema: ArgsSchema | None = ApifyTikTokScraperInput

    def _client_call(
        self,
        search_query: str,
        search_type: TikTokSearchType = 'search',
        max_results: int = _DEFAULT_SOCIAL_RESULTS_LIMIT,
    ) -> _ClientCall:
        return self._call(
            'tiktok_scrape',
            search_query=search_query,
            search_type=search_type,
            max_results=self._clamp_items(max_results),
            timeout_secs=self.max_timeout_secs,
            source=_TIKTOK_ACTOR_ID,
        )


class ApifyFacebookPostsScraperTool(_ApifyGenericTool):
    """Scrape public Facebook page posts.

    Uses the ``apify/facebook-posts-scraper`` Actor under the hood.
    Only public Facebook pages are supported - personal profiles cannot
    be scraped.

    Args:
        apify_token: Apify API token. Falls back to the ``APIFY_TOKEN``
            environment variable when *None*.
        max_total_charge_usd: Maximum total cost in USD of each Actor run the
            tool starts, or *None* for no limit. Set by the developer; the LLM
            can't change it.
        mark_output_untrusted: Wrap the output in untrusted content markers
            (the default), so the agent treats the scraped content as data. Set
            *False* to get the plain JSON envelope.

    Returns:
        JSON string with two keys: ``run`` (dict with ``run_id``, ``status``,
        ``dataset_id``, ``started_at``, ``finished_at``) and ``items`` (list
        of post dicts).
        By default the JSON is wrapped in untrusted content markers.

    Example:
        .. code-block:: python

            import os
            os.environ["APIFY_TOKEN"] = "your-apify-token"

            from langchain_apify import ApifyFacebookPostsScraperTool

            tool = ApifyFacebookPostsScraperTool()
            result = tool.invoke({
                "page_url": "https://www.facebook.com/humansofnewyork/",
                "max_results": 20,
            })
    """

    name: str = 'apify_facebook_posts_scraper'
    description: str = (
        'Scrape posts from a public Facebook page and return them as JSON.'
        ' Required: page_url (str - Facebook page URL; personal profiles are not supported).'
        f' Optional: max_results (int, default {_DEFAULT_SOCIAL_RESULTS_LIMIT}),'
        ' only_posts_newer_than (str - date filter, e.g. "2025-01-01" or "1 week"),'
        ' only_posts_older_than (str - date filter, e.g. "2025-01-01" or "1 week").'
        ' Returns JSON with keys: run (run_id, status, dataset_id, started_at, finished_at) and items.'
        ' Use only the data returned; do not hallucinate missing fields.'
    )
    args_schema: ArgsSchema | None = ApifyFacebookPostsScraperInput

    def _client_call(
        self,
        page_url: str,
        max_results: int = _DEFAULT_SOCIAL_RESULTS_LIMIT,
        only_posts_newer_than: str | None = None,
        only_posts_older_than: str | None = None,
    ) -> _ClientCall:
        return self._call(
            'facebook_posts_scrape',
            page_url=page_url,
            max_results=self._clamp_items(max_results),
            only_posts_newer_than=only_posts_newer_than,
            only_posts_older_than=only_posts_older_than,
            timeout_secs=self.max_timeout_secs,
            source=_FACEBOOK_ACTOR_ID,
        )


# Convenience tool-class list for selective agent binding.
APIFY_SOCIAL_TOOLS: list[type[BaseTool]] = [
    ApifyInstagramScraperTool,
    ApifyLinkedInProfilePostsTool,
    ApifyLinkedInProfileSearchTool,
    ApifyLinkedInProfileDetailTool,
    ApifyTwitterScraperTool,
    ApifyTikTokScraperTool,
    ApifyFacebookPostsScraperTool,
]

"""Smoke tests that run each search and social tool once against its live Actor.

Each test asks for a single result. A full pass costs about $0.18. They run
weekly through ``poe live-scraper-tests``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from langchain_apify import (
    ApifyEcommerceScraperTool,
    ApifyFacebookPostsScraperTool,
    ApifyGoogleMapsTool,
    ApifyGoogleSearchTool,
    ApifyInstagramScraperTool,
    ApifyLinkedInProfileDetailTool,
    ApifyLinkedInProfilePostsTool,
    ApifyLinkedInProfileSearchTool,
    ApifyRAGWebBrowserTool,
    ApifyTikTokScraperTool,
    ApifyTwitterScraperTool,
    ApifyWebCrawlerTool,
    ApifyYouTubeScraperTool,
)
from langchain_apify._utils import _resolve_apify_token
from tests.integration_tests.conftest import payload

if TYPE_CHECKING:
    from collections.abc import Callable

    from langchain_core.tools import BaseTool

pytestmark = [
    pytest.mark.live_scrapers,
    pytest.mark.skipif(not _resolve_apify_token(), reason='APIFY_TOKEN not set'),
]

# Targets are Apify's own pages and accounts, or the platform's own account where Apify has no
# reachable one. The LinkedIn profile tools only take personal profiles, so they use a public figure.
#
# Each charge limit is the lowest the Actor accepts, or $0.05 where it sets no minimum.
# The website content crawler bills platform usage, not events, so it gets none.
_CASES = [
    pytest.param(
        ApifyGoogleSearchTool,
        0.5,
        {'query': 'apify web scraping', 'max_results': 1},
        id='google-search',
    ),
    pytest.param(
        ApifyWebCrawlerTool,
        None,
        {'url': 'https://docs.apify.com', 'max_crawl_pages': 1, 'max_crawl_depth': 0},
        id='web-crawler',
    ),
    pytest.param(
        ApifyRAGWebBrowserTool,
        0.05,
        {'query': 'https://docs.apify.com', 'max_results': 1},
        id='rag-web-browser',
    ),
    pytest.param(
        ApifyGoogleMapsTool,
        0.5,
        {'query': 'Apify Prague', 'max_results': 1},
        id='google-maps',
    ),
    pytest.param(
        ApifyYouTubeScraperTool,
        0.05,
        {'search_query': 'https://www.youtube.com/@Apify', 'search_type': 'channel', 'max_results': 1},
        id='youtube',
    ),
    pytest.param(
        ApifyEcommerceScraperTool,
        1.0,
        {
            'url': 'https://warehouse-theme-metal.myshopify.com/collections/sales',
            'url_type': 'category',
            'max_results': 1,
        },
        id='ecommerce',
    ),
    pytest.param(
        ApifyInstagramScraperTool,
        0.05,
        {'search_type': 'user', 'search_query': 'instagram', 'max_results': 1},
        id='instagram',
    ),
    pytest.param(
        ApifyLinkedInProfilePostsTool,
        0.05,
        {'profile_url': 'https://www.linkedin.com/in/satyanadella/', 'max_results': 1},
        id='linkedin-posts',
    ),
    pytest.param(
        ApifyLinkedInProfileSearchTool,
        0.2,
        {'query': 'Apify', 'max_results': 1},
        id='linkedin-search',
    ),
    pytest.param(
        ApifyLinkedInProfileDetailTool,
        0.05,
        {'profile_url': 'https://www.linkedin.com/in/satyanadella/'},
        id='linkedin-detail',
    ),
    pytest.param(
        ApifyTwitterScraperTool,
        0.05,
        {'search_query': 'apify', 'search_mode': 'user', 'max_results': 1},
        id='twitter',
    ),
    pytest.param(
        ApifyTikTokScraperTool,
        0.5,
        {'search_query': 'apifytech', 'search_type': 'user', 'max_results': 1},
        id='tiktok',
    ),
    pytest.param(
        ApifyFacebookPostsScraperTool,
        0.05,
        {'page_url': 'https://www.facebook.com/facebook', 'max_results': 1},
        id='facebook',
    ),
]


@pytest.mark.parametrize(('tool_class', 'max_total_charge_usd', 'tool_input'), _CASES)
def test_tool_smoke(
    tool_class: Callable[..., BaseTool],
    max_total_charge_usd: float | None,
    tool_input: dict[str, Any],
) -> None:
    # Raise on a failed run, so the test reports the platform's error instead of failing to parse it as JSON.
    tool = tool_class(max_total_charge_usd=max_total_charge_usd, handle_tool_error=False)

    parsed = payload(tool.invoke(tool_input))

    assert parsed['run']['status'] == 'SUCCEEDED'
    assert parsed['items'], 'the run returned no items'
    # Some Actors report a failed scrape as an item with an error key, not as a failed run.
    assert 'error' not in parsed['items'][0], parsed['items'][0]
    # The crawler and RAG tools reduce items to url, title and content, so a page they failed to read has no content.
    if 'content' in parsed['items'][0]:
        assert parsed['items'][0]['content'], parsed['items'][0]
    # A notice flags placeholder data, such as the Twitter Actor's demo items on the free plan.
    assert 'notice' not in parsed, parsed.get('notice')

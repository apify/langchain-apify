"""Integration smoke tests for the search and social tools.

Each test runs the tool's Actor once with the smallest input it accepts (one
result, or one crawled page) and checks that the run succeeded and returned
data. They require the ``APIFY_TOKEN`` environment variable, and one pass of
all of them costs about $0.18 in Actor charges, most of it the LinkedIn
profile search.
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

pytestmark = pytest.mark.skipif(
    not _resolve_apify_token(),
    reason='APIFY_TOKEN not set',
)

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
        {'query': 'what is apify?', 'max_results': 1},
        id='rag-web-browser',
    ),
    pytest.param(
        ApifyGoogleMapsTool,
        0.5,
        {'query': 'coffee in San Francisco', 'max_results': 1},
        id='google-maps',
    ),
    pytest.param(
        ApifyYouTubeScraperTool,
        0.05,
        {'search_query': 'python tutorial', 'max_results': 1},
        id='youtube',
    ),
    pytest.param(
        ApifyEcommerceScraperTool,
        1.0,
        {'url': 'https://www.ebay.com/b/Laptops/175672', 'url_type': 'category', 'max_results': 1},
        id='ecommerce',
    ),
    pytest.param(
        ApifyInstagramScraperTool,
        0.05,
        {'search_type': 'hashtag', 'search_query': 'webdevelopment', 'max_results': 1},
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
        {'query': 'software engineer', 'max_results': 1},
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
        {'search_query': 'web scraping', 'max_results': 1},
        id='twitter',
    ),
    pytest.param(
        ApifyTikTokScraperTool,
        0.5,
        {'search_query': 'python', 'search_type': 'hashtag', 'max_results': 1},
        id='tiktok',
    ),
    pytest.param(
        ApifyFacebookPostsScraperTool,
        0.05,
        {'page_url': 'https://www.facebook.com/humansofnewyork/', 'max_results': 1},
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
    # A notice flags placeholder data, such as the Twitter Actor's demo items on the free plan.
    assert 'notice' not in parsed, parsed.get('notice')

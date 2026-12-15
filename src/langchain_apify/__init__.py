"""LangChain integration for the Apify platform. The public API is what this module exports in ``__all__``."""

from importlib import metadata

from langchain_apify._document_loaders import ApifyCrawlLoader, ApifyDatasetLoader
from langchain_apify._retrievers import ApifySearchRetriever
from langchain_apify._tools import (
    APIFY_CORE_TOOLS,
    APIFY_SEARCH_TOOLS,
    APIFY_SOCIAL_TOOLS,
    ApifyActorsTool,
    ApifyEcommerceScraperTool,
    ApifyFacebookPostsScraperTool,
    ApifyGetDatasetItemsTool,
    ApifyGoogleMapsTool,
    ApifyGoogleSearchTool,
    ApifyInstagramScraperTool,
    ApifyLinkedInProfileDetailTool,
    ApifyLinkedInProfilePostsTool,
    ApifyLinkedInProfileSearchTool,
    ApifyRAGWebBrowserTool,
    ApifyRunActorAndGetDatasetTool,
    ApifyRunActorTool,
    ApifyRunTaskAndGetDatasetTool,
    ApifyRunTaskTool,
    ApifyScrapeUrlTool,
    ApifyTikTokScraperTool,
    ApifyTwitterScraperTool,
    ApifyWebCrawlerTool,
    ApifyYouTubeScraperTool,
)
from langchain_apify._wrappers import ApifyWrapper

try:
    __version__ = metadata.version(__package__) if __package__ is not None else ''
except metadata.PackageNotFoundError:
    __version__ = ''
del metadata  # optional, avoids polluting the results of dir(__package__)

__all__ = [  # noqa: RUF022 - grouped by tool family
    # Existing components (backward-compatible)
    'ApifyActorsTool',
    'ApifyCrawlLoader',
    'ApifyDatasetLoader',
    'ApifySearchRetriever',
    'ApifyWrapper',
    # Core generic tools
    'ApifyGetDatasetItemsTool',
    'ApifyRunActorAndGetDatasetTool',
    'ApifyRunActorTool',
    'ApifyRunTaskAndGetDatasetTool',
    'ApifyRunTaskTool',
    'ApifyScrapeUrlTool',
    # Social media Actor tools
    'ApifyFacebookPostsScraperTool',
    'ApifyInstagramScraperTool',
    'ApifyLinkedInProfileDetailTool',
    'ApifyLinkedInProfilePostsTool',
    'ApifyLinkedInProfileSearchTool',
    'ApifyTikTokScraperTool',
    'ApifyTwitterScraperTool',
    # Search & crawling tools
    'ApifyGoogleSearchTool',
    'ApifyWebCrawlerTool',
    'ApifyRAGWebBrowserTool',
    'ApifyGoogleMapsTool',
    'ApifyYouTubeScraperTool',
    'ApifyEcommerceScraperTool',
    # Tool group lists
    'APIFY_CORE_TOOLS',
    'APIFY_SOCIAL_TOOLS',
    'APIFY_SEARCH_TOOLS',
    # Meta
    '__version__',
]

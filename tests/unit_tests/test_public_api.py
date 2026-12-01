"""The public API is what the package root exports. The implementation modules are private."""

from __future__ import annotations

import importlib

import pytest

import langchain_apify


@pytest.mark.parametrize('module', ['document_loaders', 'retrievers', 'tools', 'wrappers'])
def test_implementation_modules_are_private(module: str) -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(f'langchain_apify.{module}')


def test_the_root_exports_exactly_the_public_api() -> None:
    public_names = {name for name in dir(langchain_apify) if not name.startswith('_')}
    assert public_names == {name for name in langchain_apify.__all__ if not name.startswith('_')}


def test_every_name_in_all_is_importable() -> None:
    for name in langchain_apify.__all__:
        assert hasattr(langchain_apify, name), name

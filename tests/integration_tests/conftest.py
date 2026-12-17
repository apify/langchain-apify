from __future__ import annotations

import json
import re
from typing import Any

_WRAPPER = re.compile(
    r'\A<<<EXTERNAL_UNTRUSTED_CONTENT id=(?P<id>[0-9a-f]{16})>>>\n.*?\n.*?\n(?P<content>.*)\n'
    r'<<<END_EXTERNAL_UNTRUSTED_CONTENT id=(?P=id)>>>\Z',
    re.DOTALL,
)


def payload(result: str) -> Any:
    """Return the tool's JSON envelope, first checking and removing the untrusted content markers, if any."""
    if result.startswith('<<<EXTERNAL_UNTRUSTED_CONTENT'):
        match = _WRAPPER.match(result)
        assert match, result[:300]
        result = match['content']
    return json.loads(result)

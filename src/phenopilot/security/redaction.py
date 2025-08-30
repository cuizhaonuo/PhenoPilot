"""Secret and sensitive-data redaction.

PRD 16.1 / 20: before submitting content to the model or writing logs, filter
API keys, access tokens, private keys, connection strings and unrelated
personal data. Suspected secrets are blocked by default, never echoed.

This module is intentionally dependency-free and deterministic so it can be
used from hooks, config loading and error paths (all of which must be fast).
"""

from __future__ import annotations

import logging
import re
from typing import Any

# Deterministic patterns for well-known credential formats. Each match is
# replaced with a stable placeholder; no reversible encoding is performed.
_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "anthropic_api_key",
        re.compile(r"sk-ant-[A-Za-z0-9_\-]{16,}"),
    ),
    (
        "generic_api_key",
        re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}\b"),
    ),
    (
        "github_token",
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b"),
    ),
    (
        "aws_access_key",
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    ),
    (
        "slack_token",
        re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b"),
    ),
    (
        "google_api_key",
        re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"),
    ),
    (
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"),
    ),
    (
        "bearer_token",
        re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{20,}"),
    ),
    (
        "private_key_block",
        re.compile(
            r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY(?: BLOCK)?-----"
            r".*?-----END (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY(?: BLOCK)?-----",
            re.DOTALL,
        ),
    ),
    (
        "connection_url",
        re.compile(
            r"(?i)\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqps?|https?)://"
            r"[^\s:/@]+:[^\s/@]+@[^\s]+"
        ),
    ),
    (
        "assigned_credential_pair",
        re.compile(
            r"(?i)\b(?:api[_-]?key|secret|password|passwd|pwd|access[_-]?token|refresh[_-]?token"
            r"|auth[_-]?token|client[_-]?secret|private[_-]?key)\b"
            r"(\s*[:=]\s*)(?!false|true|null|none|\"\")"
            r"([\"']?)[A-Za-z0-9._~+/=\-]{8,}\2"
        ),
    ),
)

PLACEHOLDER = "[REDACTED]"

# Keys whose *entire* value is sensitive whenever they appear in mappings.
SENSITIVE_KEY_NAMES = frozenset(
    {
        "api_key",
        "api-key",
        "apikey",
        "secret",
        "secret_key",
        "client_secret",
        "access_token",
        "refresh_token",
        "auth_token",
        "authorization",
        "password",
        "passwd",
        "private_key",
        "token",
        "credentials",
        "anthropic_api_key",
    }
)


def contains_secret(text: str) -> bool:
    """Return True when ``text`` matches any known secret pattern."""
    return any(pattern.search(text) for _, pattern in _PATTERNS)


def redact_text(text: str) -> str:
    """Replace every credential-like substring with a stable placeholder."""
    result = text
    for _, pattern in _PATTERNS:
        result = pattern.sub(PLACEHOLDER, result)
    return result


def redact_dict(value: Any) -> Any:
    """Recursively redact a mapping/list structure.

    - values under sensitive keys are dropped entirely (not just masked)
    - remaining strings are pattern-redacted
    - non-string scalars pass through unchanged
    """
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            if isinstance(key, str) and key.strip().lower() in SENSITIVE_KEY_NAMES:
                cleaned[key] = PLACEHOLDER
                continue
            cleaned[key] = redact_dict(item)
        return cleaned
    if isinstance(value, (list, tuple)):
        cleaned_list = [redact_dict(item) for item in value]
        return type(value)(cleaned_list) if isinstance(value, tuple) else cleaned_list
    if isinstance(value, str):
        return redact_text(value)
    return value


class RedactionFilter(logging.Filter):
    """Logging filter that redacts secret patterns from every record.

    Install once on root or on PhenoPilot loggers::

        logging.getLogger().addFilter(RedactionFilter())
    """

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact_text(str(record.msg))
        if record.args:
            if isinstance(record.args, dict):
                record.args = redact_dict(record.args)
            else:
                record.args = tuple(
                    redact_text(str(arg)) if isinstance(arg, str) else arg for arg in record.args
                )
        return True

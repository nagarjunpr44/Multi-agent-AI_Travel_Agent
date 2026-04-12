from __future__ import annotations

from typing import Any

from schemas.agent_output import ErrorRecord, ErrorSeverity


def make_error_record(
    source: str,
    code: str,
    message: str,
    recoverable: bool = True,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    record = ErrorRecord(
        source=source,
        code=code,
        message=message,
        severity=ErrorSeverity.RECOVERABLE if recoverable else ErrorSeverity.FATAL,
        recoverable=recoverable,
        details=details or {},
    )
    return record.model_dump(mode="json")

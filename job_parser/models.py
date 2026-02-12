from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, Field, field_serializer, field_validator


def _normalize_date(value: str) -> str:
    value = value.strip()
    if not value:
        return value

    value = value.replace("/", "-")
    for fmt in (
        "%Y-%m-%d",
        "%m-%d-%Y",
        "%d-%m-%Y",
        "%B %d, %Y",
        "%b %d, %Y",
        "%d %B %Y",
        "%d %b %Y",
    ):
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            continue

    try:
        # Support ISO datetime input and trim to date.
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date().isoformat()
    except ValueError:
        return value


class JobTime(BaseModel):
    posted_date: Optional[str] = Field(default=None, description="ISO date if present")
    employment_type: Optional[str] = Field(default=None)

    @field_validator("posted_date")
    @classmethod
    def normalize_posted_date(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        normalized = _normalize_date(value)
        return normalized or None


class Job(BaseModel):
    title: str = Field(min_length=1)
    time: JobTime
    description: str = Field(min_length=1)
    job_url: Optional[str] = None
    location: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("title", "description", "job_url", "location", mode="before")
    @classmethod
    def trim_strings(cls, value: Optional[str]) -> Optional[str]:
        if isinstance(value, str):
            trimmed = value.strip()
            return trimmed or None
        return value


class PageResult(BaseModel):
    source_url: str
    scraped_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    jobs: list[Job] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)

    @field_serializer("scraped_at")
    def serialize_scraped_at(self, value: datetime) -> str:
        value = value.astimezone(timezone.utc)
        return value.isoformat().replace("+00:00", "Z")

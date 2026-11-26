"""Greenhouse public Job Board API: https://developers.greenhouse.io/job-board.html"""
import httpx

from ingest.connectors.base import parse_iso
from ingest.normalize import RawJob, html_to_text

URL = "https://boards-api.greenhouse.io/v1/boards/{token}/jobs?content=true"


def parse(payload: dict) -> list[RawJob]:
    jobs = []
    for j in payload.get("jobs", []):
        departments = [d.get("name") for d in j.get("departments") or [] if d.get("name")]
        jobs.append(
            RawJob(
                external_id=str(j["id"]),
                title=j.get("title") or "",
                location=(j.get("location") or {}).get("name") or "",
                description=html_to_text(j.get("content") or "", escaped=True),
                apply_url=j.get("absolute_url") or "",
                department=departments[0] if departments else None,
                posted_at=parse_iso(j.get("first_published") or j.get("updated_at")),
            )
        )
    return jobs


def fetch(http: httpx.Client, token: str) -> list[RawJob]:
    resp = http.get(URL.format(token=token))
    resp.raise_for_status()
    return parse(resp.json())

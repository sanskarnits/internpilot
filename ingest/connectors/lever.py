"""Lever public Postings API: https://github.com/lever/postings-api"""
import httpx

from ingest.connectors.base import parse_epoch_ms
from ingest.normalize import RawJob, html_to_text

URL = "https://api.lever.co/v0/postings/{token}?mode=json"


def _description(j: dict) -> str:
    parts = [j.get("descriptionPlain") or ""]
    for lst in j.get("lists") or []:
        parts.append(f"{lst.get('text', '')}\n{html_to_text(lst.get('content') or '')}")
    parts.append(j.get("additionalPlain") or "")
    return "\n\n".join(p.strip() for p in parts if p and p.strip())


def parse(payload: list) -> list[RawJob]:
    jobs = []
    for j in payload:
        cats = j.get("categories") or {}
        workplace = (j.get("workplaceType") or "").lower()
        jobs.append(
            RawJob(
                external_id=j["id"],
                title=j.get("text") or "",
                location=cats.get("location") or ", ".join(cats.get("allLocations") or []),
                description=_description(j),
                apply_url=j.get("hostedUrl") or j.get("applyUrl") or "",
                department=cats.get("team") or cats.get("department"),
                posted_at=parse_epoch_ms(j.get("createdAt")),
                remote_hint=(workplace == "remote") if workplace and workplace != "unspecified" else None,
                employment_hint=cats.get("commitment"),
            )
        )
    return jobs


def fetch(http: httpx.Client, token: str) -> list[RawJob]:
    resp = http.get(URL.format(token=token))
    resp.raise_for_status()
    return parse(resp.json())

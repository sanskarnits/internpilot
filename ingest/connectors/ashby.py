"""Ashby public Job Postings API: https://developers.ashbyhq.com/docs/public-job-posting-api"""
import httpx

from ingest.connectors.base import parse_iso
from ingest.normalize import RawJob

URL = "https://api.ashbyhq.com/posting-api/job-board/{token}"


def parse(payload: dict) -> list[RawJob]:
    jobs = []
    for j in payload.get("jobs", []):
        if j.get("isListed") is False:
            continue
        locations = [j.get("location") or ""] + [
            s.get("location") for s in j.get("secondaryLocations") or [] if s.get("location")
        ]
        # isRemote is sometimes true for hybrid roles; workplaceType is the stricter signal.
        workplace = (j.get("workplaceType") or "").lower()
        remote = workplace == "remote" if workplace else j.get("isRemote")
        jobs.append(
            RawJob(
                external_id=j["id"],
                title=j.get("title") or "",
                location="; ".join(l for l in locations if l),
                description=j.get("descriptionPlain") or "",
                apply_url=j.get("jobUrl") or j.get("applyUrl") or "",
                department=j.get("department") or j.get("team"),
                posted_at=parse_iso(j.get("publishedAt")),
                remote_hint=remote,
                employment_hint=j.get("employmentType"),
            )
        )
    return jobs


def fetch(http: httpx.Client, token: str) -> list[RawJob]:
    resp = http.get(URL.format(token=token))
    resp.raise_for_status()
    return parse(resp.json())

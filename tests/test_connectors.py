import json
from pathlib import Path

from ingest.connectors import ashby, greenhouse, lever
from ingest.normalize import normalize

FIX = Path(__file__).parent / "fixtures"


def load(name):
    return json.loads((FIX / f"{name}.json").read_text())


def test_greenhouse_parse():
    jobs = greenhouse.parse(load("greenhouse"))
    assert len(jobs) == 3
    j = jobs[0]
    assert j.external_id and j.title and j.apply_url.startswith("https://")
    assert "<" not in j.description and len(j.description) > 200
    assert j.posted_at is not None


def test_lever_parse():
    jobs = lever.parse(load("lever"))
    assert len(jobs) == 3
    assert all(j.apply_url.startswith("https://jobs.lever.co/") for j in jobs)
    assert all(j.employment_hint for j in jobs)


def test_ashby_parse_and_intern_detection():
    jobs = ashby.parse(load("ashby"))
    assert len(jobs) == 3
    levels = [normalize(j).level for j in jobs]
    assert "internship" in levels

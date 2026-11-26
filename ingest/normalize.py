"""Turn raw postings from any source into one clean shape, with rule-based labels."""
import hashlib
import html
import re
from dataclasses import dataclass, field
from datetime import datetime

from bs4 import BeautifulSoup

from ingest.skills import extract_skills

MAX_DESCRIPTION_CHARS = 8000


@dataclass
class RawJob:
    """What every connector returns. `hints` carry source-specific signals."""

    external_id: str
    title: str
    location: str
    description: str  # plain text
    apply_url: str
    department: str | None = None
    posted_at: datetime | None = None
    remote_hint: bool | None = None  # source says remote / not remote
    employment_hint: str | None = None  # e.g. "Intern", "Full-time"


@dataclass
class NormalizedJob:
    external_id: str
    title: str
    location: str
    description: str
    apply_url: str
    department: str | None
    posted_at: datetime | None
    is_remote: bool
    in_india: bool
    level: str
    skills: list[str] = field(default_factory=list)
    content_hash: str = ""


def html_to_text(raw: str, *, escaped: bool = False) -> str:
    """Greenhouse double-escapes its HTML (&lt;p&gt;), so unescape first when told to."""
    if not raw:
        return ""
    if escaped:
        raw = html.unescape(raw)
    soup = BeautifulSoup(raw, "html.parser")
    for li in soup.find_all("li"):
        li.insert_before("\n• ")
    for br in soup.find_all(["br", "p", "div", "h1", "h2", "h3", "h4", "ul", "ol"]):
        br.insert_after("\n")
    text = soup.get_text()
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


_INTERN = re.compile(
    r"\b(interns?|internships?|co-?op|apprentices?(?:hip)?|trainees?|summer (?:analyst|associate))\b",
    re.IGNORECASE,
)
_SENIOR = re.compile(
    r"\b(senior|sr\.?|staff|principal|lead|leader|manager|director|head|vp|vice president|"
    r"chief|architect|distinguished|fellow|partner|iii|iv|v)\b",
    re.IGNORECASE,
)
_ENTRY = re.compile(
    r"\b(new grad(?:uate)?s?|graduate|grad|entry[- ]level|junior|jr\.?|early[- ]career|"
    r"university|campus|fresher|freshers|associate (?:software|engineer|developer|data|product|analyst)|"
    r"engineer i|developer i|analyst i|sde[- ]?(?:1|i)|level 1|l1)\b",
    re.IGNORECASE,
)
_MID = re.compile(r"\b(ii|2|sde[- ]?2|mid[- ]level)\b", re.IGNORECASE)


def detect_level(title: str, employment_hint: str | None = None) -> str:
    if employment_hint and re.search(r"intern", employment_hint, re.IGNORECASE):
        return "internship"
    if _INTERN.search(title):
        return "internship"
    if _SENIOR.search(title):
        return "senior"
    if _ENTRY.search(title):
        return "entry"
    if _MID.search(title):
        return "mid"
    return "unknown"


_REMOTE = re.compile(r"\b(remote|anywhere|work from home|wfh|distributed)\b", re.IGNORECASE)


def detect_remote(location: str, title: str, remote_hint: bool | None) -> bool:
    if remote_hint is not None:
        return remote_hint or bool(_REMOTE.search(location))
    return bool(_REMOTE.search(location) or _REMOTE.search(title))


INDIA_PLACES = [
    "india", "bangalore", "bengaluru", "mumbai", "pune", "hyderabad", "chennai", "delhi",
    "new delhi", "gurgaon", "gurugram", "noida", "kolkata", "ahmedabad", "jaipur", "kochi",
    "coimbatore", "chandigarh", "indore", "trivandrum", "thiruvananthapuram", "mysore",
    "mysuru", "lucknow", "bhubaneswar", "guwahati", "nagpur", "vadodara", "surat", "goa", "ncr",
]
_INDIA = re.compile(r"\b(" + "|".join(re.escape(p) for p in INDIA_PLACES) + r")\b", re.IGNORECASE)


def detect_india(location: str) -> bool:
    return bool(_INDIA.search(location or ""))


# Query-side location aliases, used by search filters.
LOCATION_ALIASES: dict[str, list[str]] = {
    "india": INDIA_PLACES,
    "bangalore": ["bangalore", "bengaluru"],
    "bengaluru": ["bangalore", "bengaluru"],
    "gurgaon": ["gurgaon", "gurugram"],
    "gurugram": ["gurgaon", "gurugram"],
    "delhi": ["delhi", "new delhi", "gurgaon", "gurugram", "noida", "ncr"],
    "ncr": ["delhi", "new delhi", "gurgaon", "gurugram", "noida", "ncr"],
    "mumbai": ["mumbai", "bombay"],
    "usa": ["united states", "usa", "u.s.", ", us", "new york", "san francisco", "seattle"],
    "us": ["united states", "usa", "u.s.", ", us", "new york", "san francisco", "seattle"],
    "uk": ["united kingdom", "london", ", uk"],
}


def location_patterns(loc: str) -> list[str]:
    key = loc.strip().lower()
    return LOCATION_ALIASES.get(key, [key])


def content_hash(title: str, location: str, description: str) -> str:
    h = hashlib.sha256()
    for part in (title, location, description):
        h.update(part.encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()


def normalize(raw: RawJob) -> NormalizedJob:
    title = re.sub(r"\s+", " ", raw.title).strip()
    location = re.sub(r"\s+", " ", raw.location or "").strip()
    description = raw.description[:MAX_DESCRIPTION_CHARS]
    return NormalizedJob(
        external_id=str(raw.external_id),
        title=title,
        location=location,
        description=description,
        apply_url=raw.apply_url,
        department=raw.department,
        posted_at=raw.posted_at,
        is_remote=detect_remote(location, title, raw.remote_hint),
        in_india=detect_india(location),
        level=detect_level(title, raw.employment_hint),
        skills=extract_skills(f"{title}\n{description}"),
        content_hash=content_hash(title, location, description),
    )

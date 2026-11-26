"""Validate candidate board tokens against the live APIs and write ingest/companies.yaml.

Only boards that respond and have at least one open job are kept, so the list never
contains guesses. Re-run any time to refresh:  uv run python -m scripts.discover_companies
"""
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import yaml

from ingest.connectors.base import client

CANDIDATES = {
    "greenhouse": """
        stripe airbnb figma coinbase robinhood discord dropbox databricks gitlab cloudflare
        mongodb elastic twilio reddit pinterest lyft instacart samsara gusto brex asana airtable
        postman phonepe rubrik grammarly duolingo okta datadog newrelic squarespace affirm chime
        carta flexport nuro anthropic scaleai nextdoor roblox unity3d twitch zscaler sumologic
        hashicorp browserstack druva innovaccer sprinklr mindtickle chargebee freshworks meesho
        groww cred razorpay urbancompany dream11 inmobi sharechat unacademy upgrad monzo intercom
        gong lattice benchling verkada wealthsimple toast doordashusa zoominfo purestorage mozilla
        wikimedia khanacademy coursera quora appdynamics cohesity thoughtspot hackerrank
        mediaiqdigital nutanix tekion zeta navi cars24 acko swiggy zomato paytm smallcase slice
        jupiter fampay khatabook simpl ninjacart udaan pocketfm eightfold whatfix atlan
        highradius capillarytech exotel netomi mpl rapido lenskart nykaa delhivery
        rippling vercel twilio-segment contentful algolia amplitude mixpanel launchdarkly
        planetscale cockroachlabs singlestore yugabyte starburst fivetran dbtlabsinc
        warp grafanalabs sentry pagerduty newrelic circleci jfrog harness
        sigmacomputing hex anyscale modal runwayml huggingface weightsandbiases pinecone
        typeform calendly loom miro canva deel remote andela turing toptal
    """,
    "lever": """
        palantir plaid netflix spotify canva cred zeta jupiter paytm upstox meesho groww dunzo
        swiggy rapido slice fampay smallcase sharechat mpl dream11 khatabook juspay hackerrank
        gojek atlan whatfix leadsquared postman zomato blinkit ola nykaa lenskart cars24 acko
        kreditbee simpl instamojo razorpay ixigo ninjacart udaan bharatpe pocketfm kukufm
        apna eightfold highradius capillary unbxd yellowai haptik exotel mindtickle netomi
        outplay zepto park+ spinny vedantu byjus toppr physicswallah scaler interviewbit
        codingninjas geeksforgeeks hevodata chargebee freshworks zoho clevertap moengage
        webengage gupshup uniphore observeai sprinklr innovaccer druva icertis
        mfine practo pharmeasy tata1mg curefit healthifyme
        shopify atlassian wealthfront binance kraken ripple
    """,
    "ashby": """
        notion openai ramp linear cohere perplexity supabase posthog retool vercel replit deel
        mercury plaid anthropic elevenlabs mistral sarvam modal runway clerk hightouch airbyte
        zapier sentry snyk watershed harvey glean writer pinecone weaviate qdrant langchain
        llamaindex huggingface wandb scale character anysphere cursor lovable mintlify resend
        raycast warp browserbase e2b inngest neon turso fly render railway zed figma duolingo
        quora razorpay cred zepto groww atlan dukaan multiplier composio
        sarvamai krutrim gan.ai unstop pocketfm rocketlane spotdraft zluri sprinto
        hasura appsmith tooljet chatwoot novu signoz plane posthog-india dyte
        ema decagon sierra hebbia rogo abridge ambience vanta drata
        brex notable docker astronomer prefect dagster temporal
    """,
}


SPECIAL_NAMES = {
    "openai": "OpenAI", "posthog": "PostHog", "elevenlabs": "ElevenLabs", "llamaindex": "LlamaIndex",
    "langchain": "LangChain", "e2b": "E2B", "signoz": "SigNoz", "spotdraft": "SpotDraft",
    "hevodata": "Hevo Data", "fampay": "FamPay", "pocketfm": "Pocket FM", "mindtickle": "MindTickle",
    "cred": "CRED", "zed": "Zed", "character": "Character.AI", "sarvam": "Sarvam AI",
}


def clean_name(name: str, token: str) -> str:
    if token in SPECIAL_NAMES and name == token:
        return SPECIAL_NAMES[token]
    name = re.sub(r"\s*(Job Board|Careers|Remote Jobs|Technologies LLC|LLC|,? Inc\.?)\s*$", "", name.strip())
    name = name.strip(" ,")
    if name.islower():
        name = name.title()
    return name or token


def check(source: str, token: str) -> dict | None:
    with client() as http:
        try:
            if source == "greenhouse":
                r = http.get(f"https://boards-api.greenhouse.io/v1/boards/{token}")
                if r.status_code != 200:
                    return None
                name = r.json().get("name") or token
                jobs = http.get(f"https://boards-api.greenhouse.io/v1/boards/{token}/jobs")
                n = len(jobs.json().get("jobs", [])) if jobs.status_code == 200 else 0
            elif source == "lever":
                r = http.get(f"https://api.lever.co/v0/postings/{token}?mode=json&limit=1")
                if r.status_code != 200 or not r.json():
                    return None
                name, n = token, 1
            else:
                r = http.get(f"https://api.ashbyhq.com/posting-api/job-board/{token}")
                if r.status_code != 200:
                    return None
                n = len(r.json().get("jobs", []))
                name = token
        except (httpx.HTTPError, ValueError):
            return None
    if n == 0:
        return None
    return {"name": clean_name(name, token), "source": source, "board_token": token}


def main() -> None:
    tasks = []
    for source, blob in CANDIDATES.items():
        for token in dict.fromkeys(blob.split()):
            tasks.append((source, token))
    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(lambda t: check(*t), tasks))
    found = [r for r in results if r]
    # One board per company name: prefer the first source that answered.
    seen, companies = set(), []
    for c in found:
        key = c["name"].lower().replace(" ", "")
        if key in seen:
            continue
        seen.add(key)
        companies.append(c)
    companies.sort(key=lambda c: (c["source"], c["name"].lower()))
    out = Path(__file__).resolve().parent.parent / "ingest" / "companies.yaml"
    out.write_text(
        "# Generated by scripts/discover_companies.py -- every board here answered with open jobs.\n"
        + yaml.safe_dump({"companies": companies}, sort_keys=False)
    )
    by_source = {s: sum(1 for c in companies if c["source"] == s) for s in CANDIDATES}
    print(f"checked {len(tasks)} candidates -> kept {len(companies)} {by_source}")


if __name__ == "__main__":
    main()

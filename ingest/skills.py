"""Skill taxonomy + deterministic matcher.

Used for both job postings and resumes, so "fit" between a person and a job is
computed the same way on both sides (and is testable without an LLM).
"""
import re

# (canonical name, regex, case_sensitive)
_SKILLS: list[tuple[str, str, bool]] = [
    # languages
    ("Python", r"\bpython\b", False),
    ("Java", r"\bjava\b(?!\s*script)", False),
    ("JavaScript", r"\bjavascript\b|\bjs\b|\bes6\b", False),
    ("TypeScript", r"\btypescript\b", False),
    ("Go", r"\bgolang\b|\bGo\b(?![-'’])", True),
    ("C++", r"\bc\+\+|\bcpp\b", False),
    ("C", r"\bC\b(?![+#])(?=\s*(?:,|/|and|or|\)|programming|language))", True),
    ("C#", r"\bc#|\.net\b|\bdotnet\b", False),
    ("Rust", r"\brust\b", False),
    ("Kotlin", r"\bkotlin\b", False),
    ("Swift", r"\bSwift\b", True),
    ("Scala", r"\bscala\b", False),
    ("Ruby", r"\bruby\b", False),
    ("PHP", r"\bphp\b", False),
    ("SQL", r"\bsql\b", False),
    ("Bash", r"\bbash\b|\bshell scripting\b", False),
    ("Dart", r"\bdart\b", False),
    ("R", r"\bR\b(?=\s*(?:,|/|and|or|\)|programming|language|studio))", True),
    # web / backend
    ("React", r"\breact(?:\.js|js)?\b(?!\s*native)", False),
    ("React Native", r"\breact native\b", False),
    ("Next.js", r"\bnext\.?js\b", False),
    ("Node.js", r"\bnode(?:\.js|js)?\b", False),
    ("Angular", r"\bangular\b", False),
    ("Vue", r"\bvue(?:\.js|js)?\b", False),
    ("HTML/CSS", r"\bhtml5?\b|\bcss3?\b", False),
    ("Tailwind", r"\btailwind\b", False),
    ("Django", r"\bdjango\b", False),
    ("Flask", r"\bflask\b", False),
    ("FastAPI", r"\bfastapi\b", False),
    ("Spring Boot", r"\bspring\s*boot\b|\bspring (?:framework|mvc|data|jpa)\b", False),
    ("Express", r"\bexpress(?:\.js|js)\b", False),
    ("Rails", r"\brails\b", False),
    ("GraphQL", r"\bgraphql\b", False),
    ("REST APIs", r"\brest(?:ful)?\s*(?:apis?|services?|endpoints?)\b|\brestful\b", False),
    ("gRPC", r"\bgrpc\b", False),
    ("Microservices", r"\bmicro-?services?\b", False),
    ("Distributed Systems", r"\bdistributed systems?\b", False),
    # data stores
    ("PostgreSQL", r"\bpostgres(?:ql)?\b", False),
    ("MySQL", r"\bmysql\b", False),
    ("MongoDB", r"\bmongo(?:db)?\b", False),
    ("Redis", r"\bredis\b", False),
    ("Elasticsearch", r"\belastic\s?search\b|\bopensearch\b", False),
    ("Cassandra", r"\bcassandra\b", False),
    ("DynamoDB", r"\bdynamodb\b", False),
    ("Kafka", r"\bkafka\b", False),
    ("RabbitMQ", r"\brabbitmq\b", False),
    ("Snowflake", r"\bsnowflake\b", False),
    ("BigQuery", r"\bbigquery\b", False),
    ("Spark", r"\b(?:apache\s)?spark\b|\bpyspark\b", False),
    ("Airflow", r"\bairflow\b", False),
    ("dbt", r"\bdbt\b", False),
    ("Hadoop", r"\bhadoop\b", False),
    # infra
    ("Docker", r"\bdocker\b", False),
    ("Kubernetes", r"\bkubernetes\b|\bk8s\b", False),
    ("AWS", r"\baws\b|\bamazon web services\b", False),
    ("GCP", r"\bgcp\b|\bgoogle cloud\b", False),
    ("Azure", r"\bazure\b", False),
    ("Terraform", r"\bterraform\b", False),
    ("Linux", r"\blinux\b|\bunix\b", False),
    ("CI/CD", r"\bci\s*/\s*cd\b|\bcontinuous (?:integration|delivery|deployment)\b|\bgithub actions\b|\bjenkins\b", False),
    ("Git", r"\bgit\b|\bgithub\b|\bgitlab\b", False),
    # ML / AI
    ("Machine Learning", r"\b[Mm]achine [Ll]earning\b|\bMACHINE LEARNING\b|\bML\b", True),
    ("Deep Learning", r"\bdeep learning\b|\bneural networks?\b", False),
    ("LLMs", r"\bllms?\b|\blarge language models?\b|\bgenai\b|\bgenerative ai\b", False),
    ("NLP", r"\bnlp\b|\bnatural language processing\b", False),
    ("Computer Vision", r"\bcomputer vision\b|\bopencv\b", False),
    ("PyTorch", r"\bpytorch\b", False),
    ("TensorFlow", r"\btensorflow\b|\bkeras\b", False),
    ("scikit-learn", r"\bscikit-?learn\b|\bsklearn\b", False),
    ("Pandas", r"\bpandas\b", False),
    ("NumPy", r"\bnumpy\b", False),
    ("RAG", r"\bRAG\b|\bretrieval[- ]augmented\b", True),
    ("Embeddings", r"\bembeddings?\b|\bvector (?:search|database|db|store)s?\b", False),
    ("LangChain", r"\blangchain\b|\blanggraph\b|\bllamaindex\b", False),
    ("Recommender Systems", r"\brecommend(?:er|ation) (?:systems?|engines?)\b", False),
    ("Statistics", r"\bstatistic(?:s|al)\b", False),
    # mobile
    ("Android", r"\bandroid\b", False),
    ("iOS", r"\bios\b", False),
    ("Flutter", r"\bflutter\b", False),
    # data / analytics / product / design
    ("Excel", r"\bExcel\b|\bspreadsheets?\b", True),
    ("Tableau", r"\btableau\b", False),
    ("Power BI", r"\bpower\s?bi\b", False),
    ("Data Analysis", r"\bdata analy(?:sis|tics)\b", False),
    ("Figma", r"\bfigma\b", False),
    ("UI/UX", r"\bui\s*/\s*ux\b|\bux design\b|\buser experience\b", False),
    # CS fundamentals
    ("Data Structures & Algorithms", r"\bdata structures?\b|\balgorithms?\b|\bdsa\b", False),
    ("OOP", r"\bobject[- ]oriented\b|\boops?\b", False),
    ("System Design", r"\bsystem design\b", False),
    ("Testing", r"\bunit tests?\b|\bjunit\b|\bpytest\b|\btest automation\b|\bselenium\b|\bcypress\b", False),
    ("Security", r"\bcyber\s?security\b|\bappsec\b|\bpenetration testing\b|\bsecurity engineering\b", False),
    ("Embedded", r"\bembedded\b|\bfirmware\b|\bmicrocontrollers?\b|\brtos\b", False),
    ("Blockchain", r"\bblockchain\b|\bsolidity\b|\bweb3\b", False),
]

_COMPILED = [
    (name, re.compile(pat, 0 if cs else re.IGNORECASE)) for name, pat, cs in _SKILLS
]

ALL_SKILLS = [name for name, _, _ in _SKILLS]
_CANON = {name.lower(): name for name in ALL_SKILLS}


def extract_skills(text: str) -> list[str]:
    """Return canonical skill names found in text, in taxonomy order."""
    if not text:
        return []
    return [name for name, rx in _COMPILED if rx.search(text)]


def canonicalize(skills: list[str]) -> list[str]:
    """Map free-form skill strings (e.g. from an LLM) onto the taxonomy where possible."""
    out: list[str] = []
    for s in skills:
        s = s.strip()
        if not s:
            continue
        hit = _CANON.get(s.lower())
        if hit is None:
            found = extract_skills(s)
            hit = found[0] if found else s
        if hit not in out:
            out.append(hit)
    return out

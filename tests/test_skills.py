from ingest.skills import canonicalize, extract_skills


def test_finds_common_skills():
    s = extract_skills("We use Java, Spring Boot, PostgreSQL and Docker on AWS. Python is a plus.")
    for k in ("Java", "Spring Boot", "PostgreSQL", "Docker", "AWS", "Python"):
        assert k in s


def test_avoids_false_positives():
    assert "REST APIs" not in extract_skills("Enjoy the rest of your day")
    assert "Excel" not in extract_skills("You will excel in a fast-paced team")
    assert "Java" not in extract_skills("Strong JavaScript skills")
    assert "Go" not in extract_skills("Own our go-to-market motion")
    assert "Machine Learning" not in extract_skills("Add 10 ml of water")


def test_symbols_and_cases():
    s = extract_skills("C++, C#, Node.js, React and Go services; REST APIs; ML models")
    for k in ("C++", "C#", "Node.js", "React", "Go", "REST APIs", "Machine Learning"):
        assert k in s, k


def test_canonicalize_maps_llm_output_to_taxonomy():
    assert canonicalize(["postgres", "Spring Boot", "Some New Tool", "java"]) == [
        "PostgreSQL", "Spring Boot", "Some New Tool", "Java",
    ]

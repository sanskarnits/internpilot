from ingest.normalize import content_hash, detect_india, detect_level, detect_remote, html_to_text, location_patterns


def test_level_detection():
    assert detect_level("Software Engineer Intern (Summer 2027)") == "internship"
    assert detect_level("Machine Learning Intern/Co-op") == "internship"
    assert detect_level("Software Engineer", employment_hint="Intern") == "internship"
    assert detect_level("New Grad Software Engineer") == "entry"
    assert detect_level("Software Engineer I") == "entry"
    assert detect_level("Senior Software Engineer") == "senior"
    assert detect_level("Staff Engineer, Infra") == "senior"
    assert detect_level("Software Engineer II") == "mid"
    assert detect_level("Software Engineer") == "unknown"
    # "internal" must not be read as "intern"
    assert detect_level("Internal Tools Engineer") == "unknown"


def test_remote_detection_prefers_source_hint():
    assert detect_remote("Remote - US", "Engineer", None)
    assert not detect_remote("San Francisco", "Engineer", None)
    assert detect_remote("San Francisco", "Engineer", True)
    assert not detect_remote("New York", "Engineer", False)


def test_india_detection_and_aliases():
    assert detect_india("Bengaluru, Karnataka")
    assert detect_india("Gurugram")
    assert not detect_india("Indianapolis, IN")
    assert "bengaluru" in location_patterns("Bangalore")
    assert "gurugram" in location_patterns("delhi")


def test_html_to_text_unescapes_greenhouse_html():
    txt = html_to_text("&lt;p&gt;Hello &amp;amp; welcome&lt;/p&gt;&lt;ul&gt;&lt;li&gt;Python&lt;/li&gt;&lt;/ul&gt;", escaped=True)
    assert "Hello & welcome" in txt and "• Python" in txt and "<" not in txt


def test_content_hash_changes_with_content():
    assert content_hash("a", "b", "c") == content_hash("a", "b", "c")
    assert content_hash("a", "b", "c") != content_hash("a", "b", "c!")
    assert content_hash("ab", "", "c") != content_hash("a", "b", "c")  # separator matters

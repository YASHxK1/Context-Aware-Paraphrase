import pytest

from synonym_engine.api import get_engine


PARAGRAPHS = [
    (
        "general",
        "The careful team examined the town's old bridge after heavy rain. "
        "They found several small cracks and quickly reported the problem to "
        "the local engineer, who recommended a thorough inspection.",
    ),
    (
        "academic",
        "The study demonstrates a strong association between regular exercise "
        "and improved memory among adults. Researchers analyzed the data from "
        "a large sample and observed a significant increase in recall accuracy. "
        "These findings suggest that the intervention may be effective, although "
        "the authors note several limitations.",
    ),
]


@pytest.fixture(scope="module")
def engine():
    # This deliberately exercises the production configuration and verifies
    # that the default semantic model really loads on CPU.
    return get_engine()


@pytest.mark.parametrize(("domain", "paragraph"), PARAGRAPHS)
def test_full_pipeline_general_and_academic_paragraphs(engine, domain, paragraph):
    result = engine.suggest(paragraph)
    assert result.original_text == paragraph
    assert result.transformed_text == paragraph
    assert result.application_status == "disabled"
    assert engine.ranker.embeddings_loaded
    assert engine.ranker.device == "cpu"
    assert result.suggestions, f"No WordNet candidates were produced for {domain} paragraph"
    assert all(item.sentence for item in result.suggestions)
    assert all(0 <= item.semantic_similarity <= 1 for item in result.suggestions)

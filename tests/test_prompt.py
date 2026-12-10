from app.rag.llm import SYSTEM_PROMPT

def test_prompt_requires_grounded_answers_and_citations():
    assert "ONLY the supplied context" in SYSTEM_PROMPT
    assert "Do not invent" in SYSTEM_PROMPT
    assert "[filename, p. N]" in SYSTEM_PROMPT

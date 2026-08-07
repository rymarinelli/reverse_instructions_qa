from vgrag_benchmark.data import BenchmarkData
from vgrag_benchmark.qa_eval import run_qa_strategy


class _FakeTextBlock:
    type = "text"

    def __init__(self, text):
        self.text = text


class _FakeResponse:
    def __init__(self, text):
        self.content = [_FakeTextBlock(text)]


class _FakeMessages:
    def __init__(self, answers):
        self._answers = answers
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeResponse(self._answers[len(self.calls) - 1])


class _FakeClient:
    def __init__(self, answers):
        self.messages = _FakeMessages(answers)


def _toy_data():
    return BenchmarkData(
        corpus_ids=[0, 1],
        corpus_texts=["Oslo er Norges hovedstad.", "Bergen ligger pa Vestlandet."],
        query_ids=["q1", "q2"],
        query_texts=["Hva er Norges hovedstad?", "Hvor ligger Bergen?"],
        gold_ids=[0, 1],
    )


def test_closed_book_scores_against_references():
    data = _toy_data()
    answers = {"q1": ["Oslo"], "q2": ["Vestlandet"]}
    client = _FakeClient(["Oslo", "Vestlandet"])

    result = run_qa_strategy("closed-book", data, answers, "fake-model", client, sample_size=None)

    assert result.num_questions == 2
    assert result.mean_exact_match == 1.0
    assert result.mean_f1 == 1.0
    assert client.messages.calls[0]["messages"][0]["content"].startswith("Spørsmål:")


def test_grounded_strategy_includes_context_in_prompt():
    data = _toy_data()
    answers = {"q1": ["Oslo"], "q2": ["Vestlandet"]}
    client = _FakeClient(["Oslo", "Ukjent"])
    context_by_query = {"q1": "Oslo er Norges hovedstad.", "q2": "Bergen ligger pa Vestlandet."}

    result = run_qa_strategy(
        "oracle", data, answers, "fake-model", client, sample_size=None, context_by_query=context_by_query
    )

    sent_prompt = client.messages.calls[0]["messages"][0]["content"]
    assert "Oslo er Norges hovedstad." in sent_prompt
    assert result.mean_exact_match == 0.5


def test_sample_size_limits_number_of_generated_calls():
    data = _toy_data()
    answers = {"q1": ["Oslo"], "q2": ["Vestlandet"]}
    client = _FakeClient(["Oslo"])

    result = run_qa_strategy("closed-book", data, answers, "fake-model", client, sample_size=1, seed=0)

    assert result.num_questions == 1
    assert len(client.messages.calls) == 1

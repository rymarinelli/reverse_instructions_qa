from vgrag_benchmark.judge import run_question_judge, sample_indices_by_group


class _FakeToolUseBlock:
    type = "tool_use"
    name = "record_judgment"

    def __init__(self, input_dict):
        self.input = input_dict


class _FakeResponse:
    def __init__(self, input_dict):
        self.content = [_FakeToolUseBlock(input_dict)]


class _FakeMessages:
    """max_workers=1 in every test below serializes calls through one
    worker thread, so submission order == completion order and this
    call-count indexing stays correct (see judge.py's ThreadPoolExecutor
    usage -- with more than one worker this indexing would race)."""

    def __init__(self, judgments):
        self._judgments = judgments
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeResponse(self._judgments[len(self.calls) - 1])


class _FakeClient:
    def __init__(self, judgments):
        self.messages = _FakeMessages(judgments)


def test_run_question_judge_parses_tool_use_response():
    client = _FakeClient(
        [
            {
                "quality_score": 4,
                "groundedness_score": 5,
                "answerable_from_article": True,
                "issues": [],
                "rationale": "Directly supported by the article.",
            }
        ]
    )

    results = run_question_judge(
        query_ids=[1],
        query_texts=["Hva skjedde?"],
        gold_texts=["Noe skjedde i dag."],
        sample_size=None,
        client=client,
        max_workers=1,
    )

    assert len(results) == 1
    assert results[0].quality_score == 4
    assert results[0].groundedness_score == 5
    assert results[0].answerable_from_article is True
    assert results[0].issues == []


def test_run_question_judge_samples_without_replacement():
    judgments = [
        {"quality_score": i, "groundedness_score": i, "answerable_from_article": True, "issues": [], "rationale": "r"}
        for i in range(1, 6)
    ]
    client = _FakeClient(judgments)

    results = run_question_judge(
        query_ids=list(range(5)),
        query_texts=[f"q{i}" for i in range(5)],
        gold_texts=[f"a{i}" for i in range(5)],
        sample_size=3,
        seed=0,
        client=client,
        max_workers=1,
    )

    assert len(results) == 3
    assert len({r.query_id for r in results}) == 3


def test_run_question_judge_sends_question_and_article_in_prompt():
    client = _FakeClient(
        [
            {
                "quality_score": 3,
                "groundedness_score": 3,
                "answerable_from_article": True,
                "issues": [],
                "rationale": "r",
            }
        ]
    )

    run_question_judge(
        query_ids=[1],
        query_texts=["Er dette et sporsmal?"],
        gold_texts=["Dette er artikkelteksten."],
        sample_size=None,
        client=client,
        max_workers=1,
    )

    sent = client.messages.calls[0]
    assert "Er dette et sporsmal?" in sent["messages"][0]["content"]
    assert "Dette er artikkelteksten." in sent["messages"][0]["content"]
    assert sent["tool_choice"] == {"type": "tool", "name": "record_judgment"}


def test_sample_indices_by_group_caps_per_group():
    groups = ["sport", "sport", "sport", "nyheter", "nyheter"]

    selected = sample_indices_by_group(groups, sample_size_per_group=1, seed=0)

    selected_groups = [groups[i] for i in selected]
    assert selected_groups.count("sport") == 1
    assert selected_groups.count("nyheter") == 1


def test_sample_indices_by_group_none_takes_everything():
    groups = ["a", "b", "a"]

    selected = sample_indices_by_group(groups, sample_size_per_group=None, seed=0)

    assert sorted(selected) == [0, 1, 2]


def test_sample_indices_by_group_interleaves_so_a_truncated_prefix_covers_every_group():
    # "big" dwarfs "small" the way vg-rag's "nyheter" section dwarfs most
    # others -- a run that dies after the first few items must still have
    # touched every group, not exhausted "big" first.
    groups = ["big"] * 100 + ["small"] * 3

    selected = sample_indices_by_group(groups, sample_size_per_group=None, seed=0)
    prefix_groups = {groups[i] for i in selected[:6]}

    assert prefix_groups == {"big", "small"}


def test_run_question_judge_attaches_group_and_respects_per_group_cap():
    judgments = [
        {"quality_score": i, "groundedness_score": i, "answerable_from_article": True, "issues": [], "rationale": "r"}
        for i in range(1, 5)
    ]
    client = _FakeClient(judgments)

    results = run_question_judge(
        query_ids=[1, 2, 3, 4],
        query_texts=["q1", "q2", "q3", "q4"],
        gold_texts=["a1", "a2", "a3", "a4"],
        sample_size=1,
        seed=0,
        client=client,
        groups=["sport", "sport", "nyheter", "nyheter"],
        max_workers=1,
    )

    assert len(results) == 2
    result_groups = {r.group for r in results}
    assert result_groups == {"sport", "nyheter"}


def test_run_question_judge_attaches_published_dates():
    judgments = [
        {"quality_score": 3, "groundedness_score": 3, "answerable_from_article": True, "issues": [], "rationale": "r"},
        {"quality_score": 4, "groundedness_score": 4, "answerable_from_article": True, "issues": [], "rationale": "r"},
    ]
    client = _FakeClient(judgments)

    results = run_question_judge(
        query_ids=[1, 2],
        query_texts=["q1", "q2"],
        gold_texts=["a1", "a2"],
        sample_size=None,
        client=client,
        published_dates=["2019-06-18 06:53", "2021-01-02 10:00"],
        max_workers=1,
    )

    published_by_id = {r.query_id: r.published for r in results}
    assert published_by_id == {1: "2019-06-18 06:53", 2: "2021-01-02 10:00"}


def test_run_question_judge_skips_failed_calls_without_raising():
    class _FlakyMessages:
        def create(self, **kwargs):
            raise RuntimeError("simulated API failure")

    class _FlakyClient:
        messages = _FlakyMessages()

    results = run_question_judge(
        query_ids=[1, 2],
        query_texts=["q1", "q2"],
        gold_texts=["a1", "a2"],
        sample_size=None,
        client=_FlakyClient(),
        max_workers=1,
    )

    assert results == []

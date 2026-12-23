"""Task tests: every headline number is checked against arithmetic done here,
by hand, rather than against whatever the implementation happened to produce.
"""

import pytest

from equalizer.models import FixtureModel
from equalizer.runner import build_fixture_model
from equalizer.stats import pass_at_k_exact
from equalizer.tasks.cot import ChainOfThoughtTask
from equalizer.tasks.lost_in_the_middle import LostInTheMiddleTask
from equalizer.tasks.passk import PassAtKTask
from equalizer.tasks.react import ReactTask, parse_step
from equalizer.tasks.self_consistency import SelfConsistencyTask
from equalizer.tasks.self_refine import SelfRefineTask

_EXPECTED_DISTRACTORS = [
    "The Orrin telescope has a primary mirror 7.4 metres across.",
    "The Tarn canal opened to traffic in 1888.",
    "Brusc reports a municipal budget of 240 million credits.",
    "The Corvel review board meets on the ninth of each month.",
    "The Zelmar observatory sits 2,900 metres above sea level.",
    "The Ardine ferry carries 96 passengers per crossing.",
    "The Halvor foundry produces 3,300 tonnes of castings a year.",
    "The Ostrava rail line runs for 61 kilometres.",
    "The Vantor spaceport handles 14 departures a day.",
]


def _run(task):
    return task.evaluate(FixtureModel(task.fixture_table()))


def test_cot_conditions_match_hand_count():
    result = _run(ChainOfThoughtTask())
    # 3 of 8 direct answers are right, 6 of 8 chain-of-thought answers are right.
    assert result.extra["conditions"]["standard"]["mean"] == pytest.approx(3 / 8)
    assert result.extra["conditions"]["cot"]["mean"] == pytest.approx(6 / 8)
    assert result.score == pytest.approx(6 / 8)
    assert result.extra["delta_cot_minus_standard"] == pytest.approx(3 / 8)


def test_cot_mcnemar_counts_discordant_pairs():
    result = _run(ChainOfThoughtTask())
    mc = result.extra["mcnemar"]
    assert mc["standard_wrong_cot_right"] == 3
    assert mc["standard_right_cot_wrong"] == 0
    assert mc["p_value"] == pytest.approx(0.25)  # 2 * (1/2)^3


def test_self_consistency_beats_its_own_greedy_baseline():
    result = _run(SelfConsistencyTask())
    greedy = result.extra["conditions"]["greedy_cot"]["mean"]
    sc = result.extra["conditions"]["self_consistency"]["mean"]
    assert greedy == pytest.approx(3 / 6)
    assert sc == pytest.approx(5 / 6)
    assert sc > greedy
    assert result.extra["mcnemar"]["p_value"] == pytest.approx(0.5)  # 2 * 0.5^2


def test_self_consistency_vote_detail_is_recorded():
    result = _run(SelfConsistencyTask())
    by_id = {s.example_id: s for s in result.scores}
    # sc-6: 3 paths say 60, 2 say 420 -> the vote is wrong, and the detail says why.
    detail = by_id["sc-6"].detail
    assert detail["voted_answer"] == "60"
    assert detail["votes_for_winner"] == 3
    assert detail["distinct_answers"] == 2
    # sc-5: 3 paths say 10, 2 say 30 -> the vote rescues a wrong greedy answer.
    assert by_id["sc-5"].detail["greedy_correct"] is False
    assert by_id["sc-5"].passed is True


def test_pass_at_k_curve_matches_the_estimator():
    result = _run(PassAtKTask())
    ns_cs = [(p["n"], p["c"]) for p in result.extra["per_problem"]]
    assert ns_cs == [(10, 10), (10, 5), (10, 2), (10, 0)]
    for k in (1, 5, 10):
        expected = sum(pass_at_k_exact(n, c, k) for n, c in ns_cs) / len(ns_cs)
        assert result.extra["curve"]["pass@%d" % k] == pytest.approx(expected, abs=1e-12)
    # Hand check of the two endpoints.
    assert result.extra["curve"]["pass@1"] == pytest.approx(0.425)
    assert result.extra["curve"]["pass@10"] == pytest.approx(0.75)


def test_pass_at_k_is_invariant_to_sample_order():
    task = PassAtKTask()
    items = {ex.id: ex for ex in task.examples()}
    table = task.fixture_table()
    shuffled = {}
    for (t, cond, ex_id), outputs in table.items():
        shuffled[(t, cond, ex_id)] = list(reversed(outputs))
    forward = task.evaluate(FixtureModel(table))
    reverse = task.evaluate(FixtureModel(shuffled))
    # pass@k depends on n and c only, never on which sample came first.
    assert forward.extra["curve"] == reverse.extra["curve"]


def test_lost_in_the_middle_curve_and_gap():
    result = _run(LostInTheMiddleTask())
    # 3 questions x 10 positions = 30 items; 22 are answered correctly.
    assert result.n == 30
    assert result.score == pytest.approx(22 / 30)
    buckets = result.extra["bucket_accuracy"]
    assert buckets["first"] == pytest.approx(1.0)
    assert buckets["middle"] == pytest.approx(4 / 12)
    assert buckets["last"] == pytest.approx(1.0)
    assert result.extra["u_shape_gap"] == pytest.approx(1.0 - 4 / 12)
    assert len(result.extra["curve"]) == 10


def test_lost_in_the_middle_moves_one_document():
    """Position must be the only variable under test."""
    task = LostInTheMiddleTask()
    docs_by_position = {ex.meta["position"]: ex.meta["docs"] for ex in task.examples() if ex.meta["question"] == "q1"}
    gold = "The Kestrel-3 rover has a payload capacity of 42 kilograms."
    for position, docs in docs_by_position.items():
        assert len(docs) == 10
        assert docs[position] == gold
        non_gold = [d for i, d in enumerate(docs) if i != position]
        assert non_gold == _EXPECTED_DISTRACTORS, position
        assert gold not in non_gold


def test_self_refine_curve():
    result = _run(SelfRefineTask())
    curve = [c["mean"] for c in result.extra["curve"]]
    assert curve == [pytest.approx(x) for x in (2 / 6, 3 / 6, 4 / 6, 5 / 6)]
    assert result.extra["delta_first_to_last"] == pytest.approx(3 / 6)
    assert result.score == pytest.approx(5 / 6)


def test_react_separates_validity_from_correctness():
    result = _run(ReactTask())
    assert result.extra["joined_accuracy"]["mean"] == pytest.approx(4 / 6)
    assert result.extra["trajectory_validity"]["mean"] == pytest.approx(5 / 6)
    assert result.extra["answer_accuracy"]["mean"] == pytest.approx(4 / 6)
    by_id = {s.example_id: s for s in result.scores}
    # ra-5 used the tool correctly and answered wrong.
    assert by_id["ra-5"].detail["trajectory_valid"] is True
    assert by_id["ra-5"].detail["answer_correct"] is False
    # ra-6 never produced a final answer: invalid, not merely wrong.
    assert by_id["ra-6"].detail["trajectory_valid"] is False
    assert by_id["ra-6"].detail["final_answer"] is None


def test_react_parse_step():
    parsed = parse_step("Thought: look it up\nAction: lookup\nAction Input: d2")
    assert parsed.action == "lookup"
    assert parsed.action_input == "d2"
    assert parsed.final_answer is None
    done = parse_step("Thought: done\nFinal Answer: Obleth")
    assert done.terminates
    assert done.final_answer == "Obleth"


def test_prompts_are_independent_of_the_target():
    """The prompt must be a function of the input alone.

    A substring check is the wrong test: a question can legitimately contain its
    own answer's digits (sc-5 asks about "10 kg"). The property that matters is
    structural — mutate the target and the prompt must not move.
    """
    import dataclasses

    for task in (ChainOfThoughtTask(), SelfConsistencyTask(), PassAtKTask(), SelfRefineTask(), ReactTask()):
        for ex in task.examples():
            mutated = dataclasses.replace(ex, target="ZZZ-NOT-THE-ANSWER-ZZZ")
            assert task.prompt(ex) == task.prompt(mutated), (task.name, ex.id)

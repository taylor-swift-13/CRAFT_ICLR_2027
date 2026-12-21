from unittest.mock import patch

import pytest

from rl_pipeline.eval.metrics import pass_at_k, pool_id
from rl_pipeline.common.program import target_count
from rl_pipeline.inference import InferenceFramework, MockRolloutProvider
from rl_pipeline.reward.filters import auto_filter
from src.output_verify import OutputVerifier
from training.reward import compute_score


def test_all_obligations_required():
    goals = [f"Goal {kind} of Invariant (file f.c, line 3) returns {status}"
             for kind, status in [("Establishment", "Valid"), ("Preservation", "Unknown"),
                                  ("Preservation", "Valid")]]
    for order in (goals, goals[::-1]):
        assert OutputVerifier().check_valid_pairs(order) == [False]
    src = "void f(int x){while(x>0){x--;} /* assert(fake); */ /*@ assert x==0; assert x<=0; */}"
    assert target_count(src) == 2
    with patch("rl_pipeline.reward.filters.frama_c_available", return_value=True), \
            patch("src.output_verify.OutputVerifier") as verifier:
        obj = verifier.return_value
        obj.syntax_correct, obj.syntax_error, obj.validate_result = True, "", []
        fw = InferenceFramework(src, rollout_provider=MockRolloutProvider([[]]))
        obj.verify_result = [True]
        assert fw._verify(src) is None
        obj.verify_result = [True, True]
        assert fw._verify(src) is True


def test_shared_prefix():
    assert not pass_at_k([False, True], 1)
    assert pass_at_k([False, True], 2)
    assert pool_id("src", [["a"], ["b"]]) != pool_id("src", [["b"], ["a"]])
    with pytest.raises(ValueError):
        pass_at_k([None], 1)


def test_no_silent_fallback():
    with patch("rl_pipeline.reward.filters.frama_c_available", return_value=False):
        with pytest.raises(RuntimeError):
            auto_filter()


def test_group_credit_restores_order():
    ids = [{"file_id": i % 2} for i in range(16)]
    with patch("training.reward._score", side_effect=lambda group: list(map(int, group[1]))):
        scores = compute_score(["c"] * 16, list(map(str, range(16))),
                               [{"raw_code": "f"}] * 16, ids)
    assert scores == list(range(16))

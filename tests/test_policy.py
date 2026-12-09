from server.backchannel import FastPath
from server.decider.base import normalize_probs
from server.decider.deepseek import _probs_from_logprobs
from server.policy import Action, decide

KW = dict(threshold=0.35, safety_net_ms=2000)


def d(**over):
    args = dict(fast_path=FastPath.NONE, probs=None, speech_ms=300, decider_failed=False, word_count=3, **KW)
    args.update(over)
    return decide(**args)


def test_safety_net_overrides_everything():
    assert d(speech_ms=2100, fast_path=FastPath.BACKCHANNEL).action is Action.YIELD
    probs = {"backchannel": 0.99, "needs_response": 0.01, "correction": 0, "noise": 0}
    assert d(speech_ms=2000, probs=probs).action is Action.YIELD


def test_fast_paths():
    assert d(fast_path=FastPath.BACKCHANNEL).action is Action.CONTINUE
    assert d(fast_path=FastPath.YIELD).action is Action.YIELD


def test_threshold_sums_response_and_correction():
    probs = {"backchannel": 0.62, "needs_response": 0.2, "correction": 0.18, "noise": 0.0}
    assert d(probs=probs).action is Action.YIELD  # 0.38 >= 0.35
    probs = {"backchannel": 0.7, "needs_response": 0.2, "correction": 0.1, "noise": 0.0}
    assert d(probs=probs).action is Action.CONTINUE  # 0.30


def test_noise_continues():
    probs = {"backchannel": 0.05, "needs_response": 0.1, "correction": 0.0, "noise": 0.85}
    assert d(probs=probs).action is Action.CONTINUE


def test_decider_failure_leans_yield():
    assert d(decider_failed=True, word_count=3).action is Action.YIELD
    assert d(decider_failed=True, word_count=1).action is Action.CONTINUE


def test_pending():
    assert d().action is Action.WAIT


def test_logprob_parsing_merges_variants_and_renormalizes():
    import math
    lp = {"content": [{"token": "B", "logprob": math.log(0.5), "top_logprobs": [
        {"token": "B", "logprob": math.log(0.5)},
        {"token": " B", "logprob": math.log(0.1)},
        {"token": "A", "logprob": math.log(0.3)},
        {"token": "The", "logprob": math.log(0.05)},
        {"token": "C", "logprob": -9999.0},
    ]}]}
    p = _probs_from_logprobs(lp)
    assert abs(p["needs_response"] - 0.6 / 0.9) < 1e-9
    assert abs(p["backchannel"] - 0.3 / 0.9) < 1e-9
    assert p["correction"] == 0 and p["noise"] == 0


def test_logprob_parsing_missing():
    assert _probs_from_logprobs(None) is None
    assert _probs_from_logprobs({"content": []}) is None


def test_normalize_empty_is_uniform():
    p = normalize_probs({})
    assert abs(sum(p.values()) - 1) < 1e-9

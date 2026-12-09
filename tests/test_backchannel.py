import pytest

from server.backchannel import FastPath, classify


@pytest.mark.parametrize("text", [
    "okay", "Okay.", "okayyy", "right", "yeah", "yeahhh", "yep", "mm-hmm", "Mhm.", "uh huh",
    "I see", "I see, okay", "got it", "makes sense", "sure", "right, right", "oh okay", "wow",
    "sounds good", "yeah, totally",
])
def test_backchannels(text):
    assert classify(text) is FastPath.BACKCHANNEL


@pytest.mark.parametrize("text", [
    "wait", "Wait, what?", "hold on", "hang on a sec", "no", "sorry?", "one second",
    "okay, wait", "yeah but", "actually", "excuse me",
])
def test_fast_yield(text):
    assert classify(text) is FastPath.YIELD


@pytest.mark.parametrize("text", [
    "how much does it cost", "okay so what is the price", "do you ship to Canada?",
    "I see, and the warranty?", "the", "yeah yeah yeah right okay sure",  # > 4 tokens: decider
])
def test_needs_decider(text):
    assert classify(text) is FastPath.NONE


def test_empty():
    assert classify("") is FastPath.NONE
    assert classify("...") is FastPath.NONE

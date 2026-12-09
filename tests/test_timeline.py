from server.history import History
from server.llm import SentenceChunker
from server.session import _map_aligned_prefix
from server.timeline import Timeline

SR = 24000


def pcm_ms(ms: float) -> int:
    return int(SR * ms / 1000) * 2


def align(text: str, start: float = 0.0, per_char: float = 50.0) -> dict:
    return {
        "chars": list(text),
        "charStartTimesMs": [start + i * per_char for i in range(len(text))],
        "charDurationsMs": [per_char] * len(text),
    }


def test_chunk_relative_offsets_accumulate():
    tl = Timeline(SR)
    # chunk 1: "Hi there " = 9 chars * 50ms = 450 ms of audio
    w1 = tl.add_chunk(pcm_ms(450), align("Hi there "))
    assert [w.text for w in w1] == ["Hi", "there"]
    # chunk 2 times are relative to its own start (0), must be offset by 450 ms
    tl.add_chunk(pcm_ms(200), align("frie"))
    w3 = tl.add_chunk(pcm_ms(250), align("nd. Ok"))
    assert [w.text for w in w3] == ["friend."]
    friend = w3[0]
    assert friend.start_ms == 450.0
    assert friend.end_ms == 450 + 200 + 3 * 50  # "nd." ends at 150 ms into chunk 3
    tail = tl.finish()
    assert [w.text for w in tail] == ["Ok"]


def test_null_alignment_still_advances_audio_clock():
    tl = Timeline(SR)
    tl.add_chunk(pcm_ms(300), None)
    words = tl.add_chunk(pcm_ms(150), align("Yo ", 0))
    assert words[0].start_ms == 300.0


def test_spoken_text_snaps_to_word_end():
    tl = Timeline(SR)
    tl.add_chunk(pcm_ms(1000), align("The price is high. ", per_char=50))
    # "The"=0-150, "price"=200-450, "is"=500-600, "high."=650-900
    assert tl.spoken_text(0) == ""
    assert tl.spoken_text(160) == "The"
    assert tl.spoken_text(440) == "The"       # mid-word: never counts the partial word
    assert tl.spoken_text(450) == "The price"
    assert tl.spoken_text(2000) == "The price is high."


def test_sentence_at():
    tl = Timeline(SR)
    tl.add_chunk(pcm_ms(2000), align("First one. Second one here. Third.", per_char=50))
    assert tl.sentence_at(100) == "First one."
    assert tl.sentence_at(700) == "Second one here."


def test_map_aligned_prefix_ignores_whitespace_differences():
    full = "Sure,  the plan costs\nfive dollars. Then"
    aligned = "Sure, the plan costs five"
    idx = _map_aligned_prefix(full, aligned)
    assert full[:idx] == "Sure,  the plan costs\nfive"


def test_history_truncation():
    h = History()
    h.add_user("tell me about plans")
    spoken = h.record_interrupted_assistant("The basic plan is cheap. The pro plan adds calls.", 24)
    assert spoken == "The basic plan is cheap."
    assert h.messages[-1]["content"] == "The basic plan is cheap.—"
    msgs = h.build()
    assert "The pro plan adds calls." in msgs[0]["content"]
    h.consume_interruption()
    assert "did NOT hear" not in h.build()[0]["content"]


def test_sentence_chunker_first_clause_early():
    c = SentenceChunker(first_min_chars=20)
    out = c.push("Well, the basic plan, which most people pick, costs five ")
    assert out and out[0].startswith("Well, the basic plan,")
    out2 = c.push("dollars. And the pro plan")
    assert any("dollars." in s for s in out2)
    assert c.flush() == ["And the pro plan"]

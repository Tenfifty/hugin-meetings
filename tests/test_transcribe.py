from hugin_meetings import transcribe


def _seg(start, text, speaker="speaker_0"):
    return {"start": start, "end": start + 2.0, "text": f" {text} ", "speaker": speaker}


def test_merge_drops_mic_echoes_of_sys_and_keeps_the_rest():
    """The text dedup is the backstop behind echo cancellation (see echo.py)."""
    sys_result = {"segments": [_seg(10.0, "vi borde titta på budgeten"), _seg(40.0, "okej")]}
    mic_result = {"segments": [
        _seg(10.4, "vi borde titta på budgeten"),  # the speaker heard through the mic
        _seg(12.0, "absolut, jag skickar den"),     # the local person answering
        _seg(30.0, "vi borde titta på budgeten"),  # said again locally, 20 s later
    ]}

    merged = transcribe.merge_channels(mic_result, sys_result)

    assert [(e["channel"], e["start"]) for e in merged] == [
        ("sys", 10.0), ("mic", 12.0), ("mic", 30.0), ("sys", 40.0),
    ]
    assert merged[0]["text"] == "vi borde titta på budgeten"


def test_merge_without_sys_keeps_the_mic_as_is():
    mic_result = {"segments": [_seg(0.0, "hej")]}
    assert [e["channel"] for e in transcribe.merge_channels(mic_result, None)] == ["mic"]


def test_subtitle_artifacts_are_dropped_only_as_whole_segments():
    # Every variant seen in the transcripts up to 2026-11-02, and the real
    # speech that mentions the same words.
    artifacts = [
        "Textning.nu",
        " Textning.nu",
        "Undertexter från Amara.org-gemenskapen",
        "Tack för att du tittade på den här videon!",
        "Tack för att ni tittade på den här videon.",
    ]
    speech = [
        "Men vill man ha en testtjänst från dem så prenumererar man på det.",
        "Textning ska vara längre och man kan också av pedagogiska skäl lägga en liten progressbar på videorna när de kör.",
        "Den kunde haft en sån här som undertexter har, en vit skugga.",
        "Kolla på Textning.nu sen.",
    ]
    result = {"language": "sv", "segments": [{"text": t} for t in artifacts + speech]}
    kept = transcribe.drop_subtitle_artifacts(result)
    assert [s["text"] for s in kept["segments"]] == speech
    assert kept["language"] == "sv"


def test_subtitle_markup_goes_and_is_cleaned_out_of_speech():
    # KB-Whisper's kind, as found in the transcripts: entities without their
    # semicolon inside speech, loops, and <i> tags.
    segments = [
        {"start": 0.0, "end": 1.0, "text": " &amp;"},
        {"start": 1.0, "end": 2.0, "text": "<i><i><i><i><i>"},
        {"start": 2.0, "end": 3.0, "text": "&lt&gt&gt&lt&gt&lt&gt&lt"},
        {"start": 3.0, "end": 4.0, "text": " Så om ni gör mycket M&amp,A och det är stora pengar."},
        {"start": 4.0, "end": 5.0, "text": "Nja, så &lt&gt&gt&lt&gt&lt&gt&lt&gt&lt&gt&lt&lt&gt"},
        {"start": 5.0, "end": 6.0, "text": "<i>Det här är sant.</i>"},
        {"start": 6.0, "end": 7.0, "text": " ... ... ..."},
        {"start": 7.0, "end": 8.0, "text": " Smith &amp;amp, ConMed och Arthrex."},
    ]
    kept = transcribe.drop_subtitle_artifacts({"segments": segments})["segments"]
    assert [s["text"] for s in kept] == [
        " Så om ni gör mycket M&,A och det är stora pengar.",
        "Nja, så ",
        "Det här är sant.",
        # Not markup: left for whoever decides about empty segments.
        " ... ... ...",
        " Smith &, ConMed och Arthrex.",
    ]
    assert [s["start"] for s in kept] == [3.0, 4.0, 5.0, 6.0, 7.0]


def _noise_with_voice(tmp_path):
    import numpy as np
    import soundfile as sf

    sr = 16000
    rng = np.random.default_rng(0)
    audio = rng.normal(0, 0.003, sr * 20).astype(np.float32)  # noise floor, about -50 dB
    audio[5 * sr : 6 * sr] += 0.1 * np.sin(np.arange(sr) * 2 * np.pi * 200 / sr)  # a voice at 5-6 s
    path = tmp_path / "mic.wav"
    sf.write(path, audio, sr)
    return path


def _mseg(a, b, text, speaker="unknown", ch="mic"):
    return {"start": a, "end": b, "text": text, "speaker": speaker, "channel": ch}


def test_on_a_call_unknown_mic_segments_under_the_far_end_are_dropped(tmp_path, capsys):
    from hugin_meetings import transcribe

    entries = [
        _mseg(0.0, 10.0, "Hej, hur går det med prognosen?", "Anna", "sys"),
        _mseg(1.0, 9.0, "Vi ses nästa vecka igen."),            # unknown under the far end: dropped
        _mseg(5.2, 5.6, "Ja."),                                  # unknown, short: dropped
        _mseg(12.0, 16.0, "Det här sa jag utan någon tur."),     # unknown, far end silent, long: kept
        _mseg(10.0, 14.0, ""),                                   # empty: dropped
        _mseg(16.0, 16.4, "Ja.", "David Fendrich"),              # named: kept, however short
        _mseg(17.0, 17.5, "Tack.", "unknown", "sys"),            # sys is never touched
    ]
    kept = transcribe.drop_mic_hallucinations(entries, _noise_with_voice(tmp_path), echo_cancelled=True)
    assert [e["text"] for e in kept] == [
        "Hej, hur går det med prognosen?", "Det här sa jag utan någon tur.", "Ja.", "Tack.",
    ]
    out = capsys.readouterr().out
    assert "Dropped 3 mic segment(s)" in out and "'Vi ses nästa vecka igen.'" in out


def test_in_a_room_only_unknown_short_texts_without_voice_are_dropped(tmp_path):
    """A distant "Ja." in a room never reaches +12 dB; once named it stays."""
    from hugin_meetings import transcribe

    entries = [
        _mseg(1.0, 2.0, "Tack."),                          # unknown, short, no voice: dropped
        _mseg(5.2, 5.6, "Ja."),                            # unknown, short, voiced: kept
        _mseg(8.0, 9.0, "Det här var riktigt tal."),       # unknown, long: kept
        _mseg(10.0, 10.4, "Nej.", "SPEAKER_2"),            # named, quiet: kept
        _mseg(11.0, 13.0, " "),                            # empty: dropped
    ]
    kept = transcribe.drop_mic_hallucinations(entries, _noise_with_voice(tmp_path), echo_cancelled=False)
    assert [e["text"] for e in kept] == ["Ja.", "Det här var riktigt tal.", "Nej."]


def test_segments_outside_every_turn_attach_to_one_within_two_seconds(capsys):
    from hugin_meetings import transcribe
    from hugin_meetings.speakers import enrollable

    result = {"segments": [
        {"start": 10.0, "end": 14.0, "text": "Inne i turen.", "speaker": "SPEAKER_0"},
        {"start": 15.0, "end": 19.0, "text": "Jag tror ju fortfarande att någon annan trycker.", },
        {"start": 400.0, "end": 401.0, "text": "Tack."},
        {"start": 30.0, "end": 31.0, "text": "Mellan två."},
    ]}
    turns = [(10.0, 14.1, "SPEAKER_0"), (31.5, 40.0, "SPEAKER_1")]
    out = transcribe.attach_to_nearest_turn(result, turns)["segments"]
    assert [s.get("speaker") for s in out] == ["SPEAKER_0", "SPEAKER_0", None, "SPEAKER_1"]
    assert [bool(s.get("speaker_attached")) for s in out] == [False, True, False, True]
    assert not enrollable(out[1])  # its audio may not be the speaker's
    entries = transcribe.merge_channels({"segments": out[:2]}, None)
    assert entries[1]["speaker_attached"] and "speaker_attached" not in entries[0]
    assert "Attached 2 segment(s)" in capsys.readouterr().out

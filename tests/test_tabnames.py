"""Naming speakers from the meeting tab's meters, on a synthetic meeting with a known answer."""

import json
import random

import numpy as np

from hugin_meetings import tabnames, tabs
from hugin_meetings.tabnames import PartClock

EPOCH = 1_796_810_745.0
TAB = "20261209-110535-abc-defg-hij"


def turns(seed, total=1800.0, share=0.1, length=(2.0, 12.0)):
    """Random speaking turns covering about ``share`` of the meeting."""
    rng = random.Random(seed)
    out, t = [], rng.uniform(0, 60)
    while t < total:
        d = rng.uniform(*length)
        out.append((t, min(t + d, total)))
        t += d / share * rng.uniform(0.5, 1.5)
    return out


def meter(spans, lag=0.2, miss_under=1.5):
    """Meter changes for spans: late by ``lag``, blind to short utterances."""
    changes = []
    for a, b in spans:
        if b - a < miss_under:
            continue
        changes += [(EPOCH + a + lag, True), (EPOCH + b + lag, False)]
    return changes


def entries_for(label, spans, channel="sys"):
    return [{"start": a, "end": b, "text": "x", "speaker": label, "channel": channel} for a, b in spans]


def build(people: dict[str, list], labels: dict[str, list]):
    participants = {
        f"p/{i}": tabs.Participant(f"p/{i}", [name], {"list": meter(spans)})
        for i, (name, spans) in enumerate(people.items())
    }
    timeline = tabs.TabTimeline(TAB, EPOCH - 60, EPOCH + 1900, participants)
    entries = [e for label, spans in labels.items() for e in entries_for(label, spans)]
    return entries, [PartClock(0.0, EPOCH)], [timeline]


def test_one_to_one_names_and_a_question():
    a, b, c = turns(1), turns(2), turns(3, share=0.02)
    entries, clocks, tls = build(
        {"Ada Lovelace": a, "Bob Kahn": b, "Cleo Shaw": c},
        {"SPEAKER_0": a, "SPEAKER_1": b, "SPEAKER_2": c},
    )
    report = tabnames.match(entries, clocks, tls)
    assert report["names"] == {"SPEAKER_0": "Ada Lovelace", "SPEAKER_1": "Bob Kahn", "SPEAKER_2": "Cleo Shaw"}
    assert all(report["labels"][l]["f1"] > 0.8 for l in report["names"])
    # Cleo speaks too little to learn a voice from; the other two are asked.
    assert sorted(q["name"] for q in report["questions"]) == ["Ada Lovelace", "Bob Kahn"]
    assert report["questions"][0]["label"] == "sys:Ada Lovelace"
    named = tabnames.apply_names(entries, report["names"])
    assert {e["speaker"] for e in named} == {"Ada Lovelace", "Bob Kahn", "Cleo Shaw"}
    assert all(e["speaker_from"] == "tab" for e in named)


def test_room_with_several_voices_names_none_of_them():
    room_x, room_y, solo = turns(4), turns(5), turns(6)
    entries, clocks, tls = build(
        {"Room Gbg": sorted(room_x + room_y), "Solo Person": solo},
        {"SPEAKER_0": room_x, "SPEAKER_1": room_y, "SPEAKER_2": solo},
    )
    report = tabnames.match(entries, clocks, tls)
    assert report["shared"] == ["Room Gbg"]
    assert report["names"] == {"SPEAKER_2": "Solo Person"}


def test_label_without_a_clear_meter_stays_anonymous():
    a, unseen = turns(7), turns(8)
    entries, clocks, tls = build({"Ada Lovelace": a}, {"SPEAKER_0": a, "SPEAKER_1": unseen})
    report = tabnames.match(entries, clocks, tls)
    assert report["names"] == {"SPEAKER_0": "Ada Lovelace"}
    assert not report["labels"]["SPEAKER_1"]["named"]


def test_two_labels_for_one_participant_name_only_the_better():
    # Diarization split one person into a long and a short label, the short
    # one too brief to say anything on its own: one-to-one keeps the name on
    # the better match only.
    a = turns(9)
    long, short = a[:-2], a[-2:]
    entries, clocks, tls = build({"Ada Lovelace": a}, {"SPEAKER_0": long, "SPEAKER_1": short})
    report = tabnames.match(entries, clocks, tls)
    assert report["names"] == {"SPEAKER_0": "Ada Lovelace"}


def test_a_split_voice_with_much_speech_in_each_half_counts_as_shared():
    # The known cost of judging rooms by coverage: two long halves of one
    # voice look like two people at one microphone, and neither is named.
    a = turns(9)
    long, short = a[: len(a) * 3 // 4], a[len(a) * 3 // 4 :]
    entries, clocks, tls = build({"Ada Lovelace": a}, {"SPEAKER_0": long, "SPEAKER_1": short})
    report = tabnames.match(entries, clocks, tls)
    assert report["shared"] == ["Ada Lovelace"]
    assert report["names"] == {}


def test_a_room_with_one_main_voice_is_shared_although_the_others_score_low():
    # 2026-12-11: one voice explained half of the room's meter, two others a
    # fifth and a twentieth, at F1 0.27 and 0.10; each lay over 90 % inside it.
    main, second, third, solo = turns(20, share=0.3), turns(21, share=0.06), turns(22, share=0.03), turns(23)
    entries, clocks, tls = build(
        {"Room Owner": sorted(main + second + third), "Solo Person": solo},
        {"SPEAKER_0": main, "SPEAKER_1": second, "SPEAKER_2": third, "SPEAKER_3": solo},
    )
    report = tabnames.match(entries, clocks, tls)
    assert report["labels"]["SPEAKER_2"]["f1"] < 0.4
    assert report["shared"] == ["Room Owner"]
    assert report["names"] == {"SPEAKER_3": "Solo Person"}
    assert [q["name"] for q in report["questions"]] == ["Solo Person"]


def test_a_noisy_meter_names_the_one_voice_inside_it():
    # 2026-12-14: Tom's meter lit for others' voices and silence too, six
    # times his own speech (F1 0.28), but his voice lay 97 % inside it.
    tom, noise, ada = turns(30, share=0.05), turns(31, share=0.3), turns(32)
    entries, clocks, tls = build(
        {"Tom Ivarsson": sorted(tom + noise), "Ada Lovelace": ada},
        {"SPEAKER_0": tom, "SPEAKER_1": ada},
    )
    report = tabnames.match(entries, clocks, tls)
    row = report["labels"]["SPEAKER_0"]
    assert row["f1"] < tabnames.MIN_F1
    assert row["coverage"] > 0.9 and row["named_by"] == "coverage"
    assert report["names"] == {"SPEAKER_0": "Tom Ivarsson", "SPEAKER_1": "Ada Lovelace"}
    q = {q["name"]: q for q in report["questions"]}
    assert q["Tom Ivarsson"]["coverage"] == row["coverage"]
    assert "coverage" not in q["Ada Lovelace"]
    json.dumps(report)


def test_coverage_leaves_a_meter_that_f1_gave_to_another_label():
    # Ada's meter misses a third of her speech, so her label is hers by F1
    # but not inside the meter; a second label lies wholly inside it. The
    # meter is Ada's already, and coverage does not give it out twice.
    a, other = turns(9), turns(36, share=0.03)
    seen = a[: len(a) * 2 // 3]
    entries, clocks, tls = build({"Ada Lovelace": sorted(seen + other)}, {"SPEAKER_0": a, "SPEAKER_1": other})
    report = tabnames.match(entries, clocks, tls)
    assert report["labels"]["SPEAKER_1"]["coverage"] > 0.9
    assert report["shared"] == []
    assert report["names"] == {"SPEAKER_0": "Ada Lovelace"}


def test_coverage_names_nobody_when_another_meter_also_covers_the_voice():
    # Two meters that both light for one voice (two tabs, or an echo):
    # no margin, no name.
    a, b = turns(33, share=0.05), turns(34, share=0.3)
    entries, clocks, tls = build(
        {"Ada Lovelace": sorted(a + b), "Bob Kahn": sorted(a + turns(35, share=0.3))},
        {"SPEAKER_0": a},
    )
    report = tabnames.match(entries, clocks, tls)
    assert report["labels"]["SPEAKER_0"]["f1"] < tabnames.MIN_F1
    assert "coverage" not in report["labels"]["SPEAKER_0"]
    assert report["names"] == {}


def test_a_rejoin_is_one_person():
    a = turns(24)
    entries, clocks, tls = build({"Ada Lovelace": a, "Bob Kahn": turns(25)}, {"SPEAKER_0": a})
    changes = tls[0].participants["p/0"].meters["list"]
    half = len(changes) // 2 // 2 * 2
    tls[0].participants["p/0"].meters["list"] = changes[:half]
    tls[0].participants["p/9"] = tabs.Participant("p/9", ["Ada Lovelace"], {"list": changes[half:]})
    report = tabnames.match(entries, clocks, tls)
    assert report["names"] == {"SPEAKER_0": "Ada Lovelace"}
    assert report["labels"]["SPEAKER_0"]["f1"] > 0.8


def test_teams_tiles_count_while_the_tab_is_hidden():
    a = turns(26)
    entries, clocks, tls = build({"Ada Lovelace": a}, {"SPEAKER_0": a})
    p = tls[0].participants["p/0"]
    p.meters = {"tile": p.meters["list"]}
    # Hidden from before the first word to the end.
    tls[0].visible = [(EPOCH - 60, False)]
    assert tabnames.match(entries, clocks, tls)["names"] == {}
    tls[0].tab = "20261211-100229-teams-39789686080795"
    assert tabnames.match(entries, clocks, tls)["names"] == {"SPEAKER_0": "Ada Lovelace"}


def test_meet_counts_the_floating_window_while_the_tab_is_hidden():
    # The tile's meter while the tab is shown, the floating window's while
    # it is hidden: each alone sees half the meeting.
    a = turns(27)
    entries, clocks, tls = build({"Ada Lovelace": a}, {"SPEAKER_0": a})
    p = tls[0].participants["p/0"]
    half = EPOCH + 900
    changes = p.meters["list"]
    # The window logs every meter's level as it opens.
    pip = [(half, False)] + [c for c in changes if c[0] >= half]
    p.meters = {"tile": [c for c in changes if c[0] < half], "pip": pip}
    tls[0].visible = [(EPOCH - 60, True), (half, False)]
    grid = EPOCH + np.arange(0, 1800, tabnames.STEP)
    shown = (grid > changes[0][0]) & (grid < half)
    hidden = grid >= half
    _, known = tabnames.meter_mask(p, tls[0], grid)
    assert known[shown].all() and known[hidden].all()
    assert tabnames.match(entries, clocks, tls)["labels"]["SPEAKER_0"]["f1"] > 0.8
    # The window's logged opening wins over the hidden tab.
    tls[0].pip = [(EPOCH - 60, False), (half + 600, True)]
    _, known = tabnames.meter_mask(p, tls[0], grid)
    assert not known[hidden & (grid < half + 600)].any() and known[grid >= half + 600].all()
    # Without the window's meters the hidden half is unknown.
    tls[0].pip = []
    p.meters = {"tile": p.meters["tile"]}
    _, known = tabnames.meter_mask(p, tls[0], grid)
    assert known[shown].all() and not known[hidden].any()


def test_voice_names_are_kept_and_disagreement_reported():
    a, b = turns(10), turns(11)
    entries, clocks, tls = build(
        {"Ada Lovelace": a, "Bob Kahn": b},
        {"Ada Lovelace": a, "Carl Wrong": b},
    )
    report = tabnames.match(entries, clocks, tls)
    assert report["names"] == {}
    assert report["disagreements"] == [{"voice": "Carl Wrong", "tab": "Bob Kahn", "f1": report["labels"]["Carl Wrong"]["f1"]}]


def test_stuck_meter_and_excluded_names_are_ignored():
    a = turns(12)
    entries, clocks, tls = build({"David Fendrich": a}, {"SPEAKER_0": a})
    assert tabnames.match(entries, clocks, tls, exclude_names={"David Fendrich"})["names"] == {}
    # A meter that turned on once and stayed on.
    tls[0].participants["p/0"].meters["list"] = [(EPOCH, True)]
    assert tabnames.match(entries, clocks, tls)["names"] == {}


def test_a_monologue_is_named_and_a_meter_stuck_after_leaving_counts_until_then():
    # Mikael Alm led 2026-12-17 10:02 and his meter was on 87 % of it;
    # Signe Vallin spoke, left after 90 s, and her tile stayed on.
    talk = [(t, t + 180.0) for t in range(100, 1800, 200)]
    signe = [(10.0, 20.0), (30.0, 40.0)]
    entries, clocks, tls = build(
        {"Alm Mikael": talk, "Vallin Signe": signe},
        {"SPEAKER_0": talk, "SPEAKER_1": signe},
    )
    tls[0].participants["p/1"].meters["list"] += [(EPOCH + 60.0, True)]
    report = tabnames.match(entries, clocks, tls)
    assert report["names"] == {"SPEAKER_0": "Alm Mikael", "SPEAKER_1": "Vallin Signe"}
    assert report["labels"]["SPEAKER_0"]["second_f1"] == 0.0


def test_closed_panel_falls_back_to_the_tile():
    a = turns(13)
    entries, clocks, tls = build({"Ada Lovelace": a}, {"SPEAKER_0": a})
    p = tls[0].participants["p/0"]
    # The panel closes after 15 min and its meter sticks "on"; the tile goes on.
    cut = EPOCH + 900
    p.meters = {"list": [c for c in p.meters["list"] if c[0] < cut] + [(cut + 1, True)],
                "tile": p.meters["list"]}
    tls[0].panel = [(EPOCH - 60, True), (cut, False)]
    assert tabnames.match(entries, clocks, tls)["labels"]["SPEAKER_0"]["f1"] > 0.8
    # Without the panel's close logged, the long stuck run is unknown anyway.
    tls[0].panel = []
    assert tabnames.match(entries, clocks, tls)["labels"]["SPEAKER_0"]["f1"] > 0.8


def test_later_parts_use_their_own_clock():
    clocks = [PartClock(0.0, EPOCH), PartClock(1800.0, EPOCH + 1805.0)]
    assert tabnames.to_epoch(10.0, clocks) == EPOCH + 10.0
    assert tabnames.to_epoch(1810.0, clocks) == EPOCH + 1815.0


def test_answers_take_questions_off_the_list(tmp_path, monkeypatch):
    monkeypatch.setattr(tabnames, "report_path", lambda ts: tmp_path / f"tabnames-{ts}.json")
    report = {"questions": [{"label": "sys:Ada Lovelace"}, {"label": "sys:Bob Kahn"}], "answers": {}}
    tabnames.write_report("20261209-110545", report)
    tabnames.record_answer("20261209-110545", "sys:Ada Lovelace", "declined")
    assert [q["label"] for q in tabnames.pending_questions("20261209-110545")] == ["sys:Bob Kahn"]


def test_rewriting_names_keeps_the_calendar_block():
    old = (
        "# Transcript 20261209-110545\n\n<!-- calendar-metadata:start -->\n## Calendar Metadata\n"
        "- Event: Sync\n<!-- calendar-metadata:end -->\n\n**[00:00:01] sys:SPEAKER_2**\n\nHej.\n"
    )
    new = "# Transcript 20261209-110545\n\n\n**[00:00:01] sys:Fredrik**\n\nHej.\n"
    out = tabnames.keep_header_blocks(old, new)
    assert "- Event: Sync" in out
    assert "sys:Fredrik" in out and "SPEAKER_2" not in out
    assert tabnames.keep_header_blocks("", new) == new


def test_a_new_transcription_keeps_davids_answers(monkeypatch):
    monkeypatch.setattr(tabnames, "part_clocks", lambda s: [])
    monkeypatch.setattr(tabnames, "session_timelines", lambda s, c: [type("T", (), {"tab": "t1"})()])
    monkeypatch.setattr(tabnames, "always_candidate_names", lambda: [])
    monkeypatch.setattr(tabnames, "match", lambda *a, **k: {"labels": {}, "names": {}, "questions": []})
    monkeypatch.setattr(tabnames, "load_report", lambda s: {"answers": {"sys:Fredrik Bergroth": "enrolled"}})
    _, report = tabnames.name_session("20261209-110545", [])
    assert report["answers"] == {"sys:Fredrik Bergroth": "enrolled"}


def test_a_rerun_takes_back_its_own_names(monkeypatch):
    # 2026-12-11: a room's main voice was named from the tab, and the rerun
    # under the coverage rule kept the name as if a voice profile had given it.
    room_x, room_y = turns(30, share=0.3), turns(31, share=0.06)
    entries, clocks, tls = build({"Room Owner": sorted(room_x + room_y)}, {"SPEAKER_0": room_x, "SPEAKER_1": room_y})
    monkeypatch.setattr(tabnames, "part_clocks", lambda s: clocks)
    monkeypatch.setattr(tabnames, "session_timelines", lambda s, c=None: tls)
    monkeypatch.setattr(tabnames, "always_candidate_names", lambda: set())
    old = tabnames.apply_names(entries, {"SPEAKER_0": "Room Owner"})
    monkeypatch.setattr(tabnames, "load_report", lambda s: {"names": {"SPEAKER_0": "Room Owner"}})
    for named in (old, [{k: v for k, v in e.items() if k != "tab_label"} for e in old]):
        again, report = tabnames.name_session("20261209-110545", named)
        assert report["shared"] == ["Room Owner"]
        assert {e["speaker"] for e in again} == {"SPEAKER_0", "SPEAKER_1"}
        assert not any("speaker_from" in e for e in again)

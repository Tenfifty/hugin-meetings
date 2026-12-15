"""The recorder's side of meeting-tab links, and timelines in and out of the archive."""

import json

import pytest

from hugin_meetings import tabs
from hugin_meetings.tabs import TabLink, TabWatch

T0 = 1_796_800_000.0
TAB = "20261209-130000-abc-defg-hij"
TAB2 = "20261209-131000-xyz-wvut-srq"


def live(tab=TAB, at=T0, **kw):
    return TabLink(tab=tab, heartbeat=at, started=at, **kw)


def ended(tab=TAB, at=T0, reason="meeting ended"):
    return TabLink(tab=tab, heartbeat=at, started=at - 600, status="ended", reason=reason, ended_at=at)


def kinds(actions):
    return [(a.kind, a.link.tab) for a in actions]


def test_new_live_tab_starts_a_recording_and_holds_it():
    watch = TabWatch()
    assert kinds(watch.step([live()], T0, recording=False)) == [("start", TAB)]
    assert watch.holds_recording()
    assert watch.step([live(at=T0 + 5)], T0 + 5, recording=True) == []


def test_tab_clicked_on_during_a_recording_joins_it():
    watch = TabWatch()
    assert kinds(watch.step([live()], T0, recording=True)) == [("link", TAB)]


def test_two_new_tabs_at_once_start_one_recording():
    watch = TabWatch()
    assert kinds(watch.step([live(), live(TAB2)], T0, recording=False)) == [
        ("start", TAB), ("link", TAB2)]


def test_meeting_end_stops_the_recording_and_releases_it():
    watch = TabWatch()
    watch.step([live()], T0, recording=False)
    assert kinds(watch.step([ended(at=T0 + 60)], T0 + 60, recording=True)) == [("stop", TAB)]
    assert not watch.holds_recording()


def test_end_while_not_recording_does_not_stop_anything():
    watch = TabWatch()
    watch.step([live()], T0, recording=True)
    assert watch.step([ended(at=T0 + 60)], T0 + 60, recording=False) == []
    assert not watch.holds_recording()


def test_one_tab_ending_leaves_the_recording_to_the_other():
    watch = TabWatch()
    watch.step([live(), live(TAB2)], T0, recording=False)
    actions = watch.step([ended(at=T0 + 60), live(TAB2, at=T0 + 60)], T0 + 60, recording=True)
    assert actions == []
    assert watch.holds_recording()


def test_rejoin_after_the_end_starts_again():
    watch = TabWatch()
    watch.step([live()], T0, recording=False)
    watch.step([ended(at=T0 + 60)], T0 + 60, recording=True)
    assert kinds(watch.step([live(at=T0 + 90)], T0 + 90, recording=False)) == [("start", TAB)]


def test_stale_heartbeat_is_lost_not_stopped():
    watch = TabWatch()
    watch.step([live()], T0, recording=False)
    later = T0 + tabs.HEARTBEAT_STALE_SECONDS + 1
    assert kinds(watch.step([live()], later, recording=True)) == [("lost", TAB)]
    assert not watch.holds_recording()
    # A stale link it never followed is not started either.
    assert TabWatch().step([live()], later, recording=False) == []


def test_link_file_removed_while_followed_is_lost():
    watch = TabWatch()
    watch.step([live()], T0, recording=False)
    assert kinds(watch.step([], T0 + 2, recording=True)) == [("lost", TAB)]


def test_ended_link_seen_first_is_ignored():
    assert TabWatch().step([ended()], T0, recording=True) == []


def test_expired_links_spare_the_followed_and_the_recent():
    old = ended(at=T0 - tabs.LINK_MAX_AGE_SECONDS - 1)
    recent = ended(TAB2, at=T0 - 10)
    assert [l.tab for l in tabs.expired_links([old, recent], T0, set())] == [TAB]
    assert tabs.expired_links([old], T0, {TAB}) == []


def test_links_round_trip(tmp_path):
    tabs.write_link(live(url="https://meet.google.com/abc-defg-hij", version="0.1.2"), tmp_path)
    (tmp_path / "broken.json").write_text("{")
    links = tabs.read_links(tmp_path)
    assert [(l.tab, l.version) for l in links] == [(TAB, "0.1.2")]
    tabs.remove_link(TAB, tmp_path)
    assert tabs.read_links(tmp_path) == []


def test_conference_code_from_meet_and_teams_sessions():
    assert tabs.conference_code(TAB) == "abc-defg-hij"
    assert tabs.conference_code("20261209-130046-teams-3693014225097486") == "3693014225097486"
    assert tabs.conference_code("20261209-130000-teams") is None
    assert tabs.conference_code("20261209-130000-meet") is None
    assert tabs.conference_code("nonsense") is None


def test_teams_name_suffixes_are_not_part_of_the_name():
    assert tabs.clean_name("Dora Halaszi (Guest)") == "Dora Halaszi"
    assert tabs.clean_name("Ada Lovelace (Extern)") == "Ada Lovelace"
    assert tabs.clean_name("Bob (Robert) Smith") == "Bob (Robert) Smith"
    assert tabs.clean_name("Tom  Ivarsson ") == "Tom Ivarsson"
    assert tabs.clean_name("Casper Winsnes (Presentation)") == ""
    assert tabs.clean_name("Fireflies.ai Notetaker Anders") == ""
    assert tabs.clean_name("Claude (Tenfifty)") == ""
    assert tabs.clean_name("Claude Monet") == "Claude Monet"


def write_timeline(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def test_archive_moves_and_never_replaces(tmp_path):
    state, archive = tmp_path / "state", tmp_path / "archive"
    write_timeline(tabs.timeline_state_path(TAB, state), [{"t": 1, "type": "start"}])
    dst = tabs.archive_timeline(TAB, state, archive)
    assert dst == archive / "2026" / f"{TAB}.jsonl"
    assert not tabs.timeline_state_path(TAB, state).exists()
    write_timeline(tabs.timeline_state_path(TAB, state), [{"t": 2, "type": "resume"}])
    with pytest.raises(FileExistsError):
        tabs.archive_timeline(TAB, state, archive)
    assert tabs.timeline_state_path(TAB, state).exists()


def test_find_timelines_by_overlap(tmp_path):
    state, archive = tmp_path / "state", tmp_path / "archive"
    start = tabs.tab_started_epoch(TAB)
    ms = lambda s: int(s * 1000)
    write_timeline(tabs.timeline_archive_path(TAB, archive),
                   [{"t": ms(start), "type": "start"}, {"t": ms(start + 1800), "type": "stop"}])
    # Left in the state dir by a host that never got its stop.
    write_timeline(tabs.timeline_state_path(TAB2, state),
                   [{"t": ms(start + 600), "type": "start"}, {"t": ms(start + 700), "type": "roster"}])
    found = lambda a, b: [p.stem for p in tabs.find_timelines(a, b, archive_dir=archive, state_dir=state)]
    assert found(start + 100, start + 200) == [TAB]
    assert found(start + 650, start + 3600) == [TAB, TAB2]
    assert found(start + 3600, start + 7200) == []


def test_parse_timeline_collects_names_meters_and_end(tmp_path):
    path = tmp_path / f"{TAB}.jsonl"
    write_timeline(path, [
        {"t": 1000, "type": "start"},
        {"t": 1500, "type": "roster", "people": {"p/1": {"name": "Ada Lovelace", "muted": False}}},
        {"t": 2000, "type": "meter", "pid": "p/1", "src": "list", "level": "OgVli", "on": True},
        {"t": 2600, "type": "meter", "pid": "p/1", "src": "list", "level": "gjg47c", "on": False},
        {"t": 3000, "type": "roster", "people": {"p/1": {"name": "Ada Lovelace"}, "p/2": {"name": "Alan Turing"}}},
        {"t": 4000, "type": "state_ended", "value": []},
        {"t": 5000, "type": "state_ended", "value": ["You left the meeting"]},
    ])
    tl = tabs.parse_timeline(path)
    assert tl.roster_names() == ["Ada Lovelace", "Alan Turing"]
    assert tl.participants["p/1"].meters["list"] == [(2.0, True), (2.6, False)]
    assert tl.ended_at == 5.0
    assert (tl.start, tl.end) == (1.0, 5.0)
    assert tl.conference_code == "abc-defg-hij"


def test_parse_timeline_reads_the_floating_window(tmp_path):
    path = tmp_path / f"{TAB}.jsonl"
    write_timeline(path, [
        {"t": 1000, "type": "pip", "api": True, "open": False},
        {"t": 2000, "type": "pip", "api": True, "open": True,
         "tiles": {"p/3": {"names": ["Grace Hopper"], "meters": 2}, "p/4": {"names": ["Claude (Tenfifty)"]}}},
        {"t": 2500, "type": "pip", "api": True, "open": True, "tiles": {"p/3": {"names": ["Grace Hopper"]}}},
        {"t": 3000, "type": "pip", "api": True, "open": False},
    ])
    tl = tabs.parse_timeline(path)
    assert tl.pip == [(1.0, False), (2.0, True), (3.0, False)]
    assert tl.roster_names() == ["Grace Hopper"]

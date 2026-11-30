"""subjects 子指令：一眼看到每位受試者的組別與每一趟做到哪裡。

這個指令只讀檔，實機正在量測時也要能跑，所以不能碰相機，也不能寫任何東西。
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from geometry.run_plan import (ExistingSegment, SubjectRow, load_plan, next_trips,
                               plan_for_order, resume_lines, subjects_text, trip_progress)
from posture_loader import load_posture_module

posture = load_posture_module("posture_subjects")
PLAN = load_plan(Path("plans/selftest.json"))


def _seg(condition, trial=1, rate=0.0, target=None):
    return ExistingSegment(condition, trial, rate, target)


TRIP1 = [_seg("natural"), _seg("upright", 1), _seg("forward"), _seg("head-forward"),
         _seg("upright", 2)]
TRIP4 = [_seg("right-shoulder-up"), _seg("left-shoulder-up")]
TILT_A = [_seg("tilt-left", 1, 0.0, 20.0), _seg("tilt-right", 1, 0.0, 20.0)]
TILT_B_PARTIAL = [_seg("tilt-right", 2, 0.0, 30.0)]


def _row(subject, group, segments, when=None):
    return SubjectRow(subject, group, tuple(segments), when)


def _lines(text):
    return text.splitlines()


def _line_for(text, subject):
    return next(line for line in _lines(text) if line.startswith(subject))


def test_a_subject_who_only_did_trip_1_is_listed_with_the_rest_not_done():
    text = subjects_text(PLAN, [_row("P01", "A", TRIP1)])
    row = _line_for(text, "P01")
    assert row.split()[:6] == ["P01", "A", "完成", "未做", "未做", "未做"]
    assert "--trips trip4,tiltA,tiltB" in text


def test_the_b_group_is_read_with_its_own_order_but_shown_in_the_plan_columns():
    # B 組的側傾 B 只做到右傾 30°：欄位仍是趟 1、趟 4、側傾 A、側傾 B。
    text = subjects_text(PLAN, [_row("P06", "B", TRIP1 + TILT_B_PARTIAL)])
    header = _lines(text)[2]
    assert header.index("趟 1") < header.index("趟 4") < header.index("側傾 A") \
        < header.index("側傾 B")
    row = _line_for(text, "P06")
    assert "未完" in row
    assert "tiltB 缺 tilt-left 10°" in row
    assert "--trips tiltB,tiltA,trip4" in text      # B 組照自己的順序補


def test_a_finished_trip_with_a_high_skip_rate_is_marked_redo_not_todo():
    segments = TRIP1 + TRIP4 + TILT_A + [_seg("tilt-right", 2, 0.46, 30.0),
                                          _seg("tilt-left", 2, 0.0, 10.0)]
    text = subjects_text(PLAN, [_row("P05", "B", segments)])
    assert "重量" in _line_for(text, "P05")
    assert "建議重量的趟：tiltB" in text
    assert "--trips" not in text          # 沒有還沒做完的趟，不印指令


def test_everything_done_says_so_instead_of_printing_a_command():
    segments = TRIP1 + TRIP4 + TILT_A + [_seg("tilt-right", 2, 0.0, 30.0),
                                          _seg("tilt-left", 2, 0.0, 10.0)]
    text = subjects_text(PLAN, [_row("S9", "A", segments)])
    assert "每一趟都做完了" in text and "--trips" not in text


def test_the_next_command_is_the_one_resume_lines_gives():
    progress = trip_progress(plan_for_order(PLAN, "A"), TRIP1)
    command = "python posture.py run-plan --subject X"
    resume = "\n".join(resume_lines(PLAN, progress, "X", command))
    todo, _redo, _both = next_trips(progress)
    assert f"{command} --trips {','.join(todo)}" in resume
    assert f"--subject X --trips {','.join(todo)}" in subjects_text(PLAN, [_row("X", "A", TRIP1)])


def test_last_measured_time_and_unregistered_folders_are_shown():
    text = subjects_text(PLAN, [_row("P01", "A", TRIP1, datetime(2026, 11, 23, 19, 14))],
                         unregistered=["S01", "P04"])
    assert "11-23 19:14" in text
    assert "S01、P04" in text
    assert "A 組 1 人" in text
    assert "「完成」看段落在不在、略過率與轉身作廢" in text


def test_no_registered_subject_still_prints_a_sentence():
    text = subjects_text(PLAN, [], unregistered=["S01"])
    assert "還沒有登記組別" in text and "S01" in text


def _folder(root, name, files):
    folder = root / name
    folder.mkdir(parents=True)
    for file in files:
        (folder / file).write_text("frame\n", encoding="utf-8")


def test_the_command_reads_the_registry_next_to_the_sessions_folder(tmp_path, capsys):
    sessions = tmp_path / "data" / "sessions"
    _folder(sessions, "P01", ["natural-1.csv", "upright-1.csv"])
    _folder(sessions, "S01", ["upright-1.csv"])
    (tmp_path / "data" / "order_groups.csv").write_text("subject,group\nP01,B\n",
                                                        encoding="utf-8")
    posture._run_subjects(SimpleNamespace(plan=Path("plans/selftest.json"), out_dir=sessions))
    out = capsys.readouterr().out
    assert "P01" in _line_for(out, "P01") and "B" in _line_for(out, "P01").split()
    assert "沒有登記組別的資料夾" in out and "S01" in out.split("沒有登記組別的資料夾")[1]


def test_a_missing_sessions_folder_is_not_an_error(tmp_path, capsys):
    posture._run_subjects(SimpleNamespace(plan=Path("plans/selftest.json"),
                                          out_dir=tmp_path / "nothing"))
    assert "還沒有登記組別" in capsys.readouterr().out


def test_the_parser_knows_subjects_and_needs_no_camera():
    args = posture.build_parser().parse_args(["subjects"])
    assert args.mode == "subjects"
    assert args.plan == Path("plans/selftest.json")
    assert args.out_dir == Path("data/sessions")
    assert not hasattr(args, "calibration")


def test_a_bad_plan_file_is_a_plain_message(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        posture._run_subjects(SimpleNamespace(plan=bad, out_dir=tmp_path))


def test_a_registered_subject_with_no_folder_is_still_listed(tmp_path, capsys):
    # 2026-11-26 的 P09：分到 B 組、開跑後中斷，沒有任何量測檔。
    sessions = tmp_path / "data" / "sessions"
    _folder(sessions, "P01", ["natural-1.csv"])
    (tmp_path / "data" / "order_groups.csv").write_text(
        "subject,group\nP01,A\nP09,B\n", encoding="utf-8")
    posture._run_subjects(SimpleNamespace(plan=Path("plans/selftest.json"), out_dir=sessions))
    out = capsys.readouterr().out
    assert "A 組 1 人、B 組 1 人" in out
    assert _line_for(out, "P09").split()[:6] == ["P09", "B", "未做", "未做", "未做", "未做"]
    assert "--subject P09 --trips trip1,tiltB,tiltA,trip4" in out


# ---- 轉身作廢（2026-12-01）：之前只看略過率，轉身的段仍報「完成」 --------------

def _turned(condition, trial=1, target=None, turn=0.0):
    return ExistingSegment(condition, trial, 0.0, target, None, None, turn)


DONE_ALL = TRIP1 + TRIP4 + TILT_A


def test_a_turned_tilt_segment_marks_the_trip_redo_not_done():
    # P01 11-26：側傾 B 兩段都轉身作廢，subjects 卻顯示「完成」。
    segments = DONE_ALL + [_turned("tilt-right", 2, 30.0, -23.0),
                           _turned("tilt-left", 2, 10.0, 4.0)]
    text = subjects_text(PLAN, [_row("P01", "A", segments)])
    row = _line_for(text, "P01")
    assert "重量" in row
    assert "tilt-right 30° #2 轉身 -23° 作廢" in row
    assert "建議重量的趟：tiltB" in text


def test_a_turn_within_the_limit_is_still_done():
    segments = DONE_ALL + [_turned("tilt-right", 2, 30.0, -9.9),
                           _turned("tilt-left", 2, 10.0, 9.9)]
    text = subjects_text(PLAN, [_row("S9", "A", segments)])
    assert "每一趟都做完了" in text


def test_a_turned_natural_is_not_asked_to_be_redone():
    # 自然坐只有第一次算數，重量也補不回來，所以不提示。
    segments = [_turned("natural", 1, None, 15.0)] + DONE_ALL[1:] + [
        _seg("tilt-right", 2, 0.0, 30.0), _seg("tilt-left", 2, 0.0, 10.0)]
    text = subjects_text(PLAN, [_row("S9", "A", segments)])
    assert "每一趟都做完了" in text and "轉身" not in _line_for(text, "S9")


def test_resume_lines_also_suggest_redoing_a_turned_trip():
    segments = DONE_ALL + [_turned("tilt-right", 2, 30.0, 0.0),
                           _turned("tilt-left", 2, 10.0, 12.0)]
    progress = trip_progress(plan_for_order(PLAN, "A"), segments)
    text = "\n".join(resume_lines(PLAN, progress, "S9", "python posture.py run-plan --subject S9"))
    assert "tilt-left 10° #2 轉身 +12° 作廢，建議整趟重量" in text
    assert "--trips tiltB" in text
    assert next_trips(progress)[1] == ["tiltB"]


def test_the_command_reads_the_turn_from_the_csv_files(tmp_path, capsys):
    # 與 cohort 同一條規則：有基準的段落對標頭的 baseline_azimuth_deg。
    from test_trips import _write
    folder = tmp_path / "data" / "sessions" / "S9"
    base = (0.0, 0.0, 45.0)
    _write(folder, "upright-1.csv", subject="S9", trip="tiltB", baseline=base,
           azimuth=45.0)
    _write(folder, "tilt-right-1.csv", subject="S9", condition="tilt-right", trip="tiltB",
           baseline=base, azimuth=20.0, extra={"target_angle_deg": 30})
    _write(folder, "tilt-left-1.csv", subject="S9", condition="tilt-left", trip="tiltB",
           baseline=base, azimuth=47.0, extra={"target_angle_deg": 10})
    (tmp_path / "data" / "order_groups.csv").write_text("subject,group\nS9,A\n",
                                                        encoding="utf-8")
    posture._run_subjects(SimpleNamespace(plan=Path("plans/selftest.json"),
                                          out_dir=tmp_path / "data" / "sessions"))
    row = _line_for(capsys.readouterr().out, "S9")
    assert "tilt-right 30° #1 轉身 -25° 作廢" in row
    assert "tilt-left 10°" not in row

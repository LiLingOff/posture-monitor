"""引導模式（`posture.py run-plan`）裡不碰硬體的那一半：計畫檔、當場檢查、作廢。

2026-11-19 S01 的自測暴露的問題幾乎都是操作，而且都是事後判讀才發現，那時人
已經走了：側傾六段都沒有輸入量角器、兩趟的 `desk_offset_cm` 都記成 10、
側傾轉身、基準和接著的端正坐差十幾度卻沒有當場重取。組員一次只能來一小時，
所以這些檢查要在量完那一段的當下就做，而且要讓操作者照著畫面就能跑完，
不必翻手冊、不必記指令。

計畫檔只描述「要跑哪幾趟」，每一趟最後還是組成一條 `study` 指令，量測方法
與 `study` 完全相同；這裡只多了流程控制。門檻沿用既有的值，不新訂：
略過率 15%（`baseline.REJECTION_LIMIT`）、轉身 10°（`study.TURN_LIMIT_DEG`），
基準與端正坐差 5° 是文件 09 與自測手冊既有的重取規則。
"""
from __future__ import annotations

import csv
import json
import math
import random
import shutil
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime
from dataclasses import dataclass, field, replace
from pathlib import Path

from .baseline import REJECTION_LIMIT
from .study import DESK_LEVELS, TURN_LIMIT_DEG, UPRIGHT, is_natural, is_tilt

# 取完基準接著量的那段端正坐，扣基準後的 θ_CA 超過這麼多度就建議重取基準。
# 文件 09「下次量測前」與自測手冊第四節的規則（設計值，沒有實機依據）。
# 2026-11-18 掃 25 份基準，只有 9 份在 5° 內，所以這一條會常常觸發，
# 每一趟只問一次，避免把一小時的組員時間全花在重取上。
BASELINE_UPRIGHT_LIMIT_DEG = 5.0

# 計畫檔本身的順序叫 A 組。
ORDER_A = "A"

# 一段最多當場重量幾次。重量一次還是不過，多半是受試者或架設的問題，
# 再量也只是讓下一位受試者等，記下來交給事後判讀。
MAX_REDO_PER_SEGMENT = 1


@dataclass(frozen=True)
class PlanTrip:
    """計畫裡的一趟：同一次坐下、不起身、自己取一份基準。"""

    trip_id: str
    title: str
    before: tuple[str, ...] = ()
    conditions: tuple[str, ...] = ()
    target_angles: tuple[float, ...] = ()
    desk_level: str | None = None
    task: str | None = None
    setup: str = ""                    # 開始前操作者要擺好的東西
    subject_does: str = ""             # 念給受試者聽、或讓受試者自己看的
    optional: bool = False
    optional_note: str = ""            # 什麼情況下可以跳過

    @property
    def segments(self) -> tuple[str, ...]:
        return self.before + self.conditions

    @property
    def tilts(self) -> int:
        return sum(1 for c in self.segments if is_tilt(c))


@dataclass(frozen=True)
class Plan:
    name: str
    trips: tuple[PlanTrip, ...]
    seconds_each: float = 60.0
    countdown: int = 20
    baseline_seconds: float = 30.0
    snapshot_raw: bool = True
    notes: tuple[str, ...] = field(default_factory=tuple)
    # 除了計畫檔本身的順序（A 組）以外的順序，(組別, 這一組的各趟)。
    orders: tuple[tuple[str, tuple["PlanTrip", ...]], ...] = field(default_factory=tuple)

    @property
    def groups(self) -> tuple[str, ...]:
        return (ORDER_A,) + tuple(name for name, _ in self.orders)


def _strings(value, where: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"{where} 要是字串清單")
    out = tuple(v.strip() for v in value)
    if any(not v for v in out):
        raise ValueError(f"{where} 裡有空的名稱")
    return out


def _numbers(value, where: str) -> tuple[float, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"{where} 要是數字清單")
    out = []
    for v in value:
        # bool 是 int 的子類別，true 不能被當成 1°。
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{where} 要是數字清單，收到 {v!r}")
        out.append(float(v))
    return tuple(out)


def _text(value, where: str) -> str:
    if value is None:
        return ""
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return "\n".join(value)
    if not isinstance(value, str):
        raise ValueError(f"{where} 要是字串")
    return value


def _flag(value, default: bool, where: str) -> bool:
    """JSON 的 true／false。寫成字串 "false" 的話 bool() 會變成 True，意思整個反過來，
    所以不轉型，直接擋（GPT 審查第 6 條）。"""
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ValueError(f"{where} 要寫 true 或 false（不加引號），收到 {value!r}")
    return value


def _optional_name(value, where: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} 要是非空字串，收到 {value!r}")
    return value.strip()


def _positive(value, default, where: str):
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"{where} 要是正數，收到 {value!r}")
    return value


def _check_same_segments(where: str, base: PlanTrip, trip: PlanTrip) -> None:
    """另一組的這一趟必須量同樣的段，只能換順序。

    每一段的身分是姿勢加側傾目標角度，所以「左傾 10°」不能偷偷變成「左傾 15°」。
    取基準後第一段要與 A 組相同：5° 基準檢查與轉身參考都靠它。A 組以端正坐收尾的趟
    （趟 1 的漂移檢查）也要照樣收尾。
    """
    name = f"{where} 的趟次 {base.trip_id}"
    if trip.tilts != len(trip.target_angles):
        raise ValueError(f"{name} 有 {trip.tilts} 段側傾，target_angle_deg 卻有 "
                         f"{len(trip.target_angles)} 個")
    if sorted(_all_keys(trip)) != sorted(_all_keys(base)):
        raise ValueError(f"{name} 量的段和 A 組不一樣；另一組只能換順序，不能增減段落"
                         f"或改側傾角度")
    if base.conditions:
        if trip.conditions[0] != base.conditions[0]:
            raise ValueError(f"{name} 取基準後第一段要和 A 組一樣（{base.conditions[0]}）")
        if (len(base.conditions) > 1 and base.conditions[-1] == UPRIGHT
                and trip.conditions[-1] != UPRIGHT):
            raise ValueError(f"{name} 最後一段要和 A 組一樣是 {UPRIGHT}（漂移檢查）")


def _parse_orders(raw, trips: list[PlanTrip]) -> tuple[tuple[str, tuple[PlanTrip, ...]], ...]:
    """計畫檔的 orders：除了 A 組（檔案本身的順序）以外的各組順序。

    {"B": {"trips": ["trip1", ...], "conditions": {"trip1": [...]},
           "target_angle_deg": {"tiltB": [30, 10]}}}
    沒寫的趟沿用 A 組的段落順序。自然坐（before）不能動：它要在任何坐姿指示之前量。
    """
    if raw is None:
        return ()
    if not isinstance(raw, dict):
        raise ValueError('orders 要是一個物件，例如 {"B": {...}}')
    by_id = {t.trip_id: t for t in trips}
    out = []
    for name, spec in raw.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("orders 的組別名稱不能是空的")
        name = name.strip()
        where = f"orders 的 {name} 組"
        if name == ORDER_A:
            raise ValueError("A 組就是計畫檔本身的順序，orders 裡不能再寫 A")
        if not isinstance(spec, dict):
            raise ValueError(f"{where} 要是一個物件")
        ids = _strings(spec.get("trips"), f"{where} 的 trips")
        if sorted(ids) != sorted(by_id):
            raise ValueError(f"{where} 的 trips 要把計畫裡每一趟各寫一次（"
                             f"{'、'.join(by_id)}）")
        tables = {}
        for label in ("conditions", "target_angle_deg"):
            table = spec.get(label) or {}
            if not isinstance(table, dict):
                raise ValueError(f"{where} 的 {label} 要是 {{趟次 id: [...]}}")
            unknown = [k for k in table if k not in by_id]
            if unknown:
                raise ValueError(f"{where} 的 {label} 有計畫裡沒有的趟次：{'、'.join(unknown)}")
            tables[label] = table
        for position, base in enumerate(trips):
            if base.before and ids[position] != base.trip_id:
                raise ValueError(f"{where} 不能移動有自然坐的趟次 {base.trip_id}："
                                 f"自然坐要在任何坐姿指示之前量")
        new_trips = []
        for trip_id in ids:
            base = by_id[trip_id]
            conditions = (_strings(tables["conditions"][trip_id],
                                   f"{where} 的 {trip_id} conditions")
                          if trip_id in tables["conditions"] else base.conditions)
            angles = (_numbers(tables["target_angle_deg"][trip_id],
                               f"{where} 的 {trip_id} target_angle_deg")
                      if trip_id in tables["target_angle_deg"] else base.target_angles)
            trip = replace(base, conditions=conditions, target_angles=angles)
            _check_same_segments(where, base, trip)
            new_trips.append(trip)
        out.append((name, tuple(new_trips)))
    return tuple(out)


def parse_plan(data) -> Plan:
    """把計畫檔的 JSON 內容轉成 Plan。內容不對就丟 ValueError，訊息說哪裡錯。

    檢查都在開相機之前做完：受試者坐下之後才發現第三趟的角度少寫一個，
    浪費的是組員的時間。
    """
    if not isinstance(data, dict):
        raise ValueError("計畫檔最外層要是一個物件（{ ... }）")
    raw_trips = data.get("trips")
    if not isinstance(raw_trips, list) or not raw_trips:
        raise ValueError("計畫檔要有 trips，而且至少一趟")
    trips, seen = [], set()
    for n, raw in enumerate(raw_trips, start=1):
        where = f"第 {n} 趟"
        if not isinstance(raw, dict):
            raise ValueError(f"{where} 要是一個物件")
        trip_id = raw.get("id")
        if not isinstance(trip_id, str) or not trip_id.strip():
            raise ValueError(f"{where} 缺 id")
        trip_id = trip_id.strip()
        if trip_id in seen:
            raise ValueError(f"趟次 id {trip_id!r} 重複")
        seen.add(trip_id)
        where = f"趟次 {trip_id}"
        before = _strings(raw.get("before"), f"{where} 的 before")
        conditions = _strings(raw.get("conditions"), f"{where} 的 conditions")
        if not before and not conditions:
            raise ValueError(f"{where} 的 before 與 conditions 都是空的")
        desk_level = raw.get("desk_level")
        if desk_level is not None and desk_level not in DESK_LEVELS:
            raise ValueError(f"{where} 的 desk_level 要是 {'、'.join(DESK_LEVELS)} 其中之一")
        trip = PlanTrip(
            trip_id=trip_id,
            title=_text(raw.get("title"), f"{where} 的 title") or trip_id,
            before=before, conditions=conditions,
            target_angles=_numbers(raw.get("target_angle_deg"),
                                   f"{where} 的 target_angle_deg"),
            desk_level=desk_level,
            task=_optional_name(raw.get("task"), f"{where} 的 task"),
            setup=_text(raw.get("setup"), f"{where} 的 setup"),
            subject_does=_text(raw.get("subject_does"), f"{where} 的 subject_does"),
            optional=_flag(raw.get("optional"), False, f"{where} 的 optional"),
            optional_note=_text(raw.get("optional_note"), f"{where} 的 optional_note"),
        )
        if trip.target_angles and len(trip.target_angles) != trip.tilts:
            raise ValueError(f"{where} 有 {trip.tilts} 段側傾，target_angle_deg 卻有 "
                             f"{len(trip.target_angles)} 個")
        if trip.tilts and not trip.target_angles:
            raise ValueError(f"{where} 有側傾段落，要給 target_angle_deg")
        trips.append(trip)
    orders = _parse_orders(data.get("orders"), trips)
    return Plan(
        name=_text(data.get("name"), "name") or "未命名計畫",
        trips=tuple(trips),
        orders=orders,
        seconds_each=float(_positive(data.get("seconds_each"), 60.0, "seconds_each")),
        countdown=int(_positive(data.get("countdown"), 20, "countdown")),
        baseline_seconds=float(_positive(data.get("baseline_seconds"), 30.0,
                                         "baseline_seconds")),
        snapshot_raw=_flag(data.get("snapshot_raw"), True, "snapshot_raw"),
        notes=tuple(_strings(data.get("notes"), "notes")),
    )


def load_plan(path: Path) -> Plan:
    """讀計畫檔（JSON，UTF-8）。"""
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ValueError(f"讀不到計畫檔 {path}：{exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"計畫檔 {path} 不是合法的 JSON：第 {exc.lineno} 行，"
                         f"{exc.msg}") from exc
    return parse_plan(data)


def _number_text(value: float) -> str:
    return f"{value:g}"


def trip_argv(plan: Plan, trip: PlanTrip, subject: str,
              desk_offset_cm: float | None,
              order_group: str | None = None) -> list[str]:
    """這一趟等同的 `study` 參數（不含 "study" 本身）。

    組成真正的指令列再交給同一個 parser，而不是自己填 Namespace：study 的預設值
    只寫在 parser 裡一處，這裡另抄一份遲早會對不上。也因此操作者看到的
    「等同指令」就是實際跑的那一條。
    """
    argv = ["--subject", subject,
            "--conditions", ",".join(trip.conditions),
            "--seconds", _number_text(plan.baseline_seconds),
            "--seconds-each", _number_text(plan.seconds_each),
            "--countdown", str(plan.countdown)]
    if trip.before:
        argv += ["--before-baseline", ",".join(trip.before)]
    if trip.desk_level is not None:
        argv += ["--desk-level", trip.desk_level]
        if desk_offset_cm is not None:
            argv += ["--desk-offset-cm", _number_text(desk_offset_cm)]
    if trip.task is not None:
        argv += ["--task", trip.task]
    if trip.target_angles:
        argv += ["--target-angle-deg",
                 ",".join(_number_text(a) for a in trip.target_angles)]
    if order_group:
        argv += ["--order-group", order_group]
    if plan.snapshot_raw:
        argv.append("--snapshot-raw")
    return argv


def estimated_minutes(plan: Plan, trip: PlanTrip) -> float:
    """一趟大概要幾分鐘（不含重量與換人）。給操作者排時間用，只是估計。

    每段：倒數或念指導語約 30 秒、量測 seconds_each；基準：倒數加取樣。
    側傾每段另加約 60 秒量角器（量開始值與結束值）。
    """
    seconds = len(trip.segments) * (30 + plan.seconds_each)
    if trip.conditions:
        seconds += plan.countdown + plan.baseline_seconds
    seconds += trip.tilts * 60
    return seconds / 60.0


@dataclass(frozen=True)
class SegmentCheck:
    """一段量完當場的檢查結果。"""

    problems: tuple[str, ...]
    retake_baseline: bool = False

    @property
    def ok(self) -> bool:
        return not self.problems


def check_segment(review, *, first_upright_after_baseline: bool) -> SegmentCheck:
    """`study.review()` 給的一段，加上「基準與第一段端正坐」這一條。

    相機掉線不在這裡處理：`study` 本身就會重新找相機、同一段重量。
    基準前的段落（自然坐）在量的當下還沒有同趟端正坐可比，轉身要到總結才知道。
    """
    if review.camera_lost:
        return SegmentCheck(())
    problems = []
    if review.too_many_rejected:
        problems.append(f"略過率 {review.rejection_rate * 100:.0f}%，"
                        f"超過 {REJECTION_LIMIT * 100:.0f}%。"
                        "請受試者把肩膀打開、上身不要轉，頭髮不要蓋住耳朵")
    if review.turned_too_far:
        problems.append(f"方位角和參考差 {review.turned_deg:+.0f}°，超過 "
                        f"{TURN_LIMIT_DEG:.0f}°，受試者轉身了。"
                        "重量前提醒他臉和肩膀朝前、盯著牆上的點")
    retake = False
    if (first_upright_after_baseline and review.condition == UPRIGHT
            and review.theta_ca_deg is not None
            and abs(review.theta_ca_deg) > BASELINE_UPRIGHT_LIMIT_DEG):
        retake = True
        problems.append(f"這段端正坐和剛取的基準差 {review.theta_ca_deg:+.1f}°，"
                        f"超過 {BASELINE_UPRIGHT_LIMIT_DEG:.0f}°，這份基準不可靠。"
                        "建議重取基準再量一次這段（受試者不用起身）")
    return SegmentCheck(tuple(problems), retake)


def discard_dir(root: Path, subject: str) -> Path:
    """作廢的段落搬去哪裡。

    不能放在 `root` 底下：`cohort data/sessions` 會遞迴找所有 CSV，作廢的段落
    會被偷偷算進去。放在旁邊的 `<root>-discarded/` 就不會，而且沒刪，
    事後要查「為什麼重量」還找得到。
    """
    root = Path(root)
    return root.parent / f"{root.name}-discarded" / subject


def discard_segment(csv_path: Path, root: Path, subject: str) -> Path:
    """把一段的 CSV 與快照資料夾搬到作廢區，回傳搬過去的 CSV 路徑。

    搬走之後 `next_trial` 會給回同一個編號，重量的那一段沿用原本的檔名，
    趟 1 的漂移檢查那段才會照舊叫 upright-2。
    作廢區已有同名檔（同一段第二次作廢）時加上序號，不覆蓋。
    """
    csv_path = Path(csv_path)
    target_dir = discard_dir(root, subject)
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = csv_path.stem
    n = 1
    target = target_dir / csv_path.name
    while target.exists() or (target_dir / f"{target.stem}-shots").exists():
        n += 1
        target = target_dir / f"{stem}.discarded{n}{csv_path.suffix}"
    if csv_path.exists():
        shutil.move(str(csv_path), str(target))
    shots = csv_path.with_name(f"{stem}-shots")
    if shots.is_dir():
        shutil.move(str(shots), str(target_dir / f"{target.stem}-shots"))
    return target


def parse_offset(text: str) -> float | None:
    """操作者輸入的桌面減手肘（公分）。不是數字回傳 None。"""
    text = text.strip().replace("＋", "+").replace("－", "-").replace("cm", "").strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def describe_offset(value: float) -> str:
    """把正負號講成白話，讓操作者確認沒有寫反。"""
    if value > 0:
        return f"桌面比手肘高 {value:g} 公分"
    if value < 0:
        return f"桌面比手肘低 {-value:g} 公分"
    return "桌面和手肘一樣高"


# ---- 只跑幾趟、接續之前的資料（2026-11-23）--------------------------------
#
# P01 那天量到一半中斷，晚上要接著做側傾，但 run-plan 每次都從趟 1 開始：
# 整個重來不但多花時間，自然坐也會變成第二次（受試者已經知道流程，不算自然）。
# 所以加 `--trips` 只跑指定的趟。刻意不做「自動從斷掉的地方接」：哪一趟算做完
# 要人判斷（例如做完了但有一段建議重量），程式猜錯的話現場不會有人發現。
# 改成同一個代號已經有資料時先停下來，列出每一趟的狀況與下一步該打的指令。

_SIDES = {"left": "tilt-left", "right": "tilt-right"}


def _side_condition(trip_id: str, side_text: str) -> str:
    """`left`、`right`（或完整的 `tilt-left`、`tilt-right`）→ 姿勢名稱。"""
    side = side_text.strip().lower()
    if side.startswith("tilt-"):
        side = side[len("tilt-"):]
    if side not in _SIDES:
        raise ValueError(f"--trips {trip_id}:{side_text} 的邊要寫 left、right"
                         f"（例如 --trips {trip_id}:right）")
    return _SIDES[side]


def _keep_sides(trip: PlanTrip, conditions: set[str]) -> PlanTrip:
    """只留指定那幾邊的側傾，端正坐等其他段照舊。角度跟著姿勢走：
    B 組的右傾排在左傾前面，不能按位置去對。"""
    if not trip.tilts:
        raise ValueError(f"趟次 {trip.trip_id} 沒有側傾，不能只選一邊")
    # 自然坐（before）理論上不會是側傾；萬一是，角度的位置要先把它算進去。
    index = sum(1 for c in trip.before if is_tilt(c))
    kept, angles = [], []
    for condition in trip.conditions:
        if not is_tilt(condition):
            kept.append(condition)
            continue
        angle = trip.target_angles[index] if index < len(trip.target_angles) else None
        index += 1
        if condition in conditions:
            kept.append(condition)
            if angle is not None:
                angles.append(angle)
    if not any(is_tilt(c) for c in kept):
        raise ValueError(f"趟次 {trip.trip_id} 沒有 {'、'.join(sorted(conditions))} 這一段")
    title = trip.title
    tilts = [c for c in kept if is_tilt(c)]
    if len(tilts) < trip.tilts and len(tilts) == 1 and angles:
        title += f"（只量 {tilts[0]} {angles[0]:g}°）"
    return replace(trip, conditions=tuple(kept), target_angles=tuple(angles), title=title)


def select_trips(plan: Plan, text: str) -> tuple[PlanTrip, ...]:
    """`--trips trip4,tiltA` → 計畫裡的那幾趟，照計畫檔的順序。

    `tiltB:right` 只量那一趟的右傾（`tiltB:left` 同理）：側傾 B 有一邊轉身作廢時，
    不必連另一邊整趟重量。同一趟寫整趟又寫單邊時，整趟優先。
    """
    wanted = [part.strip() for part in text.split(",") if part.strip()]
    if not wanted:
        raise ValueError("--trips 是空的，例如 --trips tiltA")
    known = [t.trip_id for t in plan.trips]
    whole: set[str] = set()
    sides: dict[str, list[str]] = {}
    unknown = []
    for item in wanted:
        trip_id, colon, side = item.partition(":")
        trip_id = trip_id.strip()
        if trip_id not in known:
            unknown.append(trip_id)
        elif colon:
            sides.setdefault(trip_id, []).append(side)
        else:
            whole.add(trip_id)
    if unknown:
        raise ValueError(f"計畫裡沒有 {'、'.join(unknown)}；"
                         f"可以用的有 {'、'.join(known)}")
    out = []
    for trip in plan.trips:
        if trip.trip_id in whole:
            out.append(trip)
        elif trip.trip_id in sides:
            conditions = {_side_condition(trip.trip_id, s) for s in sides[trip.trip_id]}
            out.append(_keep_sides(trip, conditions))
    return tuple(out)


@dataclass(frozen=True)
class ExistingSegment:
    """資料夾裡已經有的一段。rejection_rate 讀不出來時是 None。"""

    condition: str
    trial: int
    rejection_rate: float | None = None
    # 側傾段標頭裡的 target_angle_deg。側傾 A（20°）與側傾 B（10°、30°）的檔名
    # 都是 tilt-left／tilt-right，只能靠它分。
    target_angle: float | None = None
    # 標頭裡的 desk_level。自然坐按桌面條件分開算。
    desk_level: str | None = None
    # 標頭裡的 trip_id。同一趟的段共用一個，用來認 upright 是哪一趟量的。
    trip_id: str | None = None
    # 相對參考方位角轉了多少（`trips.turned_deg`，與 cohort 同一條規則）。算不出來是 None。
    # 超過 TURN_LIMIT_DEG 的段 cohort 會作廢，列表與接續就不能再報「完成」。
    turned_deg: float | None = None

    @property
    def turned(self) -> bool:
        return self.turned_deg is not None and abs(self.turned_deg) > TURN_LIMIT_DEG


def segment_key(condition: str, target: float | None) -> str:
    """一段的身分：姿勢，側傾再加目標角度（tilt-left@10）。"""
    if is_tilt(condition) and target is not None:
        return f"{condition}@{target:g}"
    return condition


def _all_keys(trip: PlanTrip) -> list[str]:
    """這一趟每一段的身分，照段落順序，重複的也留著（趟 1 有兩段端正坐）。
    側傾段依序對應 target_angle_deg。"""
    keys = []
    tilt_index = 0
    for condition in trip.segments:
        target = None
        if is_tilt(condition):
            if tilt_index < len(trip.target_angles):
                target = trip.target_angles[tilt_index]
            tilt_index += 1
        keys.append(segment_key(condition, target))
    return keys


def _trip_keys(trip: PlanTrip) -> tuple[str, ...]:
    """這一趟有哪幾種段（不重複）。"""
    return tuple(dict.fromkeys(_all_keys(trip)))


def _label(key: str) -> str:
    """給人看的名稱：tilt-left@10 → tilt-left 10°。"""
    name, _, target = key.partition("@")
    return f"{name} {target}°" if target else name


def _own_keys(plan: Plan, trip: PlanTrip) -> tuple[str, ...]:
    """只有這一趟才有的段。upright 每一趟都有，看不出是哪一趟量的。"""
    others = {k for t in plan.trips if t is not trip for k in _trip_keys(t)}
    keys = _trip_keys(trip)
    own = tuple(k for k in keys if k not in others)
    return own or keys


@dataclass(frozen=True)
class TripProgress:
    trip: PlanTrip
    present: tuple[str, ...]
    missing: tuple[str, ...]
    high_skip: tuple[str, ...]        # 「right-shoulder-up #1 略過 17%」
    # 「tilt-right 30° #2 轉身 −23° 作廢」。自然坐不列：只有第一次算數，重量也補不回來。
    turned: tuple[str, ...] = ()

    @property
    def needs_redo(self) -> tuple[str, ...]:
        """建議重量的理由：略過率偏高或轉身作廢。"""
        return self.high_skip + self.turned

    @property
    def done(self) -> bool:
        return not self.missing

    @property
    def started(self) -> bool:
        return bool(self.present)


def _missing_shared(trip: PlanTrip, own, latest, segments) -> tuple[str, ...]:
    """各趟共用的段（端正坐）有沒有少。只算和這一趟獨有段同一個 trip_id 的。

    趟 1 收尾的端正坐之前中斷的話，獨有的段都在，光看它們會報「完成」。
    自然坐重量時不再量，會留在舊的 trip_id，所以不拿它認趟次。舊檔沒有
    trip_id 就認不出來，照原本的判法。
    """
    ids = {latest[k].trip_id for k in own
           if not is_natural(k) and latest[k].trip_id}
    if not ids:
        return ()
    have = Counter(segment_key(s.condition, s.target_angle)
                   for s in segments if s.trip_id in ids)
    need = Counter(k for k in _all_keys(trip) if k not in own)
    return tuple(_label(k) for k in need if have[k] < need[k])


def trip_progress(plan: Plan, segments) -> list[TripProgress]:
    """每一趟做到哪裡。同一種姿勢量過好幾次時看最新的那一次。"""
    latest: dict[str, ExistingSegment] = {}
    for seg in segments:
        key = segment_key(seg.condition, seg.target_angle)
        if key not in latest or seg.trial > latest[key].trial:
            latest[key] = seg
    out = []
    for trip in plan.trips:
        own = _own_keys(plan, trip)
        present = tuple(_label(k) for k in own if k in latest)
        missing = tuple(_label(k) for k in own if k not in latest)
        if not missing:
            missing = _missing_shared(trip, own, latest, segments)
        high = tuple(
            f"{_label(k)} #{latest[k].trial} 略過 {latest[k].rejection_rate:.0%}"
            for k in own
            if k in latest and latest[k].rejection_rate is not None
            and latest[k].rejection_rate > REJECTION_LIMIT)
        turned = tuple(
            f"{_label(k)} #{latest[k].trial} 轉身 {latest[k].turned_deg:+.0f}° 作廢"
            for k in own
            if k in latest and not is_natural(k) and latest[k].turned)
        out.append(TripProgress(trip, present, missing, high, turned))
    return out


def without_measured_natural(trip: PlanTrip, segments) -> PlanTrip:
    """這位受試者在這個桌面條件量過自然坐的話，把這一趟取基準之前的自然坐拿掉。

    第一次之後受試者已經知道流程、聽過「請坐正」，再量到的不是平常的坐法
    （2026-11-26 P05 重量趟 1 時又量了一次）。分析那邊同樣按桌面條件只取
    第一次（`trips.repeated_naturals`）。讀不出桌面條件的舊檔當作量過。
    """
    if not any(is_natural(s.condition) and s.desk_level in (None, trip.desk_level)
               for s in segments):
        return trip
    before = tuple(c for c in trip.before if not is_natural(c))
    return trip if before == trip.before else replace(trip, before=before)


def next_trips(progress: list[TripProgress]) -> tuple[list[str], list[str], list[str]]:
    """還要做的趟：(沒做完的, 做完但建議重量的, 兩者合起來照計畫順序)。"""
    todo = [p.trip.trip_id for p in progress if not p.done]
    redo = [p.trip.trip_id for p in progress if p.done and p.needs_redo]
    both = [p.trip.trip_id for p in progress
            if p.trip.trip_id in todo or p.trip.trip_id in redo]
    return todo, redo, both


def resume_lines(plan: Plan, progress: list[TripProgress], subject: str,
                 command: str) -> list[str]:
    """同一個代號已經有資料時印給操作者看的話，含下一步可以照打的指令。

    `command` 是不含 --trips 的那一段，例如 `python posture.py run-plan --subject S02`。
    """
    lines = [f"{subject} 已經有量過的資料："]
    for p in progress:
        name = f"{p.trip.title}（{p.trip.trip_id}）"
        if not p.started:
            state = "還沒做"
        elif p.done:
            state = "做完了"
        else:
            state = f"沒做完，還缺 {'、'.join(p.missing)}"
        if p.needs_redo:
            state += f"；{'、'.join(p.needs_redo)}，建議整趟重量"
        lines.append(f"  ・{name}：{state}")

    todo, redo, both = next_trips(progress)
    lines.append("")
    if todo:
        lines.append("只補還沒做完的：")
        lines.append(f"  {command} --trips {','.join(todo)}")
    if redo:
        lines.append("連建議重量的一起做：")
        lines.append(f"  {command} --trips {','.join(both)}")
    if not todo and not redo:
        lines.append("每一趟都做完了。真的要重量某一趟，加 --trips，例如：")
        lines.append(f"  {command} --trips {plan.trips[-1].trip_id}")
    if any(p.started and any(c.startswith("natural") for c in p.trip.segments)
           for p in progress):
        lines.append("自然坐已經量過，重量那一趟時程式會自動略過它：受試者知道流程後就不算自然坐了。")
    lines.append("如果其實是另一位受試者，換一個沒用過的代號。")
    return lines


# ---- 受試者列表（`posture.py subjects`，2026-11-24）---------------------------

@dataclass(frozen=True)
class SubjectRow:
    subject: str
    group: str
    segments: tuple           # ExistingSegment，這位受試者資料夾裡已有的段落
    last_measured: datetime | None = None


def _width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _width(text))


def _trip_state(p: TripProgress) -> str:
    if not p.started:
        return "未做"
    if not p.done:
        return "未完"
    return "重量" if p.needs_redo else "完成"


def subjects_text(plan: Plan, rows: Sequence[SubjectRow],
                  unregistered: Sequence[str] = (), command: str | None = None) -> str:
    """每位受試者每一趟做到哪裡，加上下一步可以照打的指令。

    欄位照計畫檔（A 組）的趟序；B 組的人先換成他自己的順序再算進度，
    段落身分（tilt-left@10）才對得上，顯示時再按 A 組的欄位擺。
    「完成」看段落在不在、略過率與轉身作廢（`ExistingSegment.turned_deg`，與 cohort
    同一條規則，2026-12-01 加上：之前只看略過率，P01 側傾 B 兩段都轉身作廢仍報完成）。
    """
    command = command or "python posture.py run-plan"
    counts = {}
    for row in rows:
        counts[row.group] = counts.get(row.group, 0) + 1
    people = "、".join(f"{g} 組 {n} 人" for g, n in sorted(counts.items())) or "沒有人"
    lines = [f"受試者列表（計畫：{plan.name}；{people}）", ""]
    if not rows:
        lines.append("data 裡還沒有登記組別的受試者。")
    columns = [t.trip_id for t in plan.trips]
    titles = {t.trip_id: t.title.split("：")[0] for t in plan.trips}
    header = ["代號", "組別", *[titles[c] for c in columns], "最後量測", "備註"]
    table, todo_lines = [], []
    for row in rows:
        progress = trip_progress(plan_for_order(plan, row.group), row.segments)
        by_id = {p.trip.trip_id: p for p in progress}
        notes = []
        for p in progress:
            if p.started and not p.done:
                notes.append(f"{p.trip.trip_id} 缺 {'、'.join(p.missing)}")
            notes.extend(p.needs_redo)
        when = row.last_measured.strftime("%m-%d %H:%M") if row.last_measured else "—"
        table.append([row.subject, row.group, *[_trip_state(by_id[c]) for c in columns],
                      when, "；".join(notes)])
        todo, redo, _both = next_trips(progress)
        if todo:
            todo_lines.append(
                f"  {command} --subject {row.subject} --trips {','.join(todo)}")
        if redo:
            todo_lines.append(
                f"  {row.subject}  另有略過率偏高或轉身作廢、建議重量的趟：{'、'.join(redo)}"
                "（重量趟 1 時自然坐會自動略過）")
    if table:
        widths = [max(_width(r[i]) for r in [header, *table]) for i in range(len(header))]
        for r in [header, *table]:
            lines.append("  ".join(_pad(cell, widths[i]) for i, cell in enumerate(r)).rstrip())
    if todo_lines:
        lines += ["", "下一步（只補還沒做完的，照打就好）："]
        lines += todo_lines
    elif table:
        lines += ["", "每位登記的受試者每一趟都做完了。"]
    if unregistered:
        lines += ["", "沒有登記組別的資料夾（多半是測試資料，不列入）："
                  + "、".join(unregistered)]
    lines += ["", "「完成」看段落在不在、略過率與轉身作廢；誤差與統計以 cohort 的報告為準。"]
    return "\n".join(lines)


# ---- 順序效應：分組與登記（2026-11-24）--------------------------------------
#
# 說明書寫「隨機分兩組採不同姿態呈現順序，檢驗順序效應」。A 組是計畫檔本身的順序，
# 其他組在計畫檔的 orders 裡，只換趟與趟內姿勢的順序。分組由程式平衡分派，不交給
# 操作者決定：操作者知道受試者是誰，人為分派會帶進偏誤。

def plan_for_order(plan: Plan, group: str) -> Plan:
    """換成這一組的順序。其餘（秒數、倒數、備註）不變。"""
    if group == ORDER_A:
        return plan
    for name, trips in plan.orders:
        if name == group:
            return replace(plan, trips=trips)
    raise ValueError(f"計畫裡沒有 {group} 組；可以用的有 {'、'.join(plan.groups)}")


def assign_order(registry: Mapping[str, str], groups: Sequence[str],
                 rng: random.Random) -> str:
    """人數少的那一組優先；一樣多就隨機。這樣組間人數最多差 1。"""
    counts = {g: 0 for g in groups}
    for group in registry.values():
        if group in counts:
            counts[group] += 1
    fewest = min(counts.values())
    return rng.choice([g for g in groups if counts[g] == fewest])


def read_order_groups(path: Path) -> dict[str, str]:
    """已登記的 受試者 → 組別。檔案還沒有就是空的；組別空白的列當作沒登記。"""
    from .trips import read_groups
    path = Path(path)
    if not path.exists():
        return {}
    return {subject: group for subject, group in read_groups(path).items()
            if group != "未分組"}


def register_order_group(path: Path, subject: str, group: str) -> None:
    """登記一位受試者的組別（附加一列，檔案不在就建立）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.exists() and path.stat().st_size > 0
    needs_newline = False
    columns = ["subject", "group"]
    if existing:
        # 手寫的登記檔欄序可能相反，照它的標頭寫，否則讀回來人與組會對調。
        with path.open(encoding="utf-8-sig", newline="") as handle:
            columns = next(csv.reader(handle), columns)
        with path.open("rb") as handle:
            handle.seek(-1, 2)
            needs_newline = handle.read(1) not in (b"\n", b"\r")
    with path.open("a", encoding="utf-8", newline="") as handle:
        if needs_newline:
            handle.write("\n")
        writer = csv.writer(handle, lineterminator="\n")
        if not existing:
            writer.writerow(columns)
        row = {"subject": subject, "group": group}
        writer.writerow([row.get(name.strip(), "") for name in columns])

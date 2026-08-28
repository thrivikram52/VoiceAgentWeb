"""Sending him outside after a long stretch.

The premise of this whole project is that a screen is where he already spends too
much time. A companion that is *good* at holding a seven-year-old's attention is
not obviously an improvement on the games it replaced — unless it also knows when
to stop.

So ChuChu ends it himself. Not a lockout, not a timer bar, not a parent tapping
his shoulder: his friend says he is going off to do something and suggests
something to go and do. That is the difference between being sent away and being
invited somewhere, and a child can feel it.

The clock lives on disk on purpose. In-memory it resets when the socket closes,
so "tap to stop, tap to start" would clear it — which is precisely the move a
child makes when told to stop, and it takes about two seconds to discover.
"""

import datetime
import json
import logging
import pathlib
import time

logger = logging.getLogger(__name__)

STATE = "playtime.json"

#: Turns further apart than this are not one continuous stretch — he wandered
#: off. Short enough that a real break counts, long enough that thinking about
#: an answer, or a slow reply, does not restart the clock.
_GAP_S = 90


def _read() -> dict:
    try:
        return json.loads(pathlib.Path(STATE).read_text())
    except FileNotFoundError:
        return {}
    except Exception as e:
        logger.error(f"playtime state unreadable: {e}")
        return {}


def _write(state: dict) -> None:
    try:
        pathlib.Path(STATE).write_text(json.dumps(state, indent=2))
    except Exception as e:
        logger.error(f"playtime write failed: {e}")


def tick(config, now: float | None = None) -> dict:
    """Call once per turn. Returns the current stretch and whether to nudge.

    Returns ``{"stretch_s": float, "nudge": bool, "today_s": float}``. ``nudge``
    is True exactly once per stretch, so ChuChu asks him to go outside and then
    lets it go — a friend who says it every single turn is a nag, and a nag is
    something you stop talking to.
    """
    now = now if now is not None else time.time()
    today = datetime.date.today().isoformat()
    state = _read()

    if state.get("date") != today:
        state = {"date": today, "today_s": 0.0, "stretch_s": 0.0,
                 "last_turn": now, "nudged": False}

    gap = now - state.get("last_turn", now)
    if gap > _GAP_S:
        # He was away. If he was away long enough to count as a break, the
        # stretch starts over and he can be asked again later.
        if gap >= config.break_minutes * 60:
            state["stretch_s"] = 0.0
            state["nudged"] = False
        gap = 0.0

    state["stretch_s"] = state.get("stretch_s", 0.0) + gap
    state["today_s"] = state.get("today_s", 0.0) + gap
    state["last_turn"] = now

    nudge = (
        not state.get("nudged")
        and state["stretch_s"] >= config.play_minutes * 60
    )
    if nudge:
        state["nudged"] = True
        logger.info(f"break nudge at {state['stretch_s'] / 60:.1f} min of play")

    _write(state)
    return {"stretch_s": state["stretch_s"], "today_s": state["today_s"],
            "nudge": nudge}


#: A one-shot completion, deliberately NOT an extra rule bolted onto the system
#: prompt. That was the first attempt and llama3.2:3b ignored it every time: by
#: the end of a long character brief plus a fresh question from the child, "also
#: end the conversation" is the least urgent thing in the context. A short prompt
#: with one job lands every time. Measured, not assumed — see docs/architecture.md.
_FAREWELL = (
    "You are ChuChu, a cheerful 7-year-old palm squirrel talking out loud to your "
    "best friend, a 7-year-old boy called Thrinetra. You have to go now because your "
    "legs have gone fidgety and you want to run about.\n\n"
    "Say goodbye in TWO short spoken sentences:\n"
    "1. Tell him YOU have to go and run about.\n"
    "2. Ask him to go and do one small thing away from the screen while you are gone "
    "— find, count, look at or draw something, outside if he can{about} — and say you "
    "want to hear about it when he comes back.\n\n"
    "Plain spoken English, no emoji, no asterisks. Never mention time, minutes, "
    "screens or breaks. Never tell him off. Reply with the two sentences and nothing "
    "else."
)


async def farewell(llm, week_topic: str | None = None) -> str:
    """ChuChu's own reason for going, and an errand to take with him.

    The errand is the point. "Go and do something else" is a dismissal; "count the
    crows on the wall and tell me" is an invitation, and only one of them makes
    leaving the screen the interesting option — or brings him back with something
    to say.
    """
    about = f", ideally something to do with {week_topic}" if week_topic else ""
    return await llm.complete(_FAREWELL.format(about=about))

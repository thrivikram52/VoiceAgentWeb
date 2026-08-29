"""Looking at what Thrinetra holds up to the camera.

This exists for one reason: to close the loop on off-screen missions. ChuChu
already says "go and find a sparkly rock and tell me". With a camera he can say
"and SHOW me" — the child leaves the screen, comes back with something real, and
his friend actually sees it. That turns the app into a reason to go outside,
which is the entire premise of the project.

TWO MODELS, NOT ONE

ChuChu stays on llama3.2:3b. A vision model looks at the picture once, in its own
call, and hands back a plain description; that description is then dropped into
ChuChu's normal conversation as text. So his voice, his character and his 0.4s
replies are all untouched, and the slow model only runs on the rare turn where
there is actually a photo. Same split as review_model — latency only matters in
some places, so only some places pay for it.

THE PICTURE IS NEVER WRITTEN TO DISK

A camera in a child's app is a different privacy category from a microphone. The
JPEG lives in memory for the length of one call and is then gone; only the
description reaches the transcript. There is nothing to leak, nothing to
subpoena, and nothing for a future me to accidentally start storing.
"""

import base64
import logging

import httpx

logger = logging.getLogger(__name__)

#: Deliberately plain. This model's only job is to say what is in the picture —
#: ChuChu supplies all the personality afterwards, and a vision model trying to
#: be charming produces worse descriptions and a second, competing voice.
_LOOK = (
    "A 7-year-old is holding this up to show his friend. Say what is in the "
    "picture in ONE or TWO plain sentences. If it is a drawing, say it is a "
    "drawing and say what it shows. Describe only what you can actually see. Do "
    "not guess at anything you cannot see, and do not describe people's faces or "
    "appearance."
)

#: The picture arrives already shrunk by the browser. This is the backstop: an
#: enormous frame would block the audio socket it shares.
MAX_BYTES = 3_000_000


async def describe(
    image: bytes,
    model: str,
    base_url: str = "http://localhost:11434",
    timeout: float = 60.0,
) -> str:
    """One plain description of the picture, or "" if anything goes wrong.

    Never raises. A failed look should cost a turn, not the session — ChuChu can
    say he could not see it, which is a thing a real squirrel might say anyway.
    """
    if not image or len(image) > MAX_BYTES:
        logger.error(f"image rejected: {len(image)} bytes")
        return ""
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                f"{base_url}/api/generate",
                json={
                    "model": model,
                    "prompt": _LOOK,
                    "images": [base64.b64encode(image).decode()],
                    "stream": False,
                    "think": False,
                    # Keep it loaded briefly: a child showing one thing usually
                    # shows three. Not indefinitely — it is 3GB and the other
                    # models in this process need the room more.
                    "keep_alive": "5m",
                },
            )
            resp.raise_for_status()
            return resp.json().get("response", "").strip()
    except Exception as e:
        logger.error(f"vision failed: {e}")
        return ""


#: ChuChu's reaction. A separate one-shot prompt, like every other place a small
#: model has one job — he reacts to the description as if he is looking at it
#: himself, and never repeats it back like a caption.
def reaction_prompt(description: str, mission: str = "") -> str:
    about = (f" He may have gone and found this because you asked him to "
             f"{mission}." if mission else "")
    return (
        "You are ChuChu, a cheerful 7-year-old palm squirrel. Your best friend "
        "Thrinetra, who is 7, has just held something up to show you.\n\n"
        f"What you can see:\n\"{description}\"\n{about}\n\n"
        "React in TWO short sentences, out loud, as if you are looking right at "
        "it: be delighted and say one specific thing you noticed, then ask him "
        "ONE question about it. Do not list what is in it — he knows, he made it "
        "or he found it. Never say the words picture, photo or image if you can "
        "help it.\n\n"
        "Plain spoken English, no emoji, no asterisks. Reply with the two "
        "sentences and nothing else."
    )

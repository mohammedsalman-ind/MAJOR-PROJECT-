#!/usr/bin/env python3
"""
advice.py  --  turn (state, slope, W) into a tyre call.

Lives beside temporal.py and NOT in the frontend on purpose. The moment this
logic exists in JavaScript, the UI and any CLI or notebook that reads the same
series can disagree about what the track is doing, and there is no way to tell
which one is wrong. Same reasoning as temporal.py itself.

Deliberately a rule, not a model. There is no labelled "should have pitted"
dataset here, and inventing one from tyre changes would be circular -- W is
already derived from tyre choice, so a model trained to predict stops from W
would be learning its own input. A transparent threshold a race engineer can
argue with is worth more than an unfalsifiable one.

The thresholds are the state machine's own (THRESH_DAMP / THRESH_WET) and its
slope gates, so a change there propagates here rather than drifting.
"""

from model.temporal import SLOPE_ENTER, THRESH_DAMP, THRESH_WET

# Urgency ladder, most severe first. The frontend colours off this.
CRITICAL, WARNING, INFO, STABLE = "critical", "warning", "info", "stable"


def recommend(state, slope, w):
    """
    -> dict(level, headline, detail, tyre)

    `tyre` is the compound being suggested, or None when no change is implied.
    Returns a STABLE call rather than None when nothing is happening, so the UI
    always has something honest to render.
    """
    # A missing STATE is fine -- with no state and no slope the ladder below
    # falls through to the steady branch and gives a band-only call, which is
    # exactly what from_clip() wants. A missing W is not: there is nothing to
    # judge. Guarding on both used to make from_clip return "No reading" on
    # every dry race.
    if w is None:
        return {
            "level": STABLE,
            "headline": "No reading",
            "detail": "Not enough signal to judge the surface.",
            "tyre": None,
        }

    slope = 0.0 if slope is None else float(slope)
    rising = slope > SLOPE_ENTER
    falling = slope < -SLOPE_ENTER

    # --- getting worse ---------------------------------------------------
    if state == "wetting" or (rising and w >= THRESH_DAMP):
        if w >= THRESH_WET:
            return {
                "level": CRITICAL,
                "headline": "Standing water — full wets.",
                "detail": "Surface is deteriorating and already past the wet "
                          "threshold. Intermediates will aquaplane.",
                "tyre": "wet",
            }
        return {
            "level": WARNING,
            "headline": "Track worsening — consider intermediates.",
            "detail": "Wetness is climbing steadily. Slicks lose grip well "
                      "before the surface looks flooded.",
            "tyre": "intermediate",
        }

    # --- getting better --------------------------------------------------
    if state == "drying" or (falling and w < THRESH_WET):
        if w < THRESH_DAMP:
            return {
                "level": WARNING,
                "headline": "Dry line forming — consider slicks soon.",
                "detail": "Wetness is falling and now below the damp threshold. "
                          "The crossover is close; going early costs a lap, "
                          "going late costs several.",
                "tyre": "slick",
            }
        return {
            "level": INFO,
            "headline": "Track improving — hold, watch the crossover.",
            "detail": "Drying, but still damp enough that slicks would be "
                      "premature.",
            "tyre": None,
        }

    # --- steady ----------------------------------------------------------
    if w >= THRESH_WET:
        return {
            "level": CRITICAL,
            "headline": "Wet and stable — stay on wets.",
            "detail": "No improvement trend. Nothing to gain by gambling.",
            "tyre": "wet",
        }
    if w >= THRESH_DAMP:
        return {
            "level": INFO,
            "headline": "Damp and stable — intermediates.",
            "detail": "Surface is holding. No crossover signal either way.",
            "tyre": "intermediate",
        }
    return {
        "level": STABLE,
        "headline": "Dry and stable — slicks.",
        "detail": "No weather action required.",
        "tyre": "slick",
    }


def latest(rows):
    """
    Advice for the most recent frame in a result set.

    Uses the SMOOTHED W where available, because the raw per-frame prediction is
    noisy and a tyre call that flickers frame to frame is worse than useless on
    a pit wall.
    """
    if not rows:
        return recommend(None, None, None)
    last = rows[-1]
    w = last.get("W_smooth")
    if w is None:
        w = last.get("W_pred")
    return recommend(last.get("state"), last.get("slope"), w)


def from_clip(trend, w_typical):
    """
    Tyre call for footage too chopped to carry a per-frame slope.

    On an edit there is no "now" to advise on -- the last frame is as likely to
    be a garage shot or a replay as the state of the track when the clip ends.
    So this deliberately answers a different question: what should you be on for
    the conditions this clip SHOWS, and which way were they heading across it.

    `w_typical` is the median over the clip rather than the final value, for the
    same reason.
    """
    if trend is None or w_typical is None:
        return {
            "level": STABLE,
            "headline": "No reading",
            "detail": "Not enough usable footage to judge the surface.",
            "tyre": None,
        }

    direction = trend["direction"]
    base = recommend(None, None, w_typical)   # band-only call, no trend claimed
    tyre, w = base["tyre"], float(w_typical)

    if direction == "improving":
        head = ("Track improved across this clip — expect a move to drier rubber."
                if w >= THRESH_DAMP else
                "Dry by the end of this clip — slicks.")
    elif direction == "worsening":
        head = ("Track worsened across this clip — expect a move to wets."
                if w >= THRESH_WET else
                "Track worsened across this clip — intermediates.")
    else:
        head = base["headline"]

    return {
        "level": base["level"],
        "headline": head,
        "detail": (f"Median wetness {trend['first']:.2f} at the start against "
                   f"{trend['last']:.2f} at the end. This is the direction across "
                   f"the whole clip, not an instantaneous trend — edited "
                   f"footage cuts too fast to support one."),
        "tyre": tyre,
    }

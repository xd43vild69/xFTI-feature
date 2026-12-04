"""Reading a training run that is still going, against the runs that came before it.

Why this is not "loss vs a fixed target". A run's loss level is set by its dataset and
bucket resolution, not by how well it is learning: across this hub's history the first
fifty updates average anywhere from 0.06 to 0.37. A constant benchmark therefore says
"far from the goal" about a run that started low and is perfectly healthy. And with random
timestep sampling, loss barely falls for a character LoRA whose likeness is fine — so
"loss went down" is a weak proxy for "it looks like the person".

What can be judged honestly while a run is live is *training health*: is it still
learning or has it levelled off, are there more loss spikes than usual, is the gradient
norm where this dataset's earlier runs put it, is it running at the speed they did. Each
of those is compared with **peers** — earlier completed runs on the same dataset — and
when there are none the check says so rather than inventing a reference.

Pure: plain lists and floats in, small frozen dataclasses out. The UI owns the files and
the pandas frames.
"""

import bisect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import median
from typing import Literal

Level = Literal["ok", "watch", "problem", "unknown"]

# A peer run shorter than this has no settled tail worth comparing against.
MIN_PEER_STEPS = 300

# The same definition domain.train_log uses for a spike: a step above this multiple of the
# run's median loss. Kept as a constant here rather than imported so the two can be read
# side by side; tests pin them together.
SPIKE_FACTOR = 5.0

# Slower than the peers' median by more than this counts as worth a look.
SLOWDOWN_WATCH = 1.4

# Smoothed loss must stay within this fraction of its latest value for the run to count as
# having levelled off. Loose on purpose: sigma sampling keeps a 50-update mean moving by a
# few percent forever.
PLATEAU_TOLERANCE = 0.04


@dataclass(frozen=True)
class Check:
    """One line of the health list: what was looked at, the verdict, and why in a sentence."""

    key: str
    label: str
    level: Level
    detail: str


@dataclass(frozen=True)
class Learning:
    """Where the loss curve is: still falling, levelled off, or too early to say."""

    state: Literal["warming_up", "falling", "levelled", "rising"]
    # Step from which the smoothed loss stayed within PLATEAU_TOLERANCE of where it is now.
    levelled_since: int | None
    smoothed_loss: float


@dataclass(frozen=True)
class PeerBand:
    """Smoothed loss of the peers, resampled on the live run's own steps."""

    steps: list[int]
    low: list[float]
    mid: list[float]
    high: list[float]
    count: int


def rolling_mean(values: Sequence[float], window: int) -> list[float]:
    """Trailing mean that uses what is there at the start instead of dropping it."""
    window = max(1, window)
    out: list[float] = []
    running = 0.0
    for index, value in enumerate(values):
        running += value
        if index >= window:
            running -= values[index - window]
        out.append(running / min(index + 1, window))
    return out


def smoothing_window(updates: int) -> int:
    """50 updates once there are plenty, a third of the run before that."""
    return min(50, max(3, updates // 3))


def assess_learning(steps: Sequence[int], losses: Sequence[float]) -> Learning | None:
    """Judge the loss curve with the noise taken into account.

    A single update's loss swings by tens of percent with the sampled sigma, so even a
    50-update mean wanders by 30–50% on this hub's runs. Any fixed "within 4% of itself"
    rule therefore calls every run falling, rising and flat in turn. Instead, blocks of
    updates are compared against the standard error their own scatter implies: a change
    smaller than about two standard errors is not a change the data can see.
    """
    if not losses:
        return None
    smooth_latest = rolling_mean(losses, smoothing_window(len(losses)))[-1]
    if len(losses) < 60:
        return Learning("warming_up", None, smooth_latest)

    # Clip spikes so one 0.6 outlier does not widen the scatter for the whole run.
    cap = SPIKE_FACTOR * float(median(losses))
    clipped = [min(value, cap) for value in losses]
    block = max(20, len(clipped) // 12)
    blocks = [
        clipped[i : i + block] for i in range(len(clipped) - block, -1, -block)
    ]  # newest first, so the partial block at the start is the one dropped
    means = [sum(chunk) / len(chunk) for chunk in blocks]
    mean_all = sum(clipped) / len(clipped)
    sigma = math.sqrt(sum((v - mean_all) ** 2 for v in clipped) / len(clipped))
    tolerance = 2.0 * sigma / math.sqrt(block)

    if len(means) < 3:
        return Learning("warming_up", None, smooth_latest)
    recent = sum(means[:2]) / 2
    # Walk back block by block while the curve stays within noise of where it is now.
    settled = 0
    for mean in means:
        if abs(mean - recent) <= tolerance:
            settled += 1
        else:
            break
    if settled >= 3:
        first_block_start = len(clipped) - settled * block
        return Learning("levelled", int(steps[max(0, first_block_start)]), smooth_latest)

    older = sum(means[2:4]) / len(means[2:4])
    if recent < older - tolerance:
        return Learning("falling", None, smooth_latest)
    if recent > older + tolerance:
        return Learning("rising", None, smooth_latest)
    return Learning("levelled", None, smooth_latest)


def seconds_remaining(
    current_step: int, total_steps: int, recent_seconds_per_step: float | None
) -> float | None:
    """Time left at the recent pace, or None when the pace is unknown."""
    if not recent_seconds_per_step or recent_seconds_per_step <= 0:
        return None
    return max(0, total_steps - current_step) * recent_seconds_per_step


def format_duration(seconds: float) -> str:
    """'48 min', '1 h 12 min', 'menos de 1 min' — never seconds-precision for a long wait."""
    minutes = round(seconds / 60)
    if minutes < 1:
        return "menos de 1 min"
    if minutes < 60:
        return f"{minutes} min"
    hours, rest = divmod(minutes, 60)
    return f"{hours} h {rest:02d} min" if rest else f"{hours} h"


def is_usable_peer(metrics: Mapping[str, object]) -> bool:
    """A completed run whose summary was stored and which ran long enough to compare."""
    steps = metrics.get("steps_executed")
    return isinstance(steps, (int, float)) and steps >= MIN_PEER_STEPS


def peer_band(
    steps: Sequence[int], peer_curves: Sequence[tuple[Sequence[int], Sequence[float]]]
) -> PeerBand | None:
    """Min / median / max of each peer's smoothed loss at the live run's steps.

    A peer that never reached a step simply does not vote there. Returns None when no
    peer covers any of the run's steps.
    """
    if not peer_curves or not steps:
        return None
    smoothed = [
        (list(peer_steps), rolling_mean(peer_losses, smoothing_window(len(peer_losses))))
        for peer_steps, peer_losses in peer_curves
        if len(peer_steps) and len(peer_steps) == len(peer_losses)
    ]
    out_steps: list[int] = []
    low: list[float] = []
    mid: list[float] = []
    high: list[float] = []
    for step in steps:
        values = [value for peer_steps, curve in smoothed if (value := _value_at(peer_steps, curve, step)) is not None]
        if not values:
            continue
        out_steps.append(int(step))
        low.append(min(values))
        mid.append(float(median(values)))
        high.append(max(values))
    if not out_steps:
        return None
    return PeerBand(out_steps, low, mid, high, count=len(smoothed))


def _value_at(peer_steps: list[int], curve: list[float], step: int) -> float | None:
    """The peer's smoothed loss at `step`, or None past the end of its run."""
    if step > peer_steps[-1] or step < peer_steps[0]:
        return None
    index = bisect.bisect_left(peer_steps, step)
    return curve[min(index, len(curve) - 1)]


def count_spikes(losses: Sequence[float]) -> int:
    """Updates whose loss is more than SPIKE_FACTOR times the run's median."""
    if not losses:
        return 0
    threshold = SPIKE_FACTOR * float(median(losses))
    return sum(1 for value in losses if value > threshold)


def health_checks(
    *,
    losses: Sequence[float],
    grad_norms: Sequence[float],
    seconds_per_step: Sequence[float],
    peers: Sequence[Mapping[str, float]],
) -> list[Check]:
    """The checks shown under the headline.

    `peers` is one mapping per peer with whichever of `spike_rate` (spikes per update),
    `grad_norm_p50` and `seconds_per_step` it has; missing keys mean that peer does not
    vote on that check.
    """
    return [
        _spike_check(losses, peers),
        _grad_norm_check(grad_norms, peers),
        _speed_check(seconds_per_step, peers),
    ]


def worst_level(checks: Sequence[Check]) -> Level:
    order: dict[Level, int] = {"unknown": 0, "ok": 1, "watch": 2, "problem": 3}
    known = [check.level for check in checks if check.level != "unknown"]
    return max(known, key=lambda level: order[level]) if known else "unknown"


def _spike_check(losses: Sequence[float], peers: Sequence[Mapping[str, float]]) -> Check:
    label = "Picos de loss"
    if len(losses) < 40:
        return Check("spikes", label, "unknown", "Aún es pronto para contarlos.")
    spikes = count_spikes(losses)
    rate = spikes / len(losses)
    peer_rates = [p["spike_rate"] for p in peers if "spike_rate" in p]
    if not peer_rates:
        return Check(
            "spikes", label, "ok" if rate < 0.08 else "watch",
            f"{spikes} en {len(losses)} updates ({rate:.0%}). Sin corridas previas con qué comparar.",
        )
    typical = float(median(peer_rates))
    if rate <= max(typical * 1.5, 0.03):
        level: Level = "ok"
        verdict = "en lo habitual"
    elif rate <= max(typical * 3, 0.06):
        level = "watch"
        verdict = "más de lo habitual"
    else:
        level = "problem"
        verdict = "muy por encima de lo habitual"
    return Check(
        "spikes", label, level,
        f"{spikes} en {len(losses)} updates ({rate:.0%}), {verdict} (tus corridas previas: ~{typical:.0%}).",
    )


def _grad_norm_check(grad_norms: Sequence[float], peers: Sequence[Mapping[str, float]]) -> Check:
    label = "Gradiente"
    recent = [value for value in grad_norms[-25:] if math.isfinite(value)]
    if len(recent) < 10:
        return Check("grad_norm", label, "unknown", "Aún es pronto para medirlo.")
    now = float(median(recent))
    peer_values = [p["grad_norm_p50"] for p in peers if "grad_norm_p50" in p]
    if not peer_values:
        # Without peers, only flag the extremes seen across this hub's history (0.007–0.018).
        if now < 0.002 or now > 0.06:
            return Check("grad_norm", label, "watch", f"Mediana {now:.4f}, fuera de lo que suele verse en este proyecto.")
        return Check("grad_norm", label, "ok", f"Mediana {now:.4f}. Sin corridas previas con qué comparar.")
    low, high = min(peer_values), max(peer_values)
        # lr and rank move the gradient norm, so the margin is wide: this flags a different
    # regime, not a small difference.
    margin_low, margin_high = low / 2.5, high * 2.5
    if margin_low <= now <= margin_high:
        return Check("grad_norm", label, "ok", f"Mediana {now:.4f}, dentro de lo que tuvieron tus corridas previas ({low:.4f}–{high:.4f}).")
    direction = "más bajo" if now < margin_low else "más alto"
    return Check("grad_norm", label, "watch", f"Mediana {now:.4f}, {direction} que en tus corridas previas ({low:.4f}–{high:.4f}).")


def _speed_check(seconds_per_step: Sequence[float], peers: Sequence[Mapping[str, float]]) -> Check:
    label = "Velocidad"
    recent = [value for value in seconds_per_step[-50:] if math.isfinite(value) and value > 0]
    if len(recent) < 10:
        return Check("speed", label, "unknown", "Aún es pronto para medirla.")
    now = float(median(recent))
    peer_values = [p["seconds_per_step"] for p in peers if "seconds_per_step" in p]
    if not peer_values:
        return Check("speed", label, "ok", f"{now:.2f} s por paso. Sin corridas previas con qué comparar.")
    typical = float(median(peer_values))
    ratio = now / typical if typical > 0 else 1.0
    if ratio <= SLOWDOWN_WATCH:
        return Check("speed", label, "ok", f"{now:.2f} s por paso (tus corridas previas: ~{typical:.2f}).")
    return Check(
        "speed", label, "watch",
        f"{now:.2f} s por paso, {ratio - 1:.0%} más lento que tus corridas previas (~{typical:.2f}). "
        "¿Otro proceso usando la GPU?",
    )

from feature_pipeline.domain import run_health as rh


def test_rolling_mean_uses_partial_window_at_start():
    assert rh.rolling_mean([2.0, 4.0, 6.0], 2) == [2.0, 3.0, 5.0]


def _noisy(base: float, n: int, amplitude: float = 0.04) -> list[float]:
    # Deterministic pseudo-noise, enough scatter that a 4% rule would flap.
    return [base + amplitude * (((i * 7919) % 13) / 6.0 - 1.0) for i in range(n)]


def test_curve_that_drops_then_stops_is_levelled_with_a_settling_step():
    steps = list(range(1, 301))
    losses = [0.30 - 0.003 * i + n for i, n in enumerate(_noisy(0, 60, 0.01))] + _noisy(0.12, 240)
    learning = rh.assess_learning(steps, losses)
    assert learning is not None and learning.state == "levelled"
    assert learning.levelled_since is not None and learning.levelled_since > 30


def test_noise_only_curve_is_levelled_from_the_start():
    learning = rh.assess_learning(list(range(1, 401)), _noisy(0.09, 400))
    assert learning is not None and learning.state == "levelled"
    assert learning.levelled_since is not None and learning.levelled_since < 40


def test_clear_ongoing_drop_is_falling():
    steps = list(range(1, 301))
    losses = [0.5 - 0.0012 * i + n for i, n in enumerate(_noisy(0, 300, 0.01))]
    learning = rh.assess_learning(steps, losses)
    assert learning is not None and learning.state == "falling"


def test_clear_ongoing_rise_is_rising():
    steps = list(range(1, 301))
    losses = [0.1 + 0.0012 * i + n for i, n in enumerate(_noisy(0, 300, 0.01))]
    learning = rh.assess_learning(steps, losses)
    assert learning is not None and learning.state == "rising"


def test_few_updates_is_warming_up():
    learning = rh.assess_learning([1, 2, 3], [0.2, 0.1, 0.1])
    assert learning is not None and learning.state == "warming_up"


def test_seconds_remaining_and_format():
    assert rh.seconds_remaining(800, 1500, 4.0) == 2800
    assert rh.seconds_remaining(800, 1500, None) is None
    assert rh.format_duration(2800) == "47 min"
    assert rh.format_duration(4320) == "1 h 12 min"
    assert rh.format_duration(10) == "menos de 1 min"


def test_peer_band_skips_steps_a_peer_never_reached():
    steps = [10, 20, 30]
    short = ([10, 20], [0.1, 0.1])
    long = ([10, 20, 30], [0.3, 0.3, 0.3])
    band = rh.peer_band(steps, [short, long])
    assert band is not None
    assert band.low[-1] == band.high[-1] == 0.3  # only the long peer reaches step 30
    assert band.low[0] < band.high[0]


def test_spike_check_compares_with_peer_rate():
    calm = [0.1] * 100
    spiky = [0.1] * 80 + [0.9] * 20
    peers = [{"spike_rate": 0.02}]
    assert rh._spike_check(calm, peers).level == "ok"
    assert rh._spike_check(spiky, peers).level == "problem"


def test_checks_without_peers_say_so():
    checks = rh.health_checks(
        losses=[0.1] * 100, grad_norms=[0.01] * 30, seconds_per_step=[3.0] * 30, peers=[]
    )
    assert all("Sin corridas previas" in c.detail for c in checks)
    assert rh.worst_level(checks) == "ok"


def test_speed_flags_slowdown_against_peers():
    check = rh._speed_check([6.0] * 30, [{"seconds_per_step": 4.0}])
    assert check.level == "watch"


def test_grad_norm_outside_peer_range_is_watch():
    assert rh._grad_norm_check([0.2] * 30, [{"grad_norm_p50": 0.01}, {"grad_norm_p50": 0.02}]).level == "watch"
    assert rh._grad_norm_check([0.015] * 30, [{"grad_norm_p50": 0.01}, {"grad_norm_p50": 0.02}]).level == "ok"

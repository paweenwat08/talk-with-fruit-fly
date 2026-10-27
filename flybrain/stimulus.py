import dataclasses

from flybrain.models import Channel, Config, SimSettings, StimulusPlan


def _channel(config: Config, cid: str) -> Channel:
    if cid not in config.channels:
        raise KeyError(f"unknown or disabled channel: {cid}")
    return config.channels[cid]


def plan_to_inputs(plan: StimulusPlan, config: Config, index_of: dict[int, int]) -> dict[int, float]:
    """Map a plan's (channel, intensity) pairs to {row index: Poisson rate in Hz}.

    A neuron in several stimulated channels gets the SUM of their rates: each
    channel is an independent Poisson input, as in Shiu et al. model.py (one
    PoissonInput per stimulated group), and independent Poisson processes add.
    Raises KeyError for a channel or intensity the config does not have.
    """
    inputs: dict[int, float] = {}
    for cid, intensity in plan.channels:
        channel = _channel(config, cid)
        if intensity not in channel.rates_hz:
            raise KeyError(f"channel {cid} has no intensity {intensity}")
        rate = float(channel.rates_hz[intensity])
        for root_id in channel.root_ids:
            row = index_of[root_id]
            inputs[row] = inputs.get(row, 0.0) + rate
    return inputs


def settings_for(plan: StimulusPlan, config: Config, base: SimSettings) -> SimSettings:
    """Base settings with trials/sim_ms lowered to the plan's tightest channel caps.

    Caps (`max_trials`, `max_sim_ms` in channels.yaml) only ever lower the base.
    Raises KeyError for an unknown or disabled channel.
    """
    trials, sim_ms = base.trials, base.sim_ms
    for cid, _ in plan.channels:
        ch = _channel(config, cid)
        if ch.max_trials is not None:
            trials = min(trials, ch.max_trials)
        if ch.max_sim_ms is not None:
            sim_ms = min(sim_ms, ch.max_sim_ms)
    return dataclasses.replace(base, trials=trials, sim_ms=sim_ms)

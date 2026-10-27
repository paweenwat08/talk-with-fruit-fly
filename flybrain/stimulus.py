from flybrain.models import Config, StimulusPlan


def plan_to_inputs(plan: StimulusPlan, config: Config, index_of: dict[int, int]) -> dict[int, float]:
    """Map a plan's (channel, intensity) pairs to {row index: Poisson rate in Hz}.

    A neuron in several stimulated channels gets the highest rate.
    Raises KeyError for a channel or intensity the config does not have.
    """
    inputs: dict[int, float] = {}
    for cid, intensity in plan.channels:
        if cid not in config.channels:
            raise KeyError(f"unknown or disabled channel: {cid}")
        channel = config.channels[cid]
        if intensity not in channel.rates_hz:
            raise KeyError(f"channel {cid} has no intensity {intensity}")
        rate = float(channel.rates_hz[intensity])
        for root_id in channel.root_ids:
            row = index_of[root_id]
            inputs[row] = max(rate, inputs.get(row, 0.0))
    return inputs

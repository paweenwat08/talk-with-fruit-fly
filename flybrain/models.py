from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix


@dataclass
class Weights:
    matrix: csr_matrix  # [N, N], row = pre, col = post, signed synapse count (float32)
    root_ids: np.ndarray  # int64, length N
    cell_types: list  # str | None, length N
    index_of: dict  # root_id -> row/col index


@dataclass
class Channel:
    id: str
    label: str
    emoji: str
    example: str
    meaning: str
    root_ids: list  # list[int]
    rates_hz: dict  # {"low"|"med"|"high": float}
    citation: str
    note: str | None = None
    max_trials: int | None = None  # optional per-channel run cap (speed)
    max_sim_ms: float | None = None  # optional per-channel run cap (speed)
    chip_intensity: str = "med"  # intensity the UI chip sends: low|med|high
    min_intensity: str | None = None  # floor applied to every plan: low|med|high
    keywords: dict = field(default_factory=dict)  # {"en"|"th": [str]} for the keyword translator


@dataclass
class Behavior:
    id: str
    label: str
    region: str  # proboscis | antennae | wings | legs
    readout: list  # [{"name": str, "root_ids": list[int]}]
    threshold_hz: float
    glow_full_hz: float
    citation: str
    suppressible: bool = False  # may show "suppressed" in a with/without comparison


@dataclass
class Feeling:
    id: str
    label: str
    meaning: str  # given to the AI translators
    channel: str | None  # the sense it sends, or None: "the fly can't feel this yet"
    max_level: str | None = None  # strongest level it may send (low|med|high); None = no cap
    keywords: dict = field(default_factory=dict)  # {"en"|"th": [str]} for the keyword translator


@dataclass
class Config:
    channels: dict  # id -> Channel
    behaviors: dict  # id -> Behavior
    disabled: dict  # id -> reason
    keyword_guards: dict = field(default_factory=dict)  # {"th": [str]}: words that contain a keyword but mean nothing
    feelings: dict = field(default_factory=dict)  # id -> Feeling (config/feelings.yaml)


@dataclass
class SimSettings:
    trials: int = 10
    sim_ms: float = 1000.0
    dt_ms: float = 0.1
    seed: int = 0
    deadline_s: float = 60.0


@dataclass
class FiringRates:
    mean_hz: np.ndarray  # length N, mean over trials
    std_hz: np.ndarray  # length N, population std over trials
    trial_hz: np.ndarray | None = None  # [N, trials] float32, rate in each trial
    bin_counts: np.ndarray | None = None  # [N, n_bins] uint16, spikes per 50 ms bin over all trials


@dataclass
class StimulusPlan:
    channels: list  # [(channel_id, intensity)], intensity in low|med|high
    unmapped: str | None  # part of the message no channel covers, if any
    source: str | None = None  # display name of the translator that made it (None for chips)
    feelings: list = field(default_factory=list)  # [(feeling_id, percent 0-100)], strongest first
    feeling_words: dict = field(default_factory=dict)  # good/bad -> the word the AI says carries it
    words: list = field(default_factory=list)  # the message's words a person can teach (chat only)
    adapted: list = field(default_factory=list)  # [{"id","from","to","repeats"}]: senses sent weaker (service)


@dataclass
class Reading:
    behaviors: list  # [{"id","label","region","state","glow","readout":[{"name","rate_hz","std_hz","baseline_hz"}]}]
    top_neurons: list  # [{"root_id","cell_type","rate_hz","delta_hz"}]

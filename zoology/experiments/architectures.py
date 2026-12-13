"""Sequence-mixer registry for every arm reported in the TALLY submission."""

from zoology.config import ModuleConfig


def sliding(window):
    """Local attention over a window: an inner mixer that cannot carry a state beyond the window."""
    def build(_d):
        return ModuleConfig(name="zoology.mixers.slide_attn.SlidingAttn", kwargs={"block_size": window, "dropout": 0.0})
    return build


def orbit(inner_builder, dim: int = 8, operator: str = "householder2",
          beta: float = 2.0, quiet_start: bool = False, context_kernel: int = 0, collapse_weight: float = 0.0,
          collapse_targets: str = "labels", collapse_confidence: float = 0.0, collapse_start_step: int = 0,
          reset_gate: bool = False, reset_anchors: int = 0, reset_axiswise: bool = False):
    """Orbit field: the input selects an orthogonal operator instead of being written in."""
    def build(d_model):
        inner = inner_builder(d_model)
        kwargs = {
            "inner": inner.model_dump() if hasattr(inner, "model_dump") else inner.dict(),
            "dim": dim, "operator": operator, "beta": beta,
        }
        if quiet_start:
            kwargs["quiet_start"] = True
        if context_kernel:
            kwargs["context_kernel"] = context_kernel
        if collapse_weight:
            kwargs["collapse_weight"] = collapse_weight
        if collapse_targets != "labels":
            kwargs["collapse_targets"] = collapse_targets
        if collapse_confidence:
            kwargs["collapse_confidence"] = collapse_confidence
        if collapse_start_step:
            kwargs["collapse_start_step"] = collapse_start_step
        if reset_gate:
            kwargs["reset_gate"] = True
        if reset_anchors:
            kwargs["reset_anchors"] = reset_anchors
        if reset_axiswise:
            kwargs["reset_axiswise"] = True
        return ModuleConfig(name="zoology.mixers.tally_orbit.OrbitField", kwargs=kwargs)
    return build


def gated_delta_product(
    expand_v: float,
    num_heads: int,
    num_householder: int = 2,
    num_v_heads: int | None = None,
    pin_beta: float | None = None,
    reachable_beta: float | None = None,
    use_forget_gate: bool = True,
    learn_init_state: bool = False,
    init_state_mode: str = "zero",
    init_state_sigma: float = 1.0,
):
    """Gated DeltaProduct with multiple Householder updates per token."""
    def build(_d):
        return ModuleConfig(
            name="zoology.mixers.delta_upgrades.GatedDeltaProduct",
            kwargs={
                "expand_v": expand_v,
                "num_heads": num_heads,
                "num_v_heads": num_v_heads,
                "num_householder": num_householder,
                "allow_neg_eigval": True,
                "use_forget_gate": use_forget_gate,
                "use_short_conv": True,
                "conv_size": 4,
                "pin_beta": pin_beta,
                "reachable_beta": reachable_beta,
                "learn_init_state": learn_init_state,
                "init_state_mode": init_state_mode,
                "init_state_sigma": init_state_sigma,
            },
        )
    return build


_GDP_NH4 = gated_delta_product(1.0, 4, 4)

def collapse_probe(inner_builder, collapse_weight: float = 1.0):
    """Any mixer with the state-collapse loss on its layer-0 output (zoology.mixers.collapse_probe)."""
    def build(d_model):
        inner = inner_builder(d_model)
        return ModuleConfig(
            name="zoology.mixers.collapse_probe.CollapseProbe",
            kwargs={"inner": inner.model_dump() if hasattr(inner, "model_dump") else inner.dict(),
                    "collapse_weight": collapse_weight},
        )
    return build


def orbit_exact(inner_builder, dim: int = 8, beta: float = 2.0):
    """Orbit field whose forward pass executes exact frame maps (zoology.mixers.tally_exact.ExactOrbitField)."""
    def build(d_model):
        inner = inner_builder(d_model)
        return ModuleConfig(
            name="zoology.mixers.tally_exact.ExactOrbitField",
            kwargs={
                "inner": inner.model_dump() if hasattr(inner, "model_dump") else inner.dict(),
                "dim": dim, "operator": "householder2", "beta": beta,
            },
        )
    return build


ARCHITECTURES = {
    "orbit-gdp": orbit(gated_delta_product(1.0, 4, 2), 8),
    "gated-deltaproduct-nh4-ev1-h4": _GDP_NH4,
    "orbit-gdp-nh4": orbit(_GDP_NH4, 8),
    "orbit-gdp-nh4-frozen": orbit(_GDP_NH4, 8, operator="identity"),
    "orbit-gdp-nh4-b1p99": orbit(_GDP_NH4, 8, beta=1.99),
    "orbit-gdp-nh4-d16": orbit(gated_delta_product(1.0, 4, 4), 16),

    "orbit-gdp-nh4-exact": orbit_exact(gated_delta_product(1.0, 4, 4), 8),
    "orbit-gdp-nh4-qs": orbit(gated_delta_product(1.0, 4, 4), 8, quiet_start=True),
    "orbit-gdp-nh4-ctx": orbit(gated_delta_product(1.0, 4, 4), 8, context_kernel=4),
    "orbit-gdp-nh4-ctx-qs": orbit(gated_delta_product(1.0, 4, 4), 8, quiet_start=True, context_kernel=4),
    "orbit-gdp-nh4-sc": orbit(gated_delta_product(1.0, 4, 4), 8, collapse_weight=1.0),
    "orbit-gdp-nh4-ssc": orbit(gated_delta_product(1.0, 4, 4), 8, collapse_weight=1.0, collapse_targets="predictions"),

    "orbit-gdp-nh4-ssc-conf": orbit(gated_delta_product(1.0, 4, 4), 8, collapse_weight=1.0, collapse_targets="predictions",
                                    collapse_confidence=0.9),
    "orbit-gdp-nh4-ssc-late": orbit(gated_delta_product(1.0, 4, 4), 8, collapse_weight=1.0, collapse_targets="predictions",
                                    collapse_start_step=939),

    "orbit-gdp-nh4-reset": orbit(gated_delta_product(1.0, 4, 4), 8, reset_gate=True),
    "orbit-gdp-nh4-reset-sc": orbit(gated_delta_product(1.0, 4, 4), 8, collapse_weight=1.0, reset_gate=True),
    "orbit-gdp-nh4-set4": orbit(gated_delta_product(1.0, 4, 4), 8, reset_gate=True, reset_anchors=4),
    "orbit-gdp-nh4-set4-sc": orbit(gated_delta_product(1.0, 4, 4), 8, collapse_weight=1.0, reset_gate=True,
                                   reset_anchors=4),


    "orbit-gdp-nh4-axis4-sc": orbit(gated_delta_product(1.0, 4, 4), 8, collapse_weight=1.0, reset_gate=True,
                                    reset_anchors=4, reset_axiswise=True),
    "orbit-gdp-nh4-axis4": orbit(gated_delta_product(1.0, 4, 4), 8, reset_gate=True, reset_anchors=4,
                                 reset_axiswise=True),
    "orbit-gdp-nh4-axis4-sc4": orbit(gated_delta_product(1.0, 4, 4), 8, collapse_weight=4.0, reset_gate=True,
                                     reset_anchors=4, reset_axiswise=True),
    "orbit-d8-axis4-sc": orbit(sliding(8), 8, collapse_weight=1.0, reset_gate=True, reset_anchors=4,
                               reset_axiswise=True),
    "orbit-d8-reset-sc": orbit(sliding(8), 8, collapse_weight=1.0, reset_gate=True),
    "orbit-d8-sc": orbit(sliding(8), 8, collapse_weight=1.0),
    "gated-deltaproduct-nh4-ev1-h4-sc": collapse_probe(gated_delta_product(1.0, 4, 4), 1.0),
    "orbit-gdp-nh4-dense": orbit(_GDP_NH4, 8, operator="dense"),
    "orbit-gdp-nh4-1refl": orbit(_GDP_NH4, 8, operator="householder1"),
    "lstm-h80": lambda d: ModuleConfig(
        name="zoology.mixers.rnn_baselines.LSTMMixer", kwargs={"hidden_size": 80}),
    "mamba2-h8": lambda d: ModuleConfig(
        name="zoology.mixers.delta_upgrades.Mamba2Mixer",
        kwargs={"num_heads": 8, "head_dim": 16, "expand": 2, "state_size": 16}),
}

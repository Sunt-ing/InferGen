"""Vertical-slice structural primitive registry and certified recurrent/MoE primitives."""
from infergen.acceleration.primitives.registry import REGISTRY, PrimitiveRegistry, PrimitiveSpec
from infergen.acceleration.primitives import gated_delta_core, key_decay, lightning_attention
from infergen.acceleration.primitives.gated_delta_core import (
    DeltaReference,
    DeltaStep,
    SourceStep,
    candidate,
    capture_boundaries,
    certify,
    reference_kernels,
    specification,
)
from infergen.acceleration.primitives.engine_plan import (
    DeltaCacheProtocol,
    DeltaPlan,
    EngineDelta,
    LocalMoE,
    MixerPlan,
    moe_math,
    plan_boundary,
)

__all__ = [
    'DeltaCacheProtocol',
    'DeltaPlan',
    'DeltaReference',
    'DeltaStep',
    'EngineDelta',
    'LocalMoE',
    'MixerPlan',
    'PrimitiveRegistry',
    'PrimitiveSpec',
    'REGISTRY',
    'SourceStep',
    'candidate',
    'capture_boundaries',
    'certify',
    'gated_delta_core',
    'key_decay',
    'lightning_attention',
    'moe_math',
    'plan_boundary',
    'reference_kernels',
    'specification',
]

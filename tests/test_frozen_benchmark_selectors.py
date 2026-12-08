from pathlib import Path

import pytest

from src.models.selector import load_selector_checkpoint
from src.selection.strategies import LearnedBenefitSelector, RankNormalizedHybridSelector


def test_frozen_v0_and_v4b_checkpoint_schemas_initialize():
    root=Path(__file__).parents[1]
    v0_path=root/'outputs/selector/selector_best.pt'
    v4b_path=root/'outputs/selector/expanded_variants/v4b/seed_43/best.pt'
    missing=[str(path.relative_to(root)) for path in (v0_path,v4b_path) if not path.is_file()]
    if missing:
        pytest.skip(
            "Frozen selector checkpoints are optional OneDrive artifacts, not tracked "
            f"in Git: {', '.join(missing)}. Restore them to run this integration check."
        )
    m0,s0,meta0=load_selector_checkpoint(v0_path)
    m4,s4,meta4=load_selector_checkpoint(v4b_path)
    v0=LearnedBenefitSelector(m0,s0,meta0['feature_names'])
    v4b=LearnedBenefitSelector(m4,s4,meta4['feature_names'])
    hybrid=RankNormalizedHybridSelector(m4,s4,meta4['feature_names'],mlp_weight=.75)
    assert (v0.feature_schema,len(v0.feature_names))==('original',7)
    assert (v4b.feature_schema,len(v4b.feature_names))==('v4b',22)
    assert hybrid.feature_schema=='v4b' and hybrid.mlp_weight==.75

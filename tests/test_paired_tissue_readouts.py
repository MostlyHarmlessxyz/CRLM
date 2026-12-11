import math

import pandas as pd
import pytest

from crlm_v2.cli.predict_cli import paired_tissue_readouts


@pytest.mark.parametrize("normal_difference", [2.0, -2.0, 0.0, None])
def test_signed_background_and_lesion_weighting(normal_difference):
    samples = [("PT", "P", 1), ("LM", "M1", 3), ("LM", "M1", 5), ("LM", "M2", 8),
               ("NC", "C", 3)]
    if normal_difference is not None:
        samples.append(("NL", "L", 3 + normal_difference))
    df = pd.DataFrame(samples, columns=["tissue_type", "lesion_uid", "s_bar"])
    df = df.assign(donor_uid="patient", lineage="T_NK", is_abstained=False)
    row, = paired_tissue_readouts(df)
    assert row["D_T"] == 5
    if normal_difference is None:
        assert all(math.isnan(row[k]) for k in ("D_N", "D_T_minus_D_N", "D_T_minus_abs_D_N"))
    else:
        assert row["D_N"] == normal_difference
        assert row["D_T_minus_D_N"] == 5 - normal_difference
        assert row["D_T_minus_abs_D_N"] == 5 - abs(normal_difference)

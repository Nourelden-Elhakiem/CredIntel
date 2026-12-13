from io import BytesIO

import pandas as pd
import pytest

from credit.batch import export_csv, parse_csv
from credit.inference import load_model, predict
from credit.schema import SAMPLE, validate


def test_demo_and_export():
    frame = parse_csv(SAMPLE.read_bytes())
    assert len(frame) == 250
    frame["extra"] = "=discard"
    raw = frame.to_csv(index=False).encode()
    with pytest.raises(ValueError, match="Unexpected"):
        parse_csv(raw, drop_extra=False)
    results = predict(load_model("XGBoost"), parse_csv(raw))
    out = pd.read_csv(BytesIO(export_csv(results, "XGBoost", 0.5)))
    assert "extra" not in out and len(out) == 250
    assert (out.prediction.eq("Approved") == out.model_score.ge(out.threshold)).all()


@pytest.mark.parametrize(
    "field,value",
    [
        ("income_annum", "not numeric"),
        ("loan_term", "1.5"),
        ("cibil_score", "901"),
        ("education", "maybe"),
        ("self_employed", ""),
        ("loan_amount", "1e300"),
        ("bank_asset_value", -1),
        ("loan_amount", None),
        ("no_of_dependents", True),
    ],
)
def test_invalid_value(field, value):
    frame = pd.read_csv(SAMPLE, nrows=1).astype(object)
    frame.loc[0, field] = value
    with pytest.raises(ValueError, match=field):
        validate(frame)


@pytest.mark.parametrize(
    "bad",
    [
        b"",
        b"a,b\n1,2",
        b"a,b\n3",
        b"a,a\n1,2",
        b'x\n"oops',
        b"\xff",
        b"a\n\x00",
        b"a" * (2 * 1024 * 1024 + 1),
    ],
)
def test_invalid_csv(bad):
    with pytest.raises(ValueError):
        parse_csv(bad)


def test_legacy_columns_and_missing_categories():
    raw = pd.read_csv(SAMPLE, nrows=3)
    legacy = raw.drop(columns=["education", "self_employed"])
    with pytest.raises(ValueError, match="Missing"):
        validate(legacy)
    legacy["education_ Not Graduate"] = raw.education.eq("Not Graduate").astype(int)
    legacy["self_employed_ Yes"] = raw.self_employed.eq("Yes").astype(int)
    legacy.rename(columns={"income_annum": " Income-Annum "}, inplace=True)
    pd.testing.assert_frame_equal(validate(legacy), validate(raw))

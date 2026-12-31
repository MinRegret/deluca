"""Compare the standalone lesson with the streaming implementation at every step."""

import numpy as np
import pytest

from scripts.check_prediction import forecasts, sample, series
from tests.tutorials import definitions


lesson = definitions("predictors/predicting_a_sequence.ipynb")


@pytest.mark.parametrize("family,noisy,degree", [
    ("Positive", False, 0), ("Mixed", True, 5), ("Rotation", False, 5),
    ("Long memory", True, 5), (None, True, 5),
])
def test_each_forecast(family, noisy, degree):
    data = sample(family, noisy, 25, 60) if family else series(25, 60)
    expected = forecasts(*data, degree=degree, ridge=.5)
    result = lesson["forecasts"](*data, degree=degree, ridge=.5)
    assert result.keys() == expected.keys()
    for name in result:
        np.testing.assert_allclose(result[name], expected[name], rtol=1e-9, atol=1e-11,
                                   err_msg=name)


def test_no_target_leakage():
    x, y, model = sample("Mixed", True, 8, 60)
    before = lesson["forecasts"](x, y, model)
    y[30:] += 10
    after = lesson["forecasts"](x, y, model)
    for name in before:
        np.testing.assert_array_equal(before[name][:31], after[name][:31], err_msg=name)

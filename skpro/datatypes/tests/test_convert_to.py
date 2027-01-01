"""Testing machine type converters for scitypes - convert_to utility."""

__author__ = ["fkiraly"]

import pandas as pd
import pytest

from skpro.datatypes._convert import convert_to
from skpro.datatypes._examples import get_examples
from skpro.tests.test_switch import run_test_module_changed
from skpro.utils import deep_equals

# hard-coded scitypes/mtypes to use in test_convert_to
#   easy to change in case the strings change
SCITYPES = ["Proba", "Table"]
MTYPES_PROBA = ["pred_interval", "pred_quantiles"]
MTYPES_TABLE = ["list_of_dict", "pd_Series_Table", "numpy2D"]


@pytest.mark.skipif(
    not run_test_module_changed(["skpro.datatypes", "skpro.utils"]),
    reason="Test only if skpro.datatypes has been changed",
)
def test_convert_to_simple():
    """Testing convert_to basic call works."""
    scitype = SCITYPES[0]

    from_fixt = get_examples(mtype=MTYPES_PROBA[1], as_scitype=scitype).get(0)
    # expectation is that the conversion is to mtype MTYPES_PROBA[0]
    exp_fixt = get_examples(mtype=MTYPES_PROBA[0], as_scitype=scitype).get(0)

    # carry out the conversion using convert_to
    converted = convert_to(from_fixt, to_type=MTYPES_PROBA[0], as_scitype=scitype)

    # compare expected output with actual output of convert_to
    msg = "convert_to basic call does not seem to work."
    assert deep_equals(converted, exp_fixt), msg


@pytest.mark.skipif(
    not run_test_module_changed(["skpro.datatypes", "skpro.utils"]),
    reason="Test only if skpro.datatypes has been changed",
)
def test_convert_to_without_scitype():
    """Testing convert_to call without scitype specification."""
    scitype = SCITYPES[0]

    from_fixt = get_examples(mtype=MTYPES_PROBA[1], as_scitype=scitype).get(0)
    # convert_to should recognize the correct scitype, otherwise same as above
    exp_fixt = get_examples(mtype=MTYPES_PROBA[0], as_scitype=scitype).get(0)

    # carry out the conversion using convert_to
    converted = convert_to(from_fixt, to_type=MTYPES_PROBA[0])

    # compare expected output with actual output of convert_to
    msg = "convert_to call without scitype does not seem to work."
    assert deep_equals(converted, exp_fixt), msg


@pytest.mark.skipif(
    not run_test_module_changed(["skpro.datatypes", "skpro.utils"]),
    reason="Test only if skpro.datatypes has been changed",
)
def test_convert_to_mtype_list():
    """Testing convert_to call to_type being a list, of same scitype."""
    # convert_to list
    target_list = MTYPES_TABLE[:2]
    scitype = SCITYPES[0]

    # example that is on the list
    from_fixt_on = get_examples(mtype=MTYPES_TABLE[1], as_scitype=scitype).get(0)
    # example that is not on the list
    from_fixt_off = get_examples(mtype=MTYPES_TABLE[2], as_scitype=scitype).get(0)

    # if on the list, result should be equal to input
    exp_fixt_on = get_examples(mtype=MTYPES_TABLE[1], as_scitype=scitype).get(0)
    # if off the list, result should be converted to mtype that is first on the list
    exp_fixt_off = get_examples(mtype=MTYPES_TABLE[0], as_scitype=scitype).get(0)

    # carry out the conversion using convert_to
    converted_on = convert_to(from_fixt_on, to_type=target_list)
    converted_off = convert_to(from_fixt_off, to_type=target_list)

    # compare expected output with actual output of convert_to
    msg = "convert_to call does not work with list for to_type."
    assert deep_equals(converted_on, exp_fixt_on), msg
    assert deep_equals(converted_off, exp_fixt_off), msg


@pytest.mark.skipif(
    not run_test_module_changed(["skpro.datatypes", "skpro.utils"]),
    reason="Test only if skpro.datatypes has been changed",
)
@pytest.mark.parametrize("name", ["a", "b", None])
def test_convert_to_series_to_df_uses_stored_column(name):
    """Converting a Series keeps its values and index, whatever its name."""
    series = pd.Series([1.0, 2.0], index=[3, 4], name=name)

    res = convert_to(
        series,
        to_type="pd_DataFrame_Table",
        as_scitype="Table",
        store={"columns": ["a"]},
        store_behaviour="freeze",
    )

    expected = pd.DataFrame({"a": [1.0, 2.0]}, index=[3, 4])
    pd.testing.assert_frame_equal(res, expected)
    assert series.name == name

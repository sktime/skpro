"""Testing utility to compare equality in value for nested objects.

Objects compared can have one of the following valid types:
    types compatible with != comparison
    pd.Series, pd.DataFrame, np.ndarray
    lists, tuples, or dicts of a valid type (recursive)
    polars.DataFrame, polars.LazyFrame
    skbase BaseObject instances
    scikit-learn BaseEstimator and BaseCrossValidator instances
"""
from skbase.base import BaseObject
from skbase.utils.deep_equals._common import _make_ret
from skbase.utils.deep_equals._deep_equals import deep_equals as _deep_equals
from skbase.utils.dependencies import _check_soft_dependencies

__author__ = ["fkiraly"]
__all__ = ["deep_equals"]


def deep_equals(x, y, return_msg=False, plugins=None):
    """Test two objects for equality in value.

    Correct if x/y are one of the following valid types:
        types compatible with != comparison
        pd.Series, pd.DataFrame, np.ndarray
        lists, tuples, or dicts of a valid type (recursive)
        polars.DataFrame, polars.LazyFrame
        skbase BaseObject instances
        scikit-learn BaseEstimator and BaseCrossValidator instances

    Important note:
        this function will return "not equal" if types of x,y are different
        for instant, bool and numpy.bool are *not* considered equal

    Parameters
    ----------
    x : object
    y : object
    return_msg : bool, optional, default=False
        whether to return informative message about what is not equal
    plugins : list, optional, default=None
        optional additional deep_equals plugins to use
        will be appended to the default plugins from ``deep_equals_custom``
        see ``deep_equals_custom`` for details of signature of plugins

    Returns
    -------
    is_equal: bool - True if x and y are equal in value
        x and y do not need to be equal in reference
    msg : str, only returned if return_msg = True
        indication of what is the reason for not being equal
            concatenation of the following strings:
            .type - type is not equal
            .class - both objects are classes but not equal
            .len - length is not equal
            .value - value is not equal
            .keys - if dict, keys of dict are not equal
                    if class/object, names of attributes and methods are not equal
            .dtype - dtype of pandas or numpy object is not equal
            .index - index of pandas object is not equal
            .series_equals, .df_equals, .index_equals - .equals of pd returns False
            [i] - if tuple/list: i-th element not equal
            [key] - if dict: value at key is not equal
            [colname] - if pandas.DataFrame: column with name colname is not equal
            != - call to generic != returns False
            .polars_equals - .equals of polars returns False
            .params - BaseObject parameters are not equal
            .__dict__ - scikit-learn object attributes are not equal
    """
    # call deep_equals_custom with default plugins
    plugins_default = [
        _polars_equals_plugin,
        _base_object_equals_plugin,
        _sklearn_equals_plugin,
    ]

    if plugins is not None:
        plugins_inner = plugins_default + plugins
    else:
        plugins_inner = plugins_default

    res = _deep_equals(x, y, return_msg=return_msg, plugins=plugins_inner)
    return res


def _polars_equals_plugin(x, y, return_msg=False):
    polars_available = _check_soft_dependencies("polars", severity="none")

    if not polars_available:
        return None

    import polars as pl

    if not isinstance(x, (pl.DataFrame, pl.LazyFrame)):
        return None

    ret = _make_ret(return_msg)

    # compare pl.DataFrame
    if isinstance(x, pl.DataFrame):
        return ret(x.equals(y), ".polars_equals")

    # compare pl.LazyFrame
    if isinstance(x, pl.LazyFrame):
        return ret(x.collect().equals(y.collect()), ".polars_equals")

    return None


def _dict_equals_with_plugins(x, y, deep_equals):
    """Compare two dicts recursively while preserving active deep_equals plugins."""
    if x.keys() != y.keys():
        return False, ".keys"
    for key in x:
        is_equal, msg = deep_equals(x[key], y[key], return_msg=True)
        if not is_equal:
            return False, f"[{key}]{msg}"
    return True, ""


def _base_object_equals_plugin(x, y, return_msg=False, deep_equals=None):
    """Compare two BaseObject instances using the active deep_equals plugins."""
    if not isinstance(x, BaseObject):
        return None

    ret = _make_ret(return_msg)

    is_equal, msg = _dict_equals_with_plugins(
        x.get_params(deep=False),
        y.get_params(deep=False),
        deep_equals,
    )
    if not is_equal:
        return ret(False, ".params" + msg)

    return ret(True, "")


def _sklearn_equals_plugin(x, y, return_msg=False, deep_equals=None):
    """Compare two scikit-learn estimators, splitters, or trees by state."""
    if isinstance(x, BaseObject):
        return None

    sklearn_available = _check_soft_dependencies("scikit-learn", severity="none")

    if not sklearn_available:
        return None

    from sklearn.base import BaseEstimator
    from sklearn.model_selection import BaseCrossValidator
    from sklearn.tree._tree import Tree

    ret = _make_ret(return_msg)

    if isinstance(x, Tree):
        state_x = {
            k: {name: v[name] for name in v.dtype.names}
            if hasattr(v, "dtype") and v.dtype.names
            else v
            for k, v in x.__getstate__().items()
        }
        state_y = {
            k: {name: v[name] for name in v.dtype.names}
            if hasattr(v, "dtype") and v.dtype.names
            else v
            for k, v in y.__getstate__().items()
        }
        is_equal, msg = _dict_equals_with_plugins(state_x, state_y, deep_equals)
        if not is_equal:
            return ret(False, ".__getstate__" + msg)
        return ret(True, "")

    if not isinstance(x, (BaseEstimator, BaseCrossValidator)):
        return None

    is_equal, msg = _dict_equals_with_plugins(x.__dict__, y.__dict__, deep_equals)
    if not is_equal:
        return ret(False, ".__dict__" + msg)

    return ret(True, "")

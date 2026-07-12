import pytest

from utils.model_utils import get_band_count, normalize_model_name


def test_get_band_count_matches_sentinel_band_sets():
    """波段组合名称应映射到模型输入通道数。"""

    assert get_band_count("rgb") == 3
    assert get_band_count("rgbnir") == 4
    assert get_band_count("leq20") == 10
    assert get_band_count("all") == 13


@pytest.mark.parametrize("name", ["ef", "siam-conc", "siam-diff"])
def test_supported_model_names(name):
    """三种论文基线模型名称都应被支持。"""

    assert normalize_model_name(name) == name

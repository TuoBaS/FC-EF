from utils.config import load_config


def test_fc_siam_diff_config_inherits_base_values():
    """模型配置只覆盖模型名，其余参数应继承基础配置。"""

    conf = load_config("configs/fc_siam_diff.yaml")

    assert conf["model"]["name"] == "siam-diff"
    assert conf["model"]["band_set"] == "all"
    assert conf["data"]["patch_size"] == 96
    assert conf["train"]["epochs"] == 50

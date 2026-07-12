import importlib


def test_entry_modules_can_be_imported():
    """训练、评估和推理入口都应能在项目环境中正常导入。"""

    for module_name in ("train", "evaluate", "eval", "infer"):
        importlib.import_module(module_name)

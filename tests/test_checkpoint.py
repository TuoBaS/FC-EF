import torch

from train import save_training_checkpoint
from utils.model_utils import load_checkpoint


def test_checkpoint_restores_model_and_metadata(tmp_path):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)
    path = tmp_path / "model.pth"

    original_weight = model.weight.detach().clone()
    save_training_checkpoint(model, optimizer, scheduler, 3, 0.5, {"model": {}}, {"dice": 0.5}, path)
    with torch.no_grad():
        model.weight.zero_()

    checkpoint = load_checkpoint(model, path)

    assert checkpoint["checkpoint"]["epoch"] == 3
    assert torch.equal(model.weight, original_weight)


def test_checkpoint_loads_legacy_model_state_key(tmp_path):
    """旧训练入口保存过 model_state，新加载函数应继续兼容。"""

    model = torch.nn.Linear(2, 1)
    path = tmp_path / "legacy.pth"
    original_weight = model.weight.detach().clone()
    torch.save({"epoch": 1, "model_state": model.state_dict()}, path)

    with torch.no_grad():
        model.weight.zero_()

    checkpoint = load_checkpoint(model, path)

    assert checkpoint["checkpoint"]["epoch"] == 1
    assert torch.equal(model.weight, original_weight)

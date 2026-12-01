import numpy as np
import pandas as pd
import torch
from torch import nn

from wbd.models import finetune as FT


class _Enc(nn.Module):
    """Stand-in for a HF encoder: embeddings only, same call signature and output attribute."""
    def __init__(self, h=8):
        super().__init__()
        self.config = type("C", (), {"hidden_size": h})()
        self.emb = nn.Embedding(50, h)

    def forward(self, input_ids, attention_mask):
        return type("O", (), {"last_hidden_state": self.emb(input_ids)})()


def _df():
    return pd.DataFrame({"hardship_type": ["none", "job_loss"], "ability_to_pay": ["unclear", "cannot_pay"],
                         "intent_to_pay": ["refuses", "wants_to_pay"], "requested_remedy": ["none", "payment_plan"],
                         "distress": ["low", "high"],
                         "reg_f_concern": [np.array(["excessive_calls", "false_or_misleading"]), np.array([])]})


def test_encode_labels_skips_false_or_misleading():
    y, rf = FT.encode_labels(_df())
    assert y["hardship_type"].tolist() == [FT.hs.HARDSHIP_TYPES.index("none"), FT.hs.HARDSHIP_TYPES.index("job_loss")]
    assert rf.shape == (2, len(FT.REG_F_USED)) and rf[0].sum() == 1 and rf[1].sum() == 0


def test_multitask_forward_loss_and_padding_invariance():
    torch.manual_seed(0)
    m = FT.build_model(_Enc()).eval()
    ids = torch.tensor([[1, 2, 3, 0, 0], [4, 5, 6, 7, 8]])
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    out, rf = m(ids, mask)
    assert {f: o.shape[1] for f, o in out.items()} == {f: len(v) for f, v in FT.FIELDS.items()}
    assert rf.shape == (2, len(FT.REG_F_USED))
    out1, _ = m(ids[:1, :3], mask[:1, :3])            # padding must not change the result (mean pooling)
    assert torch.allclose(out1["distress"], out["distress"][:1], atol=1e-6)
    y, yrf = FT.encode_labels(_df())
    loss = FT.loss_fn(out, rf, {f: torch.tensor(v) for f, v in y.items()}, torch.tensor(yrf))
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_tune_thresholds_finds_the_separating_cut():
    rf = np.array([[0.1], [0.3], [0.35], [0.9]])
    y = np.array([[0], [0], [1], [1]])
    assert 0.3 <= FT.tune_thresholds(rf, y)[0] <= 0.35

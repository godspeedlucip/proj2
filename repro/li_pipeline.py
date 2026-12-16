"""Entry point for Li's patient-specific DVF inference (Table 3)."""

from torch import Tensor

from .li_inputs import check_pair


def infer(views, keys, *, subject, predictor) -> Tensor:
    """Use a predictor already bound to the declared subject and its codebooks."""
    check_pair(views, keys, subject, field_key=None)
    return predictor(views)

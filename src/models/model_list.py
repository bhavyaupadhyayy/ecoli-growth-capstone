from typing import Literal, get_args
import torch
from .bilinear_als import BilinearALS
from .bilinear_gd import BilinearGD
from .bi_encoder import BiEncoderGD
from .predict_mean import MeanBaseline
from .tab_foundation_models import TabDPT, TabPFNV2, MitraV2

# type definition
ModelName = Literal[
    # Bi-nonlinear models
    "bi_encoder",
    "bi_piecewise",
    "bilinear_piecewise",
    # Bilinear Models
    "bilinear_gd",
    "bilinear_als",
    "bilinear_sa_ran",
    "bilinear_sa_us",
    # Baseline Models
    "predict_mean",
    # Tabular Foundation models
    "tab_dpt",
    "tab_pfn",
    "mitra"
]

def model_class_from_name(model_name:ModelName):
    """Given a model name, return its corresponding class implementation"""
    model_class_dict = {
        # Bi-nonlinear models
        "bi_encoder":BiEncoderGD,
        "bi_piecewise":None, # piecewise traits, connected by dot product
        "bilinear_piecewise":None, # linear traits, connected by piecewise functions
        # Bilinear Models
        "bilinear_gd":BilinearGD,
        "bilinear_als":BilinearALS,
        "bilinear_sa_ran":None,
        "bilinear_sa_us":None,
        # Baseline Models
        "predict_mean":MeanBaseline,
        # Tabular Foundation models
        "tab_dpt":TabDPT,
        "tab_pfn":TabPFNV2,
        "mitra":MitraV2,
    }
    if not isinstance(model_name, str):
        raise TypeError(
            f"model_name argument must be a string, but was {type(model_name)}."
            f"\n\tmodel_name: {model_name}"
        )
    gpu_needed_models = ("tab_dpt", "tab_pfn", "mitra")
    if model_name in gpu_needed_models:
        assert torch.cuda.is_available(), f"Model {model_name} needs a GPU, but no GPU available."

    model_names = get_args(ModelName)
    if model_name not in model_names:
        raise ValueError(
            f"model_name must be one of the following but was '{model_name}'."
            f"\n\tAllowed models: {model_names}"
        )

    if model_class_dict[model_name] is None:
        raise NotImplementedError(f"model '{model_name}' is not yet implemented.")

    return model_class_dict[model_name]

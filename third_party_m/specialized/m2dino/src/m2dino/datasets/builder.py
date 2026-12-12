from .dw9c import DW19C
from .multimodal import MultiModalDataset


def build_dataset(dataset_type, data_path, mode, img_size, config_path):
    """Build a dataset from a small, explicit registry.

    ``dw9c`` keeps the original village-level NDVI workflow. ``multimodal``
    uses the generic optical + auxiliary directory layout configured by JSON.
    """
    dataset_type = dataset_type.lower()

    if dataset_type == "dw9c":
        return DW19C(
            data_path=data_path,
            mode=mode,
            img_size=img_size,
            config_path=config_path,
        )

    if dataset_type == "multimodal":
        return MultiModalDataset(
            data_path=data_path,
            mode=mode,
            img_size=img_size,
            config_path=config_path,
        )

    raise ValueError(f"Unsupported dataset_type: {dataset_type!r}. Use 'dw9c' or 'multimodal'.")


def infer_aux_channels(dataset):
    """Infer the number of auxiliary channels without loading a sample."""
    aux_modes = getattr(dataset, "aux_modes", None)
    if aux_modes:
        return len(aux_modes)
    return 1

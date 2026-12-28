from typing import Dict, Tuple

import numpy as np
from sklearn.model_selection import train_test_split


def load_npz_splits(
    npz_path: str,
    split_seed: int = 42,
    with_jets: bool = False
) -> Dict[str, Tuple[np.ndarray, ...]]:
    """
    Load a pre-serialised JetClass archive and split it 80/10/10 (stratified), as in the PAG notebook.

    Parameters
    ----------
    npz_path: str
        Archive with 'X_particles' of shape (num_jets, 4, max_num_particles) and one-hot 'Y' of shape (num_jets, 10).
        Optionally 'X_jets' of shape (num_jets, 4) holding [jet_pt, jet_eta, jet_phi, jet_energy].
    split_seed: int, optional
        Random state of both splits. Keep it fixed so training and evaluation see the same test set.
    with_jets: bool, optional
        Also return the jet-level features. Default False, which keeps the two-element tuples every
        existing caller unpacks. The partition itself does not depend on this flag: `train_test_split`
        draws one permutation from `split_seed` and `stratify` and applies it to each array it is given,
        so `split_seed=42` yields the same test set either way and runs stay comparable across the flag.

    Returns
    -------
    Dict[str, Tuple[np.ndarray, ...]]
        {'train': (X_particles, y), ...}, or {'train': (X_particles, X_jets, y), ...} when `with_jets`.

    Raises
    ------
    KeyError
        If `with_jets` is set but the archive holds no 'X_jets'. Archives written by an older
        `read_file` call that dropped the jet branches have to be regenerated to use this.
    """
    archive = np.load(npz_path, mmap_mode='r')
    X_particles = archive['X_particles']
    y = archive['Y']

    if not with_jets:
        X_train, X_val, y_train, y_val = train_test_split(
            X_particles, y, test_size=0.2, random_state=split_seed, stratify=y
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_val, y_val, test_size=0.5, random_state=split_seed, stratify=y_val
        )

        return {
            'train': (X_train, y_train),
            'val': (X_val, y_val),
            'test': (X_test, y_test)
        }

    if 'X_jets' not in archive.files:
        raise KeyError(
            f"with_jets=True, but {npz_path} holds no 'X_jets' (found: {archive.files}). "
            f"Regenerate the archive with `read_file`, which returns jet features as its second value."
        )

    X_jets = archive['X_jets']
    if X_jets.shape[0] != X_particles.shape[0]:
        raise ValueError(
            f"'X_jets' has {X_jets.shape[0]} rows but 'X_particles' has {X_particles.shape[0]}; "
            f"the archive is inconsistent."
        )

    X_train, X_val, J_train, J_val, y_train, y_val = train_test_split(
        X_particles, X_jets, y, test_size=0.2, random_state=split_seed, stratify=y
    )
    X_val, X_test, J_val, J_test, y_val, y_test = train_test_split(
        X_val, J_val, y_val, test_size=0.5, random_state=split_seed, stratify=y_val
    )

    return {
        'train': (X_train, J_train, y_train),
        'val': (X_val, J_val, y_val),
        'test': (X_test, J_test, y_test)
    }

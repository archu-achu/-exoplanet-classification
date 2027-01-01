import numpy as np


def normalize_light_curve(lc):

    # Remove missing values
    lc = lc.remove_nans()

    # Normalize flux
    lc = lc.normalize()

    return lc


def fold_light_curve(lc, period, epoch):

    if period <= 0:
        raise ValueError("Period must be greater than zero.")

    folded = lc.fold(
        period=period,
        epoch_time=epoch
    )

    return folded


def extract_flux(lc):

    flux = np.asarray(
        lc.flux.value,
        dtype=np.float32
    )

    # Replace invalid values
    flux = np.nan_to_num(
        flux,
        nan=1.0,
        posinf=1.0,
        neginf=1.0
    )

    return flux


def prepare_input(flux, size=200):

    flux = np.asarray(flux, dtype=np.float32)

    if len(flux) == 0:
        raise ValueError("Flux array is empty.")

    if size <= 0:
        raise ValueError("Size must be greater than zero.")

    # Original coordinates
    x_old = np.linspace(
        0,
        1,
        len(flux)
    )

    # Target coordinates
    x_new = np.linspace(
        0,
        1,
        size
    )

    # Resample light curve
    processed = np.interp(
        x_new,
        x_old,
        flux
    )

    return processed.astype(np.float32)


def create_cnn_input(flux):

    processed = prepare_input(
        flux,
        size=200
    )

    # CNN input shape: (200, 1)
    processed = processed.reshape(
        200,
        1
    )

    return processed

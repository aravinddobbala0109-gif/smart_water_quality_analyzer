"""
Preprocessing and input validation utilities.
"""

import pandas as pd

from .features import get_feature_columns


# Reasonable physical/application limits for user input.
INPUT_LIMITS = {

    "pH": (0.0, 14.0),

    "Dissolved_Oxygen_mg_L": (
        0.0,
        float("inf")
    ),

    "BOD5_mg_L": (
        0.0,
        float("inf")
    ),

    "COD_mg_L": (
        0.0,
        float("inf")
    ),

    "Turbidity_NTU": (
        0.0,
        float("inf")
    ),

    "TDS_mg_L": (
        0.0,
        float("inf")
    ),

    "Nitrate_mg_L": (
        0.0,
        float("inf")
    ),

    "Temperature_C": (
        -50.0,
        100.0
    )
}


def validate_input(input_data):
    """
    Validate user-provided water-quality parameters.
    """

    feature_columns = get_feature_columns()

    # Check missing features
    missing_features = [
        feature
        for feature in feature_columns
        if feature not in input_data
    ]

    if missing_features:
        raise ValueError(
            f"Missing input features: {missing_features}"
        )

    # Validate every feature
    for feature in feature_columns:

        value = input_data[feature]

        # Numeric validation
        try:
            value = float(value)
        except (TypeError, ValueError):

            raise ValueError(
                f"{feature} must be numeric."
            )

        # Range validation
        lower, upper = INPUT_LIMITS[feature]

        if value < lower or value > upper:

            raise ValueError(
                f"{feature} must be between "
                f"{lower} and {upper}."
            )

    return True


def prepare_input(input_data):
    """
    Validate and convert user input into a DataFrame
    with the exact feature order expected by the model.
    """

    validate_input(input_data)

    feature_columns = get_feature_columns()

    X = pd.DataFrame(
        [[
            float(input_data[feature])
            for feature in feature_columns
        ]],
        columns=feature_columns
    )

    return X
import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import predict_water_quality


def main():

    sample_input = {
        "pH": 7.3,
        "Dissolved_Oxygen_mg_L": 4.5,
        "BOD5_mg_L": 3.0,
        "COD_mg_L": 55.0,
        "Turbidity_NTU": 5.5,
        "TDS_mg_L": 1000.0,
        "Nitrate_mg_L": 39.0,
        "Temperature_C": 26.0
    }

    prediction = predict_water_quality(sample_input)

    print("=" * 60)
    print("PREDICTION TEST")
    print("=" * 60)

    print("\nInput:")

    for key, value in sample_input.items():
        print(f"{key}: {value}")

    print("\nPrediction:")
    print(prediction)

    print("=" * 60)


if __name__ == "__main__":
    main()
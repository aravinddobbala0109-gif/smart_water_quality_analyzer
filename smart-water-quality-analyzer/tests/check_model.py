import joblib

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "model"
    / "water_quality_svm.pkl"
)


model = joblib.load(MODEL_PATH)

print("=" * 60)
print("SAVED MODEL CHECK")
print("=" * 60)

print("\nModel object:")
print(model)

print("\nModel type:")
print(type(model))

print("\nModel steps:")

if hasattr(model, "steps"):

    for name, step in model.steps:
        print(f"{name}: {type(step).__name__}")

else:

    print("The saved object is not a Pipeline.")

print("=" * 60)
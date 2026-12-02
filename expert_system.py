
from knowledge_base import validate_health_data


def analyze_health_data(data):
    return validate_health_data(data)


if __name__ == "__main__":
    sample_data = {
        "age": 50,
        "trestbps": 120,
        "chol": 200,
        "thalach": 150
    }

    results = analyze_health_data(sample_data)

    print("MEDVISION AI - EXPERT SYSTEM")
    print("=" * 35)

    for result in results:
        print("-", result)

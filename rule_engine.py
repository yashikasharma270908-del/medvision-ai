
from knowledge_base import KNOWLEDGE_BASE


def run_rule_engine(data):
    results = []

    for field, rule in KNOWLEDGE_BASE.items():
        description = rule["description"]

        if field not in data or data[field] is None:
            results.append({
                "rule": f"R_{field.upper()}",
                "status": "NOT CHECKED",
                "message": f"{description} is missing."
            })
            continue

        value = data[field]

        if rule["minimum"] <= value <= rule["maximum"]:
            results.append({
                "rule": f"R_{field.upper()}",
                "status": "PASSED",
                "message": (
                    f"{description} value {value} is within "
                    "the configured demo input range."
                )
            })
        else:
            results.append({
                "rule": f"R_{field.upper()}",
                "status": "FLAGGED",
                "message": (
                    f"{description} value {value} is outside "
                    f"the configured demo input range "
                    f"({rule['minimum']}–{rule['maximum']})."
                )
            })

    return results


if __name__ == "__main__":
    sample_data = {
        "age": 50,
        "trestbps": 120,
        "chol": 200,
        "thalach": 150
    }

    print("MEDVISION AI - EXPLAINABLE RULE ENGINE")
    print("=" * 45)

    for result in run_rule_engine(sample_data):
        print(f"\nRule: {result['rule']}")
        print(f"Status: {result['status']}")
        print(f"Explanation: {result['message']}")

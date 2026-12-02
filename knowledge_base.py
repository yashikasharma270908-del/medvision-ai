
KNOWLEDGE_BASE = {
    "age": {
        "minimum": 1,
        "maximum": 120,
        "description": "Age"
    },
    "trestbps": {
        "minimum": 50,
        "maximum": 250,
        "description": "Resting blood pressure"
    },
    "chol": {
        "minimum": 50,
        "maximum": 700,
        "description": "Cholesterol"
    },
    "thalach": {
        "minimum": 50,
        "maximum": 250,
        "description": "Maximum heart rate"
    }
}


def validate_health_data(data):
    findings = []

    for field, rules in KNOWLEDGE_BASE.items():
        if field not in data or data[field] is None:
            findings.append(
                f"Missing value: {rules['description']}."
            )
            continue

        value = data[field]

        if not rules["minimum"] <= value <= rules["maximum"]:
            findings.append(
                f"{rules['description']} is outside the "
                f"demo input range of {rules['minimum']} "
                f"to {rules['maximum']}."
            )

    if not findings:
        findings.append(
            "All required values passed the demo input checks. "
            "This does not establish medical normality."
        )

    return findings

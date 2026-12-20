from src.recommendation_engine import generate_recommendations

def test_only_positive_supported_drivers():
    result = generate_recommendations({
        "Contract": 0.4,
        "MonthlyCharges": -0.2,
        "gender": 0.8,
        "tenure": 0.1
    })
    assert len(result) == 2
    assert result[0]["feature"] == "Contract"

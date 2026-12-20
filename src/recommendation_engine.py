
def generate_recommendation(probability):

    if probability >= 0.75:

        risk = "High"
        recommendation = (
            "Contact customer immediately and offer "
            "a personalized retention plan."
        )

    elif probability >= 0.40:

        risk = "Medium"
        recommendation = (
            "Offer loyalty benefits and improve "
            "customer engagement."
        )

    else:

        risk = "Low"
        recommendation = (
            "Maintain regular communication and "
            "provide loyalty rewards."
        )

    return {
        "Risk Level": risk,
        "Churn Probability": round(
            float(probability) * 100, 2
        ),
        "Recommendation": recommendation
    }

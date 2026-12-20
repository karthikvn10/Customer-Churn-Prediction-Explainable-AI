
import pandas as pd

from config import (
    CONTACT_COST,
    OFFER_COST,
    CUSTOMER_MARGIN,
    RETENTION_SUCCESS_RATE
)


def calculate_retention_benefit(probabilities, budget):

    data = pd.DataFrame({
        "Churn_Probability": probabilities
    })

    data = data.sort_values(
        by="Churn_Probability",
        ascending=False
    )

    campaign_cost = CONTACT_COST + OFFER_COST

    data["Campaign_Cost"] = campaign_cost

    data["Expected_Benefit"] = (
        data["Churn_Probability"]
        * RETENTION_SUCCESS_RATE
        * CUSTOMER_MARGIN
    )

    data["Net_Benefit"] = (
        data["Expected_Benefit"]
        - data["Campaign_Cost"]
    )

    selected = []
    remaining_budget = budget

    for index, row in data.iterrows():

        if (
            remaining_budget >= campaign_cost
            and row["Net_Benefit"] > 0
        ):

            selected.append(index)
            remaining_budget -= campaign_cost

    data["Selected"] = data.index.isin(selected)

    total_cost = (
        data.loc[data["Selected"], "Campaign_Cost"].sum()
    )

    total_benefit = (
        data.loc[data["Selected"], "Expected_Benefit"].sum()
    )

    return {
        "customers_selected": len(selected),
        "total_cost": total_cost,
        "expected_benefit": total_benefit,
        "net_benefit": total_benefit - total_cost,
        "remaining_budget": remaining_budget,
        "customer_details": data
    }

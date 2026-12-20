from src.cost_benefit import campaign_economics

def test_empty_population():
    result = campaign_economics([])
    assert result["selected_customers"] == 0

def test_probabilities_out_of_range():
    try:
        campaign_economics([1.5])
    except ValueError:
        return
    raise AssertionError("Expected ValueError")

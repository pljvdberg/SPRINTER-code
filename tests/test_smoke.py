def test_imports():
    from cfr_dispatch.policies import PolicyEvaluator
    from cfr_dispatch import simulation
    assert len(simulation.policy_names) >= 1

def test_policy_evaluation():
    from cfr_dispatch.policies import PolicyEvaluator
    pe=PolicyEvaluator([2.0,4.0],[0.2,0.3],[True,False])
    result=pe.Evaluate_sendnalertsattime0(1)
    assert len(result)==5

def test_plan_has_paired_budget_and_holdout():
    from experiments.run import build_jobs,make_instances
    xs=make_instances(include_standard=False)
    jobs=build_jobs(xs,mode='quick')
    assert {j['group'] for j in jobs}>={'main_eval','main_time','sensitivity','exact','neural'}
    formal={j['instance'] for j in jobs if j['group']=='main_eval'}
    tuning={j['instance'] for j in jobs if j['group']=='sensitivity'}
    assert not formal&tuning
    eval_jobs=[j for j in jobs if j['group']=='main_eval']
    assert all(j['max_evals']==300 for j in eval_jobs)

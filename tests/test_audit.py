import pytest


def test_audit_rejects_false_length_and_invalid_route():
    from core.model import Instance
    from experiments.audit import validate_record
    x=Instance('x',[[0,0],[1,0],[0,1]])
    r=dict(route=[0,1,2],length=2+2**.5,evaluations=1,max_evals=2)
    validate_record(x,r)
    with pytest.raises(AssertionError): validate_record(x,r|{'length':1})
    with pytest.raises(AssertionError): validate_record(x,r|{'route':[0,0,2]})
    with pytest.raises(AssertionError): validate_record(x,r|{'evaluations':3})

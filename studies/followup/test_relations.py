import numpy as np
from studies.followup.relation_prediction import predict,observe,words


def test_power_remainder_identity_and_bound():
    rng=np.random.default_rng(91)
    F=np.eye(4)+rng.normal(size=(4,4))*.02
    s=rng.normal(size=4);E=F-np.eye(4)
    for n in range(1,17):
        remainder=sum(((n-1-j)*np.linalg.matrix_power(F,j)@(E@E@s) for j in range(n-1)),start=np.zeros(4))
        exact=np.linalg.matrix_power(F,n)@s
        np.testing.assert_allclose(s+n*E@s+remainder,exact,atol=1e-12)
        bound=np.linalg.norm(E@E@s)*sum((n-1-j)*np.linalg.norm(F,2)**j for j in range(n-1))
        assert np.linalg.norm(remainder)<=bound+1e-12


def test_rotation_readout_crossing_and_bounds():
    angle=.01
    F=np.array([[[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]]])
    s=np.array([1.,0.]);C=np.array([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]])
    pred,v,a,rho=predict(F,s,C,256)
    first,_,_=observe(F,s,C,v,a,rho,256)
    assert first[0]==79
    assert pred[0]['guaranteed_correct_endpoints']<79
    upper=pred[0]['guaranteed_wrong_by']
    assert upper is None or upper>=79


def test_relation_selection_does_not_need_task_labels():
    T=np.array([[0,1,2],[1,2,0]])
    selected,meta=words(T)
    assert selected==[]
    assert meta['enumerated_first_return_words']==1


def test_second_order_identity_and_radial_failure():
    from studies.followup.curvature_prediction import predict_curvature
    angle=.01;F=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    s=np.array([1.,0.]);E=F-np.eye(2);C=np.array([[1.,0.],[-1.,0.]])
    for n in (1,2,3,10,70):
        remainder=sum((((n-1-j)*(n-2-j)/2)*np.linalg.matrix_power(F,j)@(E@E@E@s)
                       for j in range(max(0,n-2))),start=np.zeros(2))
        approximate=s+n*(E@s)+n*(n-1)/2*(E@E@s)
        np.testing.assert_allclose(approximate+remainder,np.linalg.matrix_power(F,n)@s,atol=1e-12)
    prediction=predict_curvature(F[None],s,C,512)[0]
    assert 130<prediction['quadratic_prediction']<160
    assert prediction['quadratic_guaranteed_correct_endpoints']<158
    assert prediction['quadratic_guaranteed_wrong_by'] is None or prediction['quadratic_guaranteed_wrong_by']>=158

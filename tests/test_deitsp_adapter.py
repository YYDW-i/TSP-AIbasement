from pathlib import Path
import numpy as np
import pytest

REPO=Path(__file__).resolve().parents[1]/'frontier/vendor/DEITSP'


@pytest.mark.skipif(not REPO.exists(),reason='下载官方固定源码后执行适配验证')
def test_official_numpy_decode_preserves_closed_permutation():
    from frontier.deitsp import decode_heatmaps
    from core.model import valid_route,tour_length,Instance
    coords=np.array([[0,0],[1,0],[1,1],[0,1]],float)
    heat=np.full((2,4,4),.01)
    for i in range(4): heat[:,i,(i+1)%4]=1
    routes,counts=decode_heatmaps(coords,heat,REPO)
    assert len(routes)==2 and all(valid_route(r,4) for r in routes)
    x=Instance('square',coords)
    assert all(tour_length(x.dist,r)==4 for r in routes)
    assert all(c>0 for c in counts)


@pytest.mark.skipif(not REPO.exists(),reason='需官方源码')
def test_decode_rejects_nonfinite_or_wrong_shape():
    from frontier.deitsp import decode_heatmaps
    for heat in [np.ones((2,3,3)),np.full((1,4,4),np.nan)]:
        with pytest.raises(ValueError): decode_heatmaps(np.zeros((4,2)),heat,REPO)


def test_checkpoint_mapping_is_strict_not_random_initialization():
    from frontier.deitsp import checkpoint_model_state,model_dimensions
    state={'model.node_embed.weight':np.zeros((256,256)),
           'model.layers.0.attention.test':np.zeros(1),
           'model.layers.5.attention.test':np.zeros(1),
           'model.out.2.weight':np.zeros((2,256,1,1))}
    mapped=checkpoint_model_state({'state_dict':state})
    assert 'node_embed.weight' in mapped
    assert model_dimensions(mapped)==(6,256,2)
    with pytest.raises(ValueError): checkpoint_model_state({'state_dict':{'unrelated':np.zeros(2)}})


@pytest.mark.skipif(not REPO.exists(),reason='需官方源码')
def test_source_files_match_pinned_git_blobs():
    from frontier.deitsp import verify_upstream
    info=verify_upstream(REPO)
    assert info['commit']=='d6f128b6d94835f6da8eec2a4d55a540af32aeb2'
    assert len(info['verified_files'])==3


@pytest.mark.skipif(not (REPO.parent.parent/'checkpoints/tsp20.ckpt').exists(),reason='需官方权重')
def test_real_cuda_inference_after_a_cuda_operation_is_reproducible():
    torch=pytest.importorskip('torch')
    if not torch.cuda.is_available(): pytest.skip('需要CUDA构建及GPU')
    from frontier.deitsp import DEITSPSolver
    from core.model import Instance,valid_route
    # 模拟使用者先运行CUDA操作，再构造推理对象的真实顺序。
    a=torch.eye(4,device='cuda'); assert float((a@a).sum())==4
    solver=DEITSPSolver(REPO,REPO.parent.parent/'checkpoints/tsp20.ckpt')
    x=Instance('integration20',np.random.default_rng(772101).random((20,2)))
    first=solver.solve(x,seed=5,steps=4); second=solver.solve(x,seed=5,steps=4)
    assert valid_route(first.route,20) and first.route==second.route
    assert first.length==second.length and first.evaluations==5
    assert first.metadata['inference_executed'] and solver.metadata['checkpoint_loaded_strict']

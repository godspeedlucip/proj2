"""Run from any folder. Verify upstream provenance, integration, and data contracts."""
import argparse
import hashlib
from pathlib import Path
import torch
from cases import HOME,TRAIN,TEST
from model import load_osc,DEFAULT_RSTAR,prior_forward,preprocess,RSTARWithOSC,SCALE
from infer import backbone


def test_source():
    sources={'Fconv.py':'5f6fae85032c405d33c02ceda8f5b05b6d0c4bd9',
             'oscnet.py':'c9ad39e0343abfd883105b727474ec9ada4cda3c',
             'init_kernel.mat':'a6f75f9639fb596af4a609f3edc889d222e9a721'}
    for filename,sha in sources.items():
        data=(HOME/'upstream'/filename).read_bytes()
        if filename=='oscnet.py':
            data=data.replace(b"os.path.join(os.path.dirname(__file__), 'init_kernel.mat')",
                              b"'utils/init_kernel.mat'")
        assert hashlib.sha1(b'blob %d\0'%len(data)+data).hexdigest()==sha, filename
    assert set(TRAIN.values()).isdisjoint(TEST.values())


def test_forward(weights=HOME/'control/prior_1000.pt'):
    torch.manual_seed(9)
    torch.set_num_threads(4)
    osc=load_osc(weights,'cpu')
    path=DEFAULT_RSTAR/'RSTAR/githubcode/checkpoints/checkpoints_Tetris2.pth'
    m,norm,profile,predict=backbone(path,DEFAULT_RSTAR,'cpu','official_v1')
    net=RSTARWithOSC(m,osc,norm).eval()
    for t in [10,11]:
        p=torch.randn(1,1,2,32,32)*.003+.023
        phase=torch.rand(1,1,t,2,32,32)
        x=torch.cat([phase,(p[:,:,None]/.02).expand(-1,-1,t,-1,-1,-1)],dim=1)
        with torch.no_grad():
            y=net(x)
            ext=torch.nn.functional.pad(p.reshape(2,1,32,32),(16,)*4,mode='reflect')
            _,xs,art=prior_forward(osc,ext)
            assert len(xs)==11 and len(art)==10
            clean=xs[-1][:,:,16:-16,16:-16].reshape_as(p)/(SCALE*.02)
            offline=preprocess(osc,p[0,0].numpy())
            torch.testing.assert_close(clean[0,0]*.02,torch.from_numpy(offline))
            expected=m(torch.cat([phase,clean[:,:,None].expand_as(phase)],dim=1))
            torch.testing.assert_close(y,expected,rtol=2.e-5,atol=2.e-6)
            assert y.shape==phase.shape and torch.isfinite(y).all()
    # Backpropagate through the complete composite, keeping RSTAR frozen.
    net.train()
    m.requires_grad_(False)
    net(x).square().mean().backward()
    grad=osc.fcnn.weights.grad
    assert torch.isfinite(grad).all() and float(grad.abs().sum())>0
    assert all(v.grad is None for v in m.parameters())
    net.eval()
    assert torch.isfinite(net(x)).all()
    print('verified T=10 and T=11, strict load, full forward and OSC gradient',float(grad.norm()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--osc',type=Path,default=HOME/'control/prior_1000.pt')
    args=parser.parse_args()
    test_source()
    test_forward(args.osc)

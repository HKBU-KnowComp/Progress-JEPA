"""CPU checks for the scientific distinction between the released snapshots."""
import importlib.util
import json
from pathlib import Path
import unittest
import torch
ROOT=Path(__file__).resolve().parents[1]

def loss_module(study):
    spec=importlib.util.spec_from_file_location(study,ROOT/'experiments/camera_ready'/study/'losses.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

class DummyPredictor:
    def predict(self,state,actions):
        return state*.7 + actions*.3

class ProtocolTests(unittest.TestCase):
    def test_target_gradient_paths(self):
        for study,retained in [('stop_gradient',False),('target_gradient',True)]:
            module=loss_module(study)
            prediction=torch.ones(2,3,4,requires_grad=True)
            target=torch.zeros(2,3,4,requires_grad=True)
            module.mse_alignment_loss(prediction,target).backward()
            self.assertEqual(target.grad is not None,retained)
            if retained:self.assertGreater(target.grad.abs().sum().item(),0)
            emb=torch.arange(40,dtype=torch.float32).reshape(1,10,4).requires_grad_()
            actions=torch.zeros_like(emb)
            loss=module.rollout_mse_loss(DummyPredictor(),emb,actions,3,5);loss.backward()
            # Future observation latents are targets only; rollout contexts use predictions.
            self.assertEqual(bool(emb.grad[:,3:8].abs().sum()>0),retained)
    def test_fixed_goal_manifest(self):
        val=json.loads((ROOT/'eval_manifests/pusht_expert_train_val_seed20260714_n50.json').read_text())['indices']
        test=json.loads((ROOT/'eval_manifests/pusht_test_seed20260928_n200.json').read_text())['indices']
        self.assertEqual(len(val),50);self.assertEqual(len(test),200)
        self.assertFalse({(x['episode'],x['start']) for x in val}&{(x['episode'],x['start']) for x in test})
    def test_snapshot_integrity(self):
        import hashlib
        hashes=json.loads((ROOT/'results/camera_ready/snapshot_hashes.json').read_text())
        for name,expected in hashes.items():self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),expected,name)

if __name__=='__main__':unittest.main()

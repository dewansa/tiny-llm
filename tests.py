"""Fast correctness tests. Run with python -m unittest tests."""
import tempfile
import unittest
from pathlib import Path

import torch

from generate import distribution, load
from model import Config, GPT, loss_for
from train import batch, checkpoint, rate


class Checks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(5)
        self.net = GPT(Config(16, 8, 2, 32, 4))
        self.x, self.y = batch(torch.arange(13) % 16, 0, 2, 6)

    def test_no_peeking(self):
        changed = self.x.clone()
        changed[:, 3:] = 14
        torch.testing.assert_close(self.net(self.x)[:, :3], self.net(changed)[:, :3])

    def test_independent_rows_and_last_position(self):
        first = self.net(self.x[:1], last_only=True)
        torch.testing.assert_close(first, self.net(self.x)[:1,-1:])
        self.assertTrue(torch.equal(self.x + 1, self.y))

    def test_save(self):
        with tempfile.TemporaryDirectory() as d:
            checkpoint(self.net, Path(d), 0)
            copy = load(Path(d)/"0.pt")
            torch.testing.assert_close(copy(self.x), self.net(self.x), atol=.001, rtol=.01)

    def test_schedule(self):
        rates = [rate(i, 100, .01) for i in range(1, 101)]
        self.assertEqual(max(rates), .01)
        self.assertAlmostEqual(rates[-1], .001)

    def test_temperature(self):
        s = torch.tensor([.5, .3, .9])
        self.assertEqual(distribution(s,0).tolist(), [0,0,1])
        self.assertEqual(distribution(s,1,2)[1].item(),0)
        self.assertGreater(distribution(s,.3)[2],distribution(s,2)[2])

    def test_one_batch(self):
        opt = torch.optim.AdamW(self.net.parameters(), lr=.01)
        errors = []
        for _ in range(30):
            opt.zero_grad(set_to_none=True)
            loss = loss_for(self.net(self.x), self.y)
            loss.backward()
            opt.step()
            errors.append(loss.item())
        self.assertLess(errors[-1], errors[0]/10)


class Followup(unittest.TestCase):
    def test_all_variants_are_causal(self):
        from variants import variant
        torch.set_num_threads(2)
        ids = torch.tensor([[6, 5, 3, 2, 1]])
        edited = ids.clone()
        edited[0, -1] = 7
        for name in ("baseline", "rope", "rms", "swiglu", "combined"):
            with self.subTest(name=name), torch.no_grad():
                net = variant(name)
                torch.testing.assert_close(net(ids)[:, :-1], net(edited)[:, :-1])

    def test_sampling_on_model_device(self):
        from generate import sample
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file("runs/tokenizer.json")
        cfg = Config(tokenizer.get_vocab_size(), 16, 1, 32, 2)
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            row = sample(GPT(cfg).to(device), tokenizer, "Lily", count=3)
            self.assertEqual(len(row["best"]), 8)


if __name__ == "__main__":
    unittest.main()

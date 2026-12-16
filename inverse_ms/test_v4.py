import unittest

import torch
from srmgt_v4_core import (
    check_budget,
    dominant_peak_loss,
    retrieval_loss,
    route_step,
    score_matrix,
)


class Core(unittest.TestCase):
    def test_query_vs_assignment(self):
        # Good total assignment does not imply correct top-1 for both queries.
        obs = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        pred = torch.tensor([[1.0, 0.0], [0.8, 0.6]])
        # Reverse the roles. Both queries now prefer candidate 0.
        s = score_matrix(pred, obs)
        self.assertGreater(s.diag().sum(), s[0, 1] + s[1, 0])
        self.assertEqual(s.argmax(1).tolist(), [0, 0])

    def test_query(self):
        x = torch.tensor([[1.0, 0.1, 0.0], [0.0, 0.1, 1.0]])
        y = x.clone().requires_grad_(True)
        labels = torch.eye(2, dtype=torch.bool)
        self.assertLess(
            retrieval_loss(x, y, labels), retrieval_loss(x, y.flip(0), labels)
        )
        (retrieval_loss(x, y, labels) + dominant_peak_loss(y, x)).backward()
        self.assertTrue(torch.isfinite(y.grad).all())
        torch.testing.assert_close(score_matrix(x, y), score_matrix(x * 5, y * 8))

    def test_mask(self):
        x = torch.eye(2)
        pos = torch.eye(2, dtype=torch.bool)
        with self.assertRaises(ValueError):
            retrieval_loss(x, x, ~torch.ones_like(pos))
        with self.assertRaises(ValueError):
            retrieval_loss(x, x, pos, pos)
        m = torch.tensor([[True, True, False], [True, True, False]])
        torch.testing.assert_close(
            retrieval_loss(x, x, pos),
            retrieval_loss(
                x,
                torch.cat((x, x[:1])),
                torch.cat([pos, torch.zeros_like(pos[:, :1])], 1),
                m,
            ),
        )

    def test_route(self):
        mass = torch.tensor([[43, 15, 12, 0]])
        valid = mass > 0
        f = torch.tensor([[0.5, 0.2, 0.3, 0.0]])
        edge = torch.zeros((1, 4, 4), requires_grad=True)
        sec = torch.zeros((1, 4, 65), requires_grad=True)
        keep = torch.zeros_like(f, requires_grad=True)
        mask = torch.zeros_like(edge, dtype=torch.bool)
        mask[0, 0, 1] = mask[0, 0, 2] = True
        r, c, n, d = route_step(mass, valid, f, keep, edge, mask, sec)
        check_budget(f, r, c, n)
        self.assertAlmostEqual(float(r[0, 2].detach()), 0.3, places=6)
        self.assertEqual(float(n[0, 1, 3:].sum().detach()), 0.0)
        self.assertEqual(float(c[0, 3].detach()), 0.0)
        self.assertTrue((d >= 12).all())
        (r.square().sum() + n.square().sum() + c.square().sum()).backward()
        for t in [keep, sec, edge]:
            self.assertTrue(torch.isfinite(t.grad).all())

    def test_random_route(self):
        torch.manual_seed(9)
        b, k = 4, 96
        mass = torch.randint(12, 501, (b, k))
        valid = torch.rand((b, k)) > 0.2
        f = torch.rand(b, k) * valid
        r, c, n, _d = route_step(
            mass,
            valid,
            f,
            torch.randn(b, k),
            torch.randn(b, k, k),
            torch.rand(b, k, k) > 0.9,
            torch.randn(b, k, 65),
        )
        for y in [r, c, n]:
            self.assertTrue((y >= 0).all())
        check_budget(f, r, c, n)


if __name__ == "__main__":
    unittest.main()

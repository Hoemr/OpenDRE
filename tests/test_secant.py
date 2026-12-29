import sys
import unittest
from unittest.mock import patch

import torch

from config import parse_args
from dre.estimators import secant_to_tangent
from dre.losses.score_matching import ScoreMatchingTrainStepFn
from dre.path.path_base import InterpXt
from nn_models.tabular_models import JointScoreModel


class SecantTests(unittest.TestCase):
    def test_direction_and_stop_gradient(self):
        x = torch.tensor([[1., 2.], [-1., 3.]])
        velocity = torch.tensor([[4., -1.], [2., 1.]])
        left = torch.tensor([[0.25], [0.5]])
        t = torch.tensor([[0.75], [0.5]])
        base = x.square().sum(1, keepdim=True) + t.square() + 3 * left
        derivative = 2 * (x * velocity).sum(1, keepdim=True) + 2 * t

        for joint in (False, True):
            with self.subTest(joint=joint):
                weight = torch.nn.Parameter(torch.tensor(2.))
                calls = 0

                def model(time, point, lower):
                    nonlocal calls
                    calls += 1
                    u = weight * (point.square().sum(1, keepdim=True) + time.square() + 3 * lower)
                    return (weight * point, u) if joint else u

                score = secant_to_tangent(model, x, velocity, left, t, joint=joint)
                self.assertEqual(calls, 1)
                if joint:
                    spatial, score = score
                    torch.testing.assert_close(spatial, weight * x)
                    spatial.sum().backward(retain_graph=True)
                    torch.testing.assert_close(weight.grad, x.sum())
                    weight.grad = None
                torch.testing.assert_close(score, weight * (base + (t - left) * derivative))
                score.sum().backward()
                torch.testing.assert_close(weight.grad, base.sum())

    def test_isa_selection_and_time_embedding(self):
        with patch.object(sys, "argv", ["main.py", "fdiv_estimation"]):
            self.assertFalse(parse_args().SAI)
        for flags in (["--subsub_method", "isadre"], ["--IA", "True"]):
            with self.subTest(flags=flags), patch.object(sys, "argv", ["main.py", "fdiv_estimation", *flags]):
                args = parse_args()
                self.assertTrue(args.SAI)
                self.assertTrue(args.IA)

        model = JointScoreModel(2, [8], embed_dim=8, args=args)
        x = torch.ones(3, 2)
        t = torch.full((3, 1), 0.5)
        _, score = secant_to_tangent(model, x, x, torch.zeros_like(t), t, joint=True)
        score.sum().backward()
        self.assertEqual(model.nfe, 1)
        for p in model.time_fusion.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_conditional_bridge_reuses_sample_noise(self):
        argv = ["main.py", "fdiv_estimation", "--subsub_method", "isadre", "--SAI",
                "--condition", "True", "--bridge", "--gamma_t", "0.4", "--path_type", "linear"]
        x0 = torch.tensor([[0.2], [1.5]])
        x1 = torch.tensor([[1.5], [-0.5]])
        z = torch.tensor([[0.5], [-1.]])
        t = torch.tensor([[0.25], [0.75]])
        left = torch.zeros_like(t)

        for joint in (False, True):
            with self.subTest(joint=joint), patch.object(sys, "argv", argv + ["--joint", str(joint)]):
                args = parse_args()
                path = InterpXt(args)
                step = ScoreMatchingTrainStepFn(args, path)

                def model(time, point, lower):
                    return (point, point) if joint else point

                with patch("torch.randn_like", return_value=z) as sample_noise:
                    result = step.loss_fn(model, x0, x1, None, None, t, l=left)
                sample_noise.assert_called_once()
                self.assertIsNone(path.z)
                var = args.gamma_t * t * (1 - t) + args.sample_noise_std * ((1 - t)**2 + t**2)
                dvar = (args.gamma_t - 2 * args.sample_noise_std) * (1 - 2 * t)
                xt = (1 - t) * x0 + t * x1 + var.sqrt() * z
                velocity = x1 - x0 + dvar * z / (2 * var.sqrt())
                residual = xt + t * velocity - result["target_cond_time_score"]
                expected = result["lambda_t_time"] * var * residual.square() / (var + 1e-5)
                torch.testing.assert_close(result["time_loss" if joint else "loss"], expected)

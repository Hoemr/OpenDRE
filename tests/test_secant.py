import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

from config import parse_args
from dre.estimators import get_density_ratio_fn, secant_to_tangent
from dre.losses.score_matching import ScoreMatchingTrainStepFn
from dre.path.path_base import InterpXt
from dre_utils.data_utils import generate_MI_data
from nn_models.tabular_models import JointScoreModel


class SecantTests(unittest.TestCase):
    def test_block_gaussian_dimensions(self):
        argv = ["main.py", "fdiv_estimation", "--subtask", "mutual_information",
                "--data", "diag_multi_gauss", "--subsub_method", "isadre"]
        with patch.object(sys, "argv", argv):
            self.assertEqual(parse_args().d, 2)
        for d in (40, 80, 120, 160):
            with self.subTest(d=d), patch.object(sys, "argv", argv + ["--d", str(d)]):
                args = parse_args()
                self.assertEqual(args.d, d)
                joint, product, mi = generate_MI_data(
                    args.rho, batch_size=8, batch_num=1, d=args.d, data_type=args.data,
                    rng=np.random.RandomState(42))
                self.assertEqual(joint.shape, (8, d))
                self.assertEqual(product.shape, joint.shape)
                self.assertEqual(mi.item(), d / 4)
        for d in ("0", "-2", "41"):
            with patch.object(sys, "argv", argv + ["--d", d]):
                with self.assertRaisesRegex(ValueError, "positive even"):
                    parse_args()

    def test_secant_partition_covers_endpoints(self):
        argv = ["main.py", "fdiv_estimation", "--subsub_method", "isadre", "--eps", "0.01"]
        with patch.object(sys, "argv", argv):
            args = parse_args()
        estimate = get_density_ratio_fn(InterpXt(args), args)
        for joint, n in ((True, 3), (False, 1)):
            x = torch.arange(1., n + 1).reshape(n, 1)
            for steps in (1, 2, 5, 50):
                intervals = []

                def model(t, point, left):
                    intervals.append((left[0].item(), t[0].item()))
                    # Exact secant of point * t**2.
                    score = point * (t + left)
                    return (point, score) if joint else score

                values, nfe = estimate(model, x, joint=joint, steps=steps)
                self.assertEqual((nfe, len(intervals)), (steps, steps))
                self.assertEqual((intervals[0][0], intervals[-1][1]), (0., 1.))
                self.assertTrue(all(a[1] == b[0] for a, b in zip(intervals, intervals[1:])))
                torch.testing.assert_close(values, x[:, 0])

    def test_one_update_isa_training(self):
        argv = ["main.py", "fdiv_estimation", "--subtask", "mutual_information",
                "--data", "diag_multi_gauss", "--d", "40", "--epochs", "1",
                "--subsub_method", "isadre", "--joint", "False", "--condition", "True",
                "--t_mode", "IS", "--path_type", "linear"]
        with patch.object(sys, "argv", argv):
            args = parse_args()
        args.device = "cpu"
        path = InterpXt(args)
        step = ScoreMatchingTrainStepFn(args, path)
        net = JointScoreModel(args.d, [8], embed_dim=8, args=args, path=path)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            loss = step(net, (torch.randn(8, args.d), torch.randn(8, args.d)))["loss"]
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for param in net.time_fusion.parameters():
            self.assertTrue(torch.isfinite(param.grad).all())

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

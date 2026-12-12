import unittest

from corpus import prioritize_moves
from predictor import Features, Prediction, Readout


class PolicyRankingTests(unittest.TestCase):
    def test_conflicting_near_tie_can_switch_to_teacher_choice(self):
        # The second example needs z above y. In the first example either
        # x or y is acceptable, but only x can beat z in both rankings.
        model = Readout(policy={"x": -2., "y": 1., "z": 0.})
        examples = []
        for policy in ({"x": .41, "y": .39, "z": .20}, {"z": .9, "y": .1}):
            features = Features({m: {m: 1.} for m in policy}, {})
            examples.append((Prediction(policy, [], None), features, None, None, None))
        prioritize_moves(model, examples)
        self.assertGreater(model.policy["x"], model.policy["z"])
        self.assertGreater(model.policy["z"], model.policy["y"])

    def test_leading_near_tie_is_preserved(self):
        model = Readout(policy={"x": 1., "y": 2.})
        target = Prediction({"x": .41, "y": .39, "z": .20}, [], None)
        features = Features({"x": {"x": 1.}, "y": {"y": 1.}}, {})
        prioritize_moves(model, [(target, features, None, None, None)])
        self.assertEqual(model.policy, {"x": 1., "y": 2.})

    def test_equal_fitted_scores_break_toward_distinguishable_teacher_choice(self):
        model = Readout(policy={"x": 1., "y": 1.})
        target = Prediction({"x": .41, "y": .39, "z": .20}, [], None)
        features = Features({"x": {"x": 1.}, "y": {"y": 1.}}, {})
        prioritize_moves(model, [(target, features, None, None, None)])
        self.assertEqual(model.predict(target.policy, features).best_move, "x")

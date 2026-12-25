import unittest

from corpus import prioritize_moves, refine_policy
from predictor import Features, Prediction, Readout


class PolicyRankingTests(unittest.TestCase):
    def test_clear_preference_overrides_reverse_preference_in_a_near_tie(self):
        # A check and an exchange both evade the attack on the first
        # board. Elsewhere only the exchange earns T1's preference.
        check = {"check": 1., "evade": 1.}
        trade = {"trade": 1., "evade": 1.}
        close = ([check, trade], [{}], check, True)
        clear = ([{"trade": 1.}], [{"check": 1.}], None, False)
        for comparisons in ([close, clear], [clear, close]):
            model = Readout(policy={"check": .1, "trade": .1, "evade": 1.})
            counts = dict.fromkeys(model.policy, 2)
            self.assertTrue(refine_policy(model, model.policy.copy(), counts, comparisons, .15))
            self.assertAlmostEqual(model.policy["trade"] - model.policy["check"], .15)
            self.assertEqual(model.policy["evade"], 1.)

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

    def test_exact_choice_after_refit_must_not_undo_another_winner(self):
        close = (Prediction({"a": .41, "b": .39, "c": .20}, [], None),
                 Features({"a": {"x": 1.}, "b": {"y": 1.}}, {}), None, None, None)
        clear = Prediction({"b": .8, "a": .2}, [], None)
        for extra in ({}, {"support": 1.}):
            other = Features({"a": {"x": 1.}, "b": {"y": 1., **extra}}, {})
            model = Readout(policy={"x": 0., "y": 1., "support": -2.})
            # A separate clear error initiates a refit even when the
            # two tied choices are initially in an acceptable order.
            refit = Features({"b": {"guard": 1.}}, {})
            prioritize_moves(model, [close, (clear, other, None, None, None),
                                     (clear, refit, None, None, None)])
            self.assertEqual(model.predict(clear.policy, other).best_move, "b")
            self.assertEqual(model.predict(close[0].policy, close[1]).best_move, "a" if extra else "b")

    def test_equal_fitted_scores_break_toward_distinguishable_teacher_choice(self):
        model = Readout(policy={"x": 1., "y": 1.})
        target = Prediction({"x": .41, "y": .39, "z": .20}, [], None)
        features = Features({"x": {"x": 1.}, "y": {"y": 1.}}, {})
        prioritize_moves(model, [(target, features, None, None, None)])
        self.assertEqual(model.predict(target.policy, features).best_move, "x")

    def test_correction_cost_tracks_the_reuse_of_each_feature(self):
        # Both signals contribute one unit to the first move. Only the
        # shared one occurs in a second position.
        first = Features({"a": {"shared": 1., "local": 1.}}, {})
        second = Features({"a": {"shared": 1., "other": 1.}}, {})
        target = Prediction({"a": .9, "b": .1}, [], None)
        model = Readout(policy={"other": 2.})
        prioritize_moves(model, [(target, f, None, None, None) for f in (first, second)])
        self.assertAlmostEqual(model.policy["local"], 2 * model.policy["shared"])
        self.assertAlmostEqual(model.policy["shared"] + model.policy["local"], .15)

    def test_two_close_legal_replies_still_respond_to_shared_updates(self):
        target = Prediction({"a": .504, "b": .496}, [], None)
        first = Features({"a": {"guard": 1.}, "b": {"capture": 1.}}, {})
        second = Features({"b": {"capture": 1.}}, {})
        model = Readout()
        prioritize_moves(model, [(target, first, None, None, None),
                                 (Prediction({"b": .9, "c": .1}, [], None), second, None, None, None)])
        self.assertGreater(model.policy["capture"], 0.)
        self.assertGreater(model.policy["guard"], model.policy["capture"])

    def test_stricter_comparison_replaces_earlier_correction(self):
        # The first comparison asks for x >= .15. The second requires
        # x - y >= .15 and makes that first correction unnecessary.
        # Minimize 2*x*x + (y-.5)**2 because two moves carry x.
        target = Prediction({"a": .9, "b": .1}, [], None)
        first = Features({"a": {"x": 1.}}, {})
        second = Features({"a": {"x": 1.}, "b": {"y": 1.}}, {})
        for examples in ((first, second), (second, first)):
            model = Readout(policy={"y": .5})
            prioritize_moves(model, [(target, f, None, None, None) for f in examples])
            self.assertAlmostEqual(model.policy["x"], .65 / 3)
            self.assertAlmostEqual(model.policy["y"], .65 / 3 - .15)

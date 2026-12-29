"""CPU tests for proposal generation, verification and exact token probabilities."""
import unittest
from verification import decode, propose, probability_check, verify_greedy


class VerificationTests(unittest.TestCase):
    def test_no_match(self):
        self.assertEqual(propose([1, 2, 3], 4), [])

    def test_limit(self):
        self.assertEqual(propose([1, 2, 3, 4, 5, 1, 2], 2), [3, 4])

    def test_first_mismatch_discards_later_match(self):
        self.assertEqual(verify_greedy([3, 4, 5], [1, 4, 5, 6]), ([1], 0, "correction"))

    def test_partial_match(self):
        self.assertEqual(verify_greedy([3, 4, 5], [3, 8, 5, 6]), ([3, 8], 1, "correction"))

    def test_bonus(self):
        self.assertEqual(verify_greedy([3, 4], [3, 4, 5]), ([3, 4, 5], 2, "bonus"))

    def test_incomplete_verification(self):
        with self.assertRaises(ValueError):
            verify_greedy([3, 4], [3, 4])

    def test_sampling(self):
        probabilities = probability_check()
        self.assertEqual(probabilities["target"], probabilities["recovered"])

    def test_bounded_output(self):
        # The target repeats [1, 2, 3]. Its conditional answer depends on each
        # candidate prefix, including wrong proposals.
        def next_steps(prefix, draft):
            return [value % 3 + 1 for value in [prefix[-1]] + draft]

        for n in range(1, 18):
            context = [1, 2, 3, 1, 2]
            verified = decode(context, next_steps, eos=99, budget=n)
            baseline = decode(context, next_steps, eos=99, budget=n, max_draft=0)
            self.assertEqual(verified["ids"], baseline["ids"])
            self.assertEqual(len(verified["ids"]), n)

    def test_early_stop(self):
        answer = decode([1, 2, 3, 1, 2], lambda p, d: [3] + [4] * len(d), eos=3)
        self.assertEqual(answer["ids"], [3])
        self.assertEqual(answer["stop"], "eos")


if __name__ == "__main__":
    unittest.main()

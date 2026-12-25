import unittest

from dynamic_rag import freshness_study as fs
from dynamic_rag.simulator import make_episodes, run_episode


class FreshnessTests(unittest.TestCase):
    def test_better_freshness_check_never_hurts_the_gated_policy(self):
        eps = make_episodes(300, 5)
        weak = sum(run_episode(e, "evidence_gated_recovery", freshness=(0.3, 0.05))[0]["episode_success"] for e in eps)
        strong = sum(run_episode(e, "evidence_gated_recovery", freshness=(0.9, 0.05))[0]["episode_success"]
                     for e in eps)
        self.assertGreater(strong, weak)

    def test_default_freshness_is_unchanged(self):
        e = make_episodes(1, 7)[0]
        self.assertEqual(run_episode(e, "evidence_gated_recovery")[0],
                         run_episode(e, "evidence_gated_recovery", freshness=(0.80, 0.05))[0])

    def test_rates_and_keywords(self):
        self.assertEqual(fs.rates([True, True, False, False], [True, False, True, False]), (0.5, 0.5))
        self.assertTrue(fs.KEYWORDS.search("who is the current president of france"))
        self.assertFalse(fs.KEYWORDS.search("who wrote the song all you need is love"))

    def test_detectors_on_a_tiny_split(self):
        timed = ["who is the current coach of team {}", "latest album by band {}", "how many titles has club {} won"]
        fixed = ["who wrote the novel {}", "when was city {} founded", "what language is spoken in country {}"]
        mk = lambda n: [{"q": t.format(i), "y": y} for i in range(n) for ts, y in ((timed, True), (fixed, False))
                        for t in ts]  # noqa: E731
        d = fs.detectors(mk(30), mk(10), mk(10))
        self.assertGreater(d["tfidf_lr_auroc"], 0.9)
        self.assertGreaterEqual(d["tfidf_lr_fa20"]["recall"], d["tfidf_lr_fa5"]["recall"])


if __name__ == "__main__":
    unittest.main()

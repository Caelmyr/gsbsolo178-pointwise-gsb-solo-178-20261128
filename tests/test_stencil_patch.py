"""Behaviour checks for bridge patch planning and evidence-gated aperture rechecks."""
import unittest

import numpy as np

from stencilpath.frame import Frame, Scene
from stencilpath.stencil_patch import aperture_evidence_recheck, decode_mask, patch_plan

H, W = 34, 40
BOUNDS = [[2, 2], [38, 31]]


def scene(name="plan"):
    return Scene(name=name, captured_at="2026-11-28T09:00:00+00:00", instrument="cam",
                 orientation="upright", light_mode="reflected", specimen_kind="stencil-plan",
                 specimen_part="stencil-window", mm_per_pixel=0.025, notes="")


def frame_from_masks(paper, opening, valid=None):
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    rgb[paper] = (220, 210, 180)          # bright retained paper
    rgb[opening] = (20, 22, 20)           # dark through-hole
    if valid is None:
        valid = np.ones((H, W), dtype=bool)
    rgb[~valid] = (90, 90, 90)
    return Frame(rgb, valid, scene())


def ring_and_chamber():
    paper = np.zeros((H, W), dtype=bool)
    opening = np.zeros((H, W), dtype=bool)
    paper[2:32, 2:4] = True
    paper[2:32, 36:38] = True
    paper[2:4, 2:38] = True
    paper[30:32, 2:38] = True
    opening[4:30, 4:36] = True
    return paper, opening


def open_window():
    """Wide chamber; islands sit low, ports use an untouched upper corridor."""
    paper, opening = ring_and_chamber()
    paper[18:22, 12:16] = True
    opening[18:22, 12:16] = False
    paper[18:22, 24:28] = True
    opening[18:22, 24:28] = False
    return paper, opening


def wall_window():
    """Two wall segments join opposite frames with a single one-cell gap at (20, 20)."""
    paper, opening = ring_and_chamber()
    paper[10:14, 12:16] = True
    opening[10:14, 12:16] = False
    paper[10:14, 24:28] = True
    opening[10:14, 24:28] = False
    paper[20, 4:20] = True
    opening[20, 4:20] = False
    paper[20, 21:36] = True
    opening[20, 21:36] = False
    return paper, opening


def open_options(objective="reinforce"):
    return {
        "points": BOUNDS, "frame_seed": [[3, 3]],
        "island_seeds": [[[14, 20]], [[26, 20]]], "ports": [[8, 8], [32, 8]],
        "objective": objective,
        "patch_candidates": [
            {"rectangle": [[12, 4], [15, 17]], "thickness_axis": "vertical"},
            {"rectangle": [[16, 18], [23, 21]], "thickness_axis": "horizontal"},
            {"rectangle": [[24, 4], [27, 17]], "thickness_axis": "vertical"},
        ],
    }


def wall_options(objective="opening"):
    return {
        "points": BOUNDS, "frame_seed": [[3, 3]],
        "island_seeds": [[[14, 12]], [[26, 12]]], "ports": [[8, 8], [32, 26]],
        "objective": objective,
        "patch_candidates": [
            {"rectangle": [[12, 14], [15, 19]], "thickness_axis": "vertical"},
            {"rectangle": [[24, 14], [27, 19]], "thickness_axis": "vertical"},
            {"rectangle": [[20, 20], [20, 20]], "thickness_axis": "horizontal"},
        ],
    }


class PatchPlanTests(unittest.TestCase):
    def test_reinforce_adopts_two_bridges_and_joins_both_islands(self):
        paper, opening = open_window()
        frame = frame_from_masks(paper, opening)
        report, arrays = patch_plan(frame, open_options("reinforce"))
        self.assertTrue(report["decision"]["usable"])
        self.assertEqual(len(report["adopted_bridges"]), 2)
        self.assertEqual(report["statistics"]["adopted_patch_candidates"],
                         report["guidance"]["adopted_candidates"])
        from scipy.ndimage import label
        components, _ = label(arrays["paper"])
        self.assertEqual(components[3, 3], components[20, 14])
        self.assertEqual(components[3, 3], components[20, 26])
        self.assertTrue(arrays["opening"][8, 8])
        self.assertTrue(arrays["opening"][8, 32])

    def test_reinforce_prefers_pair_with_wider_narrow_bridge(self):
        paper, opening = open_window()
        frame = frame_from_masks(paper, opening)
        report, _ = patch_plan(frame, open_options("reinforce"))
        # The two vertical strips (0, 2) give a 14 px narrow bridge; the horizontal
        # block combinations only reach 8 px.
        self.assertEqual(report["statistics"]["adopted_patch_candidates"], [0, 2])
        self.assertEqual(report["statistics"]["narrow_bridge_width_px"], 14)
        review = {tuple(item["candidate_pair"]): item for item in report["candidate_review"]}
        self.assertEqual(review[(0, 1)]["narrow_bridge_width_px"], 8)

    def test_open_chamber_allows_five_cell_gauge(self):
        paper, opening = open_window()
        frame = frame_from_masks(paper, opening)
        report, _ = patch_plan(frame, open_options("opening"))
        self.assertTrue(report["decision"]["usable"])
        self.assertEqual(report["statistics"]["largest_gauge_side_px"], 5)
        self.assertTrue(all(row["passes"] for row in report["gauge_checks"]))

    def test_wall_gap_blocks_thick_gauge_but_one_cell_still_passes(self):
        paper, opening = wall_window()
        frame = frame_from_masks(paper, opening)
        report, _ = patch_plan(frame, wall_options("opening"))
        self.assertTrue(report["decision"]["usable"])
        sides = {row["gauge_side_px"]: row["passes"] for row in report["gauge_checks"]}
        self.assertTrue(sides[1])
        self.assertFalse(sides[3])
        self.assertFalse(sides[5])
        self.assertEqual(report["statistics"]["largest_gauge_side_px"], 1)

    def test_no_compliant_pair_when_no_pair_reaches_both_islands(self):
        paper, opening = wall_window()
        frame = frame_from_masks(paper, opening)
        params = wall_options()
        # Every candidate connects only the left island; no pair can join both.
        params["patch_candidates"] = [
            {"rectangle": [[12, 14], [13, 19]], "thickness_axis": "vertical"},
            {"rectangle": [[14, 14], [15, 19]], "thickness_axis": "vertical"},
            {"rectangle": [[13, 14], [14, 19]], "thickness_axis": "vertical"},
        ]
        report, _ = patch_plan(frame, params)
        self.assertFalse(report["decision"]["usable"])
        self.assertEqual(len(report["candidate_review"]), 3)
        for row in report["candidate_review"]:
            self.assertIn("an island is not joined", row["failed_conditions"][0])
        self.assertNotIn("guidance", report)

    def test_unmeasured_rectangle_is_rejected(self):
        paper, opening = open_window()
        valid = np.ones((H, W), dtype=bool)
        valid[6, 13] = False
        frame = frame_from_masks(paper, opening, valid)
        with self.assertRaises(ValueError):
            patch_plan(frame, open_options())

    def test_round_trip_encoded_opening(self):
        paper, opening = open_window()
        frame = frame_from_masks(paper, opening)
        report, arrays = patch_plan(frame, open_options())
        decoded = decode_mask(report["guidance"]["planned_open_runs"], frame.shape)
        self.assertTrue(np.array_equal(decoded, arrays["opening"]))

    def test_only_measured_open_pixels_are_filled(self):
        paper, opening = open_window()
        frame = frame_from_masks(paper, opening)
        report, arrays = patch_plan(frame, open_options())
        added = arrays["paper"] & ~paper
        self.assertTrue(np.all(opening[added]))
        self.assertEqual(int(added.sum()), report["statistics"]["filled_opening_pixels"])

    def test_objectives_can_select_different_pairs_on_same_original(self):
        paper, opening = ring_and_chamber()
        paper[20:23, 10:13] = True
        opening[20:23, 10:13] = False
        paper[20:23, 26:29] = True
        opening[20:23, 26:29] = False
        frame = frame_from_masks(paper, opening)
        opts = {
            "points": BOUNDS, "frame_seed": [[3, 3]],
            "island_seeds": [[[11, 21]], [[27, 21]]], "ports": [[8, 8], [32, 8]],
            "patch_candidates": [
                {"rectangle": [[10, 4], [11, 19]], "thickness_axis": "vertical"},
                {"rectangle": [[13, 18], [25, 22]], "thickness_axis": "horizontal"},
                {"rectangle": [[26, 4], [27, 19]], "thickness_axis": "vertical"},
            ],
        }
        reinforce, _ = patch_plan(frame, dict(opts, objective="reinforce"))
        open_up, _ = patch_plan(frame, dict(opts, objective="opening"))
        self.assertEqual(reinforce["statistics"]["adopted_patch_candidates"], [0, 2])
        self.assertEqual(open_up["statistics"]["adopted_patch_candidates"], [1, 2])
        self.assertGreater(reinforce["statistics"]["narrow_bridge_width_px"],
                           open_up["statistics"]["narrow_bridge_width_px"])
        self.assertGreater(open_up["statistics"]["largest_gauge_side_px"],
                           reinforce["statistics"]["largest_gauge_side_px"])

    def test_tied_pairs_are_listed_and_one_deterministically_adopted(self):
        paper, opening = ring_and_chamber()
        paper[20:23, 10:14] = True
        opening[20:23, 10:14] = False
        paper[20:23, 24:28] = True
        opening[20:23, 24:28] = False
        frame = frame_from_masks(paper, opening)
        opts = {
            "points": BOUNDS, "frame_seed": [[3, 3]],
            "island_seeds": [[[12, 21]], [[26, 21]]], "ports": [[8, 8], [32, 8]],
            "objective": "reinforce",
            "patch_candidates": [
                {"rectangle": [[10, 4], [13, 19]], "thickness_axis": "vertical"},
                {"rectangle": [[10, 4], [13, 19]], "thickness_axis": "vertical"},
                {"rectangle": [[24, 4], [27, 19]], "thickness_axis": "vertical"},
            ],
        }
        report, _ = patch_plan(frame, opts)
        self.assertTrue(report["decision"]["usable"])
        self.assertEqual(sorted(report["equivalent_pairs"]), [[0, 2], [1, 2]])
        self.assertEqual(report["statistics"]["adopted_patch_candidates"], [0, 2])

    def test_three_distinct_components_required(self):
        paper, opening = open_window()
        paper[18:22, 12:16] = False       # erase one island
        frame = frame_from_masks(paper, opening)
        with self.assertRaises(ValueError):
            patch_plan(frame, open_options())


class RecheckTests(unittest.TestCase):
    def _plan(self, geometry="open"):
        builder = open_window if geometry == "open" else wall_window
        options = open_options() if geometry == "open" else wall_options()
        paper, opening = builder()
        source = frame_from_masks(paper, opening)
        report, arrays = patch_plan(source, options)
        self.assertTrue(report["decision"]["usable"])
        return source, report, arrays

    def test_verified_when_current_photo_confirms_route(self):
        source, plan, planned = self._plan("open")
        current = frame_from_masks(planned["paper"], planned["opening"])
        report, arrays = aperture_evidence_recheck(
            current, source, {"stencil_finding": plan["guidance"], "gauge_side": 5})
        self.assertEqual(report["decision"]["status"], "verified")
        self.assertEqual(report["statistics"]["confirmed_open_pixels"],
                         report["statistics"]["saved_planned_open_pixels"])
        self.assertTrue(arrays["path"].any())

    def test_pending_when_route_needs_unmeasured_saved_pixels(self):
        source, plan, planned = self._plan("wall")
        valid = np.ones((H, W), dtype=bool)
        valid[20, 20] = False             # the only wall gap is unmeasured
        current = frame_from_masks(planned["paper"], planned["opening"], valid)
        report, _ = aperture_evidence_recheck(
            current, source, {"stencil_finding": plan["guidance"], "gauge_side": 1})
        self.assertEqual(report["decision"]["status"], "evidence_pending")
        self.assertIn([20, 20], report["pending_route_missing_samples"])
        self.assertGreater(report["statistics"]["unmeasured_window_pixels"], 0)

    def test_cannot_verify_when_saved_opening_is_physically_blocked(self):
        source, plan, planned = self._plan("wall")
        blocked = planned["paper"].copy()
        blocked_opening = planned["opening"].copy()
        blocked[20, 20] = True
        blocked_opening[20, 20] = False
        current = frame_from_masks(blocked, blocked_opening)
        report, _ = aperture_evidence_recheck(
            current, source, {"stencil_finding": plan["guidance"], "gauge_side": 1})
        self.assertEqual(report["decision"]["status"], "cannot_verify")
        self.assertGreaterEqual(report["statistics"]["saved_open_blocked_pixels"], 1)

    def test_new_hole_is_counted_but_never_extends_saved_channel(self):
        source, plan, planned = self._plan("wall")
        new_paper = planned["paper"].copy()
        new_opening = planned["opening"].copy()
        y, x = 20, 8                     # a planned paper cell on the left wall
        new_paper[y, x] = False
        new_opening[y, x] = True
        current = frame_from_masks(new_paper, new_opening)
        report, arrays = aperture_evidence_recheck(
            current, source, {"stencil_finding": plan["guidance"], "gauge_side": 1})
        self.assertGreaterEqual(report["statistics"]["newly_opened_pixels"], 1)
        self.assertTrue(arrays["new_opening"][y, x])
        self.assertFalse(arrays["opening"][y, x])

    def test_rejects_other_gauge_widths(self):
        source, plan, _ = self._plan("open")
        current = frame_from_masks(np.zeros((H, W), bool), np.ones((H, W), bool))
        with self.assertRaises(ValueError):
            aperture_evidence_recheck(current, source,
                                      {"stencil_finding": plan["guidance"], "gauge_side": 7})

    def test_rejects_non_plan_guidance(self):
        source, plan, _ = self._plan("open")
        current = frame_from_masks(np.zeros((H, W), bool), np.ones((H, W), bool))
        bad = dict(plan["guidance"])
        bad["kind"] = "other"
        with self.assertRaises(ValueError):
            aperture_evidence_recheck(current, source, {"stencil_finding": bad, "gauge_side": 1})

    def test_legacy_window_counts_are_retained(self):
        source, plan, _ = self._plan("open")
        self.assertEqual(plan["statistics"]["window_pixels"],
                         plan["guidance"]["window_pixels"])
        self.assertEqual(plan["statistics"]["observed_pixels"],
                         plan["guidance"]["observed_pixels"])


if __name__ == "__main__":
    unittest.main()

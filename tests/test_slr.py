import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from slr import extract_features, load_model


class SignFeatureTests(unittest.TestCase):
    def test_extract_features_returns_normalized_landmarks_and_distances(self):
        points = [
            SimpleNamespace(x=index / 20, y=(20 - index) / 20, z=index / 100)
            for index in range(21)
        ]
        features = extract_features(SimpleNamespace(landmark=points))

        self.assertEqual(len(features), 69)
        self.assertEqual(features[:3], [0.0, 1.0, 0.0])
        self.assertEqual(features[60:63], [1.0, 0.0, 1.0])
        self.assertAlmostEqual(
            features[63],
            math.sqrt((points[4].x - points[8].x) ** 2
                      + (points[4].y - points[8].y) ** 2
                      + (points[4].z - points[8].z) ** 2),
        )

    def test_load_model_reports_missing_artifact_with_training_hint(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing_path = Path(temp_dir) / "missing.pkl"
            with self.assertRaisesRegex(FileNotFoundError, "Train it with"):
                load_model(missing_path)


if __name__ == "__main__":
    unittest.main()

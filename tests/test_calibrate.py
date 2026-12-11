import joblib
import numpy as np

from credit_default import calibrate


def test_saved_platt_calibrator_round_trips(tmp_path):
    y_true = np.array([0, 0, 1, 1, 0, 1])
    scores = np.array([0.05, 0.2, 0.7, 0.9, 0.3, 0.8])
    artifact = {
        "method": "platt",
        "estimator": calibrate._fit_calibrator("platt", y_true, scores),
    }

    path = tmp_path / "calibrator.joblib"
    joblib.dump(artifact, path)
    loaded = joblib.load(path)

    np.testing.assert_allclose(
        calibrate.apply_calibrator(loaded, scores),
        calibrate.apply_calibrator(artifact, scores),
    )

from src.data_pipeline import generate_synthetic_telemetry, load_and_engineer_features


def test_feature_engineering(tmp_path):
    raw_file = tmp_path / "raw.csv"
    out_file = tmp_path / "processed.csv"

    generate_synthetic_telemetry(str(raw_file), n_samples=200, seed=42)
    df = load_and_engineer_features(str(raw_file), str(out_file))

    assert len(df) == 200
    assert "revenue_per_seat" in df.columns
    assert "engagement_velocity" in df.columns
    assert "support_friction_index" in df.columns
    assert df.isna().sum().sum() == 0

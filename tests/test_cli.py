from time_series_lab.cli import main


def test_cli_demo(capsys):
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "seasonal strength" in out
    assert "HoltWinters" in out


def test_cli_benchmark_small(capsys):
    assert main(["benchmark", "--horizon", "6", "--origins", "2"]) == 0
    out = capsys.readouterr().out
    assert "trend+seasonal" in out
    assert "intermittent" in out
    assert "| Model |" in out


def test_cli_forecast_csv(tmp_path, capsys):
    csv_file = tmp_path / "series.csv"
    lines = ["date,value"] + [f"2024-{i % 12 + 1:02d},{50 + i}"
                              for i in range(48)]
    csv_file.write_text("\n".join(lines))
    assert main(["forecast", str(csv_file), "--horizon", "3"]) == 0
    out = capsys.readouterr().out
    assert "step,forecast,lower90,upper90" in out
    assert len(out.strip().splitlines()) == 4

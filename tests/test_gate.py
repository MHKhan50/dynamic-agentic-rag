from dynamic_rag.gate import Gate, main

TIME = ["who is the current president of {}", "what is the latest population of {}", "who won the most recent {} cup",
        "who is the coach of {} now"]
STATIC = ["what is the capital of {}", "who wrote the anthem of {}", "when was {} founded", "what language is spoken in {}"]
PLACES = ["france", "peru", "kenya", "japan", "chile", "egypt", "spain", "nepal", "ghana", "italy"]


def rows(templates, y):
    return [{"q": t.format(p), "y": y} for t in templates for p in PLACES]


def gate(fa=0.2):
    data = rows(TIME, True) + rows(STATIC, False)
    return Gate.fit(data, data, fa)


def test_flags_time_dependent_and_passes_static():
    g = gate()
    assert g.needs_refresh("who is the current president of brazil")
    assert not g.needs_refresh("what is the capital of brazil")


def test_threshold_follows_false_alarm_setting():
    assert gate(0.05).threshold >= gate(0.5).threshold


def test_save_load_and_cli(tmp_path, capsys):
    p = tmp_path / "g.joblib"
    gate().save(str(p))
    out = main(["check", "--model", str(p), "who is the current president of chile", "when was chile founded"])
    assert [r for _, r in out] == [True, False]
    assert "REFRESH" in capsys.readouterr().out

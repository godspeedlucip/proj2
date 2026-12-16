import pytest

from repro.evidence import paper, verify


def test_paper_boundary():
    w, l = paper("wang"), paper("li")
    assert verify("wang") and verify("li")
    cfg = w["reported"]["image_diffusion"]
    assert (cfg["time_steps"], cfg["training_as_printed"]) == (100, "120 iterations")
    assert cfg["noise_level_as_printed"] == "10⁻⁴"
    assert w["reported"]["mc_os_sart"]["decrement_as_printed"] == "10e-2"
    assert w["unspecified_or_ambiguous"]["noise_schedule"] is None
    assert l["reported"]["inference"]["reported_sampling_steps"] == 20
    assert l["unspecified_or_ambiguous"]["diffusion_training_T"] is None
    with pytest.raises(KeyError):
        paper("unknown")


def test_hash_mismatch_and_missing_file(monkeypatch):
    import repro.evidence as evidence

    entry = paper("wang")
    entry["file"] = paper("li")["file"]
    monkeypatch.setattr(evidence, "paper", lambda key: entry)
    assert verify("wang") is False
    entry["file"] = "ref/missing-version.pdf"
    assert verify("wang") is False

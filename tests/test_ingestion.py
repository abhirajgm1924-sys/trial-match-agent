import zipfile
from pathlib import Path

import pytest

from trialmatch.corpus import age_to_years, iter_trial_xml, parse_trial_xml
from trialmatch.criteria import clean_text, split_criteria

FIXTURES = Path(__file__).parent / "fixtures"
XML = (FIXTURES / "NCT00000102.xml").read_bytes()


# ---------- corpus.py ----------


@pytest.mark.parametrize(
    ("value", "years"),
    [("18 Years", 18.0), ("6 Months", 0.5), ("N/A", None), ("", None), (None, None)],
)
def test_age_to_years(value, years):
    assert age_to_years(value) == years


def test_parse_trial_xml_keeps_fields_ir_datasets_drops():
    trial = parse_trial_xml(XML)
    assert trial["nct_id"] == "NCT00000102"
    assert trial["conditions"] == ["Adrenal Hyperplasia, Congenital", "Hypertension"]
    assert trial["gender"] == "All"
    assert (trial["min_age_years"], trial["max_age_years"]) == (14.0, 35.0)
    assert trial["interventions"] == ["Nifedipine"]
    assert "Inclusion Criteria:" in trial["criteria_raw"]
    assert "\n" in trial["criteria_raw"]  # line structure kept for splitting


def test_iter_trial_xml_filters_wanted_ids(tmp_path):
    zip_path = tmp_path / "part.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("NCT0000xxxx/NCT00000102.xml", XML)
        archive.writestr("NCT0000xxxx/NCT00000999.xml", XML)
        archive.writestr("readme.txt", "not a trial")
    assert len(list(iter_trial_xml([zip_path], wanted={"NCT00000102"}))) == 1
    assert len(list(iter_trial_xml([zip_path], wanted=None))) == 2


# ---------- criteria.py ----------


def test_clean_text_removes_markdown_escapes():
    assert clean_text("Age \\> 18   years\n  HbA1c \\< 7%") == "Age > 18 years\nHbA1c < 7%"


def test_split_criteria_from_real_xml():
    items, structure = split_criteria(parse_trial_xml(XML)["criteria_raw"])
    assert structure == "both"
    assert [(i.kind, i.text) for i in items] == [
        ("inclusion", "Age 14 to 35 years"),
        (
            "inclusion",
            "Diagnosis of congenital adrenal hyperplasia with HbA1c < 7% and "
            "blood pressure within normal range",
        ),  # wrapped line joined, '\<' unescaped
        ("exclusion", "Pregnancy"),
    ]


def test_split_criteria_handles_odd_headers_and_numbering():
    raw = (
        "Inclusion Criteria :\n\n1. Age ≥18 years.\n2. Type 2 diabetes\n\n"
        "Exclusion Criteria:\n* Heart failure\n* eGFR \\< 30"
    )
    items, structure = split_criteria(raw)
    assert structure == "both"
    assert [i.kind for i in items] == ["inclusion", "inclusion", "exclusion", "exclusion"]
    assert items[-1].text == "eGFR < 30"


def test_split_criteria_inline_header_text():
    items, _ = split_criteria("Inclusion criteria: adults with asthma\nExclusion criteria: smokers")
    assert [(i.kind, i.text) for i in items] == [
        ("inclusion", "adults with asthma"),
        ("exclusion", "smokers"),
    ]


def test_split_criteria_nci_subheadings_become_context():
    raw = (
        "DISEASE CHARACTERISTICS:\n- Stage IV melanoma\n\n"
        "PATIENT CHARACTERISTICS:\n- Age: 18 and over"
    )
    items, structure = split_criteria(raw)
    assert structure == "unstructured"
    assert [(i.context, i.text) for i in items] == [
        ("DISEASE CHARACTERISTICS", "Stage IV melanoma"),
        ("PATIENT CHARACTERISTICS", "Age: 18 and over"),
    ]


def test_split_criteria_empty():
    assert split_criteria("   \n ") == ([], "empty")

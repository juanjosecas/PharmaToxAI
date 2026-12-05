import pytest

from pharmatoxai.data_io import load_data, load_csv_tsv


PUBCHEM_CSV = """PUBCHEM_RESULT_TAG,PUBCHEM_CID,Activity
RESULT_TYPE,,FLOAT
RESULT_DESCR,,"Description, including a comma"
RESULT_UNIT,,mg/kg-bw/day
1,1981,3
2,54676537,0.2
"""


def _write_csv(path, contents):
    path.write_text(contents, encoding="utf-8")
    return path


def test_load_data_drops_pubchem_metadata_rows_and_warns(tmp_path):
    path = _write_csv(tmp_path / "pubchem.csv", PUBCHEM_CSV)

    with pytest.warns(UserWarning, match="3 PubChem metadata rows"):
        df = load_data(str(path))

    assert df["PUBCHEM_RESULT_TAG"].tolist() == ["1", "2"]
    assert df["PUBCHEM_CID"].tolist() == [1981, 54676537]


def test_load_csv_tsv_can_keep_pubchem_metadata_rows(tmp_path):
    path = _write_csv(tmp_path / "pubchem.csv", PUBCHEM_CSV)

    df = load_csv_tsv(str(path), pubchem_metadata="keep")

    assert len(df) == 5
    assert df["PUBCHEM_RESULT_TAG"].iloc[0] == "RESULT_TYPE"


def test_non_pubchem_csv_result_tags_are_not_filtered(tmp_path):
    path = _write_csv(
        tmp_path / "ordinary.csv",
        "Record,Value\nRESULT_TYPE,metadata\n1,data\n",
    )

    df = load_data(str(path))

    assert df["Record"].tolist() == ["RESULT_TYPE", "1"]


def test_pubchem_metadata_detection_uses_tag_column_when_reordered(tmp_path):
    path = _write_csv(
        tmp_path / "reordered.csv",
        "PUBCHEM_CID,PUBCHEM_RESULT_TAG\n,RESULT_TYPE\n1981,1\n",
    )

    with pytest.warns(UserWarning, match="1 PubChem metadata row"):
        df = load_data(str(path))

    assert df["PUBCHEM_CID"].tolist() == [1981]

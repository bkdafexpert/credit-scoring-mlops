import numpy as np
import pandas as pd
import pytest

from credit_scoring.features import clean_column_names, drop_uninformative, one_hot_encoder


def test_one_hot_encoder_renvoie_les_nouvelles_colonnes():
    df = pd.DataFrame({"SK_ID_CURR": [1, 2, 3], "STATUS": ["A", "B", None]})
    encoded, new_cols = one_hot_encoder(df, nan_as_category=True)
    assert set(new_cols) == {"STATUS_A", "STATUS_B", "STATUS_nan"}
    assert encoded["STATUS_nan"].tolist() == [0, 0, 1]
    assert "STATUS" not in encoded.columns


def test_clean_column_names_retire_les_caracteres_speciaux():
    df = pd.DataFrame(columns=["NAME_TYPE_SUITE_Spouse, partner", "A/B (c)", "OK_1"])
    assert list(clean_column_names(df).columns) == ["NAME_TYPE_SUITE_Spouse_partner", "A_B_c", "OK_1"]


def test_clean_column_names_refuse_les_doublons():
    with pytest.raises(ValueError):
        clean_column_names(pd.DataFrame(columns=["A B", "A,B"]))


def test_drop_uninformative_garde_id_et_cible():
    df = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3, 4],
            "TARGET": [0, 0, 0, 0],
            "utile": [1.0, 2.0, 3.0, 4.0],
            "constante": [5, 5, 5, 5],
            "vide": [np.nan, np.nan, np.nan, 1.0],
        }
    )
    out = drop_uninformative(df, max_missing=0.5)
    assert list(out.columns) == ["SK_ID_CURR", "TARGET", "utile"]

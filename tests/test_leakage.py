"""QA anti-fuga de datos: todo lo que se aprende se aprende SOLO con Train."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from tpi.config import COLS_MED, FEATS_BIN, FEATS_CAT, FEATS_NUM, FORBIDDEN_PREDICTORS, PCA_VARS
from tpi.data import armar_X, load_data, medianas, preparar, split_train_test


def test_particion_estratificada_y_sin_solapamiento():
    df = load_data()
    train, test = split_train_test(df)
    assert len(train) + len(test) == len(df)
    assert set(train.index).isdisjoint(test.index)
    assert abs(train.hta.mean() - test.hta.mean()) < 0.005
    assert abs(len(test) / len(df) - 0.2) < 0.001


def test_particion_reproducible():
    a, _ = split_train_test(load_data())
    b, _ = split_train_test(load_data())
    assert list(a.index) == list(b.index)


def test_medianas_son_de_train_no_de_toda_la_base():
    df = load_data()
    train, _ = split_train_test(df)
    med = medianas(train)
    assert np.allclose(med.values, train[COLS_MED].median().values)
    # y no coinciden exactamente con las de toda la base (si no, el control no distinguiría nada)
    assert not np.allclose(med.values, df[COLS_MED].median().values, atol=1e-12)


def test_preparar_no_deja_faltantes_en_numericas():
    df = load_data()
    train, test = split_train_test(df)
    t = preparar(test, medianas(train))
    assert not t[COLS_MED].isna().any().any()


def test_escalador_y_pca_se_ajustan_con_train():
    df = load_data()
    train, test = split_train_test(df)
    imp = SimpleImputer(strategy="median").fit(train[PCA_VARS])
    sc = StandardScaler().fit(imp.transform(train[PCA_VARS]))
    assert np.allclose(sc.mean_, imp.transform(train[PCA_VARS]).mean(axis=0))
    assert not np.allclose(sc.mean_, imp.transform(df[PCA_VARS]).mean(axis=0), atol=1e-12)
    pca = PCA().fit(sc.transform(imp.transform(train[PCA_VARS])))
    z = pca.transform(sc.transform(imp.transform(test[PCA_VARS])))
    assert z.shape == (len(test), len(PCA_VARS))


def test_predictores_no_incluyen_el_resultado_ni_lo_que_depende_de_el():
    usados = set(FEATS_NUM) | set(FEATS_BIN) | set(FEATS_CAT)
    assert usados.isdisjoint(FORBIDDEN_PREDICTORS)
    df = load_data()
    X = armar_X(df)
    assert set(X.columns).isdisjoint(FORBIDDEN_PREDICTORS)
    assert X.shape == (len(df), len(usados))

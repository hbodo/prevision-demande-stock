""" Chargement de données """
import pathlib

import pandas as pd
import numpy as np

RACINE = pathlib.Path(__file__).parents[1]
DOSSIER_BRUT = RACINE / "data" / "raw"


def load(dossier = None, mag = None, prod = None) :
    """ Charge la base
    Retourne (X,y) :
        X        Dataframe pandas
        y        Serie pandas
        ts       Serie pandas avec les dates
    """

    # si un dossier est précisé
    dossier = DOSSIER_BRUT if dossier is None else pathlib.Path(dossier) 

    # chargement des données
    data = pd.read_csv(dossier / "train.csv")
    X = data.iloc[:,[0,1,2]]
    y = data.iloc[:,3]
    ts = X.iloc[:,0]
    ts = pd.to_datetime(ts)
    if mag is None and prod is None :
        return X,y, ts
    else :
        masque = (X.item==prod) & (X.store == mag)
        X = X[masque]
        y = y[masque]
        ts = ts[masque]
        
        return X,y,ts

def split(X,y,ts,seuil) :
    est_train = ts < seuil
    ts_train = ts[est_train ]
    X_train = X[est_train]
    y_train = y[est_train]
    ts_test = ts[~est_train]
    X_test = X[~est_train]
    y_test = y[~est_train]

    if len(X_test) + len(X_train) != len(X) :
        raise ValueError("Problème de split")

    return X_train, X_test, y_train, y_test, ts_train, ts_test 


def split_date(X) :

    origine = pd.Timestamp("2013-01-01")

    X["date"] = pd.to_datetime(X["date"])
    X=  X.assign(jour=X["date"].dt.day_of_week)
    X=  X.assign(jour_annee=X["date"].dt.day_of_year)
    X["cpt_jour"] =(X["date"] -  origine).dt.days
    X = X.drop("date", axis = 1)
    return X


def ajout_sin_cos(X) :
    X_copy = X.copy()
    X_copy["sin_an"] = np.sin(2 * np.pi * X_copy["jour_annee"] / 365.25)
    X_copy["cos_an"] = np.cos(2 * np.pi * X_copy["jour_annee"] / 365.25)
    X_copy = X_copy.drop("jour_annee", axis=1)
    return X_copy

def ajout_14jretard(X,y) :
    X_retard = X.copy()
    X_retard["retard_14"] = y.shift(14)
    return X_retard
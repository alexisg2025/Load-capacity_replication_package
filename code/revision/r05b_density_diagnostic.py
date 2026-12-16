"""Diagnostico previo de la densidad de poblacion como control (F-CTRL, ampliacion).

La densidad de WDI (EN.POP.DNST) es la poblacion a mitad de anio dividida por la
superficie terrestre. Con superficie aproximadamente constante, ln(densidad)
coincide con ln P salvo una constante. El diagnostico usa ln P de NEFBA como
aproximacion y reporta, por economia, en 1961-2023:
  acf1_dlnP   autocorrelacion de primer orden de la primera diferencia de ln P
  R2_lnP_t    R2 de ln P sobre constante y tendencia lineal
  cond_A      numero de condicion (regresores estandarizados) de A
  cond_A_lnP  idem, con ln P anadido a A
Uso: python r05b_density_diagnostic.py <components_extract.csv> <salida.csv>
"""
import sys
import numpy as np
import pandas as pd


def cond(X):
    s = X.std(0)
    Z = (X - X.mean(0)) / np.where(s > 0, s, 1.0)
    Z[:, 0] = 1.0
    return float(np.linalg.cond(Z))


def main(src, out):
    d = pd.read_csv(src)
    d = d[(d.anio >= 1961) & (d.anio <= 2023)].dropna(subset=["nefba_pop_miles", "ln_y_ppa2021"])
    rows = []
    for iso, g in d.groupby("iso3"):
        g = g.sort_values("anio")
        lp = np.log(g.nefba_pop_miles.to_numpy())
        t = g.anio.to_numpy() - 1960.0
        x = g.ln_y_ppa2021.to_numpy()
        z = g.v2x_pubcorr.to_numpy()
        dl = np.diff(lp)
        T1 = np.column_stack([np.ones_like(t), t])
        e = lp - T1 @ np.linalg.lstsq(T1, lp, rcond=None)[0]
        XA = np.column_stack([np.ones_like(t), t, x, x ** 2, z])
        rows.append(dict(
            iso3=iso, T=len(g),
            acf1_dlnP=float(np.corrcoef(dl[:-1], dl[1:])[0, 1]),
            R2_lnP_t=float(1 - e.var() / lp.var()),
            cond_A=cond(XA),
            cond_A_lnP=cond(np.column_stack([XA, lp])),
        ))
    r = pd.DataFrame(rows)
    r.round(4).to_csv(out, index=False)
    print(r.describe().round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

"""Genera registros LAS sintéticos y topes reproducibles."""
from pathlib import Path
import numpy as np
import pandas as pd


def generar(raiz=Path(__file__).resolve().parent, semilla=2026):
    rng = np.random.default_rng(semilla)
    carpeta = raiz / "entradas" / "las"
    carpeta.mkdir(parents=True, exist_ok=True)
    topes = []
    # GR, NPHI, RHOB, log10(RD): respuestas sintéticas con solapamiento.
    centros = np.array([[32, .11, 2.18, 1.5], [58, .19, 2.30, 1.1],
                        [94, .31, 2.43, .65], [43, .24, 2.22, 1.9]])
    for w in range(6):
        nombre = f"SINT-{w+1:02d}"
        n = 720
        z = 3000 + 110*w + np.arange(n)*.5
        facies = []
        anterior = -1
        while len(facies) < n:
            anterior = int(rng.choice([k for k in range(4) if k != anterior]))
            facies.extend([anterior] * int(rng.integers(35, 120)))
        centro = pd.DataFrame(centros[facies[:n]]).rolling(5, center=True, min_periods=1).mean().to_numpy()
        ruido = rng.normal(size=(n, 4))
        for i in range(1, n):
            ruido[i] = .65*ruido[i-1] + np.sqrt(1-.65**2)*ruido[i]
        valores = centro + ruido*np.array([5, .016, .035, .12])
        gr, nphi, rhob, logrd = valores.T
        rd = 10**logrd
        vsh = np.clip((gr-30)/(110-30), 0, 1)
        phid = (2.65-rhob)/(2.65-1.0)
        phit = np.sqrt((phid**2+nphi**2)/2)
        phie = np.clip(phit-vsh*.25, 0, .5)
        sw = np.clip(np.sqrt(0.08 / (np.maximum(phie, .01)**2 * rd)), 0, 1)
        perm = np.maximum(0.003, 1000 * phie**3 / np.maximum(sw, .05)**2)
        bit = np.full(n, 8.5)
        cal = bit + np.maximum(0, rng.normal(.35, .23, n))
        inicio = int(rng.integers(80, n-40))
        cal[inicio:inicio+18] += rng.uniform(1.5, 3, 18)
        datos = pd.DataFrame(dict(DEPT=z, GR=gr, NPHI=nphi, RHOB=rhob, RD=rd,
                                  BITSIZE=bit, CALIPER=cal, VSHALE=vsh,
                                  PHIE=phie, SW=sw, PERM=perm))
        for col in ["GR", "NPHI", "RHOB", "RD"]:
            for longitud in (5, 16):
                pos = int(rng.integers(15, n-longitud-15))
                datos.loc[pos:pos+longitud-1, col] = -999.25
        unidades = ["FT", "API", "V/V", "G/CC", "OHM.M", "IN", "IN", "V/V", "V/V", "V/V", "MD"]
        cab = ["~Version", "VERS. 2.0", "WRAP. NO", "~Well", f"WELL. {nombre}",
               "NULL. -999.25", "~Curve"]
        cab += [f"{c}.{u} : {c}" for c, u in zip(datos.columns, unidades)]
        with (carpeta / f"{nombre}.las").open("w", encoding="utf-8") as f:
            f.write("\n".join(cab) + "\n~ASCII\n")
            np.savetxt(f, datos.to_numpy(), fmt="%.5f")
        for j in range(3):
            topes.append([nombre, f"Unidad {j+1}", z[0]+120*j, z[0]+120*(j+1)])
    pd.DataFrame(topes, columns=["WELL", "FORMATION", "TOP_FT", "BASE_FT"]).to_excel(
        raiz / "entradas" / "topes_pozos.xlsx", index=False)


if __name__ == "__main__":
    generar()

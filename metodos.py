"""Preparación compartida y algoritmos de electrofacies."""
from pathlib import Path
import numpy as np
import pandas as pd
import lasio
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from sklearn.preprocessing import (PowerTransformer, QuantileTransformer, StandardScaler,
                                   RobustScaler, MinMaxScaler)
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

CURVAS = ["GR", "NPHI", "RHOB", "RD"]
UNIDADES = {"GR":"API", "NPHI":"v/v", "RHOB":"g/cm³", "RD":"Ω·m",
            "VSHALE":"v/v", "PHIE":"v/v", "SW":"v/v", "PERM":"mD"}


def leer_registros(raiz=Path(".")):
    raiz = Path(raiz)
    archivos = sorted((raiz/"entradas"/"las").glob("*.las"))
    if not archivos:
        raise FileNotFoundError("No se encontraron registros LAS.")
    bloques = []
    for archivo in archivos:
        las = lasio.read(str(archivo))
        if las.curves[0].unit.upper().strip() not in {"FT","F","FEET","FOOT"}:
            raise ValueError(f"{archivo.name}: se requiere profundidad en pies.")
        d = las.df().reset_index()
        d = d.rename(columns={d.columns[0]:"DEPTH"})
        d["WELL"] = str(las.well.WELL.value).strip().upper()
        faltan = [c for c in CURVAS if c not in d.columns]
        if faltan:
            raise ValueError(f"{archivo.name} | {d['WELL'].iloc[0]}: faltan curvas {', '.join(faltan)}.")
        # Los límites y las figuras usan API, fracción, g/cm³ y ohm·m.
        unidades = {str(c.mnemonic).upper(): str(c.unit).strip().upper().replace(" ", "")
                    for c in las.curves}
        admitidas = {"GR": {"API", "GAPI"}, "NPHI": {"V/V", "DEC", "FRAC", "%", "PCT"},
                     "RHOB": {"G/CC", "G/CM3", "G/CM^3", "G/C3"},
                     "RD": {"OHM.M", "OHMM", "OHM-M", "OHM*M", "OHM·M", "ΩM"}}
        for curva in CURVAS:
            unidad = unidades.get(curva, "")
            if unidad not in admitidas[curva]:
                raise ValueError(f"{archivo.name}: revisar la unidad de {curva} ({unidad or 'sin unidad'}).")
        if unidades["NPHI"] in {"%", "PCT"}:
            d["NPHI"] = d["NPHI"] / 100
        bloques.append(d)
    datos = pd.concat(bloques, ignore_index=True).sort_values(["WELL","DEPTH"]).reset_index(drop=True)
    if datos.duplicated(["WELL","DEPTH"]).any():
        raise ValueError("Hay profundidades duplicadas por pozo.")
    pasos = datos.groupby("WELL").DEPTH.diff().dropna()
    if not np.isclose(pasos, .5, atol=1e-5).all():
        raise ValueError("Prepare los LAS a un paso uniforme de 0,5 ft.")
    topes = pd.read_excel(raiz/"entradas"/"topes_pozos.xlsx")
    datos["FORMATION"] = pd.Series(pd.NA, index=datos.index, dtype="string")
    for _, t in topes.iterrows():
        if t.BASE_FT <= t.TOP_FT:
            raise ValueError("Intervalo de formación inválido.")
        m = (datos.WELL == str(t.WELL).strip().upper()) & (datos.DEPTH >= t.TOP_FT) & (datos.DEPTH < t.BASE_FT)
        if datos.loc[m, "FORMATION"].notna().any():
            raise ValueError("Hay intervalos de formación solapados.")
        datos.loc[m, "FORMATION"] = t.FORMATION
    sin_formacion = datos["FORMATION"].isna()
    if sin_formacion.any():
        casos = datos.loc[sin_formacion, ["WELL", "DEPTH"]].head(8)
        detalle = "; ".join(f"{r.WELL} | {r.DEPTH:g} ft" for r in casos.itertuples())
        raise ValueError("Hay muestras sin formación asignada. Revisar los topes. Primeros casos: " + detalle)
    return datos


def interpolar_cortos(datos, curvas, limite_ft=5.0):
    """Solo huecos internos completos, por curva y pozo. No extrapola."""
    salida = datos.copy()
    for _, ids in salida.groupby("WELL", sort=False).groups.items():
        bloque = salida.loc[ids].copy()
        z = bloque.DEPTH.to_numpy()
        for col in curvas:
            y = bloque[col].to_numpy(dtype=float, copy=True)
            missing = np.isnan(y)
            cambios = np.diff(np.r_[False, missing, False].astype(int))
            for a, b in zip(np.where(cambios == 1)[0], np.where(cambios == -1)[0]):
                if a == 0 or b == len(y):
                    continue
                # Espesor del tramo ausente a paso de 0,5 ft.
                if (b-a)*.5 <= limite_ft:
                    y[a:b] = np.interp(z[a:b], [z[a-1], z[b]], [y[a-1], y[b]])
            salida.loc[ids, col] = y
    return salida


def preparar(datos, curvas, transformador="yeo_johnson", escalador="standard", log_rd=True):
    """Ajusta solo la combinación seleccionada y conserva las curvas originales."""
    faltan = set(curvas)-set(datos.columns)
    if faltan:
        raise ValueError(f"Faltan curvas: {sorted(faltan)}")
    d = datos[curvas].apply(pd.to_numeric, errors="coerce").replace([np.inf,-np.inf], np.nan)
    invalidos = d.isna()
    if log_rd and "RD" in curvas:
        invalidos["RD"] |= d["RD"].le(0)
    if invalidos.to_numpy().any():
        casos = []
        for idx in invalidos.index[invalidos.any(axis=1)][:8]:
            curvas_invalidas = ", ".join(invalidos.columns[invalidos.loc[idx]])
            casos.append(f"{datos.loc[idx, 'WELL']} | {datos.loc[idx, 'DEPTH']:g} ft | {curvas_invalidas}")
        raise ValueError("Preparar entrenamiento: hay datos ausentes, no finitos o RD no positiva "
                         "para log10. Corregir los intervalos antes de entrenar. "
                         "Primeros casos: " + "; ".join(casos))
    if log_rd and "RD" in curvas:
        d["RD"] = np.log10(d["RD"])
    if len(d) < 10:
        raise ValueError("No hay suficientes muestras para el entrenamiento.")
    x = d.to_numpy()
    if transformador == "yeo_johnson":
        x = PowerTransformer(method="yeo-johnson", standardize=False).fit_transform(x)
    elif transformador == "quantile":
        x = QuantileTransformer(n_quantiles=min(1000,len(x)), output_distribution="normal",
                                random_state=123).fit_transform(x)
    elif transformador == "log10":
        if (x <= 0).any():
            raise ValueError("Log10 requiere valores positivos.")
        x = np.log10(x)
    elif transformador != "none":
        raise ValueError("Transformador desconocido.")
    escaladores = {"standard":StandardScaler, "robust":RobustScaler, "minmax":MinMaxScaler}
    if escalador in escaladores:
        x = escaladores[escalador]().fit_transform(x)
    elif escalador != "none":
        raise ValueError("Escalador desconocido.")
    return pd.DataFrame(x, index=d.index, columns=curvas)


def evaluar(x, etiquetas, ruido=False):
    # En DBSCAN se calculan las métricas sobre los grupos, sin la etiqueta de ruido -1.
    etiquetas = np.asarray(etiquetas)
    mask = etiquetas != -1 if ruido else np.ones(len(etiquetas), dtype=bool)
    x, lab = np.asarray(x)[mask], etiquetas[mask]
    salida = {"Silhouette":np.nan, "Davies-Bouldin":np.nan, "Calinski-Harabasz":np.nan}
    if len(lab) < 3 or not 1 < len(np.unique(lab)) < len(lab):
        return salida
    try:
        salida["Silhouette"] = silhouette_score(x, lab, sample_size=min(2000,len(lab)), random_state=123)
    except ValueError:
        pass
    salida["Davies-Bouldin"] = davies_bouldin_score(x, lab)
    salida["Calinski-Harabasz"] = calinski_harabasz_score(x, lab)
    return salida


def codo(x, ks=range(1, 9)):
    return [KMeans(n_clusters=k, n_init=20, random_state=123).fit(x).inertia_ for k in ks]


def kmeans(x, k=5, semilla=123):
    return KMeans(n_clusters=k, n_init=20, init="k-means++", random_state=semilla).fit_predict(x)


def dbscan(x, eps=.45, min_samples=100):
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(x)


def bic(x, ks=range(2, 9)):
    return [GaussianMixture(n_components=k, covariance_type="full", random_state=123).fit(x).bic(x) for k in ks]


def gmm(x, k=5, semilla=123):
    return GaussianMixture(n_components=k, covariance_type="full", init_params="k-means++",
                           random_state=semilla).fit_predict(x)


def som(x, size=12, iteraciones=15000, k=5, semilla=123):
    """SOM rectangular con vecindad gaussiana y K-Means sobre sus pesos."""
    x = np.asarray(x)
    rng = np.random.default_rng(semilla)
    grid = np.stack(np.meshgrid(np.arange(size), np.arange(size), indexing="ij"), axis=-1).reshape(-1,2)
    pca = PCA(n_components=2).fit(x)
    w = pca.mean_ + ((2*grid/(size-1)-1)*np.sqrt(pca.explained_variance_)) @ pca.components_
    for t in range(iteraciones):
        sample = x[rng.integers(len(x))]
        winner = np.argmin(((w-sample)**2).sum(axis=1))
        rate = .5*np.exp(-3*t/iteraciones)
        sigma = max(.6, size/4*np.exp(-3*t/iteraciones))
        h = np.exp(-((grid-grid[winner])**2).sum(axis=1)/(2*sigma**2))
        w += rate*h[:,None]*(sample-w)
    winners, errors, topo = [], [], []
    for start in range(0,len(x),256):
        chunk = x[start:start+256]
        d = np.maximum((chunk**2).sum(1)[:,None]+(w**2).sum(1)[None,:]-2*chunk@w.T, 0)
        nearest = np.argsort(d,axis=1)[:,:2]
        winners.extend(nearest[:,0])
        errors.extend(np.sqrt(d[np.arange(len(chunk)), nearest[:,0]]))
        topo.extend((np.max(abs(grid[nearest[:,0]]-grid[nearest[:,1]]),axis=1)>1).astype(float))
    neuron_groups = kmeans(w, k, semilla)
    u = np.zeros((size,size))
    weights = w.reshape(size,size,-1)
    for i in range(size):
        for j in range(size):
            vecinos = [weights[a,b] for a,b in [(i-1,j),(i+1,j),(i,j-1),(i,j+1)]
                       if 0 <= a < size and 0 <= b < size]
            u[i,j] = np.linalg.norm(np.array(vecinos)-weights[i,j],axis=1).mean()
    return neuron_groups[np.array(winners)], u, float(np.mean(errors)), float(np.mean(topo))



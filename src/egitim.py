"""Sinir ağlarının tam yığın (full-batch) eğitimi: her adımda tüm eğitim düğümleri birlikte.

Elliptic'te kenarlar yalnız aynı zaman adımındaki işlemleri bağlar, bu yüzden bir eğitim düğümünün temsili
yalnız eğitim dönemindeki komşulardan gelir; test bilgisi sızmaz. Etiketsiz düğümler mesaj iletiminde
kullanılır ama kayba girmez (yarı denetimli öğrenme). Hız için ileri besleme, hedef düğümlerin komşuluk alt
grafında yapılır; hedeflerin çıktısı tüm grafla birebir aynıdır.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch_geometric.utils import k_hop_subgraph, subgraph, to_undirected

from .kayiplar import dengeli_ornek, kayip_olustur
from .modeller import MODELLER

CIHAZ = torch.device(os.environ.get("CIHAZ", "cpu"))  # Apple GPU için CIHAZ=mps


@dataclass
class Ayar:
    gizli: int = 64
    derinlik: int = 2
    dropout: float = 0.3
    lr: float = 0.01
    agirlik_curume: float = 5e-4
    en_cok_epok: int = 500
    sabir: int = 50        # doğrulama PR-AUC'si bu kadar epok iyileşmezse dur
    deg_sikligi: int = 5   # kaç epokta bir doğrulama
    erken_durdurma: bool = True  # False: tam en_cok_epok epok eğitilir, son ağırlıklar kullanılır


@dataclass
class Sonuc:
    olasilik: np.ndarray   # tüm düğümler için P(yasa dışı)
    gomme: np.ndarray | None
    en_iyi_epok: int
    sure: float
    model: torch.nn.Module


def tohumla(tohum: int) -> None:
    torch.manual_seed(tohum)
    np.random.seed(tohum)


def alt_graf(idx: torch.Tensor, kenar: torch.Tensor, n: int, derinlik: int):
    """Hedef düğümlerin çıktısını tam grafla birebir aynı hesaplamaya yetecek en küçük alt graf.

    L katmanlı bir GNN'de hedefin çıktısı L adım komşuluğa bağlıdır; GCN'nin derece normalizasyonu için
    L. adımdaki düğümlerin derecesi de doğru olmalı, bu yüzden L+1 adım alınır. Komşuluk iki yönde de
    aranır (yönlü modeller hem gelen hem giden akışa bakar), alt grafa ise verilen kenarlar aynen alınır.
    Kenarsız modelde (MLP) alt graf hedef düğümlerin kendisidir. Döndürülenler: alt düğüm kümesi, yeniden
    numaralanmış kenarlar, hedeflerin alt kümedeki konumları.
    """
    if kenar.numel() == 0:
        return idx, kenar, torch.arange(len(idx))
    alt, _, konum, _ = k_hop_subgraph(idx, derinlik + 1, to_undirected(kenar, num_nodes=n), num_nodes=n)
    alt_kenar, _ = subgraph(alt, kenar, relabel_nodes=True, num_nodes=n)
    return alt, alt_kenar, konum


def egit(model_adi: str, x: torch.Tensor, kenar: torch.Tensor, y: np.ndarray, egitim: np.ndarray,
         dogrulama: np.ndarray | None, strateji: str, tohum: int, ayar: Ayar | None = None,
         alfa: float = 0.5, gamma: float = 2.0, gomme_al: bool = False) -> Sonuc:
    ayar = ayar or Ayar()
    tohumla(tohum)
    model = MODELLER[model_adi](x.shape[1], ayar.gizli, ayar.derinlik, ayar.dropout).to(CIHAZ)
    opt = torch.optim.Adam(model.parameters(), lr=ayar.lr, weight_decay=ayar.agirlik_curume)

    # Eğitim ve doğrulama yalnız ilgili düğümlerin komşuluk alt grafında yürür (tüm graf 8 kat büyük)
    n = x.shape[0]
    alt_e, kenar_e, konum_e = alt_graf(torch.from_numpy(np.flatnonzero(egitim)), kenar, n, ayar.derinlik)
    x_e, kenar_e, konum_e = x[alt_e].to(CIHAZ), kenar_e.to(CIHAZ), konum_e.to(CIHAZ)
    if ayar.erken_durdurma:
        alt_d, kenar_d, konum_d = alt_graf(torch.from_numpy(np.flatnonzero(dogrulama)), kenar, n, ayar.derinlik)
        x_d, kenar_d, konum_d = x[alt_d].to(CIHAZ), kenar_d.to(CIHAZ), konum_d.to(CIHAZ)
        y_dog = y[dogrulama]

    y_egitim = torch.from_numpy(y[egitim]).float()
    kayip_fn = kayip_olustur(strateji, y_egitim, alfa, gamma).to(CIHAZ)
    uretec = torch.Generator().manual_seed(tohum)
    y_egitim_c = y_egitim.to(CIHAZ)

    en_iyi, en_iyi_epok, en_iyi_durum = -1.0, 0, None
    bas = time.perf_counter()
    for epok in range(1, ayar.en_cok_epok + 1):
        model.train()
        opt.zero_grad()
        logit = model(x_e, kenar_e)[konum_e]
        if strateji == "ornekleme":
            secim = dengeli_ornek(y_egitim, uretec).to(CIHAZ)
            kayip = kayip_fn(logit[secim], y_egitim_c[secim])
        else:
            kayip = kayip_fn(logit, y_egitim_c)
        kayip.backward()
        opt.step()

        if ayar.erken_durdurma and epok % ayar.deg_sikligi == 0:
            model.eval()
            with torch.no_grad():
                p = torch.sigmoid(model(x_d, kenar_d)[konum_d]).cpu().numpy()
            ap = average_precision_score(y_dog, p)
            if ap > en_iyi:
                en_iyi, en_iyi_epok = ap, epok
                en_iyi_durum = {k: v.clone() for k, v in model.state_dict().items()}
            elif epok - en_iyi_epok >= ayar.sabir:
                break

    if ayar.erken_durdurma:
        model.load_state_dict(en_iyi_durum)
    else:
        en_iyi_epok = ayar.en_cok_epok
    model.eval()
    with torch.no_grad():
        x_t, kenar_t = x.to(CIHAZ), kenar.to(CIHAZ)
        olasilik = torch.sigmoid(model(x_t, kenar_t)).cpu().numpy()
        gomme = model.gomme(x_t, kenar_t).cpu().numpy() if gomme_al else None
    return Sonuc(olasilik, gomme, en_iyi_epok, time.perf_counter() - bas, model)

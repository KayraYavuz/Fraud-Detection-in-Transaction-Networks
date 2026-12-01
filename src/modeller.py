"""Sinir ağı modelleri. Hepsi aynı derinlik ve genişlikte; fark yalnız komşulardan bilgiyi nasıl aldıkları.

MLP:        h' = σ(W h)                                   (graf yok, her düğüm bağımsız)
GCN:        h' = σ(W · Σ_j Â_ij h_j)                      (kendisi + komşular, simetrik normalize, tek ağırlık)
GraphSAGE:  h' = σ(W_1 h + W_2 · ort_j h_j)                (kendi temsili ile komşu özeti ayrı ağırlıklarla)
GAT:        h' = σ(Σ_j α_ij W h_j)                        (komşu payları öğrenilen dikkat ağırlıklarıyla)
YonluSAGE:  h' = σ(W_0 h + W_g · ort_gelen + W_c · ort_giden)  (para akışının yönü ayrı ağırlıklarla)
"""
from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv


class _Taban(nn.Module):
    def __init__(self, katmanlar: list[nn.Module], gizli: int, dropout: float):
        super().__init__()
        self.katmanlar = nn.ModuleList(katmanlar)
        self.dropout = nn.Dropout(dropout)
        self.cikis = nn.Linear(gizli, 1)  # tek logit: yasa dışı olma

    def _katman(self, katman: nn.Module, h: torch.Tensor, kenar: torch.Tensor) -> torch.Tensor:
        return katman(h, kenar)

    def gomme(self, x: torch.Tensor, kenar: torch.Tensor) -> torch.Tensor:
        """Sınıflandırıcıdan önceki son gizli temsil (t-SNE ve hibrit model için)."""
        h = x
        for katman in self.katmanlar:
            h = self.dropout(torch.relu(self._katman(katman, h, kenar)))
        return h

    def forward(self, x: torch.Tensor, kenar: torch.Tensor) -> torch.Tensor:
        return self.cikis(self.gomme(x, kenar)).squeeze(-1)


def _boyutlar(girdi: int, gizli: int, derinlik: int) -> list[tuple[int, int]]:
    boyut = [girdi] + [gizli] * derinlik
    return list(zip(boyut, boyut[1:]))


class MLP(_Taban):
    def __init__(self, girdi: int, gizli: int = 64, derinlik: int = 2, dropout: float = 0.3):
        super().__init__([nn.Linear(a, b) for a, b in _boyutlar(girdi, gizli, derinlik)], gizli, dropout)

    def _katman(self, katman, h, kenar):
        return katman(h)


class GCN(_Taban):
    def __init__(self, girdi: int, gizli: int = 64, derinlik: int = 2, dropout: float = 0.3):
        # cached=False: eğitim, doğrulama ve çıkarım farklı (alt) graflarda yürür
        super().__init__([GCNConv(a, b) for a, b in _boyutlar(girdi, gizli, derinlik)], gizli, dropout)


class GraphSAGE(_Taban):
    def __init__(self, girdi: int, gizli: int = 64, derinlik: int = 2, dropout: float = 0.3):
        super().__init__([SAGEConv(a, b, aggr="mean") for a, b in _boyutlar(girdi, gizli, derinlik)],
                         gizli, dropout)


class GAT(_Taban):
    """Graph Attention Network (Veličković ve ark., 2018). Her komşunun payı öğrenilen bir dikkat skoruyla
    belirlenir; bilgi taşımayan komşunun payı küçülebilir. Düğüm kendine de bakar (öz döngü). 4 kafa,
    birleştirilmiş çıktı = gizli boyut, böylece diğer modellerle aynı genişlikte."""

    KAFA = 4

    def __init__(self, girdi: int, gizli: int = 64, derinlik: int = 2, dropout: float = 0.3):
        super().__init__([GATConv(a, b // self.KAFA, heads=self.KAFA) for a, b in _boyutlar(girdi, gizli, derinlik)],
                         gizli, dropout)


class _YonluKatman(nn.Module):
    """h' = W_0 h + W_g · ort(parayı gönderenler) + W_c · ort(parayı alanlar)."""

    def __init__(self, girdi: int, cikti: int):
        super().__init__()
        self.kok = nn.Linear(girdi, cikti)
        self.gelen = SAGEConv(girdi, cikti, aggr="mean", root_weight=False, bias=False)
        self.giden = SAGEConv(girdi, cikti, aggr="mean", root_weight=False, bias=False)

    def forward(self, h: torch.Tensor, kenar: torch.Tensor) -> torch.Tensor:
        # PyG'de mesaj kaynaktan hedefe akar: kenar (u -> v) ile v, u'dan (gelen) toplar
        return self.kok(h) + self.gelen(h, kenar) + self.giden(h, kenar.flip(0))


class YonluSAGE(_Taban):
    """GraphSAGE'in yönlü hâli (Rossi ve ark., 2023'teki Dir-GNN fikri): gelen ve giden para akışı ayrı
    ağırlıklarla toplanır. Yönlü kenar listesi ister."""

    def __init__(self, girdi: int, gizli: int = 64, derinlik: int = 2, dropout: float = 0.3):
        super().__init__([_YonluKatman(a, b) for a, b in _boyutlar(girdi, gizli, derinlik)], gizli, dropout)


MODELLER = {"MLP": MLP, "GCN": GCN, "GraphSAGE": GraphSAGE, "GAT": GAT, "YonluSAGE": YonluSAGE}
YONLU_MODELLER = {"YonluSAGE"}  # bunlara yönlü kenar listesi verilir

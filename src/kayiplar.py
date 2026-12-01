"""Dengesiz sınıf dağılımı için kayıp fonksiyonları.

Dört strateji, her biri tek bir mekanizmayı yalıtır:
  yok        : düz ikili çapraz entropi (BCE)
  agirlikli  : sınıf ağırlıklı BCE; azınlık örneği n_yasal / n_yasadisi kat ağır sayılır (yeniden ağırlıklandırma)
  focal      : Focal Loss (Lin ve ark., 2017); kolay örneklerin payını (1 - p_t)^γ ile bastırır (odaklama)
  ornekleme  : düz BCE, ama kayıp her epokta sınıfları eşitleyen ağırlıklı örneklemle seçilen düğümlerde
               hesaplanır (yeniden örnekleme). Beklenen değerde 'agirlikli' ile aynı kayba eşittir; fark,
               gradyan gürültüsünde ve aynı azınlık örneğinin tekrar tekrar görülmesindedir.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class FocalKayip(nn.Module):
    """FL(p_t) = -α_t (1 - p_t)^γ log(p_t).

    γ = 0 ve α = 0.5 iken 0.5·BCE'ye; γ = 0 iken sınıf ağırlıklı BCE'ye indirgenir.
    """

    def __init__(self, alfa: float = 0.5, gamma: float = 2.0):
        super().__init__()
        self.alfa = alfa
        self.gamma = gamma

    def forward(self, logit: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
        p = torch.sigmoid(logit)
        p_t = p * y + (1 - p) * (1 - y)
        alfa_t = self.alfa * y + (1 - self.alfa) * (1 - y)
        return (alfa_t * (1 - p_t) ** self.gamma * bce).mean()


def kayip_olustur(strateji: str, y_egitim: torch.Tensor, alfa: float = 0.5, gamma: float = 2.0) -> nn.Module:
    if strateji in ("yok", "ornekleme"):
        return nn.BCEWithLogitsLoss()
    if strateji == "agirlikli":
        n_poz = y_egitim.sum()
        return nn.BCEWithLogitsLoss(pos_weight=(len(y_egitim) - n_poz) / n_poz)
    if strateji == "focal":
        return FocalKayip(alfa, gamma)
    raise ValueError(f"bilinmeyen strateji: {strateji}")


def dengeli_ornek(y_egitim: torch.Tensor, uretec: torch.Generator) -> torch.Tensor:
    """Her sınıfı eşit olasılıkla seçen, yerine koymalı örneklem (eğitim kümesi boyutunda) indeksleri."""
    sayi = torch.bincount(y_egitim.long(), minlength=2).float()
    w = 1.0 / sayi[y_egitim.long()]
    return torch.multinomial(w, len(y_egitim), replacement=True, generator=uretec)

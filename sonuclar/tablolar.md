## Tablo 1 — Ön işleme ablasyonu (sinir ağları, sınıf ağırlıklı BCE, test)

| Model | Öznitelik | Ön işleme | Doğrulama PR-AUC | Test PR-AUC | F1 |
|---|---|---|---|---|---|
| MLP | LF | z-puanı | 0,959 ± 0,004 | 0,541 ± 0,073 | 0,669 ± 0,019 |
| MLP | LF | Kırpılmış z (±5) | 0,958 ± 0,004 | 0,682 ± 0,032 | 0,663 ± 0,046 |
| MLP | LF | Kantil dönüşümü | 0,965 ± 0,004 | 0,771 ± 0,007 | 0,657 ± 0,069 |
| MLP | AF | z-puanı | 0,899 ± 0,006 | 0,349 ± 0,054 | 0,512 ± 0,028 |
| MLP | AF | Kırpılmış z (±5) | 0,905 ± 0,024 | 0,380 ± 0,030 | 0,499 ± 0,047 |
| MLP | AF | Kantil dönüşümü | 0,952 ± 0,005 | 0,773 ± 0,004 | 0,666 ± 0,033 |
| GCN | LF | z-puanı | 0,896 ± 0,034 | 0,465 ± 0,045 | 0,431 ± 0,052 |
| GCN | LF | Kırpılmış z (±5) | 0,922 ± 0,008 | 0,394 ± 0,022 | 0,358 ± 0,011 |
| GCN | LF | Kantil dönüşümü | 0,961 ± 0,006 | 0,723 ± 0,012 | 0,598 ± 0,040 |
| GCN | AF | z-puanı | 0,857 ± 0,030 | 0,481 ± 0,061 | 0,504 ± 0,062 |
| GCN | AF | Kırpılmış z (±5) | 0,870 ± 0,015 | 0,413 ± 0,116 | 0,455 ± 0,075 |
| GCN | AF | Kantil dönüşümü | 0,960 ± 0,003 | 0,727 ± 0,010 | 0,686 ± 0,019 |
| GraphSAGE | LF | z-puanı | 0,955 ± 0,006 | 0,515 ± 0,032 | 0,583 ± 0,024 |
| GraphSAGE | LF | Kırpılmış z (±5) | 0,967 ± 0,003 | 0,643 ± 0,035 | 0,629 ± 0,038 |
| GraphSAGE | LF | Kantil dönüşümü | 0,970 ± 0,005 | 0,784 ± 0,004 | 0,675 ± 0,042 |
| GraphSAGE | AF | z-puanı | 0,954 ± 0,007 | 0,465 ± 0,057 | 0,541 ± 0,036 |
| GraphSAGE | AF | Kırpılmış z (±5) | 0,961 ± 0,001 | 0,554 ± 0,029 | 0,556 ± 0,008 |
| GraphSAGE | AF | Kantil dönüşümü | 0,974 ± 0,003 | 0,765 ± 0,013 | 0,696 ± 0,035 |

## Tablo 2 — Ana karşılaştırma (test, t=35-49)

Her model ve öznitelik kümesi için dengesizlik stratejisi doğrulama PR-AUC'sine göre seçildi.

| Model | Öznitelik | Strateji | Kesinlik | Duyarlılık | F1 | F1 (eşik 0,5) | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| Lojistik Reg. | LF | Yok | 0,281 | 0,726 | **0,405** | 0,383 | 0,194 | 0,835 |
| Rastgele Orman | LF | Sınıf ağırlıklı | 0,785 ± 0,018 | 0,695 ± 0,008 | **0,737 ± 0,004** | 0,754 ± 0,002 | 0,754 ± 0,007 | 0,900 ± 0,001 |
| XGBoost | LF | Yok | 0,770 ± 0,065 | 0,696 ± 0,019 | **0,729 ± 0,019** | 0,746 ± 0,005 | 0,771 ± 0,001 | 0,917 ± 0,003 |
| MLP | LF | Yok | 0,654 ± 0,071 | 0,729 ± 0,007 | **0,688 ± 0,039** | 0,636 ± 0,052 | 0,776 ± 0,004 | 0,916 ± 0,006 |
| GCN | LF | Ağırlıklı örnekleme | 0,561 ± 0,061 | 0,722 ± 0,005 | **0,629 ± 0,036** | 0,357 ± 0,031 | 0,740 ± 0,008 | 0,911 ± 0,003 |
| GraphSAGE | LF | Focal Loss | 0,696 ± 0,019 | 0,728 ± 0,004 | **0,712 ± 0,010** | 0,758 ± 0,023 | 0,786 ± 0,002 | 0,923 ± 0,003 |
| GAT | LF | Yok | 0,665 ± 0,029 | 0,707 ± 0,009 | **0,685 ± 0,013** | 0,646 ± 0,042 | 0,754 ± 0,003 | 0,915 ± 0,009 |
| Yönlü GraphSAGE | LF | Focal Loss | 0,792 ± 0,024 | 0,723 ± 0,004 | **0,755 ± 0,010** | 0,779 ± 0,005 | 0,790 ± 0,004 | 0,924 ± 0,006 |
| Lojistik Reg. | AF | Yok | 0,241 | 0,721 | **0,361** | 0,311 | 0,263 | 0,873 |
| Rastgele Orman | AF | Sınıf ağırlıklı | 0,918 ± 0,027 | 0,709 ± 0,006 | **0,800 ± 0,007** | 0,765 ± 0,018 | 0,778 ± 0,002 | 0,905 ± 0,005 |
| XGBoost | AF | Sınıf ağırlıklı | 0,766 ± 0,035 | 0,736 ± 0,002 | **0,751 ± 0,016** | 0,759 ± 0,006 | 0,791 ± 0,002 | 0,921 ± 0,002 |
| MLP | AF | Yok | 0,691 ± 0,015 | 0,725 ± 0,007 | **0,708 ± 0,006** | 0,766 ± 0,013 | 0,777 ± 0,005 | 0,908 ± 0,005 |
| GCN | AF | Ağırlıklı örnekleme | 0,690 ± 0,060 | 0,673 ± 0,006 | **0,680 ± 0,029** | 0,642 ± 0,029 | 0,725 ± 0,018 | 0,905 ± 0,008 |
| GraphSAGE | AF | Ağırlıklı örnekleme | 0,700 ± 0,073 | 0,720 ± 0,009 | **0,708 ± 0,036** | 0,639 ± 0,044 | 0,774 ± 0,007 | 0,917 ± 0,004 |
| GAT | AF | Ağırlıklı örnekleme | 0,656 ± 0,068 | 0,714 ± 0,010 | **0,682 ± 0,036** | 0,665 ± 0,091 | 0,751 ± 0,015 | 0,909 ± 0,007 |
| Yönlü GraphSAGE | AF | Yok | 0,736 ± 0,063 | 0,721 ± 0,007 | **0,727 ± 0,028** | 0,760 ± 0,019 | 0,777 ± 0,003 | 0,916 ± 0,002 |

## Tablo 3 — Dengesizlik stratejileri (sinir ağları, test)

| Model | Öznitelik | Strateji | Kesinlik@0,5 | Duyarlılık@0,5 | F1@0,5 | F1 (ayarlı eşik) | PR-AUC |
|---|---|---|---|---|---|---|---|
| MLP | LF | Yok | 0,563 ± 0,085 | 0,739 ± 0,007 | 0,636 ± 0,052 | 0,688 ± 0,039 | 0,776 ± 0,004 |
| MLP | LF | Sınıf ağırlıklı | 0,233 ± 0,008 | 0,811 ± 0,013 | 0,362 ± 0,010 | 0,657 ± 0,069 | 0,771 ± 0,007 |
| MLP | LF | Focal Loss | 0,872 ± 0,019 | 0,699 ± 0,007 | 0,776 ± 0,008 | 0,679 ± 0,018 | 0,770 ± 0,004 |
| MLP | LF | Ağırlıklı örnekleme | 0,245 ± 0,011 | 0,804 ± 0,008 | 0,376 ± 0,013 | 0,657 ± 0,043 | 0,774 ± 0,003 |
| MLP | AF | Yok | 0,833 ± 0,028 | 0,710 ± 0,005 | 0,766 ± 0,013 | 0,708 ± 0,006 | 0,777 ± 0,005 |
| MLP | AF | Sınıf ağırlıklı | 0,571 ± 0,096 | 0,732 ± 0,012 | 0,637 ± 0,056 | 0,666 ± 0,033 | 0,773 ± 0,004 |
| MLP | AF | Focal Loss | 0,901 ± 0,075 | 0,695 ± 0,019 | 0,783 ± 0,021 | 0,679 ± 0,037 | 0,775 ± 0,005 |
| MLP | AF | Ağırlıklı örnekleme | 0,530 ± 0,100 | 0,739 ± 0,010 | 0,612 ± 0,070 | 0,680 ± 0,010 | 0,775 ± 0,007 |
| GCN | LF | Yok | 0,513 ± 0,043 | 0,719 ± 0,007 | 0,598 ± 0,027 | 0,657 ± 0,022 | 0,741 ± 0,006 |
| GCN | LF | Sınıf ağırlıklı | 0,216 ± 0,021 | 0,806 ± 0,015 | 0,340 ± 0,024 | 0,598 ± 0,040 | 0,723 ± 0,012 |
| GCN | LF | Focal Loss | 0,783 ± 0,077 | 0,678 ± 0,026 | 0,724 ± 0,018 | 0,658 ± 0,032 | 0,740 ± 0,004 |
| GCN | LF | Ağırlıklı örnekleme | 0,230 ± 0,028 | 0,809 ± 0,020 | 0,357 ± 0,031 | 0,629 ± 0,036 | 0,740 ± 0,008 |
| GCN | AF | Yok | 0,800 ± 0,043 | 0,647 ± 0,020 | 0,714 ± 0,011 | 0,698 ± 0,020 | 0,736 ± 0,011 |
| GCN | AF | Sınıf ağırlıklı | 0,642 ± 0,056 | 0,691 ± 0,015 | 0,664 ± 0,025 | 0,686 ± 0,019 | 0,727 ± 0,010 |
| GCN | AF | Focal Loss | 0,730 ± 0,083 | 0,655 ± 0,011 | 0,688 ± 0,032 | 0,667 ± 0,035 | 0,722 ± 0,020 |
| GCN | AF | Ağırlıklı örnekleme | 0,601 ± 0,062 | 0,693 ± 0,016 | 0,642 ± 0,029 | 0,680 ± 0,029 | 0,725 ± 0,018 |
| GraphSAGE | LF | Yok | 0,575 ± 0,052 | 0,742 ± 0,009 | 0,647 ± 0,031 | 0,702 ± 0,047 | 0,789 ± 0,003 |
| GraphSAGE | LF | Sınıf ağırlıklı | 0,330 ± 0,021 | 0,786 ± 0,005 | 0,465 ± 0,020 | 0,675 ± 0,042 | 0,784 ± 0,004 |
| GraphSAGE | LF | Focal Loss | 0,803 ± 0,055 | 0,719 ± 0,006 | 0,758 ± 0,023 | 0,712 ± 0,010 | 0,786 ± 0,002 |
| GraphSAGE | LF | Ağırlıklı örnekleme | 0,344 ± 0,035 | 0,782 ± 0,015 | 0,477 ± 0,033 | 0,687 ± 0,058 | 0,785 ± 0,007 |
| GraphSAGE | AF | Yok | 0,784 ± 0,081 | 0,701 ± 0,022 | 0,738 ± 0,023 | 0,703 ± 0,017 | 0,769 ± 0,007 |
| GraphSAGE | AF | Sınıf ağırlıklı | 0,592 ± 0,073 | 0,727 ± 0,011 | 0,650 ± 0,041 | 0,696 ± 0,035 | 0,765 ± 0,013 |
| GraphSAGE | AF | Focal Loss | 0,848 ± 0,040 | 0,710 ± 0,006 | 0,772 ± 0,015 | 0,706 ± 0,041 | 0,781 ± 0,005 |
| GraphSAGE | AF | Ağırlıklı örnekleme | 0,571 ± 0,080 | 0,734 ± 0,015 | 0,639 ± 0,044 | 0,708 ± 0,036 | 0,774 ± 0,007 |
| GAT | LF | Yok | 0,592 ± 0,075 | 0,717 ± 0,009 | 0,646 ± 0,042 | 0,685 ± 0,013 | 0,754 ± 0,003 |
| GAT | LF | Sınıf ağırlıklı | 0,310 ± 0,042 | 0,772 ± 0,021 | 0,440 ± 0,039 | 0,668 ± 0,041 | 0,754 ± 0,006 |
| GAT | LF | Focal Loss | 0,823 ± 0,037 | 0,674 ± 0,010 | 0,740 ± 0,010 | 0,689 ± 0,027 | 0,754 ± 0,006 |
| GAT | LF | Ağırlıklı örnekleme | 0,260 ± 0,026 | 0,789 ± 0,023 | 0,390 ± 0,027 | 0,657 ± 0,033 | 0,755 ± 0,006 |
| GAT | AF | Yok | 0,773 ± 0,071 | 0,677 ± 0,015 | 0,720 ± 0,023 | 0,688 ± 0,021 | 0,752 ± 0,010 |
| GAT | AF | Sınıf ağırlıklı | 0,620 ± 0,134 | 0,711 ± 0,027 | 0,653 ± 0,077 | 0,647 ± 0,037 | 0,741 ± 0,016 |
| GAT | AF | Focal Loss | 0,871 ± 0,054 | 0,653 ± 0,011 | 0,745 ± 0,013 | 0,694 ± 0,012 | 0,753 ± 0,011 |
| GAT | AF | Ağırlıklı örnekleme | 0,641 ± 0,152 | 0,712 ± 0,014 | 0,665 ± 0,091 | 0,682 ± 0,036 | 0,751 ± 0,015 |
| Yönlü GraphSAGE | LF | Yok | 0,722 ± 0,048 | 0,725 ± 0,008 | 0,723 ± 0,021 | 0,739 ± 0,018 | 0,791 ± 0,010 |
| Yönlü GraphSAGE | LF | Sınıf ağırlıklı | 0,390 ± 0,024 | 0,776 ± 0,006 | 0,519 ± 0,022 | 0,721 ± 0,037 | 0,789 ± 0,005 |
| Yönlü GraphSAGE | LF | Focal Loss | 0,855 ± 0,014 | 0,715 ± 0,003 | 0,779 ± 0,005 | 0,755 ± 0,010 | 0,790 ± 0,004 |
| Yönlü GraphSAGE | LF | Ağırlıklı örnekleme | 0,385 ± 0,032 | 0,782 ± 0,011 | 0,515 ± 0,029 | 0,733 ± 0,037 | 0,792 ± 0,007 |
| Yönlü GraphSAGE | AF | Yok | 0,823 ± 0,050 | 0,708 ± 0,009 | 0,760 ± 0,019 | 0,727 ± 0,028 | 0,777 ± 0,003 |
| Yönlü GraphSAGE | AF | Sınıf ağırlıklı | 0,564 ± 0,071 | 0,732 ± 0,006 | 0,635 ± 0,044 | 0,680 ± 0,015 | 0,766 ± 0,008 |
| Yönlü GraphSAGE | AF | Focal Loss | 0,813 ± 0,067 | 0,706 ± 0,005 | 0,754 ± 0,027 | 0,721 ± 0,013 | 0,775 ± 0,006 |
| Yönlü GraphSAGE | AF | Ağırlıklı örnekleme | 0,544 ± 0,047 | 0,737 ± 0,005 | 0,625 ± 0,033 | 0,697 ± 0,024 | 0,774 ± 0,011 |

## Tablo 4 — Tablo modellerinde sınıf ağırlığı (test)

| Model | Öznitelik | Strateji | Kesinlik@0,5 | Duyarlılık@0,5 | F1@0,5 | F1 (ayarlı eşik) | PR-AUC |
|---|---|---|---|---|---|---|---|
| Lojistik Reg. | AF | Sınıf ağırlıklı | 0,140 | 0,947 | 0,245 | 0,312 | 0,203 |
| Lojistik Reg. | AF | Yok | 0,190 | 0,849 | 0,311 | 0,361 | 0,263 |
| Lojistik Reg. | LF | Sınıf ağırlıklı | 0,129 | 0,899 | 0,226 | 0,385 | 0,182 |
| Lojistik Reg. | LF | Yok | 0,258 | 0,742 | 0,383 | 0,405 | 0,194 |
| Rastgele Orman | AF | Sınıf ağırlıklı | 0,984 ± 0,006 | 0,627 ± 0,026 | 0,765 ± 0,018 | 0,800 ± 0,007 | 0,778 ± 0,002 |
| Rastgele Orman | AF | Yok | 0,801 ± 0,018 | 0,717 ± 0,002 | 0,757 ± 0,008 | 0,499 ± 0,029 | 0,770 ± 0,001 |
| Rastgele Orman | LF | Sınıf ağırlıklı | 0,867 ± 0,006 | 0,667 ± 0,003 | 0,754 ± 0,002 | 0,737 ± 0,004 | 0,754 ± 0,007 |
| Rastgele Orman | LF | Yok | 0,840 ± 0,008 | 0,649 ± 0,003 | 0,732 ± 0,003 | 0,720 ± 0,023 | 0,747 ± 0,002 |
| XGBoost | AF | Sınıf ağırlıklı | 0,784 ± 0,013 | 0,735 ± 0,001 | 0,759 ± 0,006 | 0,751 ± 0,016 | 0,791 ± 0,002 |
| XGBoost | AF | Yok | 0,889 ± 0,030 | 0,717 ± 0,002 | 0,793 ± 0,013 | 0,649 ± 0,059 | 0,788 ± 0,006 |
| XGBoost | LF | Sınıf ağırlıklı | 0,407 ± 0,015 | 0,766 ± 0,003 | 0,531 ± 0,012 | 0,752 ± 0,015 | 0,774 ± 0,003 |
| XGBoost | LF | Yok | 0,840 ± 0,039 | 0,672 ± 0,016 | 0,746 ± 0,005 | 0,729 ± 0,019 | 0,771 ± 0,001 |

## Tablo 5 — Topoloji ablasyonu (sınıf ağırlıklı BCE, test)

| Model | Öznitelik | Graf | F1 | PR-AUC |
|---|---|---|---|---|
| GCN | LF | Gerçek graf | 0,598 ± 0,040 | 0,723 ± 0,012 |
| GCN | LF | Karıştırılmış graf | 0,547 ± 0,015 | 0,600 ± 0,013 |
| GCN | LF | Kenarsız | 0,623 ± 0,055 | 0,775 ± 0,004 |
| GCN | AF | Gerçek graf | 0,686 ± 0,019 | 0,727 ± 0,010 |
| GCN | AF | Karıştırılmış graf | 0,453 ± 0,019 | 0,460 ± 0,031 |
| GCN | AF | Kenarsız | 0,678 ± 0,029 | 0,774 ± 0,004 |
| GraphSAGE | LF | Gerçek graf | 0,675 ± 0,042 | 0,784 ± 0,004 |
| GraphSAGE | LF | Karıştırılmış graf | 0,596 ± 0,039 | 0,762 ± 0,002 |
| GraphSAGE | LF | Kenarsız | 0,654 ± 0,036 | 0,777 ± 0,003 |
| GraphSAGE | AF | Gerçek graf | 0,696 ± 0,035 | 0,765 ± 0,013 |
| GraphSAGE | AF | Karıştırılmış graf | 0,644 ± 0,048 | 0,753 ± 0,006 |
| GraphSAGE | AF | Kenarsız | 0,655 ± 0,082 | 0,770 ± 0,009 |
| GAT | LF | Gerçek graf | 0,668 ± 0,041 | 0,754 ± 0,006 |
| GAT | LF | Karıştırılmış graf | 0,573 ± 0,050 | 0,666 ± 0,015 |
| GAT | LF | Kenarsız | 0,633 ± 0,034 | 0,774 ± 0,004 |
| GAT | AF | Gerçek graf | 0,647 ± 0,037 | 0,741 ± 0,016 |
| GAT | AF | Karıştırılmış graf | 0,621 ± 0,010 | 0,643 ± 0,021 |
| GAT | AF | Kenarsız | 0,652 ± 0,049 | 0,770 ± 0,006 |

## Tablo 6 — Eşleştirilmiş bootstrap: test PR-AUC farkı (A − B, tohum ortalaması), %95 güven aralığı

| Soru | A | B | Tohum (A/B) | Fark | %95 GA | Anlamlı mı? |
|---|---|---|---|---|---|---|
| Graf katkısı (GraphSAGE) | GraphSAGE LF | MLP LF | 5/5 | +0,009 | [+0,004, +0,014] | evet |
| Graf katkısı (GCN) | GCN LF | MLP LF | 5/5 | -0,036 | [-0,047, -0,026] | evet |
| Graf katkısı (GAT) | GAT LF | MLP LF | 5/5 | -0,022 | [-0,030, -0,013] | evet |
| Para akışının yönü | Yönlü GraphSAGE LF | GraphSAGE LF | 5/5 | +0,004 | [+0,001, +0,007] | evet |
| Graf katkısı, AF ile | GraphSAGE AF | MLP AF | 5/5 | -0,003 | [-0,009, +0,003] | hayır |
| Öğrenilen ve elle hazırlanmış komşuluk | GraphSAGE LF | MLP AF | 5/5 | +0,008 | [+0,002, +0,014] | evet |
| Elle komşuluk özetinin ağaca katkısı | Rastgele Orman AF | Rastgele Orman LF | 5/5 | +0,023 | [+0,014, +0,033] | evet |
| Elle komşuluk özetinin XGBoost'a katkısı | XGBoost AF | XGBoost LF | 5/5 | +0,020 | [+0,015, +0,025] | evet |
| En iyi ağaç ve GraphSAGE | XGBoost AF | GraphSAGE LF | 5/5 | +0,005 | [-0,001, +0,011] | hayır |
| En iyi ağaç ve en iyi GNN | XGBoost AF | Yönlü GraphSAGE LF | 5/5 | +0,001 | [-0,005, +0,007] | hayır |
| Katlama dışı GNN skorunun katkısı | XGBoost AF + GNN skoru (katlama dışı) | XGBoost AF | 5/5 | +0,013 | [+0,010, +0,016] | evet |
| İstifleme ve en iyi GNN | XGBoost AF + GNN skoru (katlama dışı) | Yönlü GraphSAGE LF | 5/5 | +0,014 | [+0,008, +0,020] | evet |

## Tablo 7 — Komşuluğa göre alt gruplar (test, 5 tohum ortalaması ± std)

| Model | Öznitelik | Yasa dışı komşu | İşlem | Yasa dışı | PR-AUC | Duyarlılık |
|---|---|---|---|---|---|---|
| MLP | LF | var | 529 | 250 | 0,918 ± 0,008 | 0,511 ± 0,018 |
| MLP | LF | yok | 16141 | 833 | 0,823 ± 0,003 | 0,794 ± 0,004 |
| GCN | LF | var | 529 | 250 | 0,799 ± 0,007 | 0,548 ± 0,008 |
| GCN | LF | yok | 16141 | 833 | 0,771 ± 0,010 | 0,774 ± 0,006 |
| GraphSAGE | LF | var | 529 | 250 | 0,874 ± 0,012 | 0,531 ± 0,006 |
| GraphSAGE | LF | yok | 16141 | 833 | 0,826 ± 0,002 | 0,788 ± 0,004 |
| GAT | LF | var | 529 | 250 | 0,814 ± 0,030 | 0,540 ± 0,005 |
| GAT | LF | yok | 16141 | 833 | 0,785 ± 0,005 | 0,757 ± 0,011 |
| Yönlü GraphSAGE | LF | var | 529 | 250 | 0,852 ± 0,013 | 0,522 ± 0,002 |
| Yönlü GraphSAGE | LF | yok | 16141 | 833 | 0,829 ± 0,002 | 0,783 ± 0,005 |
| XGBoost | LF | var | 529 | 250 | 0,925 ± 0,009 | 0,429 ± 0,038 |
| XGBoost | LF | yok | 16141 | 833 | 0,819 ± 0,001 | 0,776 ± 0,014 |
| MLP | AF | var | 529 | 250 | 0,928 ± 0,003 | 0,523 ± 0,012 |
| MLP | AF | yok | 16141 | 833 | 0,815 ± 0,007 | 0,786 ± 0,008 |
| GraphSAGE | AF | var | 529 | 250 | 0,898 ± 0,018 | 0,533 ± 0,012 |
| GraphSAGE | AF | yok | 16141 | 833 | 0,806 ± 0,008 | 0,777 ± 0,010 |
| XGBoost | AF | var | 529 | 250 | 0,920 ± 0,002 | 0,536 ± 0,004 |
| XGBoost | AF | yok | 16141 | 833 | 0,831 ± 0,002 | 0,797 ± 0,002 |
| Rastgele Orman | AF | var | 529 | 250 | 0,888 ± 0,004 | 0,488 ± 0,009 |
| Rastgele Orman | AF | yok | 16141 | 833 | 0,820 ± 0,002 | 0,776 ± 0,006 |

## Tablo 8 — İstifleme: GraphSAGE çıktısını ağaç modeline eklemek (test PR-AUC)

Her satırda ağacın ana karşılaştırmada seçilen dengesizlik stratejisi kullanıldı.

| Model | Öznitelik | Yalnız ağaç | + gömme (naif) | + GNN skoru (naif) | + GNN skoru (katlama dışı) |
|---|---|---|---|---|---|
| Rastgele Orman | LF | 0,754 ± 0,007 | 0,749 ± 0,024 | 0,700 ± 0,037 | 0,774 ± 0,006 |
| Rastgele Orman | AF | 0,778 ± 0,002 | 0,695 ± 0,005 | 0,742 ± 0,007 | 0,787 ± 0,003 |
| XGBoost | LF | 0,771 ± 0,001 | 0,785 ± 0,009 | 0,781 ± 0,004 | 0,791 ± 0,003 |
| XGBoost | AF | 0,791 ± 0,002 | 0,746 ± 0,005 | 0,771 ± 0,005 | 0,804 ± 0,004 |

## Tablo 9 — Karanlık pazar kapanışından önce ve sonra (AF, seçili strateji, adım başına F1 ortalaması)

| Model | t=35-42 | t=43-49 |
|---|---|---|
| Lojistik Reg. | 0,493 | 0,088 |
| Rastgele Orman | 0,874 | 0,049 |
| XGBoost | 0,847 | 0,022 |
| MLP | 0,784 | 0,043 |
| GCN | 0,733 | 0,026 |
| GraphSAGE | 0,789 | 0,009 |
| GAT | 0,753 | 0,032 |
| Yönlü GraphSAGE | 0,804 | 0,024 |

## Tablo 10 — Kayan pencereyle yeniden eğitim (test, eşik 0,5, 3 tohum)

| Model | Protokol | PR-AUC | F1 (tümü) | F1 t=35-42 | F1 t=43-49 | PR-AUC t=43-49 |
|---|---|---|---|---|---|---|
| GraphSAGE (LF) | Statik (1–34) | 0,791 ± 0,012 | 0,783 ± 0,027 | 0,879 ± 0,019 | 0,012 ± 0,005 | 0,049 ± 0,011 |
| GraphSAGE (LF) | Kayan pencere | 0,824 ± 0,004 | 0,809 ± 0,003 | 0,892 ± 0,002 | 0,022 ± 0,000 | 0,131 ± 0,022 |
| XGBoost (AF) | Statik (1–34) | 0,802 ± 0,002 | 0,793 ± 0,002 | 0,897 ± 0,000 | 0,033 ± 0,001 | 0,044 ± 0,003 |
| XGBoost (AF) | Kayan pencere | 0,913 ± 0,001 | 0,872 ± 0,002 | 0,913 ± 0,002 | 0,589 ± 0,011 | 0,695 ± 0,004 |
| Rastgele Orman (AF) | Statik (1–34) | 0,791 ± 0,001 | 0,802 ± 0,006 | 0,884 ± 0,007 | 0,034 ± 0,000 | 0,047 ± 0,002 |
| Rastgele Orman (AF) | Kayan pencere | 0,904 ± 0,002 | 0,816 ± 0,002 | 0,898 ± 0,002 | 0,056 ± 0,011 | 0,642 ± 0,014 |

## Tablo 11 — Yeniden üretilebilirlik: seçilen yapılandırmaların 1-4. tohumlarla yeniden koşulması

| Model | Öznitelik | Strateji | Koşu | En büyük mutlak fark (PR-AUC) | En büyük mutlak fark (F1) |
|---|---|---|---|---|---|
| GCN | AF | Ağırlıklı örnekleme | 4 | 0,0000 | 0,0000 |
| GCN | LF | Ağırlıklı örnekleme | 4 | 0,0000 | 0,0000 |
| GraphSAGE | AF | Ağırlıklı örnekleme | 4 | 0,0000 | 0,0000 |
| GraphSAGE | LF | Focal Loss | 4 | 0,0000 | 0,0000 |
| MLP | AF | Yok | 4 | 0,0000 | 0,0000 |
| MLP | LF | Yok | 4 | 0,0000 | 0,0000 |
| Rastgele Orman | AF | Sınıf ağırlıklı | 4 | 0,0000 | 0,0000 |
| Rastgele Orman | LF | Sınıf ağırlıklı | 4 | 0,0000 | 0,0000 |
| XGBoost | AF | Sınıf ağırlıklı | 4 | 0,0000 | 0,0000 |
| XGBoost | LF | Yok | 4 | 0,0000 | 0,0000 |

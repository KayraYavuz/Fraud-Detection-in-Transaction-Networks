---
title: "İşlem Ağlarında Dolandırıcılık Tespiti: Graf Sinir Ağları ile Tablo Tabanlı Sınıflandırıcıların Karşılaştırılması"
subtitle: "Yapay Sinir Ağları — Dönem Projesi"
author: "Kayra Yavuz"
date: "Ekim 2026"
lang: tr
---

# Özet

Finansal işlem ağlarında kara para aklama ve dolandırıcılık, tek tek işlemlerden çok paranın akış
örüntülerinde iz bırakır. Bu çalışmada Elliptic Bitcoin veri seti (203.769 işlem, 234.355 para akışı, %9,8
yasa dışı etiket oranı) üzerinde dört graf sinir ağı (GCN, GraphSAGE, GAT, yönlü GraphSAGE), klasik tablo
tabanlı sınıflandırıcılarla (Lojistik Regresyon, Rastgele Orman, XGBoost, MLP) zamansal bir bölmede
karşılaştırıldı. Aşırı dengesiz sınıf dağılımı için düz, sınıf ağırlıklı, Focal Loss ve ağırlıklı örnekleme
stratejileri incelendi. Topolojinin katkısı derece korumalı kenar karıştırma ile yalıtıldı, farklar 5 tohumlu
eşleştirilmiş bootstrap ile sınandı ve tüm sonuçlar bağımsız tekrar koşularıyla birebir yeniden üretildi.
Sonuçlar şunlardır:

- En iyi GNN (yönlü GraphSAGE, PR-AUC 0,790) ile en iyi ağaç modeli (XGBoost, 0,791) istatistiksel olarak
  başa baştır.
- Grafın katkısı mimariye bağlıdır. Düğümün kendi sinyalini ayrı tutan GraphSAGE, aynı öznitelikleri gören
  MLP'yi anlamlı biçimde geçer ve elle hazırlanmış 72 komşuluk özniteliğinin bilgisini kendisi öğrenir.
  Kendi sinyalini komşularıyla karıştıran GCN ve GAT ise graf kullanmayan modelin gerisinde kalır.
- Katlama dışı üretilmiş GNN skoru XGBoost'a eklendiğinde PR-AUC 0,804'e çıkar; aynı skor naif biçimde
  eklendiğinde sızıntı nedeniyle zarar verir.
- Dengesizlik stratejileri sıralama kalitesini değiştirmez, yalnızca karar eşiğini kaydırır. Ağırlıklı
  örnekleme, kuramsal olarak öngörüldüğü gibi, ağırlıklı kayıpla aynı davranır.
- Baskın zorluk zamansal kaymadır. Test dönemindeki uç değerler sinir ağlarını ancak kantil dönüşümüyle
  rekabetçi kılar (PR-AUC 0,35–0,54 → 0,72–0,78). Karanlık pazar kapanışından sonra statik modellerin hepsi
  çöker; her adımda yeniden eğitilen XGBoost ise birkaç adımda toparlanır (PR-AUC 0,802 → 0,913), GraphSAGE
  toparlanamaz.
- Sistem hesap düzeyinde sentetik bir transfer dünyasında yeniden eğitildi ve canlı bir izleme platformunda
  denendi. Komşuluk özniteliği olmayan bu dünyada GraphSAGE açıkça öndedir (PR-AUC 0,792; XGBoost 0,728).
  Geçmişi temiz yeni suç gruplarına karşı canlı testte iki model toplamda başa baştır. GraphSAGE ağ
  yapısında iz bırakan türlerde (bölme, dağıt-topla), XGBoost hesabın kendi davranışında iz bırakan türlerde
  (döngü, fazla fiyatlı mal) öndedir.

**Anahtar kelimeler:** graf sinir ağları, GraphSAGE, GCN, GAT, dolandırıcılık tespiti, kara para aklama,
dengesiz öğrenme, Focal Loss, istifleme, kavram kayması, Elliptic veri seti

# 1. Giriş

Kara para aklama ve dolandırıcılık tek bir işlemin özelliklerinden çok, paranın hesaplar arasında nasıl
dolaştığında iz bırakır: parçalama (*smurfing*), katmanlama (*layering*), karıştırıcı servisler ve kısa sürede
art arda yapılan transferler birer **ağ örüntüsüdür**. Klasik sınıflandırıcılar (lojistik regresyon, karar
ağaçları, çok katmanlı algılayıcı) her işlemi bağımsız bir satır olarak görür; komşuluk bilgisini ancak elle
hazırlanmış özniteliklerle (ör. "komşuların ortalama tutarı") alabilir. Graf sinir ağları (GNN) ise bu
toplulaştırmayı **öğrenilebilir mesaj iletimi** olarak modelin içine taşır.

Bu projede Elliptic Bitcoin veri seti [1] üzerinde şu sorular yanıtlanır:

1. **Topoloji katkısı:** GCN [2], GraphSAGE [3], GAT [11] ve yönlü GraphSAGE [12], aynı öznitelikleri gören
   MLP, lojistik regresyon, Rastgele Orman ve XGBoost [4]'a göre ne kazandırır?
2. **Kazancın kaynağı:** Kazanç gerçekten kimin kime para gönderdiğinden mi gelir? Bunu sınamak için kenarları
   her düğümün derecesini koruyarak rastgele yeniden bağlayan bir **boş model (null model)** kullanılır.
3. **Öğrenilen ve elle hazırlanmış komşuluk:** Elliptic'in 72 özniteliği zaten komşuluk özetidir. Yalnız yerel
   öznitelikleri gören bir GNN, bu elle hazırlanmış özetlerin sağladığını kendisi öğrenebilir mi?
4. **Aşırı dengesizlik:** Etiketli işlemlerin yalnız %9,8'i yasa dışıdır. Sınıf ağırlıklı kayıp, Focal Loss [5]
   ve ağırlıklı örnekleme, modelin **sıralama kalitesini** mi yoksa yalnızca **karar eşiğini** mi değiştirir?

**Katkılar.** (i) Sekiz model, iki öznitelik kümesi ve dört dengesizlik stratejisinin beş tohumla, aynı
zamansal protokolde karşılaştırılması; (ii) derece korumalı kenar karıştırma ile topolojinin yalıtılması;
(iii) Focal Loss için α–γ duyarlılık analizi ve ağırlıklı örneklemenin beklenen değerde ağırlıklı kayba eşit
olduğunun gösterilmesi; (iv) dikkat mekanizmasının (GAT) ve para akışı yönünün (yönlü GraphSAGE) katkısının
ölçülmesi; (v) GNN çıktısının ağaç modellerine sızıntısız eklenmesi (katlama dışı istifleme); (vi) karanlık
pazar kapanışı sonrası çöküşün ve her adımda yeniden eğitimin bu çöküşü ne ölçüde giderdiğinin analizi;
(vii) tüm sonuçların yeniden üretilebilirliğinin bağımsız tekrar koşularıyla doğrulanması.

# 2. İlgili Çalışmalar

**Elliptic veri seti.** Weber ve ark. [1], 203.769 Bitcoin işleminden oluşan grafı yayımlamış ve Rastgele
Orman'ın (illicit F1 = 0,788) GCN'yi (0,628) geride bıraktığını, GCN gömmelerinin Rastgele Orman'a eklenmesinin
ise küçük bir iyileşme sağladığını (0,796) raporlamıştır. EvolveGCN [6] zamansal dinamikleri modelleyerek
0,720'ye ulaşmış, ancak yazarlar test dönemindeki bir karanlık pazar kapanışından sonra hiçbir yöntemin yeni
yasa dışı örüntüleri yakalayamadığını vurgulamıştır. Elliptic++ [7] veri setine cüzdan (adres) düzeyinde bir
graf eklemiştir.

**Graf sinir ağları.** GCN [2], komşuluk matrisinin simetrik normalize hâliyle birinci dereceden spektral
filtre uygular; düğümün kendi temsili ile komşularınınki tek bir ağırlık matrisiyle karışır. GraphSAGE [3]
kendi temsili ile komşu özetini **ayrı ağırlıklarla** birleştirir ve tümevarımsal (inductive) çalışır. Bu
ayrım, komşuları kendisinden farklı sınıfta olan (heterofilik) düğümler için önemlidir [8]. GAT [11] komşuların
payını öğrenilen dikkat ağırlıklarıyla belirler. Rossi ve ark. [12], yönlü graflarda gelen ve giden kenarları
ayrı ağırlıklarla toplamanın (Dir-GNN) özellikle heterofilik graflarda başarıyı artırdığını göstermiştir.

**Dengesiz öğrenme.** Sınıf ağırlıklı kayıp ve yeniden örnekleme klasik yaklaşımlardır. Focal Loss [5],
modelin zaten doğru ve emin olduğu kolay örneklerin kayba katkısını $(1-p_t)^\gamma$ çarpanıyla bastırarak
öğrenmeyi zor örneklere odaklar.

**İstifleme ve kavram kayması.** İstiflemede (stacked generalization) [13] bir modelin çıktısı başka bir
modele girdi olur; ikinci modelin eğitim verisindeki çıktıların katlama dışı (out-of-fold) üretilmesi gerekir,
aksi hâlde ikinci model örneklem içi, aşırı iyimser skorlara güvenir. Veri dağılımının zamanla değişmesi
(kavram kayması) için en yaygın önlem, modelin yeni etiketlerle düzenli olarak yeniden eğitilmesidir [14].

# 3. Veri Seti

## 3.1 Elliptic Bitcoin veri seti

| | Sayı | Oran |
|---|---|---|
| İşlem (düğüm) | 203.769 | |
| Para akışı (yönlü kenar) | 234.355 | |
| Yasa dışı (illicit) | 4.545 | %2,2 (etiketlilerin %9,8'i) |
| Yasal (licit) | 42.019 | %20,6 |
| Etiketsiz | 157.205 | %77,1 |
| Zaman adımı | 49 | her biri ≈ 2 hafta |

: Elliptic veri setinin özeti

Her düğüm bir Bitcoin **işlemidir**; yönlü kenar, bir işlemin çıktısının başka bir işlemin girdisi olarak
harcandığını, yani **BTC akışını** gösterir. Proje tanımındaki "düğüm = hesap, kenar = transfer" soyutlamasının
UTXO (harcanmamış işlem çıktısı) modelindeki karşılığı budur: Bitcoin'de bakiye hesaplarda değil işlem
çıktılarında tutulur. Her işlemin 166 özniteliği vardır:

- 1 zaman adımı (1–49, her biri yaklaşık iki hafta),
- 93 **yerel** öznitelik (girdi/çıktı sayısı, ücret, tutar vb.; anonimleştirilmiş),
- 72 **toplulaştırılmış** öznitelik: bir adım komşulardan derlenen istatistikler (maks., min., std. vb.).

Bu projede iki öznitelik kümesi kullanılır: **LF** (93 yerel) ve **AF** (93 yerel + 72 toplulaştırılmış = 165).
Zaman adımı öznitelik olarak verilmez; test dönemindeki değerler eğitimde hiç görülmediği için modelin bu
değere dayanması genellenemez.

## 3.2 Grafın yapısı

Veri analizi (`deneyler/calistir.py veri`) modellemeyi doğrudan etkileyen dört özellik ortaya koydu:

1. **Zaman adımları birbirinden kopuktur.** Hiçbir kenar iki farklı zaman adımını bağlamaz; graf tam olarak 49
   zayıf bağlı bileşenden oluşur (her zaman adımı bir bileşen). Bu, tüm grafı tek seferde işleyen eğitimin test
   dönemi bilgisini eğitime sızdırmadığını garanti eder.
2. **Graf yönlü döngü içermez (DAG).** Kahn algoritmasıyla doğrulandı: UTXO modelinde para hep ileri akar.
   Dolayısıyla proje tanımındaki "kara para aklama döngüleri" bu işlem grafında doğrudan döngü olarak
   görünmez; ancak cüzdan (adres) düzeyinde bir grafta ortaya çıkabilir (bkz. Bölüm 6 ve 8).
3. **Güçlü homofili, ama seyrek komşuluk.** İki ucu da etiketli kenarların %95,4'ü aynı sınıfı bağlar. Yasa dışı
   bir işlemin etiketli komşularının %54,1'i yasa dışıdır; yasal işlemlerde bu oran yalnız %2,4'tür (taban oran
   %9,8). Öte yandan yasa dışı işlemlerin yalnız **%30'unun** etiketli bir yasa dışı komşusu vardır ve yasa dışı
   işlemlerin derecesi düşüktür (ortanca 1, ortalama 2,0; yasallarda ortanca 2, ortalama 3,1). Kısacası
   komşuluk bilgisi güçlü ama yalnız işlemlerin bir kısmı için mevcuttur.
4. **Öznitelik dağılımı zamanla kayar.** Eğitim dönemine göre z-puanına çevrilen özniteliklerde |z| > 10
   olan değerlerin oranı eğitimde %0,09, doğrulamada %0,13, testte %0,23'tür; en büyük |z| eğitimde 321,
   testte **1.799**'dur. Yani test döneminde eğitimde hiç görülmemiş büyüklükte değerler vardır. Bu durum
   karar ağaçlarını etkilemez (bölme eşiklerinin ötesindeki her değer aynı yaprağa düşer), ancak doğrusal
   katmanlarla kurulan sinir ağlarında çıktıyı orantısız büyütür (bkz. Bölüm 5.1).

![Şekil 1. Etiketli işlemlerin zaman adımlarına dağılımı. Gri bantlar doğrulama ve test dönemleridir.](../sekiller/1_zaman_dagilimi.png)

## 3.3 Zamansal bölme

Dolandırıcılık tespiti geleceğe dönük bir görevdir; rastgele bölme, aynı dönemdeki benzer işlemleri hem
eğitime hem teste koyarak başarıyı şişirir. Bu nedenle **zamansal bölme** kullanıldı:

| Bölüm | Zaman adımları | Yasa dışı | Yasal |
|---|---|---|---|
| Eğitim | 1–29 | 2.871 | 23.510 |
| Doğrulama | 30–34 | 591 | 2.922 |
| Test | 35–49 | 1.083 | 15.587 |

Test dönemi Weber ve ark. [1] ile aynıdır, böylece sonuçlar literatürle karşılaştırılabilir. Onlardan farklı
olarak eğitim döneminin son beş adımı **doğrulama** için ayrıldı; erken durdurma, strateji seçimi ve karar
eşiği yalnız bu kümeyle belirlendi.

**IEEE-CIS veri seti neden kullanılmadı?** Proje tanımında alternatif olarak geçen IEEE-CIS Fraud Detection bir
Kaggle yarışması verisidir; indirmek için yarışma kurallarını kabul etmek gerekir ve doğal bir graf içermez
(kart, e-posta, cihaz gibi ortak özniteliklerden graf kurmak ayrı bir tasarım kararıdır). Elliptic ise hazır
bir işlem grafı sunduğu ve literatürde ortak bir karşılaştırma zemini olduğu için tercih edildi.

# 4. Yöntem

## 4.1 Modeller

Beş sinir ağı **aynı derinlik ve genişlikte** tasarlandı (2 gizli katman × 64 nöron, ReLU, dropout 0,3,
ardından tek çıkışlı doğrusal sınıflandırıcı); tek fark komşulardan bilgiyi nasıl aldıklarıdır. $h_v^{(l)}$,
$v$ düğümünün $l$. katmandaki temsili, $\mathcal{N}(v)$ komşuları olsun:

- **MLP:** $h_v^{(l+1)} = \sigma\big(W^{(l)} h_v^{(l)}\big)$ — graf kullanılmaz.
- **GCN [2]:** $h_v^{(l+1)} = \sigma\Big(W^{(l)} \sum_{u \in \mathcal{N}(v) \cup \{v\}} \frac{1}{\sqrt{\hat d_u \hat d_v}}\, h_u^{(l)}\Big)$
  — düğüm kendisi ve komşularının derece-normalize ortalamasını **tek** ağırlıkla dönüştürür.
- **GraphSAGE [3]:** $h_v^{(l+1)} = \sigma\Big(W_1^{(l)} h_v^{(l)} + W_2^{(l)} \frac{1}{|\mathcal{N}(v)|}\sum_{u \in \mathcal{N}(v)} h_u^{(l)}\Big)$
  — kendi temsili ile komşu özeti **ayrı** ağırlıklarla birleşir.
- **GAT [11]:** $h_v^{(l+1)} = \sigma\Big(\sum_{u \in \mathcal{N}(v) \cup \{v\}} \alpha_{vu}\, W^{(l)} h_u^{(l)}\Big)$,
  $\alpha_{vu}$ öğrenilen dikkat ağırlıkları (4 kafa × 16 = 64 boyut) — komşuların payı öğrenilir, ama düğümün
  kendisi de aynı $W$ ile dönüştürülüp komşularla birlikte ağırlıklandırılır.
- **Yönlü GraphSAGE [12]:** $h_v^{(l+1)} = \sigma\Big(W_0^{(l)} h_v^{(l)} + W_g^{(l)} \operatorname{ort}_{u \to v} h_u^{(l)} + W_c^{(l)} \operatorname{ort}_{v \to w} h_w^{(l)}\Big)$
  — parayı gönderen (gelen kenar) ve parayı alan (giden kenar) işlemler ayrı ağırlıklarla toplanır.

İki katmanlı GNN, her işlem için iki adım uzaklığa kadar olan para akışını görür. Yönlü GraphSAGE dışındaki
modellerde graf yönsüz kullanıldı (para akışının iki yönü de bilgi taşır). Etiketsiz işlemler mesaj iletimine katılır ama kayba girmez; bu
anlamda GNN'ler **yarı denetimli** öğrenir.

Sinir ağları PyTorch Geometric [10] ile gerçeklendi. Tablo tabanlı karşılaştırma modelleri: **Lojistik Regresyon** (standartlaştırılmış öznitelikler),
**Rastgele Orman** (300 ağaç, `max_features=50`, [1] ile uyumlu) ve **XGBoost** (öğrenme hızı 0,05, derinlik 6,
doğrulama PR-AUC'si ile erken durdurma).

## 4.2 Dengesizlik stratejileri

Her strateji tek bir mekanizmayı yalıtacak şekilde seçildi. $p$ modelin yasa dışı olasılığı, $y \in \{0,1\}$
etiket, $p_t$ doğru sınıfın olasılığı olsun.

1. **Yok (BCE):** $\mathcal{L} = -\frac{1}{N}\sum_i \big[y_i \log p_i + (1-y_i)\log(1-p_i)\big]$
2. **Sınıf ağırlıklı BCE (yeniden ağırlıklandırma):** yasa dışı örneklerin terimi
   $w_+ = N_{\text{yasal}} / N_{\text{yasa dışı}}$ ile çarpılır (eğitimde ≈ 8,2).
3. **Focal Loss (odaklama) [5]:** $\mathcal{L}_{FL} = -\alpha_t (1-p_t)^\gamma \log p_t$.
   $\gamma = 0$ iken sınıf ağırlıklı BCE'ye indirgenir; $\gamma > 0$ iken model emin olduğu örneklerden
   neredeyse hiç gradyan almaz. α ve γ, GraphSAGE üzerinde yapılan bir ızgara taramasıyla doğrulama
   kümesinde seçildi; γ = 0 zaten ikinci stratejiye denk olduğu için seçim γ > 0 ile sınırlandı (Bölüm 5.4).
4. **Ağırlıklı örnekleme (yeniden örnekleme):** düz BCE, ama her epokta kayıp, her sınıfı eşit olasılıkla seçen
   yerine koymalı bir örneklem üzerinde hesaplanır.

**Ağırlıklı örnekleme ile ağırlıklı kaybın ilişkisi.** Örneklemede $i$. eğitim örneğinin seçilme olasılığı
$q_i \propto 1/N_{y_i}$'dir ($N_+$ ve $N_-$ yasa dışı ve yasal örnek sayıları). Yerine koymalı $N$ çekilişle
($s_1, \dots, s_N$) hesaplanan örneklem kaybının beklenen değeri

$$\mathbb{E}\Big[\frac{1}{N}\sum_{j=1}^{N} \ell_{s_j}\Big] = \sum_i q_i \ell_i
= \frac{1}{2}\Big(\frac{1}{N_+}\sum_{i:\,y_i=1}\ell_i + \frac{1}{N_-}\sum_{i:\,y_i=0}\ell_i\Big)$$

olup bu, $w_+ = N_-/N_+$ ağırlıklı BCE ile **bir sabit çarpan dışında aynıdır**. Dolayısıyla iki strateji aynı
amaç fonksiyonunu optimize eder; fark yalnızca gradyanın varyansında (her epokta bazı örnekler hiç
görülmez, azınlık örnekleri tekrar tekrar görülür) ortaya çıkar. Deneylerde bu öngörü sınanmıştır.

Tablo modellerinde Focal Loss ve örnekleme uygulanmadı; yalnızca "yok" ve "sınıf ağırlıklı" (Rastgele Orman'da
`class_weight`, XGBoost'ta `scale_pos_weight`) karşılaştırıldı.

## 4.3 Eğitim ve değerlendirme protokolü

- **Eğitim:** Adam, öğrenme hızı 0,01, ağırlık sönümü $5\cdot10^{-4}$, en çok 500 epok, tam yığın
  (full-batch: her adımda tüm eğitim düğümleri). Elliptic'te kenarlar yalnızca aynı zaman adımındaki
  işlemleri bağladığı için test bilgisi eğitime sızmaz. Hız için ileri besleme, eğitim düğümlerinin 3 adımlık
  komşuluk alt grafında yapılır (89.725 düğüm); 2 katmanlı bir modelde hedef düğümlerin çıktısı tüm grafla
  birebir aynıdır (fark 0 olarak doğrulandı). Her 5 epokta doğrulama PR-AUC'si ölçülür, 50 epok iyileşme
  olmazsa durulur ve en iyi ağırlıklar geri yüklenir.
- **Öznitelik ön işleme (sinir ağları):** eğitim dönemindeki tüm işlemlere (etiketsizler dahil) uydurulan
  **kantil dönüşümü** (normal dağılıma). Dönüşüm sıralamayı korur ve uç değerleri sınırlar. z-puanı ve kırpılmış
  z-puanı ile karşılaştırması Bölüm 5.1'dedir; seçim doğrulama PR-AUC'sine göre yapıldı. Ağaç modelleri
  monoton dönüşümlerden etkilenmediği için ham özniteliklerle eğitildi.
- **Model seçimi:** her (model, öznitelik kümesi) için dengesizlik stratejisi doğrulama PR-AUC'sine göre seçilir.
- **Karar eşiği:** doğrulama kümesinde yasa dışı F1'i en yüksek yapan eşik; ayrıca sabit 0,5 eşiğindeki
  sonuçlar da verilir (dengesizlik stratejilerinin eşiği nasıl kaydırdığını görmek için).
- **Metrikler:** pozitif sınıf yasa dışıdır. Kesinlik, duyarlılık, F1, **PR-AUC** (ortalama kesinlik) ve
  ROC-AUC. Dengesiz veride ROC-AUC iyimser kalır; ana ölçüt eşikten bağımsız PR-AUC ve uygulamadaki karşılığı
  olan F1'dir.
- **Tekrarlanabilirlik:** her yapılandırma 5 farklı tohumla çalıştırıldı (Focal taraması 3 tohum); ortalama ±
  standart sapma raporlanır. Lojistik regresyon deterministik olduğu için tek koşudur. Seçilen yapılandırmalar
  bağımsız süreçlerde yeniden koşularak kayıtlı sonuçlarla karşılaştırıldı (Bölüm 5.11).
- **İstatistiksel karşılaştırma:** eşleştirilmiş bootstrap (1.000 yeniden örnekleme): test düğümleri yerine
  koymalı yeniden örneklenir ve her örneklemde iki modelin **5 tohum üzerinden ortalama** PR-AUC'si farkı
  hesaplanır. %95 güven aralığı 0'ı içermiyorsa fark anlamlı sayılır.

## 4.4 Ek protokoller

**İstifleme.** GraphSAGE'in yasa dışı olasılığı (logit olarak) ağaç modellerine ek bir öznitelik olarak verilir.
İki yol karşılaştırılır: *naif* yolda GraphSAGE tüm eğitim etiketleriyle eğitilir, dolayısıyla eğitim
düğümlerindeki skor örneklem içidir; *katlama dışı* yolda eğitim dönemi beş zaman bloğuna (1–6, 7–12, 13–18,
19–24, 25–29) bölünür ve her bloğun skoru o bloğu görmemiş bir modelden gelir; doğrulama ve test skorları beş
modelin ortalamasıdır.

**Kayan pencere.** Her test adımı $T$ için model, $1..T-1$ adımlarının etiketleriyle yeniden eğitilir ve yalnız
$T$ tahmin edilir (etiketlerin bir adım gecikmeyle geldiği varsayımı). Karşılaştırma için *statik* model 1–34
ile bir kez eğitilir. İki protokolde de hiperparametreler sabittir ve erken durdurma yoktur (GraphSAGE: LF,
Focal Loss, 200 epok; XGBoost ve Rastgele Orman: AF, sınıf ağırlıklı, XGBoost 400 ağaç); karar eşiği 0,5'tir.

# 5. Deneyler ve Sonuçlar

Bu bölümdeki tüm sayılar test dönemine (t = 35–49) aittir ve aksi belirtilmedikçe 5 tohumun ortalaması ±
standart sapmasıdır. Ana kayıtta 529 koşu vardır (`sonuclar/kosular.csv`); bunlara ek olarak 40 tekrar koşusu,
istifleme için 60 ve kayan pencere için 144 eğitim yapılmıştır.

## 5.1 Ön işleme: sinir ağları için en büyük etken

Bölüm 3.2'de gösterilen öznitelik kayması, sinir ağlarının başarısını her şeyden çok etkiledi. Aynı model ve
kayıp fonksiyonuyla yalnız ön işleme değiştirildiğinde test PR-AUC'si z-puanıyla **0,35–0,54**, kantil
dönüşümüyle **0,72–0,78** oldu (Tablo 1, Şekil 2). Kırpma (±5) kısmen yardımcı oldu ama tutarlı değildi
(GCN'de z-puanından da kötü).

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

Table: Tablo 1. Ön işleme ablasyonu (sinir ağları, sınıf ağırlıklı BCE, test).

![Şekil 2. Ön işlemenin test PR-AUC'sine etkisi (sınıf ağırlıklı BCE, 5 tohum).](../sekiller/2_on_isleme.png)

Bu seçim test kümesine bakılmadan yapılabildi: altı satırın hepsinde doğrulama PR-AUC'si de kantil dönüşümünü
en iyi buldu. Ancak doğrulamadaki fark küçük (ör. GraphSAGE AF: 0,954 → 0,974), testteki fark büyüktür
(0,465 → 0,765). Bunun nedeni doğrulama döneminin uç değer içermemesidir (en büyük |z| = 267, eğitimdeki
321'in altında). Sorunun gerçek boyutu ancak test döneminde ortaya çıkar. Ağaç modelleri bu etkiden
korunur: bir bölme eşiğinin ötesindeki tüm değerler aynı yaprağa düşer. Lojistik regresyon ise z-puanı
kullandığı için aynı sorundan etkilenir (PR-AUC 0,19–0,26). Bu bölümden sonraki tüm sinir ağı sonuçları kantil
dönüşümüyle elde edilmiştir.

## 5.2 Ana karşılaştırma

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

Table: Tablo 2. Ana karşılaştırma (test, t=35-49). Her model ve öznitelik kümesi için dengesizlik stratejisi doğrulama PR-AUC'sine göre seçildi.

![Şekil 3. Ana karşılaştırma: PR-AUC ve doğrulamada seçilen eşikteki F1 (5 tohum ortalaması ± std).](../sekiller/3_ana_karsilastirma.png)

**Eşikten bağımsız sıralama kalitesinde (PR-AUC) en iyi graf modeli ile en iyi ağaç modeli başa baştır:**
yönlü GraphSAGE (LF) 0,790 ± 0,004, XGBoost (AF) 0,791 ± 0,002. Aradaki fark, eşleştirilmiş bootstrap ile
+0,001 [−0,005; +0,007] olup anlamlı değildir (Tablo 6). Dikkat çekici olan, yönlü GraphSAGE'in bu düzeye
elle hazırlanmış komşuluk öznitelikleri **olmadan** ulaşmasıdır. Yalnız yerel özniteliklerin (LF) kullanıldığı
koşulda iki GraphSAGE varyantı tüm modellerin önündedir (yönlü 0,790, yönsüz 0,786; XGBoost LF 0,771, MLP LF
0,776, Rastgele Orman LF 0,754). Komşu bilgisini düğümün kendi temsiliyle tek ağırlıkla karıştıran GCN (LF
0,740) ve GAT (LF 0,754) ise MLP'nin gerisinde kalır.

**F1'de ise Rastgele Orman (AF) önde:** 0,800 ± 0,007. Bunu yönlü GraphSAGE LF (0,755) ve XGBoost AF (0,751)
izler. F1, eşik seçimine çok duyarlıdır (Bölüm 5.3 ve 6); örneğin yönlü GraphSAGE LF sabit 0,5 eşiğinde
0,779, MLP AF 0,766 F1 verir.

**Literatürle karşılaştırma.** Weber ve ark.'nın [1] protokolü (1–34 eğitim, 50 ağaçlı Rastgele Orman, 0,5
eşiği) bu kod tabanında yeniden üretildiğinde AF ile F1 = **0,809 ± 0,004** (makalede 0,788), LF ile 0,768
± 0,005 (makalede 0,694) elde edildi (`sonuclar/weber_yeniden_uretim.json`). Veri hattı makaleyle tutarlıdır.
Makaledeki GCN 0,628, Skip-GCN 0,705, EvolveGCN [6] 0,720 F1 vermiştir. Bu çalışmadaki GCN LF (0,629) ilkine
denk; GraphSAGE (0,708–0,712) Skip-GCN ve EvolveGCN düzeyinde, yönlü GraphSAGE (0,755) ise üzerindedir.
Rastgele Orman'ın F1'de en iyi olması makalenin bulgusuyla uyumludur.

![Şekil 4. Test kesinlik-duyarlılık eğrileri (tohum 0). Noktalı çizgi taban orandır.](../sekiller/4_pr_egrileri.png)

Şekil 4'teki eğrilerin ortak bir özelliği dikkat çekicidir: güçlü modellerin hepsi duyarlılık ≈ 0,6'ya kadar
kesinliği 1'e yakın tutar, ardından duyarlılık ≈ 0,72–0,75 civarında bir **duvara** çarpar. Test dönemindeki
yasa dışı işlemlerin yaklaşık dörtte biri, hangi model olursa olsun yasal işlemlerden ayrılamamaktadır.
Bölüm 5.8 bunun büyük ölçüde karanlık pazar kapanışından kaynaklandığını, Bölüm 5.9 ise yeniden eğitimle
kısmen aşılabildiğini gösterir.

## 5.3 Dengesizlik stratejileri: sıralama değil eşik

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

Table: Tablo 3. Dengesizlik stratejileri (sinir ağları, test).

![Şekil 5. Dengesizlik stratejileri: PR-AUC, sabit 0,5 eşiğinde F1 ve doğrulamada seçilen eşikte F1.](../sekiller/5_dengesizlik_stratejileri.png)

Tablo 3 ve Şekil 5 projenin temel sorularından birine net bir yanıt verir. Beş sinir ağının hepsinde aynı
örüntü görülür:

1. **Stratejiler sıralama kalitesini neredeyse değiştirmez.** Her model ve öznitelik kümesinde dört stratejinin
   PR-AUC'leri birbirinden en çok ~0,02 farklıdır (ör. yönlü GraphSAGE LF: 0,791 / 0,789 / 0,790 / 0,792;
   GAT LF: 0,754 / 0,754 / 0,754 / 0,755).
2. **Değiştirdikleri şey karar eşiğidir.** Sabit 0,5 eşiğinde F1 dramatik biçimde oynar. MLP LF'de düz BCE
   0,636, sınıf ağırlıklı BCE 0,362, Focal Loss 0,776, ağırlıklı örnekleme 0,376 verir. Sınıf ağırlıklı BCE
   duyarlılığı 0,81'e çıkarır ama kesinliği 0,23'e düşürür. Bunun nedeni kuramsal olarak açıktır:
   $w_+$ ağırlığıyla eğitilen model, gerçek sonsal olasılık $p$ yerine
   $p_w = \frac{w_+ p}{w_+ p + (1-p)}$'yi öğrenir. $p_w \geq 0{,}5$ koşulu $p \geq 1/(1+w_+) \approx 0{,}11$'e
   denktir, yani sınıf ağırlığı yalnızca eşiği aşağı kaydırır. Seçilen Focal Loss ise α = 0,25 ile tersini
   yapar: pozitifleri hafifletir (etkin ağırlık α/(1−α) = 1/3), eşiği yukarı kaydırır, kesinliği 0,87'ye çıkarır.
3. **Eşik doğrulamada seçildiğinde farklar büyük ölçüde kapanır** (MLP LF: 0,688 / 0,657 / 0,679 / 0,657).
   Düz BCE çoğu durumda en iyi ya da en iyiye yakındır.
4. **Ağırlıklı örnekleme, öngörüldüğü gibi, sınıf ağırlıklı BCE ile aynı davranır** (Bölüm 4.2'deki beklenen
   değer eşitliği). PR-AUC (MLP LF 0,771 – 0,774; GraphSAGE LF 0,784 – 0,785) ve sabit eşikteki F1 (MLP LF
   0,362 – 0,376; GCN LF 0,340 – 0,357; yönlü GraphSAGE LF 0,519 – 0,515) çiftler hâlinde neredeyse aynıdır.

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

Table: Tablo 4. Tablo modellerinde sınıf ağırlığı (test).

Tablo modellerinde de sınıf ağırlığı PR-AUC'yi yalnızca ±0,01 oynatır. 0,5 eşiğindeki etkisi ise modele
göre değişir: XGBoost LF'de F1'i 0,746'dan 0,531'e düşürür, Rastgele Orman AF'de kesinliği 0,98'e çıkarır.

## 5.4 Focal Loss duyarlılık analizi

![Şekil 6. Focal Loss α–γ ızgarası (GraphSAGE, AF, 3 tohum).](../sekiller/6_focal_alfa_gamma.png)

GraphSAGE (AF) üzerinde α ∈ {0,25; 0,5; 0,75; 0,9} ve γ ∈ {0; 1; 2; 5} taraması (Şekil 6) şunu gösterir:

- **Doğrulama PR-AUC'si ızgara boyunca neredeyse sabittir** (0,964–0,978). Tek tutarlı örüntü γ = 5'in her α'da
  en düşük değeri vermesidir: aşırı odaklama zararlıdır.
- **Genel en iyi nokta γ = 0, α = 0,75'tir (0,978).** Bu, odaklama terimi olmayan, pozitif ağırlığı 3 olan bir
  sınıf ağırlıklı BCE'dir. Yani odaklama bu problemde sıralamaya katkı sağlamamıştır. γ > 0 ile sınırlı
  seçimde en iyi nokta α = 0,25, γ = 2'dir (0,977). Bu, Lin ve ark.'nın [5] nesne tespiti için önerdiği
  varsayılan değerin aynısıdır.
- **α, bir eşik düğmesi gibi davranır:** γ = 0'da α 0,25'ten 0,9'a çıktıkça 0,5 eşiğindeki duyarlılık
  0,70'ten 0,75'e yükselir, F1 0,775'ten 0,582'ye düşer.

Focal Loss, yoğun nesne tespitinde ~1:1000 dengesizlik ve çok sayıda kolay negatif için tasarlanmıştır.
Burada etiketli dengesizlik ~1:8'dir ve asıl zorluk kolay negatiflerin baskınlığı değil, zamansal kaymadır.
Bu yüzden odaklamanın katkısının olmaması şaşırtıcı değildir.

## 5.5 Topoloji ablasyonu ve mimari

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

Table: Tablo 5. Topoloji ablasyonu (sınıf ağırlıklı BCE, test).

![Şekil 7. Topoloji ablasyonu: gerçek, karıştırılmış ve kenarsız graf (sınıf ağırlıklı BCE). Kesikli çizgi aynı öznitelikle MLP.](../sekiller/7_topoloji_ablasyonu.png)

Derece korumalı karıştırma, her işlemin kaç komşusu olduğunu aynen bırakıp kimin kime bağlı olduğunu bozar.
Kenarsız varyantta model yalnız düğümün kendi özniteliğini görür (pratikte MLP'ye denktir: GCN kenarsız LF
0,775, MLP LF 0,771). Sonuçlar mimariye göre ikiye ayrılır:

- **GCN ve GAT'te gerçek graf zarar verir.** GCN LF'de gerçek grafla PR-AUC 0,723, kenarsız 0,775; GAT LF'de
  0,754 ve 0,774. Karıştırılmış grafla ikisi de çöker: GCN 0,600 (AF'de **0,460**), GAT 0,666 (AF'de 0,643).
- **GraphSAGE gerçek grafla kenarsıza eşit ya da biraz daha iyidir** (LF 0,784 – 0,777; AF 0,765 – 0,770).
  Karıştırılmış grafta biraz düşer (0,762 ve 0,753).

İki sonuç birlikte okunmalıdır. Karıştırılmış grafın üç modeli de belirgin biçimde kötüleştirmesi, modellerin
komşu bilgisini **gerçekten kullandığını** ve gerçek topolojinin rastgele bağlantılardan daha bilgilendirici
olduğunu gösterir. Öte yandan GCN ve GAT'in gerçek grafla bile kenarsız hâllerinin gerisinde kalması
mimariyle ilgilidir: ikisi de düğümün kendi temsilini komşularınkiyle **aynı ağırlık matrisiyle** dönüştürüp
birlikte ortalar (GCN derece-normalize ortalamayla, GAT öğrenilen dikkat ağırlıklarıyla). Yasa dışı
işlemlerin çoğunun derecesi 1–2'dir ve %70'inin etiketli yasa dışı komşusu yoktur. Bu yüzden kendi ayırt edici
sinyalleri çoğunlukla etiketsiz ya da yasal komşularla seyrelir (aşırı yumuşatma / heterofili sorunu [8]).
**Dikkat mekanizması bu sorunu çözmez:** GAT'in komşuları ağırlıklandırması, düğümün kendi temsilinin
ortalamaya katılmasını engellemez. GraphSAGE'in ve yönlü GraphSAGE'in ayrı kök ağırlığı ($W_1 h_v$, $W_0 h_v$)
ise düğümün kendi sinyalini korur, komşu bilgisini yalnız işe yaradığında ekler.

**Para akışının yönü küçük ama anlamlı bir katkı sağlar.** Gelen ve giden akışı ayrı ağırlıklarla toplayan
yönlü GraphSAGE, yönsüz GraphSAGE'i LF'de +0,004 [+0,001; +0,007] geçer (Tablo 6) ve F1'de belirgin biçimde
öndedir (0,755 – 0,712). Bir işlemin parayı kimden aldığı ile kime gönderdiği farklı bilgi taşır; bu, Rossi ve
ark.'nın [12] heterofilik graflar için bulgusuyla uyumludur.

## 5.6 Graf nerede işe yarıyor?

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

Table: Tablo 6. Eşleştirilmiş bootstrap: test PR-AUC farkı (A − B, tohum ortalaması), %95 güven aralığı.

Eşleştirilmiş bootstrap, artık 5 tohumun ortalaması üzerinden (1.000 yeniden örnekleme), şu sonuçları verir:

- **GraphSAGE, aynı öznitelikleri gören MLP'yi anlamlı biçimde geçer:** LF'de +0,009 [+0,004; +0,014].
  GCN (−0,036) ve GAT (−0,022) ise anlamlı biçimde geride kalır.
- **Öğrenilen komşuluk, elle hazırlanmış komşuluktan biraz daha iyidir:** yalnız yerel öznitelikle GraphSAGE,
  72 hazır komşuluk özniteliğini de gören MLP'yi +0,008 [+0,002; +0,014] geçer. GraphSAGE, Elliptic'i
  hazırlayanların elle tasarladığı komşuluk özetinin sağladığı bilgiyi kendisi öğrenmiştir.
- **Ağaç modelleri ise bu hazır komşuluk özniteliklerinden anlamlı biçimde yararlanır** (Rastgele Orman +0,023,
  XGBoost +0,020). Komşuluk bilgisi ağaçlara öznitelik mühendisliğiyle, GNN'lere mimariyle girer.
- AF'ye zaten sahip bir MLP'ye graf eklemek ek bir şey kazandırmaz (−0,003, anlamsız).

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

Table: Tablo 7. Komşuluğa göre alt gruplar (test, 5 tohum ortalaması ± std).

![Şekil 8. Komşuluğa göre duyarlılık: yasa dışı komşusu olan ve olmayan test işlemleri (5 tohum ortalaması ± std).](../sekiller/8_komsuluk_alt_grup.png)

Alt grup analizi kazancın **nerede** oluştuğunu gösterir (Tablo 7, Şekil 8). Test dönemindeki 16.670 etiketli
işlemden 529'unun etiketli bir yasa dışı komşusu vardır ve bunların 250'si (%47) yasa dışıdır.

- Yasa dışı komşusu **olmayan** işlemlerde modellerin duyarlılığı birbirine yakındır (0,76–0,80). Graf burada
  bir şey eklemez.
- Yasa dışı komşusu **olan** işlemlerde yalnız yerel öznitelik gören modeller ayrışır: XGBoost 0,43 ± 0,04,
  MLP 0,51 ± 0,02; graf modelleri ise 0,52–0,55 (GraphSAGE 0,53, GAT 0,54, GCN 0,55). Komşu bilgisini
  mimarisinde taşıyan modeller, komşuluğun bilgi taşıdığı yerde daha çok yasa dışı işlem yakalar.
- Hazır komşuluk özniteliklerini gören XGBoost AF de bu grupta 0,54'e çıkar, graf modelleriyle aynı düzeye.
  Bu, Tablo 6'daki "öğrenilen ≈ elle hazırlanmış" bulgusunun alt gruptaki karşılığıdır.

Bir uyarı: grup içi PR-AUC GNN'lerde daha yüksek değildir (ör. MLP LF 0,918, GraphSAGE LF 0,874). GNN'nin
kazancı, grup içi sıralamayı iyileştirmekten çok, yasa dışı bir komşuluktaki işlemlerin skorunu diğer
işlemlere göre yukarı taşımasından (homofili sinyali) gelmektedir. Bu nedenle GCN ve GAT, bu grupta en yüksek
duyarlılığa sahip olsalar da genel PR-AUC'de geride kalırlar: aynı karıştırma, komşuluğu bilgisiz işlemlerde
zarar verir.

## 5.7 İstifleme: GNN çıktısını ağaç modeline sızıntısız eklemek

| Model | Öznitelik | Yalnız ağaç | + gömme (naif) | + GNN skoru (naif) | + GNN skoru (katlama dışı) |
|---|---|---|---|---|---|
| Rastgele Orman | LF | 0,754 ± 0,007 | 0,749 ± 0,024 | 0,700 ± 0,037 | 0,774 ± 0,006 |
| Rastgele Orman | AF | 0,778 ± 0,002 | 0,695 ± 0,005 | 0,742 ± 0,007 | 0,787 ± 0,003 |
| XGBoost | LF | 0,771 ± 0,001 | 0,785 ± 0,009 | 0,781 ± 0,004 | 0,791 ± 0,003 |
| XGBoost | AF | 0,791 ± 0,002 | 0,746 ± 0,005 | 0,771 ± 0,005 | 0,804 ± 0,004 |

Table: Tablo 8. İstifleme: GraphSAGE çıktısını ağaç modeline eklemek (test PR-AUC). Her satırda ağacın ana karşılaştırmada seçilen dengesizlik stratejisi kullanıldı.

GraphSAGE'in çıktısını ağaç modellerine ek öznitelik olarak vermenin sonucu, **nasıl** verildiğine bağlıdır
(Tablo 8):

- **Naif yol zarar verir.** GraphSAGE'in son gizli katmanı (64 boyut) ya da skoru, tüm eğitim etiketleriyle
  öğrenilmiş bir modelden geldiğinde, hazır komşuluk öznitelikleri varken ağaçları geriletir: Rastgele Orman AF
  0,778'den 0,695'e (gömme) ve 0,742'ye (skor), XGBoost AF 0,791'den 0,746'ya ve 0,771'e düşer. Bu, istiflemede
  bilinen sızıntıdır [13]: skor, ağacın eğitileceği **aynı etiketlerle** üretildiği için eğitim düğümlerinde
  sınıfları neredeyse kusursuz ayırır; ağaç ona aşırı güvenir, testte ise skor o kadar güvenilir değildir.
- **Katlama dışı (OOF) skor, dört durumun dördünde de kazandırır:** Rastgele Orman LF 0,754 → 0,774, AF
  0,778 → 0,787; XGBoost LF 0,771 → 0,791, AF 0,791 → **0,804 ± 0,004**. Sonuncusu bu çalışmadaki en yüksek
  PR-AUC'dir; kazanç hem XGBoost AF'ye (+0,013 [+0,010; +0,016]) hem de en iyi GNN'e (+0,014 [+0,008; +0,020])
  göre anlamlıdır (Tablo 6).

Yani ağaç modeli ile graf modeli birbirinin yerine değil, **birbirini tamamlayacak** biçimde kullanıldığında en
iyi sonuç alınır; ama bunun için GNN skorunun katlama dışı üretilmesi şarttır. Weber ve ark.'nın raporladığı
küçük kazanç (0,788 → 0,796) da bu çerçevede yorumlanmalıdır.

## 5.8 Zamansal kayma: karanlık pazar kapanışı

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

Table: Tablo 9. Karanlık pazar kapanışından önce ve sonra (AF, seçili strateji, adım başına F1 ortalaması).

![Şekil 9. Zaman adımına göre yasa dışı F1 (AF, 5 tohum ortalaması) ve test adımlarındaki yasa dışı işlem sayısı.](../sekiller/9_zaman_adimi_f1.png)

Karanlık pazarın 43. zaman adımında kapanmasından önce lojistik regresyon dışındaki modellerin F1'i 0,73–0,87
iken, sonrasında **tüm modeller 0,01–0,09'a çöker** (Tablo 9, Şekil 9). Kapanış sonrasındaki 169 yasa dışı
işlem, test dönemindeki 1.083 yasa dışı işlemin %15,6'sıdır ve Şekil 4'teki duyarlılık duvarının önemli bir
kısmını açıklar. Bu çöküşü hiçbir mimari (GNN dahil) ya da kayıp fonksiyonu önleyememiştir. Modeller belirli
bir karanlık pazarın işlem örüntülerini öğrenmiştir; kapanıştan sonra ortaya çıkan aktörler farklı
davranmaktadır. Bu bulgu Weber ve ark. [1] ile örtüşür.

## 5.9 Kayan pencere: her adımda yeniden eğitim

| Model | Protokol | PR-AUC | F1 (tümü) | F1 t=35-42 | F1 t=43-49 | PR-AUC t=43-49 |
|---|---|---|---|---|---|---|
| GraphSAGE (LF) | Statik (1–34) | 0,791 ± 0,012 | 0,783 ± 0,027 | 0,879 ± 0,019 | 0,012 ± 0,005 | 0,049 ± 0,011 |
| GraphSAGE (LF) | Kayan pencere | 0,824 ± 0,004 | 0,809 ± 0,003 | 0,892 ± 0,002 | 0,022 ± 0,000 | 0,131 ± 0,022 |
| XGBoost (AF) | Statik (1–34) | 0,802 ± 0,002 | 0,793 ± 0,002 | 0,897 ± 0,000 | 0,033 ± 0,001 | 0,044 ± 0,003 |
| XGBoost (AF) | Kayan pencere | 0,913 ± 0,001 | 0,872 ± 0,002 | 0,913 ± 0,002 | 0,589 ± 0,011 | 0,695 ± 0,004 |
| Rastgele Orman (AF) | Statik (1–34) | 0,791 ± 0,001 | 0,802 ± 0,006 | 0,884 ± 0,007 | 0,034 ± 0,000 | 0,047 ± 0,002 |
| Rastgele Orman (AF) | Kayan pencere | 0,904 ± 0,002 | 0,816 ± 0,002 | 0,898 ± 0,002 | 0,056 ± 0,011 | 0,642 ± 0,014 |

Table: Tablo 10. Kayan pencereyle yeniden eğitim (test, eşik 0,5, 3 tohum).

![Şekil 10. Statik model (1–34 ile bir kez eğitilir) ve kayan pencere (her test adımında o ana kadarki etiketlerle yeniden eğitilir), 3 tohum ortalaması, eşik 0,5.](../sekiller/10_kayan_pencere.png)

Zamansal kaymaya karşı en doğal önlem modeli yeni etiketlerle sürekli güncellemektir [14]. Kayan pencere
protokolünde (Bölüm 4.4) sonuç modele göre çok farklıdır:

- **XGBoost kapanışa birkaç adımda uyum sağlar.** Kapanış sonrası F1 0,03'ten **0,59**'a, kapanış sonrası
  PR-AUC 0,04'ten 0,70'e çıkar; tüm test döneminde PR-AUC 0,802'den **0,913**'e yükselir. Şekil 10'da
  kapanışın hemen ardından (t = 43–45) başarı düşük kalır, çünkü yeni örüntünün henüz etiketi yoktur;
  birkaç adım etiket biriktikten sonra (t = 48–49) F1 0,72–0,86'ya ulaşır.
- **Rastgele Orman sıralamayı toparlar, eşiği toparlamaz.** Kapanış sonrası PR-AUC 0,05'ten 0,64'e çıkar,
  ama yeni yasa dışı işlemlere verdiği olasılıklar 0,5'in altında kaldığı için F1 yalnız 0,03'ten 0,06'ya
  yükselir. Bu, Weber ve ark.'nın her adımda yeniden eğitilen Rastgele Orman'ın bile yeni yasa dışı işlemleri
  güvenilir biçimde yakalayamadığı gözlemini açıklar: sorun sıralamada değil, sabit karar eşiğindedir.
- **GraphSAGE neredeyse hiç uyum sağlamaz.** Kapanış öncesi dönemde biraz iyileşir, ama kapanış sonrası
  PR-AUC yalnız 0,05'ten 0,13'e çıkar, F1 0,02'de kalır.

Ağaç modelleri, az sayıdaki yeni örneği ayrı yapraklara ayırarak yeni bir örüntüyü hızla öğrenebilir. Sinir
ağı ise binlerce eski örnekle birlikte eğitildiğinde ve ağırlık sönümüyle düzenlendiğinde, birkaç düzine yeni
örneğe karar sınırını taşıyacak kadar uyum sağlayamaz. Bu sonuç, uygulamada graf modelinin tek başına değil,
hızlı güncellenen bir ağaç modeliyle birlikte (Bölüm 5.7) kullanılmasını destekler.

## 5.10 Gömme uzayı

![Şekil 11. Test işlemlerinin t-SNE izdüşümü: kantil dönüşümlü LF öznitelikleri, MLP ve GraphSAGE gizli katmanları (sınıf ağırlıklı BCE, tohum 0).](../sekiller/11_tsne_gommeler.png)

t-SNE [9] izdüşümünde (Şekil 11), ham (kantil dönüşümlü) LF özniteliklerinde yasa dışı işlemler birçok küçük
kümeye dağılmıştır (siluet skoru 0,068). Her iki öğrenilmiş uzay sınıfları belirgin biçimde ayırır: MLP gizli
katmanı 0,269, GraphSAGE gizli katmanı **0,296** siluet skoru verir. GraphSAGE'de yasa dışı işlemlerin ana
kümesi daha derli topludur. Fark ölçülüdür ve Bölüm 5.6'daki bulguyla uyumludur: komşu bilgisi temsili bir
miktar zenginleştirir, ama ayrımın büyük kısmı işlemin kendi özniteliklerinden gelir.

## 5.11 Yeniden üretilebilirlik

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

Table: Tablo 11. Yeniden üretilebilirlik: seçilen yapılandırmaların 1-4. tohumlarla yeniden koşulması.

Seçilen on yapılandırma (sinir ağları ve ağaç modelleri), 1–4. tohumlarla bağımsız süreçlerde yeniden
koşuldu. 40 koşunun hepsi kayıtlı PR-AUC ve F1 değerlerini **birebir** verdi (en büyük fark 0). Sonuçlar, aynı
kod ve tohumla deterministik olarak yeniden üretilebilir. Bu tekrar koşuları ayrıca tüm tohumların test
olasılıklarını sağlayarak Bölüm 5.6'daki 5 tohumlu bootstrap ve alt grup analizlerini mümkün kılmıştır.

# 6. Canlı Test: Sentetik Transfer Dünyası ve İzleme Platformu

Elliptic üzerinde eğitilen modeller yeni bir transferi puanlayamaz: 165 öznitelik anonimdir ve sabit bir işlem
grafından hesaplanmıştır. Ayrıca Elliptic'te düğümler işlemdir; hesaplar arasındaki döngüler bu grafta görünmez
(Bölüm 3.2). Sistemi canlı denemek için aynı yaklaşım hesap düzeyinde sentetik bir transfer dünyasında yeniden
kuruldu. Model sınıfları, eğitim, erken durdurma ve eşik seçimi değişmedi. Bu dünyanın üzerine, iki kişi
arasında para ya da mal gönderilip sistemin kararının anında izlendiği bir platform yazıldı.

## 6.1 Sentetik dünya

Her dünyada 1.500 bireysel ve 120 işletme hesabı vardır. Ayrıca 14 suç grubu kurulur: her grupta bir
organizatör, bir toplayıcı, 4–10 katır ve yeni açılmış 1–2 paravan şirket bulunur. Organizatör, toplayıcı ve
katırlar sıradan müşteriler arasından seçilir ve normal hayatlarına devam eder. Hesapların yaklaşık %9'u
suçludur.

Normal hayat 90 gün boyunca gün gün üretilir: maaş, kira, mağaza alışverişi, arkadaşlar arası transfer ve
geri ödeme, ikinci el mal satışı, işletmeler arası tedarik ödemesi. Aklamaya benzeyen masum davranışlar
bilerek eklendi. Böylece sorun basit kurallarla çözülemez:

- maaş gününde işverenin onlarca kişiye para göndermesi (dağıtma),
- 9.000–9.950 TL'lik taksitler (bildirim eşiğinin hemen altı),
- maaşın birkaç saat içinde aileye aktarılması (hızlı geçiş),
- arkadaşlar arasında karşılıklı transfer (kısa döngü).

Her grup 90 gün içinde Tablo 12'deki türlerden rastgele 3–6 operasyon yapar. Bir dünyada yaklaşık 106.000
transfer vardır; bunların 280–365'i yasa dışıdır (55–62 operasyon). Bildirim eşiği 10.000 TL'dir.

| Tür | Akış | Bıraktığı iz |
|---|---|---|
| Eşik altına bölme (smurfing) | Paravan → organizatör → 3–10 katır, her biri 7.500–9.900 TL | Eşik altı tutarlar, kısa sürede çok alıcı |
| Toplama (fan-in) | Katırlar → toplayıcı, her biri 6.000–9.900 TL | Bir hesaba çok sayıda göndericiden benzer tutar |
| Dağıt-topla | Bölme ve 2–30 saat sonra katırlardan toplayıcıya ya da paravana | Para hızla geçer, dağılıp yeniden birleşir |
| Döngüsel aklama | Organizatör → paravanlar/katırlar → organizatör; paravanlar arası adımlar sahte faturalı | Para çıktığı hesaba döner |
| Katmanlama zinciri | 3–5 ara hesaptan geçen zincir, her adımda %0,5–5 eksilerek | Uzun, hızlı geçiş zinciri |
| Fazla fiyatlı mal (ticari aklama) | Paravan, sıradan bir malı olağan fiyat aralığının üst sınırının 2,5–8 katına satın alır | Fiyat piyasaya göre aşırı yüksek |

Table: Tablo 12. Sentetik dünyadaki aklama türleri.

## 6.2 Öznitelikler ve protokol

Her hesap için 21 öznitelik hesaplanır:

- giden ve gelen transferlerin sayısı, toplamı ve ortalaması,
- farklı karşı taraf sayısı,
- eşiğin hemen altındaki (7.500–9.999 TL) transferlerin oranı,
- gelen paranın 24 saat içinde dışarı çıkan oranı,
- bir günde en çok transfer, gece (00–06) işlem oranı, karşılıklılık,
- mal alım ve satım sayısı, mal fiyatının piyasa fiyatına en yüksek oranı,
- hesap yaşı, işletme olup olmadığı ve gelen-giden dengesi.

Elliptic'in aksine öznitelikler yalnız hesabın kendi işlemlerinden gelir; komşuluk bilgisini yalnız graf
modelleri kullanır. Graf, aralarında en az bir transfer olan hesap çiftlerinden kurulur.

Elliptic'teki zamansal bölmenin karşılığı olarak birbirinden bağımsız üç dünya kullanıldı: kişiler ve suç
grupları farklıdır, üç dünya tek grafta bağlantısız bileşenler olarak birleştirilir.

- Dünya 1: eğitim.
- Dünya 2: doğrulama (erken durdurma ve karar eşiği).
- Dünya 3: test.

Sinir ağlarına kantil dönüşümü uygulandı, dengesizlik stratejisi kullanılmadı ve her model 5 tohumla eğitildi.

| Model | PR-AUC | F1 | Bölme | Toplama | Dağıt-topla | Döngü | Katmanlama | Fazla fiyatlı mal |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| GraphSAGE | **0,792 ± 0,013** | **0,709** | 0,76 | **0,67** | **0,85** | 0,88 | **0,79** | 0,96 |
| Yönlü GraphSAGE | 0,778 ± 0,019 | 0,676 | 0,72 | 0,56 | 0,69 | 0,81 | 0,73 | 0,96 |
| GAT | 0,771 ± 0,032 | 0,708 | 0,73 | 0,56 | 0,77 | 0,91 | 0,77 | 0,99 |
| XGBoost | 0,728 ± 0,007 | 0,640 | 0,61 | 0,47 | 0,58 | 0,87 | **0,79** | **1,00** |
| GCN | 0,728 ± 0,002 | 0,657 | 0,75 | 0,60 | 0,82 | **0,93** | 0,77 | 0,99 |
| Rastgele Orman | 0,704 ± 0,002 | 0,633 | 0,66 | 0,51 | 0,66 | 0,84 | 0,73 | **1,00** |
| MLP | 0,698 ± 0,006 | 0,611 | 0,73 | 0,64 | 0,75 | 0,88 | 0,67 | 0,93 |

Table: Tablo 13. Sentetik test dünyası (dünya 3), 5 tohum ortalaması. Son altı sütun: o türde rol alan hesapların doğrulamada seçilen eşikte yakalanma oranı.

Sonuçlar Elliptic'ten farklıdır:

- **Graf modelleri açıkça önde.** GraphSAGE'in 5 tohumunun en kötüsü (0,776), XGBoost'un en iyisini (0,734)
  geçer. Bunun nedeni, burada Elliptic'teki toplulaştırılmış öznitelikler (AF) gibi komşuluğu kodlayan bir
  öznitelik olmamasıdır. MLP'den GraphSAGE'e farkın (0,698 → 0,792) tamamı graftan gelir; bu, Elliptic'in
  LF bulgusunun tekrarıdır.
- **Kazanç ağ yapısında iz bırakan türlerde yoğunlaşır.** Dağıt-topla 0,85'e 0,58, bölme 0,76'ya 0,61,
  toplama 0,67'ye 0,47'dir. İzin hesabın kendi işlemlerinde olduğu türlerde (fazla fiyatlı mal, döngü) fark
  yoktur.
- **GraphSAGE yine GCN'den iyi.** Mimari bulgu (Bölüm 5.5) burada da geçerlidir. Bu dünyada GCN bile MLP'yi
  geçer; suç grupları kendi aralarında işlem yaptığından komşuluk bilgilendiricidir.
- **Yönlü GraphSAGE kazanç sağlamadı.**

## 6.3 İzleme platformu

![Şekil 12. İzleme platformu. Solda transfer formu ve hazır senaryolar, ortada skor ve işlem akışı (her satırda iki modelin kararı ve gerçek durum), sağda seçili hesabın dosyası ve para ilişkileri ağı.](../sekiller/12_platform.png)

Platform yerel bir web uygulamasıdır (`python3 simulasyon/sunucu.py`). Oturum eğitimde hiç görülmemiş bir
dünyayla (tohum 7) 90. günde başlar ve kullanıcı iki şey yapabilir:

- **Elle transfer:** iki hesap arasında para ya da mal gönderir; isterse transferi "kara para" olarak etiketler.
- **Hazır senaryo:** altı türden birini başlatır. Senaryo, daha önce hiç suça karışmamış hesaplardan yeni bir
  grup kurar; katırlar sıradan müşterilerdir, paravanlar birkaç gün önce açılmış şirketlerdir. Böylece modeller
  grubu geçmiş suç kayıtlarından değil, yalnız yeni davranışından tanıyabilir. "Son grup devam etsin"
  seçeneğiyle aynı grup yeni bir operasyon yapar. Senaryo sürerken dünya normal hayatına devam eder; aynı
  sürede binlerce masum transfer de gerçekleşir.

Her transferden sonra öznitelikler ve graf yeniden hesaplanır, GraphSAGE ve XGBoost tüm hesapları yeniden
puanlar (yaklaşık 0,15 sn). Skoru doğrulama dünyasında seçilen eşiği geçen hesap şüpheli sayılır; göndereni ya
da alıcısı şüpheli olan transfer alarm üretir. Akışta her transferin yanında iki modelin kararı ve gerçek durum
görünür. Hesap dosyasında şunlar yer alır:

- iki modelin skoru ve eşiği,
- simülasyondaki gerçek rol,
- hesabın diğer hesaplardan en çok ayrıldığı davranışlar (yüzdelik sıraya göre; modelin iç açıklaması değildir),
- para ilişkileri ağı.

**Canlı sistemde öznitelik penceresi modelin bir parçasıdır.** Platformun ilk sürümünde öznitelikler tüm
geçmişten birikimli hesaplanıyordu. Oturum 50 gün ilerlediğinde sayımlar eğitim dünyalarındaki aralığın dışına
çıktı ve sonuçlar ayrıştı:

- GraphSAGE, normal bir günde işlem yapan 905 masum hesabın 812'sini şüpheli işaretledi.
- XGBoost etkilenmedi; ağaçlar eğitim aralığının dışında sabit kalır.

Öznitelikler son 90 günden (eğitim dünyalarının süresi) hesaplanınca yanlış alarm oranı %3'ün altına indi.
Bu, Bölüm 5.1 ve 5.8'deki bulgunun canlı karşılığıdır: sinir ağları eğitim dağılımının dışındaki girdilere
ağaçlardan çok daha duyarlıdır.

## 6.4 Canlı test sonuçları

Platformdaki senaryolar sistematik olarak koşuldu (`python3 simulasyon/canli_deney.py`):

- eğitimde görülmemiş üç dünya (tohum 7, 8, 9),
- her türden toplam 6 yeni grup, her grup art arda 3 operasyon,
- gruplar arasında bir günlük normal faaliyet.

Her operasyondan sonra grup üyelerinin şüpheli işaretlenme oranı ölçüldü.

| Tür | GraphSAGE 1. op. | 2. op. | 3. op. | XGBoost 1. op. | 2. op. | 3. op. |
|---|--:|--:|--:|--:|--:|--:|
| Eşik altına bölme (smurfing) | **0,31** | **0,47** | **0,44** | 0,08 | 0,27 | 0,26 |
| Toplama (fan-in) | 0,17 | 0,14 | 0,19 | 0,19 | 0,19 | 0,29 |
| Dağıt-topla | **0,55** | **0,83** | **0,92** | 0,29 | 0,55 | 0,68 |
| Döngüsel aklama | 0,36 | 0,51 | 0,79 | **0,61** | **0,89** | **0,90** |
| Katmanlama zinciri | 0,27 | 0,51 | 0,54 | 0,47 | 0,56 | 0,60 |
| Fazla fiyatlı mal (ticari aklama) | 0,75 | 0,67 | 0,56 | 0,69 | **0,83** | **0,89** |
| **Tümü** | 0,40 | 0,52 | 0,57 | 0,39 | 0,55 | 0,60 |
| En az bir üyesi işaretlenen grup | 0,83 | 0,92 | 0,92 | 0,78 | 0,97 | 0,97 |

Table: Tablo 14. Canlı test: operasyon sonunda grup üyelerinin şüpheli işaretlenme oranı (1., 2., 3. operasyon). Her hücre 6 grubun ortalamasıdır.

Senaryodan önce grup üyelerinin %3'ten azı işaretliydi (GraphSAGE 0,027, XGBoost 0,013). Normal bir günde
masum hesapların işaretlenme oranı iki modelde de aynıdır: %2,7 ± 0,7.

- **Canlı test, çevrimdışı testten zordur ama tekrar eden davranış yakalanır.** Test dünyasındaki gruplar 90
  günde 3–6 operasyon yapmıştı. Canlı testte grubun geçmişi temizdir ve ilk operasyondan sonra üyelerin
  ancak %40'ı işaretlenir. Operasyon tekrarlandıkça oran artar: GraphSAGE'de %40 → %52 → %57, XGBoost'ta
  %39 → %55 → %60. Grup düzeyinde tablo daha iyidir: ilk operasyondan sonra grupların %83'ünde (GraphSAGE) en
  az bir üye işaretlenir. Analist bu üyenin dosyasından ağı açarak grubun kalanına ulaşabilir.
- **Toplamda iki model başa baş; fark aklama türünde.** GraphSAGE ağ yapısında iz bırakan türlerde açıkça
  öndedir: bölmede ilk operasyonda %31'e %8, dağıt-toplada %55 → %92'ye %29 → %68. XGBoost ise izin hesabın
  kendisinde olduğu türlerde öndedir: döngüde ilk operasyonda %61'e %36, fazla fiyatlı malda üçüncü
  operasyonda %89'a %56.
- **Toplama her iki model için de zordur (%14–29).** Bir katırın tek bir küçük transferi, masum bir ödemeden
  ayırt edilemez.
- **Kesinliği taban oranı belirler.** Bir oturumda binlerce masum hesaba karşı birkaç düzine suçlu vardır.
  %2,7'lik yanlış alarm oranı bile, şüpheli listesindeki hesapların çoğunun masum olması demektir. Gerçek
  izleme sistemlerindeki baskın sorun da budur.

İki modelin farklı türlerde güçlü olması, Bölüm 5.7'deki istifleme sonucunu somutlaştırır: GNN skoru ağaç
modeline eklendiğinde ikisinden de iyi olur, çünkü ikisi farklı aklama izlerini yakalar.

**Sınırlılıklar.**

- Sentetik dünya bizim varsayımlarımızı yansıtır ve türler ders kitabı örnekleridir; gerçek suç grupları
  izlendiklerini fark edip davranışlarını değiştirir.
- Canlı testte hücre başına 6 grup vardır; tür bazındaki farklar gürültülüdür, yalnız büyük farklar
  yorumlanmalıdır.
- Platformdaki modeller oturum boyunca sabittir; yeni etiketlerle çevrimiçi yeniden eğitim yapılmaz.

# 7. Tartışma

**Ağ tabanlı modeller topolojik ilişkileri yakalıyor mu?** Evet; ama kazanç mimariye bağlı ve koşullu.
Kanıtlar beş yerden gelir:

1. Kenarlar derece korunarak karıştırıldığında GNN'lerin başarısı düşer (Bölüm 5.5). Modeller gerçek
   bağlantılara dayanmaktadır.
2. GraphSAGE, aynı öznitelikleri gören MLP'yi istatistiksel olarak anlamlı biçimde geçer (Bölüm 5.6).
3. Kazanç, yasa dışı bir işlemle doğrudan para alışverişi olan işlemlerde yoğunlaşır. Komşuluğu bilgisiz
   olan işlemlerde modeller birbirine yakındır.
4. GraphSAGE, yalnız yerel özniteliklerle, Elliptic'teki 72 elle hazırlanmış komşuluk özniteliğinin sağladığı
   bilgiyi kendisi öğrenir; hatta onları gören MLP'yi biraz geçer.
5. Para akışının yönünü ayrı ağırlıklarla kullanan yönlü GraphSAGE, yönsüzüne göre küçük ama anlamlı bir
   kazanç sağlar ve en iyi ağaç modeliyle başa baş gelir.

Graf modellerinin güçlü tablo modellerini (XGBoost, Rastgele Orman) tek başına geçememesinin üç nedeni
vardır. (i) Elliptic'in toplulaştırılmış öznitelikleri bir adım komşuluğu zaten kodlar; ağaçlar bu bilgiyi
öznitelik mühendisliğiyle alır. (ii) Yasa dışı işlemlerin yalnız %30'unun bilgilendirici (etiketli yasa dışı)
bir komşusu vardır ve dereceleri düşüktür. (iii) Asıl zorluk topolojik değil zamansaldır: test dönemindeki
hatanın büyük kısmı, statik hiçbir modelin aşamadığı karanlık pazar kapanışından kaynaklanır.

**Mimari, "graf mı tablo mu" sorusundan daha önemli.** Aynı graf bilgisiyle GCN ve GAT MLP'nin gerisinde
kalırken GraphSAGE ve yönlü GraphSAGE önüne geçer. Belirleyici fark, düğümün kendi temsilinin komşularınkiyle
aynı ağırlıkla karıştırılıp karıştırılmamasıdır; dikkat mekanizması (GAT) bu karıştırmayı ortadan kaldırmadığı
için sorunu çözmez. Dolandırıcılık gibi azınlık sınıfının seyrek ve düşük dereceli olduğu problemlerde, kendi
sinyalini ayrı ağırlıkla koruyan mimariler (GraphSAGE, Dir-GNN [12], H2GCN [8]) tercih edilmelidir.

**Graf ve ağaç birbirinin rakibi değil, tamamlayıcısıdır.** En yüksek PR-AUC (0,804), XGBoost'a katlama dışı
üretilmiş GraphSAGE skoru eklenerek elde edildi. Aynı skor naif biçimde (örneklem içi) eklendiğinde ise
başarı düştü. Bu, istiflemenin bilinen ama sık atlanan bir kuralının pratikte ne kadar önemli olduğunu
gösterir: GNN çıktısını başka bir modele veren her çalışma, bu çıktıyı eğitim etiketlerinden bağımsız
üretmelidir.

**Dağılım kayması altında ön işleme kritik.** Statik deneylerdeki en büyük tekil etki bir mimari ya da kayıp
fonksiyonundan değil, ön işlemeden geldi: kantil dönüşümü sinir ağlarının PR-AUC'sini ~0,3 artırdı. Ağaç
modellerinin Elliptic'teki bilinen üstünlüğünün bir kısmı, uç değerlere karşı doğal dayanıklılıklarından
kaynaklanıyor olabilir.

**Kayma, yeniden eğitimle kısmen aşılabiliyor; ama her model aynı hızda uyum sağlamıyor.** Her test adımında
yeniden eğitilen XGBoost, karanlık pazar kapanışından birkaç adım sonra yeni örüntüyü yakaladı (tüm test
PR-AUC'si 0,802 → 0,913). GraphSAGE ise neredeyse hiç uyum sağlayamadı. Hızlı değişen bir dolandırıcılık
ortamında modelin ne kadar iyi olduğu kadar, **ne kadar hızlı güncellenebildiği** de belirleyicidir.

**Dengesizlik stratejileri birer eşik ayarıdır.** Sınıf ağırlığı, Focal Loss'taki α ve ağırlıklı örnekleme,
beş sinir ağının hepsinde modelin sıralamasını değil, olasılıkların ölçeğini değiştirdi. Bu nedenle
stratejiler eşikten bağımsız bir ölçütle (PR-AUC) karşılaştırılmalı, karar eşiği ise ayrıca ve açıkça
seçilmelidir. Ağırlıklı örneklemenin, beklenen değerde ağırlıklı kayıpla aynı amaç fonksiyonunu optimize
ettiği deneylerle de doğrulandı. Focal Loss'un odaklama terimi (γ) bu veri setinde katkı sağlamadı.

**Eşik de kayar.** Doğrulama dönemi test döneminden "kolay"dır: güçlü modellerde doğrulama PR-AUC'leri
0,95–0,99, test PR-AUC'leri ~0,78'dir. Doğrulamada seçilen eşik bazen testte ciddi zarar verir. Örneğin sınıf
ağırlıksız Rastgele Orman AF'nin F1'i 0,5 eşiğinde 0,757 iken, doğrulamada seçilen eşikte (ortalama 0,33) 0,499'a
düşer. Kayan pencerede de Rastgele Orman'ın sıralaması toparlanırken sabit eşik onu yanılttı. Uygulamada
eşiğin düzenli olarak yeniden ayarlanması ya da sabit bir uyarı bütçesiyle (ör. günde en şüpheli k işlem)
çalışılması daha güvenlidir.

**Sınırlılıklar.**

- Tek bir gerçek veri seti kullanıldı ve düğümler hesap değil işlem; döngüsel kara para aklama örüntüleri bu
  grafta görünmez. Hesap düzeyindeki sentetik dünya (Bölüm 6) bunu kısmen telafi eder ama sentetiktir.
- Hiperparametreler (gizli boyut 64, öğrenme hızı 0,01) kapsamlı biçimde aranmadı. Ön işleme ve Focal
  parametreleri dışındaki seçimler sabit tutuldu. Kayan pencerede GraphSAGE'in zayıf uyumu, daha yüksek öğrenme
  hızı, son adımlara ağırlık veren örnekleme ya da önceki modelden ince ayar gibi seçeneklerle iyileşebilir;
  bunlar denenmedi.
- Doğrulama dönemi kolay olduğundan doğrulamaya dayalı seçimler zayıf bilgilendiricidir.
- Bootstrap, test düğümlerinin bağımsız olduğunu varsayar; aynı zaman adımındaki işlemler arasındaki
  bağımlılık güven aralıklarını olduğundan dar gösterebilir.
- Kayan pencere deneyi 3 tohumla ve üç yapılandırmayla sınırlıdır; etiketlerin bir adım gecikmeyle geldiği
  varsayımı iyimserdir.

# 8. Sonuç ve Gelecek Çalışmalar

Bu projede Elliptic Bitcoin işlem grafında yasa dışı işlem tespiti için dört graf sinir ağı (GCN, GraphSAGE,
GAT, yönlü GraphSAGE) dört tablo tabanlı modelle (Lojistik Regresyon, Rastgele Orman, XGBoost, MLP) aynı
zamansal protokolde karşılaştırıldı. Dört dengesizlik stratejisi, topoloji ve ön işleme ablasyonları,
istifleme, kayan pencereyle yeniden eğitim ve istatistiksel karşılaştırmalar yapıldı; tüm sonuçlar bağımsız
tekrar koşularıyla birebir yeniden üretildi. Başlıca sonuçlar:

1. En iyi GNN (yönlü GraphSAGE, yalnız yerel öznitelik, PR-AUC 0,790) ile en iyi ağaç modeli (XGBoost, tüm
   öznitelikler, 0,791) istatistiksel olarak başa baştır. F1'de Rastgele Orman (0,800) öndedir.
2. Grafın katkısı mimariye bağlıdır. Düğümün kendi sinyalini ayrı ağırlıkla koruyan GraphSAGE ve yönlü
   GraphSAGE, aynı öznitelikleri gören MLP'yi geçer, elle hazırlanmış komşuluk özniteliklerinin sağladığını
   kendisi öğrenir ve yasa dışı komşusu olan işlemlerde daha çok yasa dışı işlem yakalar. Kendi sinyalini
   komşularla aynı ağırlıkla karıştıran GCN ve GAT ise graf kullanmayan modelin gerisinde kalır; dikkat
   mekanizması bunu düzeltmez. Para akışının yönü küçük ama anlamlı bir katkı sağlar.
3. Graf ve ağaç birlikte en iyisidir: katlama dışı üretilen GNN skoru XGBoost'a eklendiğinde PR-AUC 0,804'e
   çıkar (ikisinden de anlamlı biçimde iyi). Aynı skor naif biçimde eklendiğinde sızıntı nedeniyle zarar verir.
4. Sınıf ağırlığı, Focal Loss ve ağırlıklı örnekleme sıralamayı değiştirmez, karar eşiğini kaydırır. Ağırlıklı
   örnekleme, kuramsal olarak öngörüldüğü gibi ağırlıklı kayıpla aynı sonucu verir.
5. Zamansal kayma baskın zorluktur. Sinir ağları ancak uç değerleri sınırlayan bir ön işlemeyle (kantil
   dönüşümü) rekabetçi olur; karanlık pazar kapanışından sonra statik modellerin hepsi çöker. Her adımda
   yeniden eğitilen XGBoost birkaç adım sonra toparlanır (tüm test PR-AUC'si 0,802 → 0,913), GraphSAGE ise
   toparlanamaz.
6. Aynı sistem hesap düzeyinde sentetik bir transfer dünyasında yeniden eğitilip canlı bir izleme platformunda
   denendi. Öznitelikler komşuluğu kodlamadığında graf modelleri açıkça öne geçer (GraphSAGE 0,792, XGBoost
   0,728). Canlı testte iki model toplamda başa baştır ama farklı aklama türlerini yakalar. Canlı bir
   sistemde öznitelik penceresi modelin parçasıdır: birikimli öznitelikler zamanla sinir ağını eğitim
   dağılımının dışına iter.

**Gelecek çalışmalar.**

- **Cüzdan düzeyinde graf:** Elliptic++ [7] ile hesap (adres) düzeyinde çalışmak; döngüsel aklama
  örüntülerinin bu düzeyde görünür olması beklenir.
- **Zamansal GNN'ler ve hızlı uyum:** EvolveGCN [6] ya da TGN gibi zamanı modelleyen mimariler; kayan pencerede
  GNN'in daha hızlı uyum sağlaması için son adımlara ağırlık veren ya da önceki modelden ince ayar yapan
  eğitim stratejileri.
- **Heterofiliye dayanıklı mimariler:** H2GCN gibi, komşu ve öz temsili ayrı tutan diğer yapıların denenmesi.
- **Eşik yönetimi:** kayan pencerede eşiğin de her adımda yeniden ayarlanması ya da sabit uyarı bütçesiyle
  değerlendirme.
- **IEEE-CIS:** kart, cihaz ve e-posta gibi ortak özniteliklerden graf kurularak aynı karşılaştırmanın
  tekrarlanması.
- **Platformda birleşik model ve çevrimiçi öğrenme:** iki modelin skorlarını istifleyen bir karar ve
  analistin onayladığı etiketlerle oturum içinde yeniden eğitim.

# Kaynakça

1. M. Weber, G. Domeniconi, J. Chen, D. K. I. Weidele, C. Bellei, T. Robinson, C. E. Leiserson. *Anti-Money
   Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics.* KDD
   Workshop on Anomaly Detection in Finance, 2019. arXiv:1908.02591.
2. T. N. Kipf, M. Welling. *Semi-Supervised Classification with Graph Convolutional Networks.* ICLR, 2017.
3. W. L. Hamilton, R. Ying, J. Leskovec. *Inductive Representation Learning on Large Graphs.* NeurIPS, 2017.
4. T. Chen, C. Guestrin. *XGBoost: A Scalable Tree Boosting System.* KDD, 2016.
5. T.-Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollár. *Focal Loss for Dense Object Detection.* ICCV, 2017.
6. A. Pareja ve ark. *EvolveGCN: Evolving Graph Convolutional Networks for Dynamic Graphs.* AAAI, 2020.
7. Y. Elmougy, L. Liu. *Demystifying Fraudulent Transactions and Illicit Nodes in the Bitcoin Network for
   Financial Forensics.* KDD, 2023.
8. J. Zhu, Y. Yan, L. Zhao, M. Heimann, L. Akoglu, D. Koutra. *Beyond Homophily in Graph Neural Networks:
   Current Limitations and Effective Designs.* NeurIPS, 2020.
9. L. van der Maaten, G. Hinton. *Visualizing Data using t-SNE.* JMLR, 2008.
10. M. Fey, J. E. Lenssen. *Fast Graph Representation Learning with PyTorch Geometric.* ICLR Workshop, 2019.
11. P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò, Y. Bengio. *Graph Attention Networks.* ICLR, 2018.
12. E. Rossi, B. Charpentier, F. Di Giovanni, F. Frasca, S. Günnemann, M. Bronstein. *Edge Directionality
    Improves Learning on Heterophilic Graphs.* Learning on Graphs Conference (LoG), 2023.
13. D. H. Wolpert. *Stacked Generalization.* Neural Networks, 5(2), 1992.
14. J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy, A. Bouchachia. *A Survey on Concept Drift Adaptation.* ACM
    Computing Surveys, 46(4), 2014.

# Ek A — Yeniden üretim

```bash
./kurulum.sh                         # sanal ortam, paketler ve birim testleri
python3 demo.py                      # ~1 dk: en iyi iki modelin eğitimi ve test sonuçları
python3 demo.py tahmin 30179316      # tek bir işlem için tahmin ve komşuluk çizimi
python3 deneyler/calistir.py hepsi   # tüm deneyler (birkaç saat)
python3 deneyler/raporla.py          # şekiller ve tablolar
python3 simulasyon/egit.py           # ~2,5 dk: sentetik dünyada eğitim ve test (Tablo 13)
python3 simulasyon/canli_deney.py    # ~2 dk: platformdaki canlı test (Tablo 14)
python3 simulasyon/sunucu.py         # izleme platformu: http://localhost:8765
```

Tüm ham sonuçlar `sonuclar/kosular.csv` (koşu başına bir satır), `sonuclar/zaman_adimi.csv` (koşu × test
zaman adımı), `sonuclar/kayan.csv` (kayan pencere) ve `sonuclar/tekrar_kontrol.csv` (yeniden üretilebilirlik)
dosyalarındadır. Sentetik dünya sonuçları `sonuclar/simulasyon.json` ve `sonuclar/canli.json`'dadır.

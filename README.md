# İşlem Ağlarında Dolandırıcılık Tespiti — Graf Sinir Ağları

Yapay Sinir Ağları dersi dönem projesi. Bitcoin işlem ağında yasa dışı (kara para aklama, dolandırıcılık,
fidye yazılımı vb.) işlemleri; graf sinir ağları (GCN, GraphSAGE, GAT, yönlü GraphSAGE) ile klasik tablo tabanlı sınıflandırıcıları
(Lojistik Regresyon, Rastgele Orman, XGBoost, MLP) karşılaştırarak tespit eder. Aşırı dengesiz sınıf dağılımı
için düz BCE, sınıf ağırlıklı BCE, Focal Loss ve ağırlıklı örnekleme kıyaslanır.

Ayrıntılı rapor: [rapor/rapor.md](rapor/rapor.md) (PDF: `rapor/rapor.pdf`).

Sistemi canlı denemek için bir de **işlem izleme platformu** var: sanal bir bankada iki hesap arasında para ya da
mal gönderilir, hazır kara para aklama senaryoları başlatılır ve iki modelin her transfer için verdiği karar
anında izlenir ([aşağıda](#canlı-test-platformu)).

## Sonuçlar (özet)

Test dönemi (zaman adımı 35–49), 5 tohum ortalaması. Tüm tablolar: [sonuclar/tablolar.md](sonuclar/tablolar.md).

| Model | Öznitelik | PR-AUC | F1 |
|---|---|---|---|
| XGBoost + katlama dışı GraphSAGE skoru | AF | **0,804** | — |
| XGBoost | AF | 0,791 | 0,751 |
| Yönlü GraphSAGE | LF | 0,790 | 0,755 |
| GraphSAGE | LF | 0,786 | 0,712 |
| Rastgele Orman | AF | 0,778 | **0,800** |
| MLP | AF | 0,777 | 0,708 |
| GAT | LF | 0,754 | 0,685 |
| GCN | LF | 0,740 | 0,629 |
| Lojistik Regresyon | AF | 0,263 | 0,361 |

- En iyi GNN (yönlü GraphSAGE, hazır komşuluk öznitelikleri olmadan) ile en iyi ağaç modeli başa baş (bootstrap).
- Grafın katkısı mimariye bağlı: düğümün kendi sinyalini ayrı ağırlıkla tutan GraphSAGE, MLP'yi anlamlı biçimde
  geçiyor ve 72 elle hazırlanmış komşuluk özniteliğinin bilgisini kendisi öğreniyor. Kendi sinyalini komşularla
  karıştıran GCN ve GAT ise kenarsız hâllerinin bile gerisinde kalıyor.
- GNN skoru ağaç modeline yalnız katlama dışı (out-of-fold) üretilirse yarıyor; naif eklendiğinde sızıntı yüzünden
  zarar veriyor.
- Dengesizlik stratejileri (sınıf ağırlığı, Focal Loss, ağırlıklı örnekleme) sıralamayı değiştirmiyor, eşiği
  kaydırıyor. Ağırlıklı örnekleme ile ağırlıklı kayıp beklenen değerde aynı.
- Sinir ağları için kantil dönüşümü kritik (test dönemindeki uç değerler). Karanlık pazar kapanışından (t=43)
  sonra statik modellerin hepsi çöküyor; her adımda yeniden eğitilen XGBoost birkaç adımda toparlanıyor
  (PR-AUC 0,802 → 0,913), GraphSAGE toparlanamıyor.
- Seçilen yapılandırmaların 40 tekrar koşusu kayıtlı sonuçları birebir verdi.

## Sorular

1. Graf yapısını kullanan modeller, aynı öznitelikleri gören tablo modellerine göre ne kazandırıyor?
2. Kazanç gerçekten topolojiden mi geliyor? (Kenarları derece korunarak karıştırınca ne oluyor?)
3. Yalnız yerel öznitelikleri gören bir GNN, elle hazırlanmış komşuluk özniteliklerini öğrenebiliyor mu?
4. Dengesizlik stratejileri sıralama kalitesini mi (PR-AUC) yoksa yalnız karar eşiğini mi değiştiriyor?
5. Dikkat mekanizması (GAT) ya da para akışının yönü (yönlü GraphSAGE) fark yaratıyor mu?
6. GNN çıktısı ağaç modeline sızıntısız nasıl eklenir? Her adımda yeniden eğitim zamansal kaymayı aşar mı?

## Hızlı başlangıç

```bash
./kurulum.sh                     # bir kez: sanal ortam, paketler (PyTorch ~120 MB), birim testleri
python3 demo.py                  # ~1 dk: veri (ilk seferde ~150 MB iner), iki model eğitilir, test sonuçları
python3 demo.py ornek            # denemek için ilginç işlem numaraları
python3 demo.py tahmin 30179316  # bir işlemin yasa dışı olasılığı + para akışı komşuluğunun çizimi
```

Terminal kullanmadan: Finder'da **`Demo.command`** dosyasına çift tıklayın (gerekirse kurulumu da yapar).

Demo, raporun ana tablosundaki en iyi iki modeli eğitir: XGBoost (tüm öznitelikler) ve yönlü GraphSAGE (yalnız
yerel öznitelikler). Modeller `modeller/`, komşuluk çizimleri `demo_cikti/` altına kaydedilir.
`python3 demo.py tahmin <no> --yeniden` kayıtlı modelleri diskten yükleyip olasılıkları yeniden hesaplar.

Betikler hangi klasörden ve hangi `python3` ile çalıştırılırsa çalıştırılsın, paketler o Python'da yoksa
kendiliğinden projenin sanal ortamına (`.venv`) geçer.

## Canlı test platformu

```bash
python3 simulasyon/sunucu.py     # http://localhost:8765 tarayıcıda açılır
```

Arayüz iki sayfadan oluşur. **Proje** (`/`) problemi, veriyi, modelleri, altı bulguyu şekilleriyle ve canlı test
sonuçlarını sade bir dille anlatır; rapor PDF'i oradan iner (`/rapor.pdf`). **Canlı test** (`/canli`) aşağıdaki
platformdur; "Rehberli turu başlat" ile altı adımda gezdirir.

Terminal kullanmadan: Finder'da **`Platform.command`** dosyasına çift tıklayın. İlk açılışta platform modelleri
eğitilir (~2,5 dk), sonraki açılışlar birkaç saniye sürer. Platform yalnız bu bilgisayardan (127.0.0.1) erişilen
yerel bir sunucudur; kapatmak için terminalde Ctrl+C.

![İzleme platformu](sekiller/12_platform.png)

- **Transfer yap:** iki hesap seçip (ad ya da hesap no ile arama) para gönderin ya da mal satışı yapın.
  "Kara para" kutusu, transferin gerçekte yasa dışı olduğunu simülasyona söyler; modeller bunu görmez.
- **Hazır senaryolar:** eşik altına bölme, toplama, dağıt-topla, döngüsel aklama, katmanlama zinciri, fazla
  fiyatlı mal. Her senaryo daha önce hiç suça karışmamış hesaplardan yeni bir suç grubu kurar; "Son grup yeni
  bir operasyonla devam etsin" ile aynı grup tekrar eder. "Bir günlük normal faaliyet" yanlış alarmı ölçer.
- **İşlem akışı:** her transferde GraphSAGE ve XGBoost'un kararı (alarm/temiz, risk skoru) ve gerçek durum.
  Soldaki siyah çizgi, iki modelin farklı karar verdiği satırları gösterir.
- **Skor:** oturumda işlem yapan hesaplar üzerinden yakalanan, kaçırılan, yanlış alarm, duyarlılık, kesinlik.
- **Hesap dosyası:** bir hesaba tıklayınca iki modelin skoru ve eşiği, gerçek rolü, öne çıkan davranışları ve
  para ilişkileri ağı.

Neden ayrı eğitim: Elliptic'teki 165 öznitelik anonimdir; yeni bir transfer için hesaplanamaz. Bu yüzden aynı
sistem (aynı modeller, eğitim, erken durdurma ve eşik seçimi) hesap düzeyinde sentetik bir transfer dünyasında
yeniden eğitilir: 1.640 hesap, 90 günde ~106.000 transfer, 14 suç grubu ve aklamaya benzeyen masum davranışlar
(maaş günü dağıtma, eşik altı taksit, maaşı hemen aileye aktarma). Dünya 1'de eğitim, 2'de doğrulama, 3'te test.

| | GraphSAGE | XGBoost |
|---|---|---|
| Sentetik test dünyası, PR-AUC (5 tohum) | **0,792 ± 0,013** | 0,728 ± 0,007 |
| Canlı test: 1. / 3. operasyon sonunda işaretlenen grup üyesi | 0,40 / 0,57 | 0,39 / 0,60 |
| Canlı test: normal günde yanlış alarm (masum hesap oranı) | %2,7 | %2,7 |

Canlı testte (geçmişi temiz yeni gruplar) iki model toplamda başa baş, ama farklı türleri yakalıyor: GraphSAGE
eşik altına bölme ve dağıt-toplada, XGBoost döngüsel aklama ve fazla fiyatlı malda önde. Ayrıntı: raporun
6. bölümü.

```bash
python3 simulasyon/egit.py          # ~2,5 dk: eğitim + test dünyası sonuçları (sonuclar/simulasyon.json)
python3 simulasyon/canli_deney.py   # ~2 dk: platform senaryolarının sistematik testi (sonuclar/canli.json)
```

## Kurulum ayrıntıları

`kurulum.sh` önce `uv`'yi, yoksa `python3.12 -m venv` + `pip`'i kullanır. Bağlantı yavaşsa ve PyTorch indirmesi
zaman aşımına düşerse, PyTorch dosyasını `curl` ile kaldığı yerden sürdürerek indirir ve PyPI'daki SHA-256 ile
doğrular. Veri indirme de yarıda kalırsa kaldığı yerden sürer. Sürümler `requirements.txt`'te sabittir.
XGBoost macOS'ta OpenMP ister: hata verirse `brew install libomp`.

## Tüm deneyler

```bash
python3 deneyler/calistir.py hepsi    # tüm deneyler (M2 CPU'da birkaç saat; adımlar ayrı süreçlerde)
python3 deneyler/raporla.py           # şekiller (sekiller/) ve tablolar (sonuclar/tablolar.md)
./rapor/pdf_olustur.sh                # rapor.md -> PDF (pandoc + Google Chrome)
.venv/bin/python -m unittest discover -s testler -t .   # birim testleri (veri gerekmez)
```

Deneyler tek tek de çalıştırılabilir: `veri`, `tablo`, `weber`, `focal`, `ana`, `topoloji`, `onisleme`,
`gomme`, `hibrit`, `tsne`, `tekrar`, `tekrar_agac`, `oof`, `yigin`, `kayan`, `kayan_agac`
(ör. `python3 deneyler/calistir.py ana`). Her koşu `sonuclar/kosular.csv`'ye eklenir; yarıda kesilirse yeniden
başlatınca biten koşular atlanır. İş paralel süreçlere bölünebilir: `--tohum 3 4`, `ana --strateji focal`;
`IPLIK` ortam değişkeni torch iş parçacığı sayısını belirler.

macOS notu: PyTorch ve XGBoost aynı süreçte ayrı OpenMP kopyaları yükleyip kilitlenir. Bu yüzden tablo
modelleri, hibrit ve t-SNE adımları torch'u hiç yüklemeyen ayrı süreçlerde çalışır (`hepsi` ve demo bunu
kendisi yapar).

## Dizin yapısı

```
demo.py          hızlı demo: eğit, değerlendir, tek işlem için tahmin ve komşuluk çizimi
kurulum.sh       tek komutla kurulum;  Demo.command, Platform.command: Finder'dan çift tıklama
src/
  ortam.py       betiklerin her klasörden / her python3 ile çalışması (.venv'e geçiş)
  veri.py        Elliptic indirme/okuma, zamansal bölme, LF/AF öznitelik kümeleri, graf varyantları
  modeller.py    MLP, GCN, GraphSAGE, GAT, yönlü GraphSAGE (aynı derinlik ve genişlik)
  kayiplar.py    Focal Loss, sınıf ağırlıklı BCE, dengeli örnekleme
  egitim.py      tam graf eğitimi, doğrulama PR-AUC'si ile erken durdurma
  tablo.py       Lojistik Regresyon, Rastgele Orman, XGBoost
  metrikler.py   kesinlik/duyarlılık/F1, PR-AUC, eşik seçimi, zaman adımı bazlı F1
simulasyon/
  dunya.py       sentetik transfer dünyası: hesaplar, normal hayat, suç grupları, aklama türleri
  oznitelik.py   hesap öznitelikleri (21) ve hesap grafı, isteğe bağlı kayan pencere
  egit.py        üç dünyada eğitim/doğrulama/test, platform modellerinin kaydı
  canli.py       canlı oturum: transfer, senaryo, yeniden puanlama, skor, hesap dosyası
  sunucu.py      yerel web sunucusu (yalnız standart kütüphane);  web/: arayüz
  canli_deney.py platform senaryolarının sistematik testi
  xgb_isci.py    XGBoost'u ayrı süreçte çalıştırır (macOS OpenMP çakışması)
deneyler/
  calistir.py    tüm deneyler
  raporla.py     şekiller ve tablolar
testler/         birim testleri
modeller/        demonun ve platformun (modeller/simulasyon/) kaydettiği eğitilmiş modeller
sonuclar/        ham sonuçlar (CSV/JSON), test olasılıkları
sekiller/        rapordaki şekiller
rapor/           proje raporu
```

## Deney protokolü (özet)

- **Bölme:** zaman adımı 1–29 eğitim, 30–34 doğrulama, 35–49 test. Test dönemi Weber ve ark. (2019) ile aynı.
- **Öznitelikler:** LF = 93 yerel öznitelik, AF = LF + 72 toplulaştırılmış komşuluk özniteliği.
  Zaman adımı öznitelik olarak kullanılmaz. Sinir ağlarına kantil dönüşümü uygulanır, ağaçlar ham değerle çalışır.
- **Model seçimi:** erken durdurma ve dengesizlik stratejisi seçimi doğrulama PR-AUC'sine göre; karar eşiği
  doğrulamada F1'i en yükselten değer. Test kümesine yalnız son raporda bakılır.
- **Tekrar:** her yapılandırma 5 tohumla; ortalama ± standart sapma raporlanır.

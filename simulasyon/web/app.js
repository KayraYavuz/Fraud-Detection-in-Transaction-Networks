"use strict";

// ------------------------------------------------------------------ sabitler ve yardımcılar
// ekranda modelin ne yaptığı yazar ("Ağ modeli"); teknik adı küçük harfle yanında durur
const MODELLER = [
  { kod: "gnn", sinif: "graf", ad: "Ağ modeli", kisa: "Ağ", teknik: "GraphSAGE", renk: "#2F4AC0",
    bakar: "hesabın kiminle para alışverişi yaptığına da bakar" },
  { kod: "xgb", sinif: "tablo", ad: "Tablo modeli", kisa: "Tablo", teknik: "XGBoost", renk: "#9A6B12",
    bakar: "yalnız hesabın kendi işlemlerine bakar" },
];
const MODEL = Object.fromEntries(MODELLER.map((m) => [m.kod, m]));
const ACIKLAMA = {
  parcalama: "Büyük bir tutar 10.000 TL'nin hemen altında parçalara bölünüp katırlara dağıtılır.",
  toplama: "Birçok katır küçük tutarları tek bir toplayıcı hesaba gönderir.",
  dagit_topla: "Para katırlara dağıtılır, birkaç saat sonra başka bir hesapta yeniden toplanır.",
  dongu: "Para paravan şirketler üzerinden dolaşıp ilk hesaba geri döner; bazı adımlar sahte faturalı.",
  katmanlama: "Para uzun bir hesap zinciri boyunca hızla aktarılır, kaynağı bulanıklaşır.",
  ticari: "Paravan şirket sıradan malları piyasa fiyatının birkaç katına satın alır.",
  normal_gun: "Maaş, kira, alışveriş, arkadaş transferleri. Masum hesaplarda yanlış alarmı ölçer.",
};
// her aklama türünün izi nerede: ağda mı, tek hesabın işlemlerinde mi (senaryo özetinde anlatılır)
const IZ = {
  parcalama: "İz: organizatör kısa sürede birçok hesaba eşiğin hemen altında para gönderiyor. Her katır tek bir " +
    "transfer aldığı için tek başına masum görünür; organizatöre ancak ağ üzerinden bağlanır.",
  toplama: "İz: birçok hesaptan tek bir hesaba benzer tutarlar. Her katır yalnız bir küçük transfer yaptığı için " +
    "bu tür iki model için de zordur.",
  dagit_topla: "İz: para dağılıp birkaç saat içinde başka bir hesapta yeniden toplanıyor. Bu iz tek bir hesapta " +
    "değil, hesaplar arasındaki ağda.",
  dongu: "İz: büyük tutar birkaç hesaptan hızla geçip başladığı hesaba dönüyor; paravanlar arasında sahte " +
    "faturalı satış var.",
  katmanlama: "İz: büyük tutar birkaç saat arayla bir zincir boyunca aktarılıyor; her ara hesap parayı hemen " +
    "dışarı çıkarıyor.",
  ticari: "İz: malın fiyatı piyasanın birkaç katı. Bu iz tek bir işlemin içinde görülür.",
};
const ROL = {
  normal: "Normal müşteri", organizator: "Organizatör", toplayici: "Toplayıcı",
  katir: "Katır (para taşıyıcı)", paravan: "Paravan şirket", "senaryo (elle)": "Elle kara para işaretlendi",
};
const ROL_ACIKLAMA = {
  normal: "Hiçbir suça karışmamış sıradan bir müşteri.",
  organizator: "Kara parayı sisteme sokan grup üyesi; sıradan hayatına da devam eder.",
  toplayici: "Aklanan paranın en sonda toplandığı grup üyesi.",
  katir: "Hesabını gruba kullandıran, parayı alıp başka hesaba aktaran kişi.",
  paravan: "Gerçek bir işi olmayan, birkaç gün ya da hafta önce açılmış şirket.",
  "senaryo (elle)": "Siz bu hesabın bir transferini kara para olarak işaretlediniz.",
};
const SVG_NS = "http://www.w3.org/2000/svg";
const azHareket = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const sayiBicim = new Intl.NumberFormat("tr-TR", { maximumFractionDigits: 0 });
const ondalik = new Intl.NumberFormat("tr-TR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

const $ = (s, k = document) => k.querySelector(s);
const sayi = (n) => sayiBicim.format(n);
const para = (n) => `${sayiBicim.format(Math.round(n))} TL`;
const risk = (p) => ondalik.format(p);
const yuzde = (p) => (p == null ? "—" : `%${Math.round(p * 100)}`);
const bekle = (ms) => new Promise((r) => setTimeout(r, ms));

// Türkçe 3. tekil iyelik eki: 17'si, 74'ü, 90'ı (sunucudaki iyelik() ile aynı kural)
function iyelik(n) {
  n = Math.abs(Math.trunc(n));
  const birler = { 1: "i", 2: "si", 3: "ü", 4: "ü", 5: "i", 6: "sı", 7: "si", 8: "i", 9: "u" };
  const onlar = { 1: "u", 2: "si", 3: "u", 4: "ı", 5: "si", 6: "ı", 7: "i", 8: "i", 9: "ı" };
  let ek;
  if (n === 0) ek = "ı";
  else if (n % 10) ek = birler[n % 10];
  else if (n % 100) ek = onlar[Math.floor(n / 10) % 10];
  else if (n % 1000) ek = "ü";
  else ek = "i";
  return `${sayi(n)}'${ek}`;
}

// Güvenli DOM kurucu: metinler her zaman textContent olarak eklenir
function h(etiket, oz = {}, ...cocuklar) {
  const e = document.createElement(etiket);
  oznitelikVer(e, oz);
  cocuklar.flat().forEach((c) => c != null && c !== false && e.append(c instanceof Node ? c : String(c)));
  return e;
}
function s(etiket, oz = {}, ...cocuklar) {
  const e = document.createElementNS(SVG_NS, etiket);
  oznitelikVer(e, oz);
  cocuklar.flat().forEach((c) => c != null && c !== false && e.append(c instanceof Node ? c : String(c)));
  return e;
}
function oznitelikVer(e, oz) {
  for (const [k, v] of Object.entries(oz || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
}

async function api(yol, govde) {
  const secenek = govde === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(govde),
  };
  let yanit;
  try {
    yanit = await fetch(yol, secenek);
  } catch {
    throw new Error("Sunucuya ulaşılamadı. Terminalde platformun çalıştığından emin olun.");
  }
  const veri = await yanit.json().catch(() => ({ hata: "Sunucudan okunamayan bir yanıt geldi." }));
  if (!yanit.ok) throw new Error(veri.hata || `İstek başarısız (${yanit.status}).`);
  return veri;
}

// ------------------------------------------------------------------ durum
const D = {
  bilgi: null,            // /api/durum
  secim: { gonderen: null, alici: null },
  model: "gnn",           // şüpheli listesi ve ağ boyaması için seçili model
  gercegiGoster: false,   // ağda gerçek suçluları göster
  acikHesap: null,
  gorulen: new Set(),     // akışta gösterilen transfer kimlikleri
  mesgul: false,
  tur: null,              // rehberli turdaki adım (kapalıysa null)
};

// ------------------------------------------------------------------ üst şerit ve skor
function durumuGoster(b) {
  D.bilgi = b;
  $("#zaman").textContent = b.zaman;
  $("#hesap-sayi").textContent = sayi(b.hesap);
  $("#transfer-sayi").textContent = sayi(b.transfer);
  $("#supheli-gnn").textContent = sayi(b.supheli.gnn);
  $("#supheli-xgb").textContent = sayi(b.supheli.xgb);
  skorGoster(b.skor);
}

function skorGoster(skor) {
  const sutunlar = [  // alan, büyük değer mi iyi, biçim
    ["yakalanan", true, sayi], ["kacirilan", false, sayi], ["yanlis_alarm", false, sayi],
    ["duyarlilik", true, yuzde], ["kesinlik", true, yuzde],
  ];
  const iyi = (alan, buyukIyi) => {
    const a = skor.gnn[alan], b = skor.xgb[alan];
    return a == null || b == null || a === b ? null : (a > b) === buyukIyi ? "gnn" : "xgb";
  };
  $("#skor").replaceChildren(...MODELLER.map((m) => h("tr", {},
    h("td", {}, h("span", { class: `iz ${m.sinif}` }, m.ad), h("small", {}, m.teknik)),
    sutunlar.map(([alan, buyukIyi, bicim]) =>
      h("td", { class: iyi(alan, buyukIyi) === m.kod ? "ustun" : null }, bicim(skor[m.kod][alan]))))));
  const g = skor.gnn;
  const suclu = g.yakalanan + g.kacirilan;
  const toplam = suclu + g.yanlis_alarm + g.dogru_normal;
  const masum = g.yanlis_alarm + g.dogru_normal;
  $("#skor-not").textContent = toplam ? "Daha iyi değer koyu." : "";
  $("#skor-ozet").replaceChildren(...(toplam
    ? [`Oturumda işlem yapan ${sayi(toplam)} hesabın ${iyelik(suclu)} kara paraya karışmış, ${sayi(masum)} hesap masum. `,
      ...MODELLER.flatMap((m, i) => [h("span", { class: `iz ${m.sinif}` }, m.ad),
        `: ${sayi(suclu)} suçludan ${iyelik(skor[m.kod].yakalanan)} yakalandı, ${sayi(skor[m.kod].yanlis_alarm)} ` +
        `masum hesaba yanlış alarm${i ? "." : "; "}`])]
    : ["Bir transfer ya da senaryo başlatınca modellerin karnesi burada birikir."]));
}

// ------------------------------------------------------------------ akış
function hesapDugme(id, ad) {
  return h("button", { type: "button", class: "hesap-ad", onclick: () => hesapAc(id) }, ad);
}

function damga(k, m) {
  const alarm = k[`alarm_${m.kod}`];
  return h("td", {},
    h("span", { class: `damga ${m.sinif}${alarm ? " alarm" : ""}`,
      title: alarm ? `${m.ad} bu transferin bir tarafını şüpheli buluyor` : `${m.ad} iki tarafı da normal buluyor` },
    alarm ? "Alarm" : "Temiz"),
    h("span", { class: "risk", title: "Risk skoru: 0 ile 1 arası; iki taraftan yüksek olanı" },
      `risk ${risk(k[`risk_${m.kod}`])}`));
}

function sonucMetni(k) {
  const g = k.alarm_gnn, x = k.alarm_xgb;
  if (k.gercek) {
    if (g && x) return "İki model de yakaladı";
    if (g) return "Yalnız ağ modeli yakaladı";
    if (x) return "Yalnız tablo modeli yakaladı";
    return "İki model de kaçırdı";
  }
  if (g && x) return "İki model de yanlış alarm verdi";
  if (g) return "Ağ modeli yanlış alarm verdi";
  if (x) return "Tablo modeli yanlış alarm verdi";
  return "";
}

function satir(k) {
  const [gun, saat] = k.zaman.split(", ");
  const ayrik = k.alarm_gnn !== k.alarm_xgb;
  const malBilgi = k.tur === "mal" ? `Mal: ${k.esya}` : null;
  return h("tr", { "data-id": k.id, class: ayrik ? "ayrik" : null, title: ayrik ? "Modeller farklı karar verdi" : null },
    h("td", { class: "zaman" }, gun, h("br"), saat),
    h("td", {}, h("div", { class: "taraf" },
      hesapDugme(k.gonderen, k.gonderen_ad),
      h("span", { class: "ok" }, "→ ", hesapDugme(k.alici, k.alici_ad)))),
    h("td", { class: "tutar sagda" }, para(k.tutar), malBilgi && h("span", { class: "esya" }, malBilgi)),
    damga(k, MODEL.gnn),
    damga(k, MODEL.xgb),
    h("td", { class: `gercek${k.gercek ? " kara" : ""}` },
      h("span", { class: "etiket" }, k.gercek ? "Kara para" : "Normal"),
      k.gercek && k.tipoloji && h("span", { class: "sonuc" }, k.tipoloji),
      h("span", { class: "sonuc" }, sonucMetni(k))));
}

function akisaEkle(k, yeni = true) {
  if (D.gorulen.has(k.id)) return;
  D.gorulen.add(k.id);
  const tr = satir(k);
  if (yeni) tr.classList.add("yeni");
  const govde = $("#akis");
  govde.prepend(tr);
  while (govde.children.length > 250) govde.lastElementChild.remove();
  $("#akis-bos").hidden = true;
}

async function akisiYukle() {
  const liste = await api("/api/akis");
  D.gorulen.clear();
  $("#akis").replaceChildren();
  liste.slice().reverse().forEach((k) => akisaEkle(k, false));
  $("#akis-bos").hidden = liste.length > 0;
}

// ------------------------------------------------------------------ senaryo özeti
function katilimciCip(k) {
  return h("button", { type: "button", class: "cip", onclick: () => hesapAc(k.id),
    title: `Risk: ağ modeli ${risk(k.risk_gnn)} · tablo modeli ${risk(k.risk_xgb)}` },
  ...MODELLER.map((m) => h("span", { class: `nokta${k[`supheli_${m.kod}`] ? ` ${m.sinif}` : ""}` })),
  k.ad);
}

// özet cümleleri hem senaryo kutusunda hem rehberli turda kullanılır
function normalGunCumleleri(o) {
  const oran = (n) => (o.masum_hesap ? `%${(100 * n / o.masum_hesap).toFixed(1).replace(".", ",")}` : "—");
  return [
    `Bir günde ${sayi(o.transfer)} transfer oldu; ${sayi(o.katilimci)} hesap işlem yaptı.`,
    `${sayi(o.masum_hesap)} masum hesaptan ağ modeli ${sayi(o.yanlis_alarm_gnn)} (${oran(o.yanlis_alarm_gnn)}), ` +
    `tablo modeli ${sayi(o.yanlis_alarm_xgb)} (${oran(o.yanlis_alarm_xgb)}) hesabı yanlışlıkla şüpheli buldu. ` +
    "Akışa yalnız alarm üreten transferler eklendi.",
  ];
}

function grupCumleleri(o) {
  const n = o.katilimci;
  const g = o.yakalanan_gnn, x = o.yakalanan_xgb;
  const kiyas = g === 0 && x === 0
    ? "İki model de grubu fark etmedi: geçmişi temiz bir grubun tek operasyonu çoğu zaman yeterli iz bırakmaz."
    : g > x ? "Bu kez ağ modeli daha çok üye yakaladı."
      : x > g ? "Bu kez tablo modeli daha çok üye yakaladı."
        : "İki model aynı sayıda üye yakaladı.";
  return [
    (o.grup_operasyon > 1 ? `Aynı grubun ${o.grup_operasyon}. operasyonu: ` : "Yeni kurulan grup ") +
    `${sayi(n)} hesap, ${sayi(o.transfer)} transfer.`,
    ...MODELLER.map((m) => [h("span", { class: `iz ${m.sinif}` }, m.ad),
      `: ${sayi(n)} üyeden ${iyelik(o[`yakalanan_${m.kod}`])} şüpheli bulundu (senaryodan önce ` +
      `${sayi(o[`once_${m.kod}`])}).`]),
    kiyas,
    IZ[o.tip] || "",
    `Aynı sürede ${sayi(o.normal_transfer)} normal transfer de oldu; masum hesaplarda yanlış alarm: ` +
    `ağ ${sayi(o.yanlis_alarm_gnn)}, tablo ${sayi(o.yanlis_alarm_xgb)}.`,
  ];
}

function ozetGoster(o) {
  const kutu = $("#senaryo-ozet");
  kutu.hidden = false;
  if (o === "bekliyor") {
    kutu.replaceChildren(h("div", { class: "ozet-satir" }, "Senaryo çalışıyor; sistem her transferden sonra yeniden puanlıyor."));
    return;
  }
  if (o.tip === "normal_gun") {
    kutu.replaceChildren(h("div", { class: "ozet-baslik" }, o.ad),
      ...normalGunCumleleri(o).map((c) => h("div", { class: "ozet-satir" }, c)));
    return;
  }
  kutu.replaceChildren(
    h("div", { class: "ozet-baslik" }, o.ad),
    ...grupCumleleri(o).map((c) => h("div", { class: "ozet-satir" }, c)),
    h("div", { class: "katilimcilar" }, o.katilimcilar.map(katilimciCip)),
    h("div", { class: "ozet-satir ipucu" }, "Grup üyeleri. Noktalar: dolu = o model şüpheli buldu (sol ağ, sağ tablo modeli). " +
      "İsme tıklayınca hesabın dosyası açılır."));
}

// ------------------------------------------------------------------ eylemler
function mesgul(durum) {
  D.mesgul = durum;
  document.querySelectorAll(".senaryo, #transfer-formu .dugme, #yeni-dunya, #rehber .dugme, #tur-baslat")
    .forEach((b) => { b.disabled = durum; });
}

async function sonrasiYenile() {
  durumuGoster(await api("/api/durum"));
  if (D.acikHesap != null) await hesapAc(D.acikHesap, false);
  else await supheliListesi();
}

async function senaryoBaslat(tip, ayniGrupIstegi = null) {
  if (D.mesgul) return null;
  mesgul(true);
  ozetGoster("bekliyor");
  try {
    const ayniGrup = tip !== "normal_gun" && (ayniGrupIstegi ?? $("#ayni-grup").checked);
    const { ozet, transferler } = await api("/api/senaryo", { tip, ayni_grup: ayniGrup });
    const gecikme = azHareket ? 0 : Math.min(220, 2400 / Math.max(1, transferler.length));
    for (const k of transferler) {
      akisaEkle(k);
      if (gecikme) await bekle(gecikme);
    }
    ozetGoster(ozet);
    if (tip !== "normal_gun") $("#ayni-grup").disabled = false;
    if (tip !== "normal_gun" && transferler.length) {
      // senaryonun merkezindeki hesabı (en çok transferi olan) aç: ağda operasyonun şekli görünür
      const sayac = new Map();
      transferler.forEach((k) => [k.gonderen, k.alici].forEach((i) => sayac.set(i, (sayac.get(i) || 0) + 1)));
      D.acikHesap = [...sayac.entries()].sort((a, b) => b[1] - a[1])[0][0];
    }
    await sonrasiYenile();
    return ozet;
  } catch (e) {
    ozetHata(e.message);
    return null;
  } finally {
    mesgul(false);
  }
}

function ozetHata(mesaj) {
  const kutu = $("#senaryo-ozet");
  kutu.hidden = false;
  kutu.replaceChildren(h("div", { class: "ozet-satir hata" }, mesaj));
}

async function transferGonder(olay) {
  olay.preventDefault();
  if (D.mesgul) return;
  const hata = $("#form-hata");
  hata.textContent = "";
  const { gonderen, alici } = D.secim;
  const tutar = Number($("#tutar").value);
  const tur = $("#tur").value;
  if (!gonderen) return void (hata.textContent = "Gönderen için listeden bir hesap seçin.");
  if (!alici) return void (hata.textContent = "Alıcı için listeden bir hesap seçin.");
  if (gonderen.id === alici.id) return void (hata.textContent = "Gönderen ve alıcı aynı hesap olamaz.");
  if (!(tutar > 0)) return void (hata.textContent = "Tutarı TL olarak girin, örneğin 9500.");
  mesgul(true);
  try {
    const k = await api("/api/transfer", {
      gonderen: gonderen.id, alici: alici.id, tutar, tur,
      esya: tur === "mal" ? $("#esya").value : "", kara_para: $("#kara-para").checked,
    });
    akisaEkle(k);
    await sonrasiYenile();
  } catch (e) {
    hata.textContent = e.message;
  } finally {
    mesgul(false);
  }
}

async function yeniDunya() {
  if (D.mesgul) return;
  if (!window.confirm("Oturumdaki tüm transferler silinir ve başka kişilerle yeni bir sanal dünya kurulur. Devam edilsin mi?")) return;
  mesgul(true);
  try {
    durumuGoster(await api("/api/sifirla", { tohum: 10 + Math.floor(Math.random() * 100000) }));
    D.acikHesap = null;
    D.secim = { gonderen: null, alici: null };
    ["gonderen", "alici"].forEach((a) => { $(`#${a}-girdi`).value = ""; });
    $("#senaryo-ozet").hidden = true;
    $("#ayni-grup").checked = false;
    $("#ayni-grup").disabled = true;
    await akisiYukle();
    await supheliListesi();
  } catch (e) {
    ozetHata(e.message);
  } finally {
    mesgul(false);
  }
}

// ------------------------------------------------------------------ hesap seçici (combobox)
function seciciKur(alan) {
  const girdi = $(`#${alan}-girdi`);
  const liste = $(`#${alan}-liste`);
  let sonuclar = [], etkin = -1, zamanlayici = null, istek = 0;

  const kapat = () => { liste.hidden = true; girdi.setAttribute("aria-expanded", "false"); etkin = -1; };
  const sec = (k) => {
    D.secim[alan] = k;
    girdi.value = `${k.ad} · ${k.id}`;
    kapat();
  };
  const ciz = () => {
    liste.replaceChildren(...sonuclar.map((k, i) => h("li", {
      role: "option", id: `${alan}-secenek-${i}`, "aria-selected": i === etkin ? "true" : "false",
      onmousedown: (e) => { e.preventDefault(); sec(k); },
    }, h("span", {}, k.ad, k.tur === "isletme" ? h("span", { class: "no" }, " · işletme") : null),
    h("span", { class: "no" }, k.id))));
    if (!sonuclar.length) liste.replaceChildren(h("li", { "aria-disabled": "true", class: "no" }, "Eşleşen hesap yok"));
    liste.hidden = false;
    girdi.setAttribute("aria-expanded", "true");
    girdi.setAttribute("aria-activedescendant", etkin >= 0 ? `${alan}-secenek-${etkin}` : "");
  };
  const ara = async () => {
    const q = girdi.value.trim();
    if (!q) return kapat();
    const no = ++istek;
    try {
      const r = await api(`/api/ara?q=${encodeURIComponent(q)}`);
      if (no !== istek) return;
      sonuclar = r;
      etkin = r.length ? 0 : -1;
      ciz();
    } catch { kapat(); }
  };

  girdi.addEventListener("input", () => {
    D.secim[alan] = null;
    clearTimeout(zamanlayici);
    zamanlayici = setTimeout(ara, 150);
  });
  girdi.addEventListener("keydown", (e) => {
    if (liste.hidden) {
      if (e.key === "ArrowDown") ara();
      return;
    }
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (!sonuclar.length) return;
      etkin = (etkin + (e.key === "ArrowDown" ? 1 : -1) + sonuclar.length) % sonuclar.length;
      ciz();
    } else if (e.key === "Enter" && etkin >= 0) {
      e.preventDefault();
      sec(sonuclar[etkin]);
    } else if (e.key === "Escape") {
      kapat();
    }
  });
  girdi.addEventListener("blur", () => setTimeout(kapat, 120));
}

function turDegisti() {
  const mal = $("#tur").value === "mal";
  $("#esya-alani").hidden = !mal;
  $("#gonderen-etiket").textContent = mal ? "Gönderen (malı alıp ödeyen)" : "Gönderen";
  $("#alici-etiket").textContent = mal ? "Alıcı (malı satan)" : "Alıcı";
  esyaIpucu();
}

function esyaIpucu() {
  const aralik = D.bilgi?.esyalar?.[$("#esya").value];
  $("#esya-ipucu").textContent = aralik ? `Olağan fiyat: ${para(aralik[0])} – ${para(aralik[1])}` : "";
}

// ------------------------------------------------------------------ sağ panel: şüpheliler
function modelSecici(degisince) {
  return h("div", { class: "segment", role: "group", "aria-label": "Model" },
    MODELLER.map((m) => h("button", {
      type: "button", "aria-pressed": D.model === m.kod ? "true" : "false",
      onclick: () => { D.model = m.kod; degisince(); },
    }, m.ad)));
}

async function supheliListesi() {
  D.acikHesap = null;
  adresYaz(null);
  const panel = $("#dosya");
  const liste = await api(`/api/supheliler?model=${D.model}`);
  panel.replaceChildren(
    h("div", { class: "dosya-ust" }, h("h2", {}, "En riskli hesaplar"), modelSecici(supheliListesi)),
    h("p", { class: "ipucu" }, `${MODEL[D.model].ad} risk skoruna göre sıralı. Hesaba tıklayınca dosyası açılır.`),
    h("ul", { class: "liste" },
      h("li", {}, h("div", { class: "liste-baslik" },
        h("span", {}, "Hesap"), h("span", { class: "iz graf" }, "Ağ"), h("span", { class: "iz tablo" }, "Tablo"))),
      liste.map((k) => h("li", {}, h("button", { type: "button", onclick: () => hesapAc(k.id) },
        h("span", { class: "ad" }, k.ad, h("small", {}, k.id),
          k.gercek ? h("span", { class: "gercek-not" }, "suçlu") : null),
        h("span", { class: `r${k.supheli_gnn ? " ustu graf" : ""}` }, risk(k.risk_gnn)),
        h("span", { class: `r${k.supheli_xgb ? " ustu tablo" : ""}` }, risk(k.risk_xgb)))))),
    h("p", { class: "ipucu" }, "Renkli skor: model eşiğini geçti, hesap şüpheli. \"suçlu\": simülasyondaki gerçek durum; modeller bunu görmez."));
}

// ------------------------------------------------------------------ sağ panel: hesap dosyası
function olcer(k, m) {
  const p = k[`risk_${m.kod}`];
  const esik = D.bilgi.esik[m.kod];
  const supheli = k[`supheli_${m.kod}`];
  return h("div", { class: "olcer" },
    h("div", { class: "olcer-ust" },
      h("span", {}, h("span", { class: `iz ${m.sinif}` }, m.ad), h("small", { class: "teknik" }, m.teknik)),
      h("span", {}, h("span", { class: "deger" }, `risk ${risk(p)} · eşik ${risk(esik)}`), " · ",
        h("span", { class: "durum", style: supheli ? `color:${m.renk}` : null }, supheli ? "şüpheli" : "normal"))),
    h("div", { class: "cubuk", role: "img", "aria-label": `${m.ad} risk ${risk(p)}, eşik ${risk(esik)}` },
      h("div", { class: `dolu ${m.sinif}`, style: `width:${Math.round(p * 100)}%` }),
      h("div", { class: "esik", style: `left:calc(${(esik * 100).toFixed(1)}% - 1px)`, title: `Eşik ${risk(esik)}` })));
}

// açık hesap adres çubuğunda tutulur (#hesap-1247): sayfa yenilenince dosya açık kalır
function adresYaz(id) {
  const hedef = id == null ? location.pathname : `#hesap-${id}`;
  if (location.hash !== (id == null ? "" : hedef)) history.replaceState(null, "", hedef);
}

async function hesapAc(id, kaydir = true) {
  D.acikHesap = id;
  adresYaz(id);
  const panel = $("#dosya");
  if (kaydir) panel.replaceChildren(h("p", { class: "yukleniyor" }, "Hesap dosyası yükleniyor…"));
  let k, ag;
  try {
    [k, ag] = await Promise.all([api(`/api/hesap/${id}`), api(`/api/komsuluk/${id}`)]);
  } catch (e) {
    panel.replaceChildren(h("p", { class: "hata" }, e.message));
    return;
  }
  if (D.acikHesap !== id) return;  // bu arada başka bir hesap açıldı
  const kara = k.rol !== "normal";
  const g = k.supheli_gnn, x = k.supheli_xgb;
  const hukum = g && x ? "İki model de bu hesabı şüpheli buluyor."
    : g ? "Yalnız ağ modeli bu hesabı şüpheli buluyor."
      : x ? "Yalnız tablo modeli bu hesabı şüpheli buluyor."
        : "İki model de bu hesabı normal buluyor.";
  const dogru = kara === (g || x) ? "" : kara ? " Gerçekte suça karışmış: bu bir kaçırma." : " Gerçekte masum: bu bir yanlış alarm.";
  panel.replaceChildren(
    h("div", { class: "dosya-ust" }, h("h2", {}, "Hesap dosyası"),
      h("button", { type: "button", class: "baglanti", onclick: supheliListesi }, "En riskli hesaplara dön")),
    h("h3", { class: "dosya-ad" }, k.ad),
    h("p", { class: "dosya-alt" },
      `Hesap no ${k.id} · ${k.tur === "isletme" ? "işletme" : "bireysel"} · ${sayi(k.transfer_sayisi)} transfer · ` +
      `${sayi(k.komsu)} bağlantı`),
    h("p", { class: "hukum" }, hukum, dogru && h("span", { class: kara ? "kacirma" : "" }, dogru)),
    ...MODELLER.map((m) => olcer(k, m)),
    h("p", { class: "ipucu" }, "Çubuk risk skorudur; dikey çizgi modelin karar eşiği. Skor eşiği geçerse hesap şüpheli sayılır."),
    h("div", { class: "bolum" }, h("h3", {}, "Gerçekte kim?"),
      h("span", { class: `rol${kara ? " kara" : ""}` }, ROL[k.rol] || k.rol),
      h("p", { class: "ipucu" }, `${ROL_ACIKLAMA[k.rol] || ""} Simülasyon bilgisidir; modeller bunu görmez.`)),
    h("div", { class: "bolum" }, h("h3", {}, "Bu hesapta dikkat çekenler"),
      k.gerekce.length
        ? h("ul", { class: "gerekce" }, k.gerekce.map((g) => h("li", {}, g)))
        : h("p", { class: "ipucu" }, "Hesabın davranışı hesapların çoğuna benziyor; uç bir özelliği yok."),
      h("p", { class: "ipucu" }, "Modelin iç açıklaması değil; hesabın diğer hesaplardan en çok ayrıldığı yönler.")),
    agBolumu(k, ag),
    h("div", { class: "bolum" }, h("h3", {}, "Son transferler"), sonTransferler(k.son_transferler)));
}

function sonTransferler(liste) {
  if (!liste.length) return h("p", { class: "ipucu" }, "Bu hesabın henüz transferi yok.");
  return h("table", { class: "son" }, h("tbody", {}, liste.map((t) => h("tr", {},
    h("td", { class: "z" }, t.zaman.replace("Gün ", "G")),
    h("td", {}, t.yon === "giden" ? "→ " : "← ", hesapDugme(t.karsi, t.karsi_ad),
      t.tur === "mal" ? h("span", { class: "esya" }, ` · mal: ${t.esya}`) : null,
      t.gercek ? h("span", { class: "kara" }, "kara para") : null),
    h("td", { class: `t ${t.yon}` }, `${t.yon === "giden" ? "−" : "+"}${para(t.tutar)}`)))));
}

// ------------------------------------------------------------------ ağ (ego graf)
function karistir(a, b, t) {
  const p = (x) => [1, 3, 5].map((i) => parseInt(x.slice(i, i + 2), 16));
  const [r1, g1, b1] = p(a), [r2, g2, b2] = p(b);
  const k = (u, v) => Math.round(u + (v - u) * t).toString(16).padStart(2, "0");
  return `#${k(r1, r2)}${k(g1, g2)}${k(b1, b2)}`;
}

function agBolumu(k, ag) {
  const kap = h("div", { class: "ag-kap" });
  const ciz = () => kap.replaceChildren(agSvg(ag));
  ciz();
  const gercekKutu = h("input", { type: "checkbox", onchange: (e) => { D.gercegiGoster = e.target.checked; ciz(); } });
  gercekKutu.checked = D.gercegiGoster;
  const m = MODEL[D.model];
  return h("div", { class: "bolum" },
    h("h3", {}, "Kiminle para alışverişi yapmış?"),
    h("div", { class: "ag-arac" },
      modelSecici(() => hesapAc(k.id, false)),
      h("label", { class: "onay" }, gercekKutu, "Gerçek suçluları göster")),
    kap,
    h("div", { class: "lejant" },
      h("span", {}, h("i", { style: `background:${karistir("#E7EBE9", m.renk, 0.15)}` }), "düşük risk"),
      h("span", {}, h("i", { style: `background:${m.renk}` }), "yüksek risk"),
      h("span", {}, h("i", { style: `background:#fff;box-shadow:inset 0 0 0 2px ${m.renk}` }), "şüpheli (halka)"),
      D.gercegiGoster && h("span", {}, h("i", { style: "background:#fff;box-shadow:inset 0 0 0 1.5px #B42318" }),
        "gerçekte suçlu; kırmızı ok kara para")),
    h("p", { class: "ipucu" },
      `Ortadaki daire bu hesap, çevredekiler para alışverişi yaptığı hesaplar. Ok paranın yönü, kalınlık toplam ` +
      `tutar; renk ${m.ad.toLocaleLowerCase("tr")} skoruna göre koyulaşır. Çevredeki hesaplar arasındaki akışlardan ` +
      "yalnız şüpheli bir hesaba değenler çizilir." +
      (ag.gizlenen ? ` Hacmi en büyük 30 ilişki gösteriliyor, ${sayi(ag.gizlenen)} ilişki gizli.` : "")));
}

function agSvg(ag) {
  const G = 400, Y = 316, m = MODEL[D.model];
  const konum = new Map(ag.dugumler.map((d) => [d.id, { ...d, px: G / 2 + (d.x - 0.5) * 268, py: Y / 2 + (d.y - 0.5) * 268 }]));
  const yaricap = (d) => (d.id === ag.merkez ? 10 : 6.5);
  const enBuyuk = Math.max(...ag.akislar.map((a) => a.toplam), 1);
  const svg = s("svg", { viewBox: `0 0 ${G} ${Y}`, role: "img", "aria-label": "Hesabın para ilişkileri ağı" });
  svg.append(s("defs", {},
    ["gri", "kara"].map((ad) => s("marker", { id: `ok-${ad}`, viewBox: "0 0 8 8", refX: 7, refY: 4, markerWidth: 7,
      markerHeight: 7, markerUnits: "userSpaceOnUse", orient: "auto" },
    s("path", { d: "M0,0 L8,4 L0,8 z", fill: ad === "kara" ? "#B42318" : "#8D99A6" })))));

  const kenarlar = s("g");
  for (const a of ag.akislar) {
    const u = konum.get(a.kaynak), v = konum.get(a.hedef);
    if (!u || !v) continue;
    // bağlantılar arası akışlardan yalnız şüpheli hesaba dokunanlar (yoksa mağazalar yüzünden yumak olur)
    const merkezde = a.kaynak === ag.merkez || a.hedef === ag.merkez;
    if (!merkezde && !u[`supheli_${m.kod}`] && !v[`supheli_${m.kod}`] && !(D.gercegiGoster && a.yasadisi)) continue;
    const dx = v.px - u.px, dy = v.py - u.py, uz = Math.hypot(dx, dy) || 1;
    // hafif eğri: karşılıklı akışlar üst üste binmesin
    const cx = (u.px + v.px) / 2 - (dy / uz) * uz * 0.12, cy = (u.py + v.py) / 2 + (dx / uz) * uz * 0.12;
    const bas = birim(cx - u.px, cy - u.py), son = birim(v.px - cx, v.py - cy);
    const x1 = u.px + bas[0] * (yaricap(u) + 1), y1 = u.py + bas[1] * (yaricap(u) + 1);
    const x2 = v.px - son[0] * (yaricap(v) + 2.5), y2 = v.py - son[1] * (yaricap(v) + 2.5);
    const kara = D.gercegiGoster && a.yasadisi;
    const kalinlik = 0.7 + 2.6 * Math.log1p(a.toplam) / Math.log1p(enBuyuk);
    kenarlar.append(s("path", {
      d: `M${x1.toFixed(1)},${y1.toFixed(1)} Q${cx.toFixed(1)},${cy.toFixed(1)} ${x2.toFixed(1)},${y2.toFixed(1)}`,
      class: `kenar${kara ? " kara" : ""}`, "stroke-width": kalinlik.toFixed(2),
      "marker-end": `url(#ok-${kara ? "kara" : "gri"})`,
    }, s("title", {}, `${u.ad} → ${v.ad}: ${sayi(a.sayi)} transfer, ${para(a.toplam)}`)));
  }
  svg.append(kenarlar);

  const dugumler = s("g");
  const sirali = [...konum.values()].sort((a, b) => (a.id === ag.merkez) - (b.id === ag.merkez));
  for (const d of sirali) {
    const r = yaricap(d), p = d[`risk_${m.kod}`], supheli = d[`supheli_${m.kod}`];
    const etiketli = d.id === ag.merkez || supheli || (D.gercegiGoster && d.gercek);
    const g = s("g", {
      class: "dugum", tabindex: 0, role: "button", "aria-label": `${d.ad}, ${m.ad} risk ${risk(p)}`,
      onclick: () => d.id !== ag.merkez && hesapAc(d.id),
      onkeydown: (e) => { if (e.key === "Enter" && d.id !== ag.merkez) hesapAc(d.id); },
      onmouseenter: (e) => ipucuGoster(e, `${d.ad} · ${d.id}\nAğ modeli ${risk(d.risk_gnn)} · Tablo modeli ${risk(d.risk_xgb)}`),
      onmousemove: ipucuTasi, onmouseleave: ipucuGizle,
    },
    D.gercegiGoster && d.gercek && s("circle", { class: "gercek-halka", cx: d.px, cy: d.py, r: r + 6.5 }),
    supheli && s("circle", { class: "isaret", cx: d.px, cy: d.py, r: r + 3, stroke: m.renk }),
    s("circle", { class: "govde", cx: d.px, cy: d.py, r, fill: karistir("#E7EBE9", m.renk, 0.15 + 0.85 * p) }),
    etiketli && etiket(d, r, d.id === ag.merkez));
    dugumler.append(g);
  }
  svg.append(dugumler);
  return svg;
}

// etiket halkanın dışına doğru: soldaki düğümde sola, sağdakinde sağa; merkezde altta
function etiket(d, r, merkez) {
  const yatay = merkez ? 0 : d.x < 0.42 ? -1 : d.x > 0.58 ? 1 : 0;
  const dikey = merkez ? 1 : yatay ? 0 : d.y < 0.5 ? -1 : 1;
  return s("text", {
    x: d.px + yatay * (r + 4), y: d.py + (dikey ? dikey * (r + 11) - (dikey < 0 ? 0 : 3) : 3.5),
    "text-anchor": yatay < 0 ? "end" : yatay > 0 ? "start" : "middle", "font-weight": merkez ? 600 : 400,
  }, kisalt(d.ad, 18));
}

const birim = (x, y) => { const u = Math.hypot(x, y) || 1; return [x / u, y / u]; };
const kisalt = (m, n) => (m.length > n ? `${m.slice(0, n - 1)}…` : m);

function ipucuGoster(e, metin) {
  const k = $("#ipucu-kutusu");
  k.replaceChildren(...metin.split("\n").flatMap((sat, i) => (i ? [h("br"), sat] : [sat])));
  k.hidden = false;
  ipucuTasi(e);
}
function ipucuTasi(e) {
  const k = $("#ipucu-kutusu");
  k.style.left = `${Math.min(e.clientX + 12, window.innerWidth - k.offsetWidth - 8)}px`;
  k.style.top = `${e.clientY + 14}px`;
}
function ipucuGizle() { $("#ipucu-kutusu").hidden = true; }

// ------------------------------------------------------------------ rehberli tur
const TUR = [
  { baslik: "Sanal banka",
    metin: (b) => [`Bu bankada ${sayi(b.hesap)} hesap var ve 90 gündür sıradan bir hayat sürüyor: maaşlar, kiralar, ` +
      "alışverişler, arkadaşlar arası transferler. Aralarında gizlenmiş 14 suç grubu da var.",
    "Modeller bu bankayı hiç görmedi. Benzer ama tamamen farklı kişilerden oluşan başka bir dünyada eğitildiler; " +
      "şimdi bu bankayı gerçek zamanlı izleyecekler."] },
  { baslik: "Normal bir gün", eylem: { tip: "normal_gun" },
    metin: () => ["Önce hiçbir suç olmadan bir gün geçirelim. İyi bir sistem masum müşterileri rahatsız etmemeli."],
    sonuc: normalGunCumleleri },
  { baslik: "Yeni bir suç grubu: dağıt-topla", eylem: { tip: "dagit_topla", ayni_grup: false },
    metin: () => ["Daha önce hiç suça karışmamış sıradan müşterilerden yeni bir grup kuruluyor. Para önce birkaç " +
      "katıra dağıtılacak, birkaç saat sonra başka bir hesapta yeniden toplanacak.",
    "Akışta transferler tek tek düşerken iki modelin kararlarını izleyin."],
    sonuc: grupCumleleri },
  { baslik: "Aynı grup ikinci kez", eylem: { tip: "dagit_topla", ayni_grup: true },
    metin: () => ["Suç grupları genelde bir kez durmaz. Aynı grup aynı yöntemi tekrar deniyor. Tekrar eden " +
      "davranış daha çok iz bırakır."],
    sonuc: grupCumleleri },
  { baslik: "Başka bir yöntem: fazla fiyatlı mal", eylem: { tip: "ticari", ayni_grup: false },
    metin: () => ["Yeni bir grup, paravan bir şirket üzerinden sıradan malları piyasa fiyatının birkaç katına " +
      "satın alıyor. Bu kez iz ağda değil, tek bir işlemin içinde: fiyatta."],
    sonuc: grupCumleleri },
  { baslik: "Sıra sizde",
    metin: () => ["Soldaki formdan kendi transferinizi yapın. Örneğin bir hesaptan üç dört farklı hesaba 9.500 TL " +
      "gönderin ve modellerin hangi adımda alarm verdiğini izleyin.",
    "Akıştaki bir isme tıklayınca o hesabın dosyası ve para ilişkileri sağda açılır. \"Gerçek suçluları göster\" " +
      "kutusu kara para akışlarını kırmızıyla gösterir."] },
];

function turGoster(adim, sonuc = null) {
  D.tur = adim;
  const panel = $("#rehber");
  if (adim == null) {
    panel.hidden = true;
    return;
  }
  const t = TUR[adim];
  const son = adim === TUR.length - 1;
  const ileri = h("button", { type: "button", class: "dugme", onclick: () => turGoster(son ? null : adim + 1) },
    son ? "Turu bitir" : adim === 0 ? "Başla" : "Sonraki adım");
  const calistir = h("button", { type: "button", class: "dugme", onclick: async () => {
    const o = await senaryoBaslat(t.eylem.tip, t.eylem.ayni_grup ?? false);
    if (o) turGoster(adim, o);
  } }, `Çalıştır: ${t.baslik.split(":")[0].toLocaleLowerCase("tr")}`);
  panel.hidden = false;
  $("#tanitim").hidden = true;
  panel.replaceChildren(
    h("div", { class: "baslik-satiri" },
      h("h2", {}, `Rehberli tur · adım ${adim + 1} / ${TUR.length}`),
      h("button", { type: "button", class: "baglanti", onclick: () => turGoster(null) }, "Turu kapat")),
    h("h3", { class: "rehber-baslik" }, t.baslik),
    ...t.metin(D.bilgi).map((m) => h("p", {}, m)),
    sonuc && h("div", { class: "rehber-sonuc" }, h("h4", {}, "Ne oldu?"),
      ...t.sonuc(sonuc).map((c) => h("p", {}, c))),
    h("div", { class: "rehber-dugmeler" }, t.eylem && !sonuc ? calistir : ileri));
  if (D.mesgul) panel.querySelectorAll(".dugme").forEach((b) => { b.disabled = true; });
}

function tanitimGoster(goster) {
  $("#tanitim").hidden = !goster;
  try { localStorage.setItem("tanitim-gizli", goster ? "0" : "1"); } catch { /* depolama kapalı olabilir */ }
}

// ------------------------------------------------------------------ açılış
async function basla() {
  seciciKur("gonderen");
  seciciKur("alici");
  $("#transfer-formu").addEventListener("submit", transferGonder);
  $("#tur").addEventListener("change", turDegisti);
  $("#esya").addEventListener("change", esyaIpucu);
  $("#yeni-dunya").addEventListener("click", yeniDunya);
  $("#tanitim-gizle").addEventListener("click", () => tanitimGoster(false));
  $("#nasil").addEventListener("click", () => { turGoster(null); tanitimGoster(true); $("#tanitim").scrollIntoView({ block: "start" }); });
  $("#tur-baslat").addEventListener("click", () => turGoster(0));
  let gizli = false;
  try { gizli = localStorage.getItem("tanitim-gizli") === "1"; } catch { /* depolama kapalı olabilir */ }
  $("#tanitim").hidden = gizli;
  $("#degistir").addEventListener("click", () => {
    const { gonderen, alici } = D.secim;
    D.secim = { gonderen: alici, alici: gonderen };
    const gv = $("#gonderen-girdi").value;
    $("#gonderen-girdi").value = $("#alici-girdi").value;
    $("#alici-girdi").value = gv;
  });

  try {
    const b = await api("/api/durum");
    durumuGoster(b);
    $("#esya").replaceChildren(...Object.keys(b.esyalar).map((e) => h("option", { value: e }, e)));
    $("#senaryolar").replaceChildren(
      ...Object.entries(b.tipolojiler).map(([tip, ad]) => senaryoDugme(tip, ad)),
      senaryoDugme("normal_gun", "Bir günlük normal faaliyet", true));
    turDegisti();
    $("#ayni-grup").disabled = !b.grup_var;
    if (b.son_ozet) ozetGoster(b.son_ozet);  // sayfa yenilense de son senaryonun özeti kalır
    await akisiYukle();
    const adres = /^#hesap-(\d+)$/.exec(location.hash);
    if (adres && Number(adres[1]) < b.hesap) await hesapAc(Number(adres[1]));
    else await supheliListesi();
  } catch (e) {
    ozetHata(e.message);
  }
}

function senaryoDugme(tip, ad, normal = false) {
  return h("button", { type: "button", class: `senaryo${normal ? " normal" : ""}`, onclick: () => senaryoBaslat(tip) },
    h("strong", {}, ad), h("span", {}, ACIKLAMA[tip] || ""));
}

basla();

"use strict";

// Proje sayfası: canlı test sonuçlarını sonuç dosyalarından (sonuclar/simulasyon.json, canli.json) okur ve
// içindekiler listesinde okunan bölümü işaretler.

const TURLER = {
  parcalama: "Eşik altına bölme", toplama: "Toplama", dagit_topla: "Dağıt-topla", dongu: "Döngüsel aklama",
  katmanlama: "Katmanlama zinciri", ticari: "Fazla fiyatlı mal",
};
const MODEL_AD = {
  GraphSAGE: "Ağ modeli (GraphSAGE)", YonluSAGE: "Yönlü GraphSAGE", GAT: "GAT", GCN: "GCN", MLP: "MLP",
  XGBoost: "Tablo modeli (XGBoost)", RastgeleOrman: "Rastgele orman",
};
const ondalik = (v, n = 2) => v.toLocaleString("tr-TR", { minimumFractionDigits: n, maximumFractionDigits: n });
const yuzde = (v) => `%${Math.round(v * 100)}`;

function h(etiket, oz = {}, ...cocuklar) {
  const e = document.createElement(etiket);
  for (const [k, v] of Object.entries(oz)) if (v != null) e.setAttribute(k, v);
  cocuklar.flat().forEach((c) => c != null && e.append(c instanceof Node ? c : String(c)));
  return e;
}

function tablo(basliklar, satirlar) {
  return h("table", { class: "rakam" },
    h("thead", {}, h("tr", {}, basliklar.map((b) => h("th", {}, b)))),
    h("tbody", {}, satirlar.map(([sinif, ...hucreler]) => h("tr", { class: sinif }, hucreler.map((c) => h("td", {}, c))))));
}

function canliSonuc({ simulasyon, canli }) {
  const kap = document.getElementById("canli-sonuc");
  const parcalar = [];
  if (simulasyon) {
    const sirali = Object.entries(simulasyon).sort((a, b) => b[1].pr_auc - a[1].pr_auc);
    parcalar.push(
      h("h3", {}, "Sentetik test dünyası"),
      h("p", {}, "Modeller bir dünyada eğitildi, bambaşka kişilerden oluşan üçüncü bir dünyada test edildi. " +
        "Komşuluk özeti olmayınca ağ modeli açıkça öne geçiyor."),
      tablo(["Model", "PR-AUC (5 tohum)"], sirali.map(([ad, o]) => [
        ad === "GraphSAGE" || ad === "XGBoost" ? "vurgu" : null,
        MODEL_AD[ad] || ad, `${ondalik(o.pr_auc, 3)} ± ${ondalik(o.pr_auc_std, 3)}`])));
  }
  if (canli) {
    const g = canli.model.GraphSAGE, x = canli.model.XGBoost;
    const son = canli.operasyon - 1;
    parcalar.push(
      h("h3", {}, "Canlı test: geçmişi temiz yeni suç grupları"),
      h("p", {}, `Eğitimde hiç görülmemiş ${canli.tohumlar.length} sanal bankada her aklama türünden yeni gruplar kuruldu; ` +
        `her grup ${canli.operasyon} kez aynı yöntemle para akladı. Tabloda, birinci ve son operasyondan sonra grup ` +
        "üyelerinin ne kadarının şüpheli bulunduğu var."),
      tablo(["Aklama türü", "Ağ modeli", "Tablo modeli"], [
        ...Object.entries(TURLER).map(([t, ad]) => {
          const [g1, g3, x1, x3] = [g.tipoloji[t][0], g.tipoloji[t][son], x.tipoloji[t][0], x.tipoloji[t][son]];
          return [null, ad, `${yuzde(g1)} → ${yuzde(g3)}`, `${yuzde(x1)} → ${yuzde(x3)}`];
        }),
        ["vurgu", "Tümü", `${yuzde(g.operasyon_orani[0])} → ${yuzde(g.operasyon_orani[son])}`,
          `${yuzde(x.operasyon_orani[0])} → ${yuzde(x.operasyon_orani[son])}`],
        [null, "Normal bir günde yanlış alarm", `%${ondalik(100 * g.yanlis_alarm_orani, 1)}`,
          `%${ondalik(100 * x.yanlis_alarm_orani, 1)}`],
      ]),
      h("p", {}, "Toplamda iki model başa baş, ama farklı şeyleri yakalıyor: ağ modeli izi hesaplar arasındaki ağda " +
        "olan türlerde (bölme, dağıt-topla), tablo modeli izi tek bir hesabın işlemlerinde olan türlerde (döngü, fazla " +
        "fiyatlı mal) önde. İkisinin birleşince en iyi sonucu vermesinin nedeni de bu."));
  }
  kap.replaceChildren(...(parcalar.length ? parcalar
    : [h("p", { class: "ipucu" }, "Sonuç dosyası yok. Üretmek için: python3 simulasyon/egit.py ve python3 simulasyon/canli_deney.py")]));
}

fetch("/api/proje").then((y) => y.json()).then(canliSonuc).catch(() => {
  document.getElementById("canli-sonuc").replaceChildren(
    h("p", { class: "ipucu" }, "Sonuçlar okunamadı. Sayfayı platform sunucusu üzerinden açın: python3 simulasyon/sunucu.py"));
});

// içindekiler: ekranda okunan bölümü işaretle
const baglantilar = [...document.querySelectorAll(".icindekiler a")];
const gozlemci = new IntersectionObserver((olaylar) => {
  for (const o of olaylar) {
    if (!o.isIntersecting) continue;
    baglantilar.forEach((a) => a.classList.toggle("etkin", a.getAttribute("href") === `#${o.target.id}`));
  }
}, { rootMargin: "-20% 0px -70% 0px" });
document.querySelectorAll(".icerik section[id]").forEach((b) => gozlemci.observe(b));

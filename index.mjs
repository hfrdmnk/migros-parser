import { promises as fs } from "fs";
import path from "path";
import dotenv from "dotenv";
import OpenAI from "openai";

dotenv.config();

const DATA_DIR = "./data";
const OUTPUT_HTML = "./report.html";
const CATEGORY_STORE = "./data/category-store.json";
const OPENAI_MODEL = process.env.OPENAI_MODEL || "gpt-4o-mini"; // kostenbewusst, sehr gut für Kategorisierung

// ======== CSV-PARSING (Semikolon) ========
function parseCsvSemicolon(text) {
  const lines = text.split(/\r?\n/).filter(l => l.trim() !== "");
  if (!lines.length) return { header: [], rows: [] };
  lines[0] = lines[0].replace(/^\uFEFF/, ""); // BOM
  const header = lines[0].split(";").map(s => s.trim());
  const rows = [];
  for (let i = 1; i < lines.length; i++) {
    const parts = lines[i].split(";").map(s => s.trim());
    if (parts.length !== header.length) continue;
    const obj = {};
    for (let j = 0; j < header.length; j++) obj[header[j]] = parts[j];
    rows.push(obj);
  }
  return { header, rows };
}

function toNumber(v) {
  if (v == null || v === "") return 0;
  const n = Number(String(v).replace(",", ".")); // safety
  return Number.isFinite(n) ? n : 0;
}

function chf(n) {
  return new Intl.NumberFormat("de-CH", { style: "currency", currency: "CHF", maximumFractionDigits: 2 }).format(n);
}

function createProgressBar(total) {
  const width = 28;
  const cappedTotal = Math.max(total, 1);
  return progress => {
    const current = Math.min(progress, cappedTotal);
    const ratio = Math.min(current / cappedTotal, 1);
    const filled = Math.round(ratio * width);
    const bar = "#".repeat(filled) + "-".repeat(width - filled);
    const percent = Math.floor(ratio * 100);
    process.stdout.write(`\r[${bar}] ${percent.toString().padStart(3, " ")}% (${current}/${total})`);
    if (current >= cappedTotal) process.stdout.write("\n");
  };
}

function median(values) {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const m = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[m] : (sorted[m - 1] + sorted[m]) / 2;
}

async function readAllCsvRows(dir) {
  const files = await fs.readdir(dir);
  const csvFiles = files.filter(f => f.toLowerCase().endsWith(".csv"));
  let all = [];
  for (const f of csvFiles) {
    const txt = await fs.readFile(path.join(dir, f), "utf8");
    const { rows } = parseCsvSemicolon(txt);
    all = all.concat(rows);
  }
  return all;
}

// ======== TAXONOMIE ========
// Du kannst diese Liste frei anpassen – absichtlich kompakt für v1.
const CATEGORY_TAXONOMY = [
  "Getränke",
  "Fertigessen & Take-away",
  "Snacks & Süsses",
  "Brot & Backwaren",
  "Obst & Gemüse",
  "Grundzutaten & Konserven",
  "Milchprodukte & Käse",
  "Fleisch/Alternativen",
  "Frühstück & Cerealien",
  "Tiefkühl",
  "Haushalt & Sonstiges",
];

// ======== OPENAI KATEGORISIERUNG ========
const openai = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY, // per .env
});

function buildStructuredOutputSpec() {
  // Wir erwarten ein Mapping: { items: [{ name, category }] }
  // category muss aus CATEGORY_TAXONOMY stammen (enum).
  return {
    type: "json_schema",
    name: "product_category_mapping",
    schema: {
      type: "object",
      properties: {
        items: {
          type: "array",
          items: {
            type: "object",
            properties: {
              name: { type: "string", description: "Original product name" },
              category: { type: "string", enum: CATEGORY_TAXONOMY },
            },
            required: ["name", "category"],
            additionalProperties: false,
          },
        },
      },
      required: ["items"],
      additionalProperties: false,
    },
    strict: true,
  };
}

function buildPromptForProducts(productNames) {
  const categoriesListing = CATEGORY_TAXONOMY.map(c => `- ${c}`).join("\n");
  const instructions =
    "Du bist ein präziser Kategorisierer für Schweizer Migros-Kassendaten. " +
    "Ordne jedes Produkt genau einer Kategorie aus der Liste zu. " +
    "Wenn unklar, wähle die plausibelste Kategorie. " +
    "Antworte ausschliesslich als JSON, passend zum Schema.";

  const userInput =
    "Kategorien (nur diese verwenden):\n" +
    categoriesListing +
    "\n\nProdukte (jeweils exakt zuordnen):\n" +
    productNames.map((p, i) => `${i + 1}. ${p}`).join("\n");

  return { instructions, userInput };
}

async function categorizeProductsWithOpenAI(names) {
  if (!process.env.OPENAI_API_KEY) {
    throw new Error("OPENAI_API_KEY fehlt. Lege ihn in .env ab.");
  }

  // Wir batchen, um Promptgrössen klein zu halten (z. B. 60/Stück).
  const BATCH = 60;
  const format = buildStructuredOutputSpec();
  const mapping = {};
  const updateProgress = createProgressBar(names.length);
  updateProgress(0);

  for (let i = 0; i < names.length; i += BATCH) {
    const chunk = names.slice(i, i + BATCH);
    const { instructions, userInput } = buildPromptForProducts(chunk);

    const response = await openai.responses.create({
      model: OPENAI_MODEL,
      // Structured outputs (JSON Schema) – stabile JSON-Antwort:
      text: { format },
      instructions,
      input: userInput,
      temperature: 0,
    });

    // In der offiziellen SDK kann man oft bequem output_text nutzen,
    // aber bei JSON-Schema ist das parsebar im content.
    // Vereinfachung: wir holen den JSON-String aus output[0]… falls unterstützt;
    // ansonsten fallback auf response.output_text.
    let text = "";
    try {
      if (response.output && response.output.length) {
        // Responses API strukturiert output – wir suchen das JSON.
        const first = response.output.find(
          p => p.type === "message" && p.content && p.content[0] && p.content[0].type === "output_text"
        );
        text = first ? first.content[0].text : response.output_text;
      } else {
        text = response.output_text;
      }
    } catch {
      text = response.output_text;
    }

    const json = JSON.parse(text);
    for (const item of json.items || []) {
      mapping[item.name] = item.category;
    }

    updateProgress(Math.min(i + chunk.length, names.length));
  }
  return mapping;
}

async function loadCategoryStore() {
  try {
    const raw = await fs.readFile(CATEGORY_STORE, "utf8");
    return JSON.parse(raw);
  } catch {
    return { version: 1, taxonomy: CATEGORY_TAXONOMY, mapping: {} };
  }
}

async function saveCategoryStore(store) {
  await fs.writeFile(CATEGORY_STORE, JSON.stringify(store, null, 2), "utf8");
}

// ======== AGGREGATION ========
function buildAggregations(rows, categoryMap) {
  // Normierte Felder
  const norm = rows.map(r => ({
    datum: r["Datum"] ?? "",
    zeit: r["Zeit"] ?? "",
    filiale: r["Filiale"] ?? "",
    kasse: r["Kassennummer"] ?? "",
    tx: r["Transaktionsnummer"] ?? "",
    artikel: r["Artikel"] ?? "",
    menge: toNumber(r["Menge"]),
    aktion: toNumber(r["Aktion"]),
    umsatz: toNumber(r["Umsatz"]),
  }));

  // Belegbildung
  const receiptMap = new Map();
  for (const r of norm) {
    const key = `${r.datum}|${r.zeit}|${r.filiale}|${r.kasse}|${r.tx}`;
    if (!receiptMap.has(key)) receiptMap.set(key, { filiale: r.filiale, sumUmsatz: 0, sumAktion: 0, positionen: 0 });
    const rec = receiptMap.get(key);
    rec.sumUmsatz += r.umsatz;
    rec.sumAktion += r.aktion;
    rec.positionen += 1;
  }
  const receipts = [...receiptMap.values()];

  // KPIs
  const einkaeufe = receipts.length;
  const gesamtAusgaben = receipts.reduce((a, r) => a + r.sumUmsatz, 0);
  const gesamtErsparnis = receipts.reduce((a, r) => a + r.sumAktion, 0);
  const warenkoerbe = receipts.map(r => r.sumUmsatz);
  const avgWarenkorb = warenkoerbe.length ? warenkoerbe.reduce((a, b) => a + b, 0) / warenkoerbe.length : 0;
  const medianWarenkorb = median(warenkoerbe);

  // Artikel
  const artikelMap = new Map();
  for (const r of norm) {
    const key = r.artikel || "(unbekannt)";
    if (!artikelMap.has(key)) artikelMap.set(key, { artikel: key, count: 0, sum: 0, sumMenge: 0 });
    const a = artikelMap.get(key);
    a.count += 1;
    a.sum += r.umsatz;
    a.sumMenge += r.menge || 0;
  }
  const artikelArr = [...artikelMap.values()];
  const topArtikelByCount = [...artikelArr].sort((a, b) => b.count - a.count || b.sum - a.sum).slice(0, 10);
  const topArtikelBySum = [...artikelArr].sort((a, b) => b.sum - a.sum || b.count - a.count).slice(0, 10);

  // Filialen
  const filialeAgg = {};
  for (const r of receipts) {
    const f = r.filiale || "(unbekannt)";
    if (!filialeAgg[f]) filialeAgg[f] = { filiale: f, sum: 0, einkaeufe: 0 };
    filialeAgg[f].sum += r.sumUmsatz;
    filialeAgg[f].einkaeufe += 1;
  }
  const filialeArr = Object.values(filialeAgg);
  const topFilialenBySum = [...filialeArr].sort((a, b) => b.sum - a.sum).slice(0, 10);
  const topFilialenByCount = [...filialeArr].sort((a, b) => b.einkaeufe - a.einkaeufe || b.sum - a.sum).slice(0, 10);

  // Pareto
  const totalUmsatzArtikel = artikelArr.reduce((acc, a) => acc + a.sum, 0) || 1;
  const top10Sum = topArtikelBySum.reduce((acc, a) => acc + a.sum, 0);
  const top10Share = top10Sum / totalUmsatzArtikel;

  // Kategorien (mithilfe categoryMap)
  const categoryAgg = {};
  for (const a of artikelArr) {
    const cat = categoryMap[a.artikel] || "Haushalt & Sonstiges";
    if (!categoryAgg[cat]) categoryAgg[cat] = { category: cat, count: 0, sum: 0 };
    categoryAgg[cat].count += a.count;
    categoryAgg[cat].sum += a.sum;
  }
  const categoriesArr = Object.values(categoryAgg);
  const topCategoriesBySum = [...categoriesArr].sort((a, b) => b.sum - a.sum);
  const topCategoriesByCount = [...categoriesArr].sort((a, b) => b.count - a.count);

  return {
    einkaeufe,
    gesamtAusgaben,
    gesamtErsparnis,
    avgWarenkorb,
    medianWarenkorb,
    topArtikelByCount,
    topArtikelBySum,
    topFilialenBySum,
    topFilialenByCount,
    top10Share,
    topCategoriesBySum,
    topCategoriesByCount,
  };
}

// ======== RENDERING ========
function escapeHtml(s) {
  return String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}
function renderTable(headers, rows) {
  const thead = `<thead><tr>${headers.map(h => `<th>${escapeHtml(h)}</th>`).join("")}</tr></thead>`;
  const tbody = `<tbody>${rows.map(r => `<tr>${r.map(c => `<td>${escapeHtml(c)}</td>`).join("")}</tr>`).join("")}</tbody>`;
  return `<table>${thead}${tbody}</table>`;
}

function buildHtml(agg) {
  const {
    einkaeufe,
    gesamtAusgaben,
    gesamtErsparnis,
    avgWarenkorb,
    medianWarenkorb,
    topArtikelByCount,
    topArtikelBySum,
    topFilialenBySum,
    topFilialenByCount,
    top10Share,
    topCategoriesBySum,
    topCategoriesByCount,
  } = agg;

  const kpiCards = `
  <div class="kpis">
    <div class="card"><div class="k">Einkäufe</div><div class="v">${einkaeufe}</div></div>
    <div class="card"><div class="k">Gesamtausgaben</div><div class="v">${chf(gesamtAusgaben)}</div></div>
    <div class="card"><div class="k">Gesparte CHF</div><div class="v">${chf(gesamtErsparnis)}</div></div>
    <div class="card"><div class="k">Ø Warenkorb (Mean)</div><div class="v">${chf(avgWarenkorb)}</div></div>
    <div class="card"><div class="k">Ø Warenkorb (Median)</div><div class="v">${chf(medianWarenkorb)}</div></div>
    <div class="card"><div class="k">Top-10 Artikel Anteil</div><div class="v">${(top10Share * 100).toFixed(1)}%</div></div>
  </div>`;

  const tArtikelCount = renderTable(
    ["Artikel", "Anzahl", "Umsatz (CHF)"],
    topArtikelByCount.map(a => [a.artikel, String(a.count), chf(a.sum)])
  );
  const tArtikelSum = renderTable(
    ["Artikel", "Umsatz (CHF)", "Anzahl"],
    topArtikelBySum.map(a => [a.artikel, chf(a.sum), String(a.count)])
  );
  const tFilialeSum = renderTable(
    ["Filiale", "Umsatz (CHF)", "Einkäufe"],
    topFilialenBySum.map(f => [f.filiale, chf(f.sum), String(f.einkaeufe)])
  );
  const tFilialeCount = renderTable(
    ["Filiale", "Einkäufe", "Umsatz (CHF)"],
    topFilialenByCount.map(f => [f.filiale, String(f.einkaeufe), chf(f.sum)])
  );
  const tCatSum = renderTable(
    ["Kategorie", "Umsatz (CHF)"],
    topCategoriesBySum.map(c => [c.category, chf(c.sum)])
  );
  const tCatCount = renderTable(
    ["Kategorie", "Anzahl Positionen"],
    topCategoriesByCount.map(c => [c.category, String(c.count)])
  );

  return `<!doctype html>
<html lang="de">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Migros Stash – Zusammenfassung</title>
<style>
  :root { --bg:#0b0c0e; --fg:#e7e9ee; --muted:#a9adbb; --card:#14161a; --accent:#7c5cff; }
  body { margin:24px; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Noto Sans, Ubuntu, Cantarell, Helvetica Neue, Arial; background:var(--bg); color:var(--fg); }
  h1 { font-size: 22px; margin: 0 0 18px; }
  h2 { font-size: 18px; margin: 28px 0 12px; }
  .kpis { display:grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap:12px; }
  .card { background: var(--card); border-radius: 12px; padding:12px; border:1px solid rgba(255,255,255,0.05); }
  .k { font-size:12px; color:var(--muted); }
  .v { font-size:18px; font-weight:600; margin-top:4px; }
  table { width:100%; border-collapse: collapse; background: var(--card); border-radius: 12px; overflow: hidden; }
  th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid rgba(255,255,255,0.06); }
  thead th { background: rgba(255,255,255,0.04); font-weight:600; }
  tbody tr:last-child td { border-bottom: none; }
  .grid { display:grid; grid-template-columns: 1fr; gap:16px; }
  @media (min-width: 900px) { .grid-2 { grid-template-columns: 1fr 1fr; } }
  .muted { color: var(--muted); font-size: 13px; }
  a { color: var(--fg); }
  .accent { color: var(--accent); }
</style>
</head>
<body>
  <h1>Migros Stash <span class="muted">– Zahlen & Kategorien (v1.1)</span></h1>
  ${kpiCards}

  <h2>Kategorien</h2>
  <div class="grid grid-2">
    <div>
      <h3>Nach Umsatz</h3>
      ${tCatSum}
    </div>
    <div>
      <h3>Nach Häufigkeit</h3>
      ${tCatCount}
    </div>
  </div>

  <h2>Top Artikel</h2>
  <div class="grid grid-2">
    <div>
      <h3>Nach Häufigkeit</h3>
      ${tArtikelCount}
    </div>
    <div>
      <h3>Nach Umsatz</h3>
      ${tArtikelSum}
    </div>
  </div>

  <h2>Top Filialen</h2>
  <div class="grid grid-2">
    <div>
      <h3>Nach Umsatz</h3>
      ${tFilialeSum}
    </div>
    <div>
      <h3>Nach Beleganzahl</h3>
      ${tFilialeCount}
    </div>
  </div>

  <p class="muted">
    Kategorien werden per OpenAI Responses API bestimmt und in <span class="accent">category-store.json</span> gecached.
    Ersparnis basiert auf Spalte <span class="accent">Aktion</span>; Umsatz auf <span class="accent">Umsatz</span>.
  </p>
</body>
</html>`;
}

// ======== MAIN ========
async function main() {
  try {
    const rows = await readAllCsvRows(DATA_DIR);
    if (!rows.length) {
      console.error(`Keine CSV-Zeilen in ${DATA_DIR} gefunden.`);
      process.exit(1);
    }

    // 1) Category-Store laden
    const store = await loadCategoryStore();
    const mapping = store.mapping || {};

    // 2) Alle Produktnamen deduplizieren
    const allNames = Array.from(
      new Set(
        rows
          .map(r => String(r["Artikel"] || "").trim())
          .filter(Boolean)
      )
    );

    // 3) Welche fehlen im Cache?
    const missing = allNames.filter(n => !mapping[n]);
    if (missing.length) {
      console.log(`Klassifiziere ${missing.length} neue Produkte mit OpenAI (${OPENAI_MODEL})…`);
      const newMap = await categorizeProductsWithOpenAI(missing);
      // Update Store (nur wenn in Taxonomie)
      for (const [name, cat] of Object.entries(newMap)) {
        if (CATEGORY_TAXONOMY.includes(cat)) mapping[name] = cat;
      }
      store.mapping = mapping;
      store.taxonomy = CATEGORY_TAXONOMY;
      await saveCategoryStore(store);
      console.log(`✅ category-store.json aktualisiert (${Object.keys(mapping).length} Einträge).`);
    } else {
      console.log("Alle Produkte bereits im category-store.json vorhanden.");
    }

    // 4) Aggregation + Report
    const agg = buildAggregations(rows, mapping);
    const html = buildHtml(agg);
    await fs.writeFile(OUTPUT_HTML, html, "utf8");
    console.log(`✅ Report erstellt: ${OUTPUT_HTML}`);
  } catch (err) {
    console.error("Fehler:", err);
    process.exit(1);
  }
}

main();

// Build the presentation deck: docs/presentation/Words_Before_Default.pptx
//   python docs/presentation/deck_data.py            (numbers from reports/)
//   node   docs/presentation/build_deck.js           (needs pptxgenjs, react-icons, react, react-dom, sharp)
// Speaker notes come from Speaker_Script.md (one "## N." section per slide), so script and deck never drift.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");

const HERE = __dirname;
const ROOT = path.resolve(HERE, "..", "..");
const D = JSON.parse(fs.readFileSync(path.join(HERE, "deck_data.json"), "utf8"));
const OUT = path.join(HERE, "Words_Before_Default.pptx");
const APPLY_THEME = process.env.APPLY_THEME_JS;

const THEME = {
  name: "Words Before Default", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1B2A2F", lt1: "FFFFFF", dk2: "0F3D3A", lt2: "EAF2F0", accent1: "13756D", accent2: "D9822B",
            accent3: "5E6E73", accent4: "A9CFC8", accent5: "B4442E", accent6: "2F5D7C",
            hlink: "13756D", folHlink: "5E6E73" },
};
const H = THEME.colors;                     // hex, for options that only take hex (chart colors, grid lines)

// ---------------------------------------------------------------- notes from the script
const script = fs.readFileSync(path.join(HERE, "Speaker_Script.md"), "utf8");
const NOTES = {};
for (const part of script.split(/^## /m).slice(1)) {
  const m = part.match(/^(\d+)\.\s[^\n]*\n([\s\S]*)$/);
  if (m) NOTES[+m[1]] = m[2].replace(/\n---[\s\S]*$/, "").trim().replace(/\n(?!\n)/g, " ");
}
const backup = script.split("## Backup answers (for questions)")[1].trim();

// ---------------------------------------------------------------- icons
async function icon(Comp, color, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size: String(size) }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE";                         // 13.333 x 7.5 in
  pres.title = "Words Before Default";
  pres.subject = "Hardship-aware collections triage for near-prime installment lending";
  pres.author = "Shubham Oza";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;
  const W = 13.333;

  // ---------------------------------------------------------------- layouts
  pres.defineSlideMaster({
    title: "TITLE_DARK", background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.4, fontSize: 54,
          bold: true, color: C.background1, valign: "bottom", margin: 0, align: "left" }, text: "" } },
      { placeholder: { options: { name: "subtitle", type: "body", x: 0.8, y: 3.55, w: 11.2, h: 1.1, fontSize: 24,
          color: C.background2, valign: "top", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "byline", type: "body", x: 0.8, y: 5.6, w: 11.2, h: 0.9, fontSize: 16,
          color: C.accent4, valign: "top", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "CONTENT", background: { color: C.background1 },
    margin: [0.5, 0.6, 0.6, 0.6],
    objects: [
      { placeholder: { options: { name: "kicker", type: "body", x: 0.6, y: 0.32, w: 12.1, h: 0.4, fontSize: 14,
          bold: true, color: C.accent1, margin: 0, valign: "middle" }, text: "" } },
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.72, w: 12.1, h: 1.0, fontSize: 30,
          bold: true, color: C.text1, margin: 0, valign: "top", align: "left" }, text: "" } },
      { text: { text: "Words Before Default", options: { x: 0.6, y: 7.0, w: 4, h: 0.3, fontSize: 10,
          color: C.accent3, margin: 0 } } },
    ],
    slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent3, align: "right" },
  });
  pres.defineSlideMaster({
    title: "CLOSE_DARK", background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 0.7, w: 11.7, h: 1.1, fontSize: 40,
          bold: true, color: C.background1, margin: 0, valign: "top", align: "left" }, text: "" } },
    ],
  });

  const content = (n, section, kicker, title) => {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
    s.addText(kicker, { placeholder: "kicker" });
    s.addText(title, { placeholder: "title" });
    if (NOTES[n]) s.addNotes(NOTES[n]);
    return s;
  };
  const caption = (s, text, y = 6.55) => s.addText(text, { x: 0.6, y, w: 12.1, h: 0.35, fontSize: 10,
    color: C.accent3, margin: 0, isTextBox: true, objectName: "Source note" });
  const card = (s, x, y, w, h, name, fill = C.background2) => s.addShape(pres.shapes.ROUNDED_RECTANGLE,
    { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { type: "none" }, objectName: name });
  const iconDot = async (s, Comp, x, y, d = 0.62, bg = C.accent1, name = "Icon") => {
    s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: bg }, line: { type: "none" }, objectName: name + " circle" });
    s.addImage({ data: await icon(Comp, "FFFFFF"), x: x + d * 0.22, y: y + d * 0.22, w: d * 0.56, h: d * 0.56,
                 altText: name, objectName: name });
  };
  const stat = (s, x, y, w, big, label, sub, color = C.accent1, size = 54) => {
    s.addText(big, { x, y, w, h: 1.0, fontSize: size, bold: true, color, fontFace: THEME.headFontFace, margin: 0,
                     isTextBox: true, objectName: "Stat " + big });
    s.addText([{ text: label, options: { bold: true, color: C.text1, breakLine: true } },
               { text: sub, options: { color: C.accent3, fontSize: 13 } }],
              { x, y: y + 1.05, w, h: 1.0, fontSize: 15, margin: 0, valign: "top", isTextBox: true,
                objectName: "Stat label " + label });
  };
  const chartFrame = (extra = {}) => ({
    catAxisLabelColor: H.accent3, valAxisLabelColor: H.accent3, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
    legendFontFace: "+mn-lt", titleFontFace: "+mn-lt", valGridLine: { color: "E3E8E7", size: 0.75 },
    catGridLine: { style: "none" }, catAxisLineShow: false, valAxisLineShow: false, legendFontSize: 12,
    legendColor: H.dk1, dataLabelColor: H.dk1, dataLabelFontSize: 12, ...extra,
  });

  // ================================================================ 1. title
  pres.addSection({ title: "Opening" });
  let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Opening" });
  s.addText("Words Before Default", { placeholder: "title" });
  s.addText("Hardship-aware collections triage for near-prime installment lending", { placeholder: "subtitle" });
  s.addText([{ text: "Shubham Oza and Harsh Joshi", options: { breakLine: true, bold: true } },
             { text: "NLP final project · LLMs in Finance · December 2026" }], { placeholder: "byline" });
  s.addNotes(NOTES[1]);

  // ================================================================ 2. the problem
  s = content(2, "Opening", "The problem", "Same days past due, three different right answers");
  const cases = [
    [fa.FaBriefcase, "“I was laid off last month. I can pay half until I find work.”", "Can't pay now",
     "Hardship plan, fewer calls, offer help, never pressure"],
    [fa.FaBalanceScale, "“I paid this loan off in October. Stop calling my sister.”", "Contests the debt",
     "Pause, check the account, no third-party contact"],
    [fa.FaCalendarAlt, "“I'll pay on Friday when my check clears.”", "Timing, not trouble",
     "Reminder or a due date that matches payday"],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1;
    const [Ic, quote, label, action] = cases[i];
    card(s, x, 2.0, 3.8, 3.9, "Case card " + (i + 1));
    await iconDot(s, Ic, x + 0.3, 2.3, 0.62, C.accent1, "Case icon " + (i + 1));
    s.addText(quote, { x: x + 0.3, y: 3.05, w: 3.2, h: 1.35, fontSize: 16, italic: true, color: C.text1,
                       margin: 0, valign: "top", isTextBox: true, objectName: "Quote " + (i + 1) });
    s.addText(label, { x: x + 0.3, y: 4.45, w: 3.2, h: 0.4, fontSize: 16, bold: true, color: C.accent1, margin: 0,
                       isTextBox: true, objectName: "Reading " + (i + 1) });
    s.addText(action, { x: x + 0.3, y: 4.85, w: 3.2, h: 0.9, fontSize: 14, color: C.text1, margin: 0,
                        valign: "top", isTextBox: true, objectName: "Action " + (i + 1) });
  }
  s.addText("All three are 15 days late and look the same in payment data. Only the message tells them apart.",
            { x: 0.6, y: 6.1, w: 12.1, h: 0.4, fontSize: 16, bold: true, color: C.text2, margin: 0, isTextBox: true,
              objectName: "Takeaway" });
  caption(s, "Synthetic example messages.");

  // ================================================================ 3. what we built
  s = content(3, "Opening", "The system", "Read, decide, draft, check, and a person approves every message");
  const steps = [
    [fa.FaUserSecret, "Mask", "Remove names, phones, account numbers"],
    [fa.FaBookReader, "Read", "Small model extracts hardship, intent, ability, disputes"],
    [fa.FaBalanceScale, "Decide", "Readable rule table; text can only lower pressure"],
    [fa.FaPenFancy, "Draft", "Template message; optional LLM polish never sees the borrower's text"],
    [fa.FaShieldAlt, "Check", "Contact and message guardrails based on Regulation F"],
    [fa.FaUserCheck, "Approve", "Named reviewer; tamper-evident log"],
  ];
  const bw = 1.82, gap = 0.24;
  for (let i = 0; i < steps.length; i++) {
    const x = 0.6 + i * (bw + gap);
    const [Ic, name, desc] = steps[i];
    card(s, x, 2.05, bw, 2.95, "Pipeline step " + name, i === 5 ? C.accent4 : C.background2);
    await iconDot(s, Ic, x + (bw - 0.7) / 2, 2.3, 0.7, i === 5 ? C.text2 : C.accent1, "Step icon " + name);
    s.addText(name, { x: x + 0.1, y: 3.1, w: bw - 0.2, h: 0.45, fontSize: 18, bold: true, align: "center",
                      color: C.text1, margin: 0, isTextBox: true, objectName: "Step name " + name });
    s.addText(desc, { x: x + 0.12, y: 3.55, w: bw - 0.24, h: 1.35, fontSize: 13, align: "center", color: C.text1,
                      margin: 0, valign: "top", isTextBox: true, objectName: "Step text " + name });
    if (i < steps.length - 1)
      s.addShape(pres.shapes.ISOSCELES_TRIANGLE,
                 { x: x + bw + 0.04, y: 3.38, w: 0.16, h: 0.22, rotate: 90, fill: { color: C.accent3 },
                   line: { type: "none" }, objectName: "Arrow " + (i + 1) });
  }
  card(s, 0.6, 5.3, 12.1, 0.95, "Monitoring band", C.background2);
  await iconDot(s, fa.FaChartLine, 0.85, 5.45, 0.62, C.accent2, "Monitor icon");
  s.addText([{ text: "Monitor  ", options: { bold: true } },
             { text: "drift in what borrowers say, model confidence, calibration of the risk model, and regular audit samples" }],
            { x: 1.7, y: 5.3, w: 10.8, h: 0.95, fontSize: 15, color: C.text1, margin: 0, valign: "middle",
              isTextBox: true, objectName: "Monitor text" });
  caption(s, "Runs on a laptop CPU (about 0.1 s per message). Built with free tools and public data only.");

  // ================================================================ 4. step 3 replication
  pres.addSection({ title: "Evidence" });
  s = content(4, "Evidence", "Step 3 · Does text carry credit signal?",
              "Borrower text adds a small, real signal beyond financials; sentiment adds none");
  const L = D.replication_lift["GBM-text vs GBM-fin"], R = D.replication_raw;
  const repl = [["BGE embeddings", R["BGE-base"]], ["TF-IDF words", L],
                ["MiniLM embeddings", D.replication_minilm["MiniLM-L6 (CPU)"]], ["FinBERT embeddings", R["FinBERT"]],
                ["FinBERT sentiment", R["FinBERT-sentiment"]]];
  s.addChart(pres.charts.BAR, [{ name: "AUC gain (points)", labels: repl.map(r => r[0]),
                                  values: repl.map(r => +(r[1].delta_auc * 100).toFixed(2)) }],
    chartFrame({ x: 0.6, y: 1.95, w: 7.3, h: 4.45, barDir: "bar", chartColors: [H.accent1], showValue: true,
                 dataLabelPosition: "outEnd", dataLabelFormatCode: "+0.00;-0.00", valAxisMinVal: 0, valAxisMaxVal: 1,
                 valAxisLabelFormatCode: "0.0", showTitle: true, title: "Out-of-time AUC gain over a financial-only model (points)",
                 titleFontSize: 13, titleColor: H.dk1, catAxisOrientation: "maxMin", barGapWidthPct: 60,
                 showLegend: false, objectName: "Chart replication lift" }));
  card(s, 8.3, 1.95, 4.4, 4.45, "Takeaway card");
  s.addText([
    { text: "Replication of Netzer et al. (2019), “When Words Sweat”", options: { bold: true, breakLine: true } },
    { text: "110,318 LendingClub loans; trained on 2007-2012, tested on 2013-2014.", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Tone is not risk.", options: { bold: true, color: C.accent1, breakLine: true } },
    { text: "So we extract the structure of a hardship (what happened, for how long, what is asked), not mood.", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Text is a proxy risk.", options: { bold: true, color: C.accent1, breakLine: true } },
    { text: "Words like “retired” and “college” stand in for age and education, so text is used only for collections treatment, never approval or pricing." },
  ], { x: 8.55, y: 2.15, w: 3.95, h: 4.1, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true,
       objectName: "Takeaway text" });
  caption(s, `Gradient boosting with text. 95% bootstrap CIs: BGE +${(R["BGE-base"].ci95[0]*100).toFixed(2)} to +${(R["BGE-base"].ci95[1]*100).toFixed(2)}; TF-IDF +${(L.ci95[0]*100).toFixed(2)} to +${(L.ci95[1]*100).toFixed(2)}; sentiment ${(R["FinBERT-sentiment"].ci95[0]*100).toFixed(2)} to +${(R["FinBERT-sentiment"].ci95[1]*100).toFixed(2)} (no signal).`);

  // ================================================================ 5. step 4 teacher-student
  s = content(5, "Evidence", "Step 4 · Reading hardship at scale",
              "A 14B open model labels; a small model learns to read almost as well, 200x faster");
  const flow = [["Qwen2.5-14B teacher", "3,999 complaints labelled on free GPUs · ~25 s each"],
                ["RoBERTa student", "Fine-tuned on the teacher's labels · ~0.12 s on a laptop CPU"],
                ["Reference check", "200 held-out complaints; validated against a team member on 45 (kappa 0.69)"]];
  for (let i = 0; i < 3; i++) {
    const y = 2.0 + i * 1.5;
    card(s, 0.6, y, 4.6, 1.25, "Flow card " + (i + 1), i === 1 ? C.accent4 : C.background2);
    s.addText([{ text: flow[i][0], options: { bold: true, breakLine: true, fontSize: 16 } },
               { text: flow[i][1], options: { fontSize: 13 } }],
              { x: 0.85, y: y + 0.1, w: 4.2, h: 1.05, color: C.text1, margin: 0, valign: "middle", isTextBox: true,
                objectName: "Flow text " + (i + 1) });
  }
  const KF = [["hardship_group", "Hardship group"], ["hardship_type", "Hardship type"], ["ability_to_pay", "Ability to pay"],
              ["intent_to_pay", "Intent to pay"], ["distress", "Distress"], ["requested_remedy", "Requested remedy"]];
  s.addChart(pres.charts.BAR, [
    { name: "14B teacher", labels: KF.map(k => k[1]), values: KF.map(k => D.kappa[k[0]].teacher) },
    { name: "RoBERTa student (deployed)", labels: KF.map(k => k[1]), values: KF.map(k => D.kappa[k[0]].roberta) },
  ], chartFrame({ x: 5.55, y: 1.95, w: 7.15, h: 4.5, barDir: "col", barGrouping: "clustered",
                  chartColors: [H.accent3, H.accent1], showValue: true, dataLabelPosition: "outEnd",
                  dataLabelFormatCode: "0.00", dataLabelFontSize: 11, valAxisMinVal: 0, valAxisMaxVal: 0.7,
                  valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "t", showTitle: true,
                  title: "Agreement with reference labels (Cohen's kappa, 200 held-out complaints)", titleFontSize: 13,
                  titleColor: H.dk1, barGapWidthPct: 70, objectName: "Chart kappa" }));
  caption(s, "Weakest field: requested remedy (0.36), so remedy only ever leads to a supportive option or human review. Low-confidence cases always go to a person.");

  // ================================================================ 6. step 5 roll-rate
  s = content(6, "Evidence", "Step 5 · Does the reason predict charge-off?",
              "Knowing why a borrower is struggling improves the risk ranking by 1.4 AUC points");
  const rr = D.rollrate, lrL = rr.lift["LR +REASON | TEST"], gbL = rr.lift["GBM +REASON | TEST"];
  stat(s, 0.6, 2.0, 3.8, `+${(lrL.delta_auc * 100).toFixed(1)} pts`, "AUC gain, out of time",
       `95% CI +${(lrL.ci95[0] * 100).toFixed(1)} to +${(lrL.ci95[1] * 100).toFixed(1)} (logistic regression)`);
  stat(s, 4.75, 2.0, 3.8, rr.n_test.toLocaleString("en-US"), "Test loans never seen in training",
       `Plans Jul 2018 to Mar 2019; ${(rr.bad_test * 100).toFixed(0)}% went bad within 12 months`);
  stat(s, 8.9, 2.0, 3.8, "Fixed", "Design written down first",
       "Train, test and headline chosen before any model ran (pre-registered)", C.text2);
  const rows = [["Model", "Without reason", "With reason", "Gain (95% CI)"],
    ["Logistic regression", rr.lr_base.toFixed(3), rr.lr_reason.toFixed(3), `+${lrL.delta_auc.toFixed(3)} (${lrL.ci95[0].toFixed(3)} to ${lrL.ci95[1].toFixed(3)})`],
    ["LightGBM (Optuna-tuned)", rr.gbm_base.toFixed(3), rr.gbm_reason.toFixed(3), `+${gbL.delta_auc.toFixed(3)} (${gbL.ci95[0].toFixed(3)} to ${gbL.ci95[1].toFixed(3)})`]];
  s.addTable(rows.map((r, i) => r.map(t => ({ text: t, options: { bold: i === 0, color: i === 0 ? C.background1 : C.text1,
              fill: { color: i === 0 ? C.text2 : (i % 2 ? C.background2 : C.background1) } } }))),
    { x: 0.6, y: 4.4, w: 12.1, colW: [3.4, 2.4, 2.4, 3.9], fontSize: 14, fontFace: THEME.bodyFontFace,
      border: { type: "none" }, rowH: 0.42, valign: "middle", objectName: "Table roll-rate" });
  caption(s, "LendingClub hardship-plan loans already past due at plan start (disaster relief excluded); 12-month outcome. Absolute AUC is about 0.59 because public data has no payment history: the reason is an add-on, not a scorecard.", 6.2);

  // ================================================================ 7. fairness
  s = content(7, "Evidence", "Step 5 · Fairness check",
              "Sensitive reasons stay out of any score, and the gain does not need them");
  const NAMES = { UNEMPLOYMENT: "Job loss", REDUCED_HOURS: "Reduced hours", DISABILITY: "Disability",
                  DIVORCE: "Divorce", INCOME_CURTAILMENT: "Income cut", FAMILY_DEATH: "Death in family",
                  EXCESSIVE_OBLIGATIONS: "Too many bills", MEDICAL: "Medical" };
  const SENS = new Set(["DIVORCE", "FAMILY_DEATH", "DISABILITY"]);
  const groups = D.fairness.groups.filter(g => NAMES[g.group]).sort((a, b) => b.bad_rate - a.bad_rate);
  const labels = groups.map(g => `${NAMES[g.group]} (${g.n})`);
  s.addChart(pres.charts.BAR, [
    { name: "Used in the score", labels, values: groups.map(g => SENS.has(g.group) ? null : +(g.bad_rate * 100).toFixed(1)) },
    { name: "Withheld: routes to care only", labels, values: groups.map(g => SENS.has(g.group) ? +(g.bad_rate * 100).toFixed(1) : null) },
  ], chartFrame({ x: 0.6, y: 1.95, w: 7.4, h: 4.5, barDir: "bar", barGrouping: "stacked", chartColors: [H.accent1, H.accent2],
                  showValue: true, dataLabelPosition: "inEnd", dataLabelColor: "FFFFFF", dataLabelFormatCode: "0",
                  valAxisMinVal: 0, valAxisMaxVal: 70, valAxisLabelFormatCode: "0", catAxisOrientation: "maxMin",
                  showLegend: true, legendPos: "t", showTitle: true, barGapWidthPct: 45,
                  title: "Went bad within 12 months, % (test loans, by stated reason)", titleFontSize: 13,
                  titleColor: H.dk1, objectName: "Chart reasons" }));
  const fl = D.fairness.lift;
  stat(s, 8.4, 2.0, 4.3, `+${(fl["TEST LR +REASON"].delta_auc * 100).toFixed(2)}`, "AUC points with every reason", "");
  stat(s, 8.4, 3.45, 4.3, `+${(fl["TEST LR +REASON_WITHHELD"].delta_auc * 100).toFixed(2)}`,
       "With divorce, death in family and disability withheld",
       `95% CI +${(fl["TEST LR +REASON_WITHHELD"].ci95[0] * 100).toFixed(1)} to +${(fl["TEST LR +REASON_WITHHELD"].ci95[1] * 100).toFixed(1)}`, C.text2);
  s.addText("Fair-lending rules (ECOA / Reg B) cover collections too. A sensitive reason can unlock more support, never a worse score.",
            { x: 8.4, y: 5.5, w: 4.3, h: 0.95, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true,
              objectName: "Fairness rule" });
  caption(s, "The gain comes mainly from job loss (riskier than the base model expected) and too many bills (less risky). Sensitive groups total 229 test loans.");

  // ================================================================ 8. step 6 triage
  pres.addSection({ title: "Product" });
  s = content(8, "Product", "Step 6 · Treatment and routing",
              "Triage puts the right cases in front of a person, and text never raises pressure");
  stat(s, 0.6, 2.0, 3.8, "90%", "Need a specialist, reach one", "Pre-registered bar of 90% met (95% CI 86 to 94%) on 200 held-out complaints");
  stat(s, 4.75, 2.0, 3.8, "96%", "With the safety net added after", "95% CI 93 to 99%. Optimistic: the test set showed what to fix", C.accent3);
  stat(s, 8.9, 2.0, 3.8, "0", "Times text raised pressure", "Supportive-only rule tested on 66,856 cases: held-out, full grid and random", C.text2);
  card(s, 0.6, 4.55, 12.1, 1.75, "Cost card");
  await iconDot(s, fa.FaBalanceScaleLeft, 0.9, 4.85, 0.62, C.accent2, "Trade-off icon");
  s.addText([{ text: "The honest trade-off. ", options: { bold: true } },
             { text: "Safety flags favour catching every dispute and stop request, so 94.5% of complaint-type cases go to a specialist (the reference says 88% should). The value is fast, correct triage: pause disputes, honour stop requests, protect vulnerable borrowers. Workload savings depend on a lender's real message mix and are measured in a pilot." }],
            { x: 1.8, y: 4.65, w: 10.7, h: 1.55, fontSize: 15, color: C.text1, margin: 0, valign: "middle", isTextBox: true,
              objectName: "Trade-off text" });
  caption(s, "Call caps per week: 3 by default, 2 in hardship, 1 for vulnerability care, 0 after a stop request. Rules, not a learned recommender: no public data links treatments to outcomes.");

  // ================================================================ 9. guardrails
  s = content(9, "Product", "Step 6 · Guardrails",
              "Every contact and every message is checked before a person sees it");
  const cols = [
    ["Contact check: may we reach out now?", fa.FaPhoneSlash, [
      "Quiet hours: 8am to 9pm local time (all US zones if unknown)", "7 call attempts in 7 days; 7 days after a conversation",
      "Stop-contact, attorney, workplace and opt-out requests", "Open dispute or fraud claim pauses collection", "Bankruptcy stay"]],
    ["Message check: is this draft safe to send?", fa.FaCommentSlash, [
      "Threats of arrest or legal action", "Debt mentioned to third parties; impersonation",
      "Amounts that are not on the account", "Pressure on a borrower in hardship", "Sensitive reasons repeated back; missing opt-out"]],
  ];
  for (let i = 0; i < 2; i++) {
    const x = 0.6 + i * 6.15;
    card(s, x, 1.95, 5.95, 3.15, "Guardrail card " + (i + 1));
    await iconDot(s, cols[i][1], x + 0.3, 2.15, 0.62, C.accent1, "Guardrail icon " + (i + 1));
    s.addText(cols[i][0], { x: x + 1.1, y: 2.15, w: 4.65, h: 0.62, fontSize: 17, bold: true, color: C.text1, margin: 0,
                            valign: "middle", isTextBox: true, objectName: "Guardrail title " + (i + 1) });
    s.addText(cols[i][2].map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < cols[i][2].length - 1 } })),
              { x: x + 0.3, y: 2.95, w: 5.4, h: 2.6, fontSize: 14, color: C.text1, margin: 0, valign: "top",
                paraSpaceAfter: 6, isTextBox: true, objectName: "Guardrail list " + (i + 1) });
  }
  s.addText([{ text: "Held-out red-team drafts: ", options: { bold: true } },
             { text: "14 of 15 non-compliant drafts blocked, 0 of 5 compliant drafts blocked. The same author wrote rules and tests; an independent set comes next." }],
            { x: 0.6, y: 5.35, w: 12.1, h: 0.8, fontSize: 15, color: C.text1, margin: 0, isTextBox: true, objectName: "Red-team result" });
  caption(s, "Regulation F (12 CFR 1006) binds third-party debt collectors. For a lender's in-house team it is applied here as a policy standard. Not legal advice.");

  // ================================================================ 10. demo
  s = content(10, "Product", "Step 7 · Live demo", "One click, offline, on a laptop");
  s.addImage({ path: path.join(ROOT, "reports", "demo", "shot_2_jobloss.png"), x: 0.6, y: 1.9, w: 7.6, h: 4.75,
               altText: "Reviewer console showing a job-loss message routed to a hardship specialist", objectName: "Demo screenshot" });
  s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y: 1.9, w: 7.6, h: 4.75, fill: { type: "none" },
             line: { color: C.accent4, width: 1 }, objectName: "Screenshot frame" });
  const watch = ["Job loss: hardship specialist, payments paused, 2 calls a week at most",
                 "“Already paid”: compliance review, no calls, no payment request",
                 "A named reviewer approves; the log is hash-chained",
                 "An 8th call this week is blocked, with the rule cited",
                 "A threatening draft is stopped", "Monitoring tab: live drift check"];
  watch.forEach((t, j) => {
    const y = 1.95 + j * 0.78;
    s.addShape(pres.shapes.OVAL, { x: 8.6, y: y + 0.04, w: 0.42, h: 0.42, fill: { color: C.accent1 }, line: { type: "none" },
                                   objectName: "Demo step dot " + (j + 1) });
    s.addText(String(j + 1), { x: 8.6, y: y + 0.04, w: 0.42, h: 0.42, fontSize: 14, bold: true, color: C.background1,
                               align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: "Demo step number " + (j + 1) });
    s.addText(t, { x: 9.2, y, w: 3.5, h: 0.7, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true,
                   objectName: "Demo step " + (j + 1) });
  });
  caption(s, "All messages in the demo are synthetic. Backup: captioned 2-minute recording of the same walkthrough.", 6.75);

  // ================================================================ 11. monitoring text
  pres.addSection({ title: "Monitoring" });
  s = content(11, "Monitoring", "Step 8 · Monitoring the text side",
              "Monitoring caught a real shift in what borrowers say, which the standard drift score missed");
  const Q = D.monitor_quarters;
  const ql = Q.map(q => q.q.replace("Q", " Q"));
  s.addChart([
    { type: pres.charts.LINE, data: [
        { name: "Expected range, upper (3 sigma)", labels: ql, values: Q.map(q => +(q.hi * 100).toFixed(1)) },
        { name: "Expected range, lower", labels: ql, values: Q.map(q => +(q.lo * 100).toFixed(1)) }],
      options: { chartColors: ["9AA7AA", "9AA7AA"], lineSize: 1.5, lineDash: "dash", lineDataSymbol: "none" } },
    { type: pres.charts.LINE, data: [
        { name: "Read as hardship", labels: ql, values: Q.map(q => +(q.share * 100).toFixed(1)) }],
      options: { chartColors: [H.accent1], lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 7 } },
  ], chartFrame({ x: 0.6, y: 1.95, w: 7.9, h: 4.5,
                  valAxisMinVal: 10, valAxisMaxVal: 35, valAxisLabelFormatCode: "0", catAxisLabelFontSize: 10,
                  showLegend: true, legendPos: "t", showTitle: true, catAxisLabelRotate: -45,
                  title: "Complaints read as hardship, % per quarter (reference 2018-2019)", titleFontSize: 13,
                  titleColor: H.dk1, objectName: "Chart monitoring share" }));
  const nAlert = Q.filter(q => q.alert).length, maxPsi = Math.max(...Q.map(q => q.psi));
  const a = D.monitor_audit, aw = Object.keys(a).map(y => a[y].mean);
  stat(s, 8.9, 1.95, 3.8, `${nAlert} of 12`, "Quarters from 2021 flagged", "Share check: outside the expected range");
  stat(s, 8.9, 3.45, 3.8, maxPsi.toFixed(2), "Highest PSI on the mix", "Never reached the 0.10 warning line", C.accent3);
  s.addText([{ text: "The model did not degrade: ", options: { bold: true } },
             { text: `agreement with the 14B model stayed at ${Math.round(Math.min(...aw) * 100)}-${Math.round(Math.max(...aw) * 100)}% every year. The borrowers changed, not the model.` }],
            { x: 8.9, y: 5.25, w: 3.8, h: 1.2, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true,
              objectName: "Monitoring takeaway" });
  caption(s, "Backtest: 2020-2023 CFPB complaints scored by the deployed model. Thresholds fixed in advance: PSI 0.10 watch / 0.25 act; shares outside a 3-sigma binomial band.");

  // ================================================================ 12. recalibration
  s = content(12, "Monitoring", "Step 8 · Monitoring the risk side",
              "When outcomes drift, the rules say recalibrate, then escalate if that is not enough");
  const rc = D.recal, deciles = rc.curve_before.map((_, i) => `${i + 1}`);
  s.addChart(pres.charts.LINE, [
    { name: "Observed bad rate", labels: deciles, values: rc.curve_before.map(p => +(p[1] * 100).toFixed(1)) },
    { name: "Predicted before", labels: deciles, values: rc.curve_before.map(p => +(p[0] * 100).toFixed(1)) },
    { name: "Predicted after recalibration", labels: deciles, values: rc.curve_after.map(p => +(p[0] * 100).toFixed(1)) },
  ], chartFrame({ x: 0.6, y: 1.95, w: 7.4, h: 4.5, chartColors: [H.dk1, H.accent2, H.accent1], lineSize: 2,
                  lineDataSymbol: "circle", lineDataSymbolSize: 7,
                  valAxisMinVal: 0, valAxisMaxVal: 100, valAxisLabelFormatCode: "0", showLegend: true, legendPos: "t",
                  showTitle: true, showCatAxisTitle: true, catAxisTitle: "Risk decile (1 = lowest predicted risk)",
                  catAxisTitleColor: H.accent3, catAxisTitleFontSize: 11,
                  title: "Stress period, later months: bad rate % by risk decile", titleFontSize: 13, titleColor: H.dk1,
                  objectName: "Chart recalibration" }));
  const st = D.risk.stress;
  stat(s, 8.4, 1.95, 4.3, `${Math.round(st.mean_predicted * 100)}% vs ${Math.round(st.observed_bad * 100)}%`,
       "Predicted vs observed bad rate", "COVID-era plans scored by the 2017-2018 model: recalibrate", C.accent5, 44);
  stat(s, 8.4, 3.55, 4.3, `${rc.before.ece.toFixed(2)} → ${rc.after.ece.toFixed(2)}`,
       "Calibration error after recalibration", `Fitted on 3 months of matured loans; average gap ${(rc.before.gap * 100).toFixed(0)} to +${(rc.after.gap * 100).toFixed(1)} points`, C.accent1, 44);
  s.addText([{ text: "Still above the 0.05 tolerance, ", options: { bold: true } },
             { text: "so the rule escalates to a model review. A COVID-type shock needs more than a recalibration." }],
            { x: 8.4, y: 5.6, w: 4.3, h: 0.9, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true,
              objectName: "Escalation text" });
  caption(s, `Recalibration judged only on plans it did not see (${rc.evaluated_on.replace("STRESS plans from ", "from ")}). Improvement in calibration error, 95% CI ${rc.ece_ci_after_minus_before[0].toFixed(2)} to ${rc.ece_ci_after_minus_before[1].toFixed(2)}.`);

  // ================================================================ 13. limits
  pres.addSection({ title: "Next steps" });
  s = content(13, "Next steps", "Limits, stated up front", "What this project does not show yet");
  const limits = [
    [fa.FaInbox, "Complaints are not inbound messages", "Trained on CFPB complaints; a lender's own messages may read differently."],
    [fa.FaHistory, "No payment history", "Public loan files lack it, so the size of the gain on a real book is unknown."],
    [fa.FaTags, "One labeller, one check", "Reference labels from one AI labeller, validated on 45 complaints by one person."],
    [fa.FaUserEdit, "Same author, rules and tests", "Guardrail red-team sets need an independent author."],
    [fa.FaBell, "False alarms by design", "Recall-first flags send some routine messages to a person."],
    [fa.FaQuestionCircle, "Rare causes missed", "Income timing and family events are rare in complaints; those cases go to a person."],
  ];
  for (let i = 0; i < 6; i++) {
    const x = 0.6 + (i % 3) * 4.1, y = 1.95 + Math.floor(i / 3) * 2.3;
    card(s, x, y, 3.85, 2.05, "Limit card " + (i + 1));
    await iconDot(s, limits[i][0], x + 0.25, y + 0.25, 0.55, C.accent3, "Limit icon " + (i + 1));
    s.addText(limits[i][1], { x: x + 0.95, y: y + 0.2, w: 2.75, h: 0.65, fontSize: 15, bold: true, color: C.text1,
                              margin: 0, valign: "middle", isTextBox: true, objectName: "Limit title " + (i + 1) });
    s.addText(limits[i][2], { x: x + 0.25, y: y + 0.95, w: 3.4, h: 1.0, fontSize: 14, color: C.text1, margin: 0,
                              valign: "top", isTextBox: true, objectName: "Limit text " + (i + 1) });
  }
  caption(s, "Each limit is documented in the project README with its numbers.");

  // ================================================================ 14. pilot
  s = content(14, "Next steps", "From proof of method to a lender's book",
              "A 90-day pilot on a lender's own data, starting with no risk to borrowers");
  const phases = [["Month 1", "Shadow mode", "Reads real inbound messages; nobody acts on it. Measure agreement with experienced agents and the real message mix."],
                  ["Month 2", "Assisted mode", "One team uses the suggestions; a person approves every message. Track handling time and guardrail hits."],
                  ["Month 3", "Measure", "Compare with a control group: cure rates, complaints, contact compliance, borrower outcomes."]];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.95, 3.85, 2.45, "Phase card " + (i + 1), i === 0 ? C.accent4 : C.background2);
    s.addText(phases[i][0], { x: x + 0.3, y: 2.1, w: 3.3, h: 0.35, fontSize: 13, bold: true, color: C.accent1, margin: 0,
                              isTextBox: true, objectName: "Phase month " + (i + 1) });
    s.addText(phases[i][1], { x: x + 0.3, y: 2.45, w: 3.3, h: 0.45, fontSize: 19, bold: true, color: C.text1, margin: 0,
                              isTextBox: true, objectName: "Phase name " + (i + 1) });
    s.addText(phases[i][2], { x: x + 0.3, y: 2.95, w: 3.3, h: 1.35, fontSize: 14, color: C.text1, margin: 0, valign: "top",
                              isTextBox: true, objectName: "Phase text " + (i + 1) });
  }
  const adds = [["Public proof (this project)", "With a lender's own data"],
                ["Hardship reason is an agent's code", "The borrower's own words: emails, chat, call notes"],
                ["No payment history in the base model", "Full payment and contact history"],
                ["Outcomes end in 2020", "Recent vintages, including post-2021 behaviour"],
                ["No treatment outcomes, so rules", "Outcomes per treatment, so a recommender that learns"]];
  s.addTable(adds.map((r, i) => r.map(t => ({ text: t, options: { bold: i === 0, color: i === 0 ? C.background1 : C.text1,
              fill: { color: i === 0 ? C.text2 : (i % 2 ? C.background2 : C.background1) } } }))),
    { x: 0.6, y: 4.75, w: 12.1, colW: [6.05, 6.05], fontSize: 14, fontFace: THEME.bodyFontFace, border: { type: "none" },
      rowH: 0.36, valign: "middle", objectName: "Table lender data" });

  // ================================================================ 15. close
  s = pres.addSlide({ masterName: "CLOSE_DARK", sectionTitle: "Next steps" });
  s.addText("Words before default carry real signal", { placeholder: "title" });
  const take = [[fa.FaSearch, "Read", "Borrower text adds a small, real signal; a small model reads it in 0.1 s on a laptop."],
                [fa.FaHandsHelping, "Help", "Signals only ever make collection more supportive; sensitive reasons never enter a score."],
                [fa.FaShieldAlt, "Guard", "Regulation F-based checks, a person on every message, and monitoring that catches drift."]];
  for (let i = 0; i < 3; i++) {
    const x = 0.8 + i * 4.0;
    await iconDot(s, take[i][0], x, 2.25, 0.8, C.accent1, "Close icon " + (i + 1));
    s.addText(take[i][1], { x, y: 3.25, w: 3.6, h: 0.5, fontSize: 22, bold: true, color: C.background1, margin: 0,
                            isTextBox: true, objectName: "Close head " + (i + 1) });
    s.addText(take[i][2], { x, y: 3.8, w: 3.6, h: 1.4, fontSize: 16, color: C.background2, margin: 0, valign: "top",
                            isTextBox: true, objectName: "Close text " + (i + 1) });
  }
  s.addText([{ text: "Thank you. Questions?", options: { bold: true, fontSize: 26, color: C.background1, breakLine: true } },
             { text: "Code, models, demo video and full write-up: see the project README.", options: { fontSize: 14, color: C.accent4 } }],
            { x: 0.8, y: 5.55, w: 11.7, h: 1.1, margin: 0, valign: "top", isTextBox: true, objectName: "Close footer" });
  s.addNotes(NOTES[15]);

  // ================================================================ appendix
  pres.addSection({ title: "Appendix" });
  s = content(16, "Appendix", "Appendix A · Data recency", "Why public 2017-2020 loans, and is the language still current?");
  s.addText([
    { text: "Outcomes need history. ", options: { bold: true } },
    { text: "A 12-month roll rate needs 12 months of follow-up after the hardship plan starts.", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 6 } },
    { text: "The newest public file stops in 2020. ", options: { bold: true } },
    { text: "LendingClub is the only public source with a stated hardship reason and a later outcome. Hardship fields start in 2017; the last public file is the December 2020 snapshot. It closed its retail notes platform at the end of 2020 and became a bank in 2021.", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 6 } },
    { text: "So: ", options: { bold: true } },
    { text: "10,902 plans from Jan 2017 to Mar 2019 have a clean window; 2,744 plans from Apr 2019 to Feb 2020 ran into COVID and are a stress test, never the headline." },
  ], { x: 0.6, y: 1.95, w: 5.4, h: 4.5, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "Recency text" });
  const yrs = Object.keys(D.cfpb_hardship_share);
  s.addChart(pres.charts.LINE, [
    { name: "Contest the debt", labels: yrs, values: yrs.map(y => +(D.cfpb_contest_share[y] * 100).toFixed(1)) },
    { name: "Describe a hardship", labels: yrs, values: yrs.map(y => +(D.cfpb_hardship_share[y] * 100).toFixed(1)) },
  ], chartFrame({ x: 6.4, y: 1.95, w: 6.3, h: 4.5, chartColors: [H.accent2, H.accent1], lineSize: 2, lineDataSymbol: "circle",
                  lineDataSymbolSize: 7, valAxisMinVal: 0, valAxisMaxVal: 70, valAxisLabelFormatCode: "0", showLegend: true,
                  legendPos: "t", showTitle: true, title: "28,728 installment and payday complaints, % by year", titleFontSize: 13,
                  titleColor: H.dk1, objectName: "Chart complaint mix" }));
  caption(s, "Confirmed without any model: CFPB's own “struggling to pay” issue tag fell from 12% to 7-9% over the same years. We do not claim why.");
  s.addNotes("Backup slide. Use if asked why the loan data ends in 2020 or whether 2017 language is still relevant.");

  s = content(17, "Appendix", "Appendix B · How we kept ourselves honest", "Safeguards against fooling ourselves");
  const guards = [["Pre-registration", "Roll-rate design and the routing evaluation plan were committed before any result was seen."],
                  ["Out-of-time tests", "Train on earlier years, test on later ones; month-grouped cross-validation for tuning."],
                  ["Held-out reference set", "200 complaints never used for training or for choosing models."],
                  ["Confidence intervals", "Paired bootstrap on every headline difference."],
                  ["Post-hoc labelled", "Fixes found on test data are reported separately and called optimistic."],
                  ["Nothing deleted", "A first roll-rate version with a non-significant result is archived, not hidden."]];
  for (let i = 0; i < 6; i++) {
    const x = 0.6 + (i % 2) * 6.15, y = 1.95 + Math.floor(i / 2) * 1.5;
    card(s, x, y, 5.95, 1.3, "Safeguard card " + (i + 1));
    s.addText([{ text: guards[i][0], options: { bold: true, breakLine: true, fontSize: 16, color: C.accent1 } },
               { text: guards[i][1], options: { fontSize: 14 } }],
              { x: x + 0.3, y: y + 0.1, w: 5.4, h: 1.1, color: C.text1, margin: 0, valign: "middle", isTextBox: true,
                objectName: "Safeguard text " + (i + 1) });
  }
  s.addNotes("Backup answers for questions:\n\n" + backup);

  await pres.writeFile({ fileName: OUT });
  if (APPLY_THEME) {
    const { applyTheme } = require(APPLY_THEME);
    await applyTheme(OUT, THEME);
  }
  console.log("wrote", OUT);
})().catch(e => { console.error(e); process.exit(1); });

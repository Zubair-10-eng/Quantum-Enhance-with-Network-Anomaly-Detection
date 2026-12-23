from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.opc.part import Part
from docx.opc.packuri import PackURI
from docx.shared import Inches, Pt
from lxml import etree
from cucd_plots import *

from paths import REPORT
from report_style import doc, p, table, cite, notes

def t(title, headers, rows, widths):
    tab=table(title,headers,rows,widths)
    left={"Dataset","Representation / model","Input / circuit","Trainable map","Direction","Classifier"}
    for row in tab.rows[1:]:
        for i,header in enumerate(headers):
            if header in left:
                row.cells[i].paragraphs[0].alignment=WD_ALIGN_PARAGRAPH.LEFT
    return tab

doc.styles["Caption"].font.bold=False
doc.styles["Caption"].font.italic=False
doc.styles["Caption"].paragraph_format.space_before=Pt(6)
doc.styles["Caption"].paragraph_format.space_after=Pt(4)
doc.styles["Normal"].paragraph_format.space_after=Pt(6)
OUT=REPORT
SEEDS={0,42,123,2026,777}
NAMES={"raw":"Raw","augmented":"Augmented"}
SHORT={"XGBoost":"XGBoost","Random Forest":"RF","RBF-SVM":"RBF-SVM"}
AUDIT={k:json.loads((W/f"cucd_{k}_audit.json").read_text(encoding="utf8")) for k in NAMES}
cu=load("cucd_*_default_*.json")+load("cucd_*_tuned_*.json")
noise=load("cucd_raw_gaussian_*.json")
esa=load("esa_results_*.json")
unsw=load("unsw_Satellite*.json")
comparison_plots(cu,esa,unsw)
noise_plot(noise)
for r in cu:
    assert sum(map(sum,r["cm"]))==AUDIT[r["name"]]["counts"]["test"][1]
    assert np.isclose(avg([{"v":x} for x in r["class_f1"]],"v"),r["macro_f1"])

def picture(name,caption,width=6.48):
    para=p("")
    para.paragraph_format.keep_with_next=True
    para.paragraph_format.space_before=Pt(8)
    para.paragraph_format.space_after=Pt(1)
    para.alignment=WD_ALIGN_PARAGRAPH.CENTER
    para.add_run().add_picture(str(W/name),width=Inches(width))
    p(caption,"Caption")

def variant(arm):
    return "Fixed ZZ" if "Fixed ZZ" in arm else "CKTA ZZ" if "Centered ZZ" in arm else "Classical"

def best(rows, measure, families=None):
    result=[]
    arms=group(rows,("arm","family"))
    for name in ("Classical","Fixed ZZ","CKTA ZZ"):
        g={k:rs for k,rs in arms.items() if k[0] in ARMS and variant(k[0])==name
           and (families is None or k[1] in families)}
        if g:
            (arm,clf),records=max(g.items(),key=lambda item:avg(item[1],measure))
            result.append((name,arm,clf,records))
    return result

def descriptor(arm,clf):
    return f"{LABELS[arm]} / {SHORT[clf]}"

def highlight_row(dataset, arm,clf,values):
    return [dataset,descriptor(arm,clf),*(f"{avg(values,k):.4f}" for k in ("accuracy","macro_f1","weighted_f1","mcc","roc_auc","ap"))]

def headline(groups,caption):
    t(caption,["Dataset","Representation / model","Accuracy","Macro-F1","Weighted F1","MCC","ROC AUC","AP"],groups,
      [.66,1.45,.73,.73,.73,.73,.73,.74])

doc.add_paragraph("Satellite anomaly detection results","Title")
p("CuCD-ID, ESA OPS-SAT-AD and UNSW-IoTSAT","Subtitle")
center_protocol="tuned" if all(any(r["name"]==ds and r["protocol"]=="tuned" for r in cu) for ds in NAMES) else "default"
chosen={ds:best([r for r in cu if r["name"]==ds and r["protocol"]==center_protocol],"macro_f1") for ds in NAMES}
if all(len(chosen[ds])==3 for ds in NAMES):
    a={ds:[avg(item[-1],"macro_f1") for item in chosen[ds]] for ds in NAMES}
    p(f"The leading classical and CKTA ZZ configurations achieved macro-F1 of {a['raw'][0]:.3f} and {a['raw'][2]:.3f} on raw CuCD-ID. On augmented CuCD-ID, the highest scores in those two representation families were {a['augmented'][0]:.3f} and {a['augmented'][2]:.3f}.")
doc.add_heading("CuCD-ID experimental setup",level=1)
cite(p("The raw and augmented CuCD-ID v3 files contain five classes. Both file hashes match the release checksums. All 22,465 augmented observations map uniquely and in order to raw observations by class and time of day. The two datasets use the same per-class chronological boundaries, at the 60% and 80% points of the raw sequence before purging. The split leaves at least 20 seconds between adjacent partitions after unwrapping the one midnight transition."),"Yasamin Fayyaz, Li Yang, and Khalil El-Khatib, CuCD-ID, version 3, Mendeley Data, https://doi.org/10.17632/7n2d42pm3n.3. See also Yasamin Fayyaz et al., Data in Brief 65 (2026), 112598, https://doi.org/10.1016/j.dib.2026.112598.")
sizes=[]
for key,d in AUDIT.items():
    sizes.append([NAMES[key],f'{d["rows"]:,}',*[f'{d["counts"][c][1]:,}' for c in ("train","validation","test")],f'{d["purged"]:,}',len(d["predictors"])])
t("Table 1. Chronological CuCD-ID split and model inputs.",
  ["Dataset","Rows","Train","Validation","Test","Purged","Predictors"],sizes,[1.46,.84,.84,.84,.84,.84,.84])
p("Packet and application IDs, sequence counter and time were excluded from model inputs. The full feature arm used 26 raw or 19 augmented predictors, including the command opcode. The other classical arms used PCA-8 or mutual-information selection of eight features with correlation pruning at |r| > 0.95. PCA retained 97.1% of raw and 86.0% of augmented training variance. All transformations were fitted on the training partition.")
p("The supplied fixed and trainable ZZ circuits were compared with the same XGBoost, random forest and RBF-SVM classifiers. Both circuits use two layers, eight qubits and 16 exact expectation values. Trainable circuits used centered kernel-target alignment (CKTA), Adam at 0.05 for 15 steps, and 80 class-balanced training observations. The main comparison uses clipped angles in [0, 2π].")
p("Defaults were XGBoost (200 trees, depth 5, learning rate 0.05), RF (150 trees, depth 10) and RBF-SVM (C = 1, gamma = scale). Five chronological folds within the training partition selected settings by macro-F1 with a 20-second purge per fold. Settings were frozen for seeds 0, 42, 123, 2026 and 777.")
p("Each CuCD-ID variant was evaluated independently. Tables give seed means. Where shown, results are means ± sample standard deviations across seeds. AP denotes average precision. CuCD-ID and UNSW use macro one-vs-rest ROC AUC and AP. ESA uses the anomaly class for ROC AUC and AP.")

if cu:
    result_heading=doc.add_heading("CuCD-ID classical and quantum results",level=1)
    result_heading.paragraph_format.page_break_before=True
    h=[highlight_row(NAMES[ds],arm,clf,rows) for ds,res in chosen.items() for _,arm,clf,rows in res]
    headline(h,f"Table 2. Highest observed macro-F1 within each representation family, {center_protocol} classifier settings.")
    p("Macro-F1 weights classes equally. Weighted F1 weights by class support. MCC is the Matthews correlation coefficient.","Caption")
    picture("figure_cucd.png","Figure 1. CuCD-ID macro-F1 by feature representation and classifier. Horizontal bars show one standard deviation across seeds. The same classifier markers are used in every panel.")
    class_rows=[]
    for ds,res in chosen.items():
        for name,arm,clf,records in res:
            if name=="Fixed ZZ": continue
            item=[NAMES[ds],descriptor(arm,clf)]
            for i in range(5):
                item.append(f"{stats.mean(r['class_f1'][i] for r in records):.3f}")
            class_rows.append(item)
    if class_rows:
        per_class=t("Table 3. Per-class F1 for the leading classical and CKTA ZZ configurations in Table 2.",
          ["Dataset","Representation / model","Command flooding","Data injection","Defence impairment","Normal","Storage exhaustion"],
          class_rows,[.77,1.64,.81,.81,.85,.76,.86])
        for row in per_class.rows[:-1]:
            for cell in row.cells:
                cell.paragraphs[0].paragraph_format.keep_with_next=True

    trained_groups=group([r for r in cu if r["protocol"]=="tuned" and r["family"]=="XGBoost" and "ckta" in r],("name","arm"))
    default_groups=group([r for r in cu if r["protocol"]=="default" and r["family"]=="XGBoost" and "ckta" in r],("name","arm"))
    if default_groups:
        doc.add_heading("CuCD-ID kernel alignment and noise",level=1)
        rows=[]
        for conditioner in ("PCA","MI"):
            for circuit in ("Fixed ZZ","Random ZZ","Uncentered ZZ","Centered ZZ"):
                arm=f"{conditioner} {circuit}"
                cells=[]
                for ds in NAMES:
                    obs=default_groups.get((ds,arm),[])
                    if not obs:
                        cells.extend(["—","—"])
                        continue
                    cells.extend([pm(obs,"ckta"),pm(obs,"macro_f1")])
                rows.append([f"{conditioner}-8 / {circuit}",*cells])
        t("Table 4. Kernel alignment ablation with the default XGBoost classifier.",
          ["Input / circuit","Raw CKTA","Raw macro-F1","Aug. CKTA","Aug. macro-F1"],rows,
          [2.10,1.10,1.10,1.10,1.10])
        by=[]
        for ds in NAMES:
            for arm in ("PCA Centered ZZ","MI Centered ZZ"):
                rs=trained_groups.get((ds,arm))
                if rs:
                    by.append([NAMES[ds],LABELS[arm],pm(rs,"rbf_ckta"),pm(rs,"delta_ckta"),
                               pm(rs,"calibration_s",2),pm(rs,"embed_ms",3)])
        if by:
            t("Table 5. Alignment against the tuned classical RBF kernel and CPU times.",
              ["Dataset","Trainable map","RBF CKTA","Δ CKTA","Calibration (s)","Map (ms/row)"],by,
              [.80,1.48,1.00,1.00,1.11,1.11])
            p("CKTA is measured on the training calibration batch. Δ CKTA subtracts the centered alignment of the classical RBF kernel evaluated on the same batch. The original decompositions have depth 54 (fixed) and 56 (trainable), with 32 CNOTs each.","Caption")
        if noise:
            picture("figure_cucd_noise.png","Figure 2. Raw CuCD-ID macro-F1 under Gaussian perturbations of held-out PCA features. Noise levels are fractions of each test feature's standard deviation. Models and transforms were fitted on clean training data, with angles unclipped during the sweep. Shading shows one standard deviation.")
        strongest=[r for r in noise if r["family"]=="Random Forest" and r["rho"]==.70]
        if strongest:
            ng=group(strongest,("arm",))
            p(f"At 70% Gaussian noise, random-forest macro-F1 was {avg(ng['PCA',],'macro_f1'):.3f} for classical PCA-8, {avg(ng['PCA Fixed ZZ',],'macro_f1'):.3f} for fixed ZZ, and {avg(ng['PCA Centered ZZ',],'macro_f1'):.3f} for CKTA ZZ.")
        p("The augmented file is evaluated as a combined condition because it lacks noise-mode and disturbance-group labels. The near-ceiling raw scores describe a chronological holdout within the same scenario sequences. Independent-run generalization and augmentation-group separation remain unverified.")

doc.add_heading("ESA OPS-SAT-AD benchmark",level=1)
cite(p("The official dataset flags assign 1,594 segments to training and 529 to testing. Of the 529 test segments, 113 are anomalous. The benchmark used 18 published features, PCA-8 and MI-8. The five-seed tuned runs used average precision for model selection in five stratified training folds."),"Bartłomiej Ruszczak et al., OPSSAT-AD benchmark data, Zenodo, https://doi.org/10.5281/zenodo.15108715.")
esa_best=best([r for r in esa if r["protocol"]=="Tuned"],"ap")
esa_rows=[highlight_row("ESA", arm, clf, rr) for _,arm,clf,rr in esa_best]
headline(esa_rows,"Table 6. ESA configurations with the highest test AP within each representation family, tuned settings.")
picture("figure_esa_clean.png","Figure 3. ESA test AP by feature representation and classifier. Horizontal bars show one standard deviation across the five seeds.")
if esa_best:
    e=esa_best[0][-1]
    p(f"The leading classical representation achieved AP of {avg(e,'ap'):.3f} and macro-F1 of {avg(e,'macro_f1'):.3f} on the official test split.")

doc.add_heading("UNSW-IoTSAT cross-satellite evaluation",level=1)
unsw_setup=p("Each model was fitted on one satellite and evaluated on the other, with source-only preprocessing. Satellite 1 contributed 177,040 valid rows and Satellite 2 contributed 227,755. Raw XGBoost and random forest each have five completed seeds per direction. The PCA and quantum comparisons each have one seed and are preliminary.")
unsw_setup.paragraph_format.keep_with_next=True
cite(unsw_setup,"Osama Abdelhameed, UNSW-IoTSAT data repository, https://github.com/Osama-Abdelhameed/UNSW-IoTSAT.")
picture("figure_unsw_clean.png","Figure 4. UNSW cross-satellite macro-F1 under default classifier settings. Bars show one standard deviation where multiple seeds are available. Raw RBF-SVM used block-stratified source subsets.")
ur=[]
for source in ("Satellite1","Satellite2"):
    dd=f"{source[-1]} to {3-int(source[-1])}"
    by=group([r for r in unsw if r["source"]==source and r["arm"]=="Raw"],("family",))
    for (family,),rs in by.items():
        ur.append([dd,SHORT[family],len(rs),*(pm(rs,k) for k in ("macro_f1","mcc","roc_auc","ap"))])
t("Table 7. UNSW raw-feature transfer benchmarks.",
  ["Direction","Classifier","Seeds","Macro-F1","MCC","ROC AUC","AP"],ur,[.81,1.12,.57,1,1,1,1])
cite(p("The public CSV does not identify the 259,333 matched training targets and 66,555 matched test targets used by the in-domain study. That experiment remains pending."),"Kyle Stein et al., arXiv:2609.10746, section III and table II, https://arxiv.org/abs/2609.10746.")
doc.add_heading("Scope of the reported comparisons",level=2)
p("SNT and CICIDS-2017 were excluded. The results cover the completed comparisons and the CuCD-ID tests shown above. Per-mode augmentation results, the circuit-capacity sweep and hardware-noise and finite-shot sweeps are not reported. The UNSW plots show the completed transfer runs.")

part=Part(PackURI("/word/footnotes.xml"),
 "application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml",
 etree.tostring(notes,xml_declaration=True,encoding="UTF-8"),doc.part.package)
doc.part.relate_to(part,RT.FOOTNOTES)
doc.save(OUT)
print(f"Word report: {len(cu)} CuCD-ID comparisons, {len(noise)} Gaussian evaluations, {len(doc.tables)} tables and {len(doc.inline_shapes)} plots")

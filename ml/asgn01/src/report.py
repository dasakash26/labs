import os
import matplotlib.pyplot as plt
import seaborn as sns
from fpdf import FPDF

from src.data_loader import load_and_process
from src.decision_tree import run_decision_tree
from src.naive_bayes import run_naive_bayes_models
from src.tuner import tune_all_models
from src.report_content import PROBLEM_STATEMENT, DISCUSSION_TOPICS


def save_confusion_matrix_plot(cm, target_names, title, filename):
    os.makedirs("outputs", exist_ok=True)
    fig, ax = plt.subplots(figsize=(3.8, 2.8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
        ax=ax,
        cbar=False,
    )
    plt.title(title, fontsize=8.5, fontweight="bold", pad=6)
    plt.xlabel("Predicted Label", fontsize=7.5)
    plt.ylabel("True Label", fontsize=7.5)
    plt.tick_params(axis="both", which="major", labelsize=7)
    plt.tight_layout()
    plt.savefig(filename, bbox_inches="tight", dpi=300)
    plt.close(fig)


def format_params_dict(params: dict) -> str:
    items = []
    for k, v in params.items():
        if isinstance(v, float):
            items.append(f"{k}={v:.2e}" if v < 0.001 else f"{k}={v}")
        else:
            items.append(f"{k}={v}")
    return ", ".join(items)


class PDFReport(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 10.5)
        self.set_text_color(30, 41, 59)
        self.cell(
            0,
            6,
            "Machine Learning Lab Report - Assignment #1",
            new_x="LMARGIN",
            new_y="NEXT",
            align="C",
        )
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(
            0,
            4,
            "Classification with Naive Bayes & Decision Trees (UCI Iris & Breast Cancer)",
            new_x="LMARGIN",
            new_y="NEXT",
            align="C",
        )
        self.ln(3)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(148, 163, 184)
        self.cell(0, 8, f"Page {self.page_no()}/{{nb}}", align="C")

    def section_header(self, title: str):
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(15, 23, 42)
        self.set_fill_color(226, 232, 240)
        self.cell(0, 7, f"  {title}", new_x="LMARGIN", new_y="NEXT", fill=True)
        self.ln(2.5)

    def subsection_header(self, title: str):
        self.set_font("Helvetica", "B", 9.5)
        self.set_text_color(30, 41, 59)
        self.cell(0, 5.5, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def bullet_point(self, title: str, body: str):
        self.set_font("Helvetica", "B", 8.5)
        self.set_text_color(15, 23, 42)
        bullet_prefix = "- "
        self.cell(4, 4.5, bullet_prefix)
        title_text = f"{title}: "
        self.cell(self.get_string_width(title_text) + 1, 4.5, title_text)
        self.set_font("Helvetica", "", 8.5)
        self.set_text_color(51, 65, 85)
        self.multi_cell(0, 4.5, body)
        self.ln(0.5)

    def render_code_file(self, filepath: str, title: str):
        if not os.path.exists(filepath):
            return
        
        if self.get_y() > 230:
            self.add_page()

        self.set_font("Helvetica", "B", 8.5)
        self.set_text_color(15, 23, 42)
        self.set_fill_color(241, 245, 249)
        self.cell(0, 5.5, f" File: {title} ({filepath})", new_x="LMARGIN", new_y="NEXT", fill=True)
        self.ln(1)

        with open(filepath, "r", encoding="utf-8") as f:
            code_text = f.read()

        self.set_font("Courier", "", 7)
        self.set_text_color(30, 41, 59)
        
        raw_lines = code_text.splitlines()
        filtered_lines = [l for l in raw_lines if not l.strip().startswith("#")]
        
        for idx, line in enumerate(filtered_lines, 1):
            if self.get_y() > 272:
                self.add_page()
                self.set_font("Courier", "", 7)
                self.set_text_color(30, 41, 59)
            formatted_line = f"{idx:3d} | {line}" if line.strip() else f"{idx:3d} |"
            self.cell(0, 3.2, formatted_line, new_x="LMARGIN", new_y="NEXT")
        self.ln(3)


def build_pdf_report(roll_no: str, student_name: str):
    os.makedirs("outputs", exist_ok=True)

    pdf = PDFReport()
    pdf.alias_nb_pages()
    pdf.set_margins(14, 14, 14)

    pdf.add_page()
    
    pdf.set_fill_color(219, 234, 254)
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(30, 58, 138)
    pdf.cell(
        0,
        7.5,
        f" Student Name: {student_name}   |   Roll Number: {roll_no}",
        new_x="LMARGIN",
        new_y="NEXT",
        fill=True,
    )
    pdf.ln(3)

    pdf.section_header("1. Problem Statement (PS)")
    
    pdf.subsection_header("1.1 Overview & Objective")
    for obj_title, obj_desc in PROBLEM_STATEMENT["objectives"]:
        pdf.bullet_point(obj_title, obj_desc)
    pdf.ln(2)

    pdf.subsection_header("1.2 Dataset Specifications")
    for ds in PROBLEM_STATEMENT["datasets"]:
        pdf.bullet_point(
            ds["name"],
            f"{ds['samples']} samples, {ds['features']} continuous features, {ds['classes']} classes. {ds['description']}",
        )
    pdf.ln(2)

    pdf.subsection_header("1.3 Required Deliverables & Performance Targets")
    for item in PROBLEM_STATEMENT["deliverables"]:
        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(51, 65, 85)
        pdf.cell(4, 4.5, "- ")
        pdf.multi_cell(0, 4.5, item)
        pdf.ln(0.5)
    pdf.ln(2)

    pdf.add_page()
    pdf.section_header("2. Source Code Implementation")
    
    source_files = [
        ("src/data_loader.py", "Data Loading & Preprocessing Pipeline"),
        ("src/evaluator.py", "Model Training & Metric Evaluation Helper"),
        ("src/naive_bayes.py", "Naive Bayes Classifier Experiments"),
        ("src/decision_tree.py", "Decision Tree Classifier & Plot Visualizer"),
        ("src/tuner.py", "GridSearchCV Hyperparameter Optimization"),
        ("main.py", "CLI Runner & Entry Point"),
    ]

    for filepath, title in source_files:
        pdf.render_code_file(filepath, title)

    pdf.add_page()
    pdf.section_header("3. Experimental Results")

    pdf.subsection_header("3.1 Naive Bayes Performance Summary")
    nb_results = run_naive_bayes_models()

    pdf.set_fill_color(226, 232, 240)
    pdf.set_font("Helvetica", "B", 8)
    pdf.cell(30, 5.5, "Dataset", border=1, fill=True)
    pdf.cell(34, 5.5, "Model Variant", border=1, fill=True)
    pdf.cell(27, 5.5, "Accuracy", border=1, fill=True)
    pdf.cell(27, 5.5, "Precision", border=1, fill=True)
    pdf.cell(27, 5.5, "Recall", border=1, fill=True)
    pdf.cell(27, 5.5, "F1-Score", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 8)
    for r in nb_results:
        pdf.cell(30, 5, r["dataset"].upper(), border=1)
        pdf.cell(34, 5, r["model_name"], border=1)
        pdf.cell(27, 5, f"{r['accuracy']:.4f}", border=1)
        pdf.cell(27, 5, f"{r['precision']:.4f}", border=1)
        pdf.cell(27, 5, f"{r['recall']:.4f}", border=1)
        pdf.cell(27, 5, f"{r['f1_score']:.4f}", border=1, new_x="LMARGIN", new_y="NEXT")

        data_dict = load_and_process(r["dataset"])
        cm_filename = f"outputs/cm_nb_{r['dataset']}_{r['model_name']}.png"
        save_confusion_matrix_plot(
            r["confusion_matrix"],
            data_dict["target_names"],
            f"{r['model_name']} ({r['dataset'].upper()})",
            cm_filename,
        )

    pdf.ln(3)

    pdf.subsection_header("3.2 Decision Tree Performance Summary")
    dt_results = run_decision_tree()

    pdf.set_fill_color(226, 232, 240)
    pdf.set_font("Helvetica", "B", 8)
    pdf.cell(30, 5.5, "Dataset", border=1, fill=True)
    pdf.cell(34, 5.5, "Splitting Criterion", border=1, fill=True)
    pdf.cell(27, 5.5, "Accuracy", border=1, fill=True)
    pdf.cell(27, 5.5, "Precision", border=1, fill=True)
    pdf.cell(27, 5.5, "Recall", border=1, fill=True)
    pdf.cell(27, 5.5, "F1-Score", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 8)
    for r in dt_results:
        pdf.cell(30, 5, r["dataset"].upper(), border=1)
        pdf.cell(34, 5, r["model_name"], border=1)
        pdf.cell(27, 5, f"{r['accuracy']:.4f}", border=1)
        pdf.cell(27, 5, f"{r['precision']:.4f}", border=1)
        pdf.cell(27, 5, f"{r['recall']:.4f}", border=1)
        pdf.cell(27, 5, f"{r['f1_score']:.4f}", border=1, new_x="LMARGIN", new_y="NEXT")

    pdf.ln(4)

    pdf.add_page()
    pdf.subsection_header("3.3 Naive Bayes Confusion Matrices")

    nb_cm_files = [
        (r["dataset"].upper(), r["model_name"], f"outputs/cm_nb_{r['dataset']}_{r['model_name']}.png")
        for r in nb_results
        if os.path.exists(f"outputs/cm_nb_{r['dataset']}_{r['model_name']}.png")
    ]

    for i in range(0, len(nb_cm_files), 2):
        y_pos = pdf.get_y()
        if y_pos > 220:
            pdf.add_page()
            y_pos = pdf.get_y()

        pdf.image(nb_cm_files[i][2], x=14, y=y_pos, w=85)
        if i + 1 < len(nb_cm_files):
            pdf.image(nb_cm_files[i + 1][2], x=105, y=y_pos, w=85)
        pdf.set_y(y_pos + 66)

    iris_dt = [r for r in dt_results if r["dataset"].lower() == "iris"]
    for idx, r in enumerate(iris_dt, 1):
        pdf.add_page()
        pdf.subsection_header(f"3.4.{idx} Decision Tree Visualization (Iris - {r['model_name']})")
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.cell(0, 5, f"Variant: {r['model_name']} | Accuracy: {r['accuracy']:.4f} | F1: {r['f1_score']:.4f}", new_x="LMARGIN", new_y="NEXT")
        if os.path.exists(r["image_path"]):
            pdf.image(r["image_path"], w=182)
            pdf.ln(2)

    cancer_dt = [r for r in dt_results if r["dataset"].lower() == "breast_cancer"]
    for idx, r in enumerate(cancer_dt, 1):
        pdf.add_page()
        pdf.subsection_header(f"3.5.{idx} Decision Tree Visualization (Breast Cancer - {r['model_name']})")
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.cell(0, 5, f"Variant: {r['model_name']} | Accuracy: {r['accuracy']:.4f} | F1: {r['f1_score']:.4f}", new_x="LMARGIN", new_y="NEXT")
        if os.path.exists(r["image_path"]):
            pdf.image(r["image_path"], w=182)
            pdf.ln(2)

    pdf.add_page()
    pdf.subsection_header("3.6 Hyperparameter Tuning Grid Search Results")
    pdf.bullet_point("Tuning Strategy", "5-fold Stratified Cross-Validation on X_train only.")
    pdf.bullet_point("Target Verification", "All tuned models evaluated on test set against >= 90% benchmark.")
    pdf.ln(2)

    tuned_results = tune_all_models()

    pdf.set_fill_color(226, 232, 240)
    pdf.set_font("Helvetica", "B", 7.5)
    pdf.cell(25, 5.5, "Dataset", border=1, fill=True)
    pdf.cell(32, 5.5, "Model", border=1, fill=True)
    pdf.cell(18, 5.5, "CV Score", border=1, fill=True)
    pdf.cell(18, 5.5, "Test Acc", border=1, fill=True)
    pdf.cell(20, 5.5, "Benchmark", border=1, fill=True)
    pdf.cell(69, 5.5, "Optimal Hyperparameters", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 7.5)
    for r in tuned_results:
        target_str = ">= 90% PASS" if r["accuracy"] >= 0.90 else "BELOW 90%"
        params_str = format_params_dict(r["best_params"])
        pdf.cell(25, 5, r["dataset"].upper(), border=1)
        pdf.cell(32, 5, r["model_name"], border=1)
        pdf.cell(18, 5, f"{r['cv_score']:.4f}", border=1)
        pdf.cell(18, 5, f"{r['accuracy']:.4f}", border=1)
        pdf.cell(20, 5, target_str, border=1)
        pdf.cell(69, 5, params_str[:48], border=1, new_x="LMARGIN", new_y="NEXT")

    pdf.ln(4)

    pdf.add_page()
    pdf.section_header("4. Discussion & Comparative Analysis")

    for section in DISCUSSION_TOPICS:
        if pdf.get_y() > 230:
            pdf.add_page()
        pdf.subsection_header(section["topic"])
        for point_title, point_body in section["points"]:
            if pdf.get_y() > 255:
                pdf.add_page()
            pdf.bullet_point(point_title, point_body)
        pdf.ln(2)

    output_filename = os.path.join("outputs", f"{roll_no}_{student_name}.pdf")
    pdf.output(output_filename)
    print(f"\n[SUCCESS] Generated Final PDF Report: {output_filename}")


if __name__ == "__main__":
    build_pdf_report(roll_no="002311001087", student_name="Akash_Das")

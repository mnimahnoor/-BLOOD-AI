"""
app.py - BLOOD-AI: Intelligent Blood Cell Analysis & Research Platform

Run with:   python app.py

This file only builds the user interface. The real work is in core/ (inference) and
utils/visualization.py (charts and HTML helpers). Every handler below is wrapped in `safe`,
so a missing checkpoint or a bad image shows a clear message instead of crashing the app.
"""
import functools
import os
import time
import traceback

import gradio as gr
import pandas as pd

from core import segmentation
import config
from core import classification, detection
from core import image_processing as ip
from core import model_loader as ml
from utils import visualization as viz

os.chdir(config.BASE_DIR)   # so relative paths and Gradio's file cache behave the same on every machine

PAGES = ["Dashboard", "WBC Classification", "Blood Cell Detection", "RBC Segmentation",
         "Model Performance", "Dataset & Methodology", "Research Results", "About Project"]

# ----------------------------------------------------------------------------
# Look and feel (dark navy + teal)
# ----------------------------------------------------------------------------
CSS = """
:root, .dark, body, .gradio-container {
  --body-background-fill: #0a1628; --background-fill-primary: #0f1f38; --background-fill-secondary: #11213a;
  --block-background-fill: #11213a; --panel-background-fill: #11213a; --block-border-color: #27405f;
  --border-color-primary: #27405f; --body-text-color: #dbeafe; --body-text-color-subdued: #93c5fd;
  --block-label-background-fill: #0f1f38; --block-label-text-color: #5eead4; --block-title-text-color: #5eead4;
  --input-background-fill: #0d1b30; --table-even-background-fill: #11213a; --table-odd-background-fill: #0f1f38;
  --button-primary-background-fill: #0d9488; --button-primary-background-fill-hover: #14b8a6;
  --button-primary-text-color: #ffffff; --button-secondary-background-fill: #11213a;
  --button-secondary-background-fill-hover: #17304f; --button-secondary-text-color: #dbeafe;
  --slider-color: #14b8a6; --color-accent: #14b8a6;
}
.gradio-container { max-width: 100% !important; background: #0a1628 !important; }
#shell { gap: 18px; align-items: flex-start; flex-wrap: nowrap; }
#sidebar { flex: 0 0 250px !important; min-width: 250px !important; background: #0d1b30; border: 1px solid #27405f;
  border-radius: 14px; padding: 14px; position: sticky; top: 10px; }
#main { min-width: 0; }
.logo { font-size: 26px; font-weight: 800; letter-spacing: 1px; color: #5eead4; }
.logo-sub { font-size: 12px; color: #93c5fd; margin-bottom: 10px; line-height: 1.35; }
.nav-btn { justify-content: flex-start !important; text-align: left !important; margin-bottom: 4px; border-radius: 10px !important; }
.side-note { font-size: 11px; color: #94a3b8; margin-top: 12px; line-height: 1.4; }
.page-title { font-size: 26px; font-weight: 700; color: #e0f2fe; margin: 2px 0 4px 0; }
.page-sub { color: #93c5fd; margin-bottom: 12px; }
.hero { background: linear-gradient(135deg, #0f2744 0%, #0b3b46 100%); border: 1px solid #1f5560; border-radius: 16px;
  padding: 22px 26px; margin-bottom: 14px; }
.hero h1 { margin: 0; font-size: 34px; color: #5eead4; letter-spacing: 1px; }
.hero p { color: #cbd5e1; margin: 6px 0 0 0; }
.card-row { display: flex; flex-wrap: wrap; gap: 12px; margin: 8px 0 12px 0; }
.metric-card { flex: 1 1 150px; background: #11213a; border: 1px solid #27405f; border-top: 3px solid #14b8a6;
  border-radius: 12px; padding: 12px 14px; }
.mc-label { font-size: 12px; color: #93c5fd; text-transform: uppercase; letter-spacing: .5px; }
.mc-value { font-size: 26px; font-weight: 700; color: #e0f2fe; margin-top: 2px; }
.mc-sub { font-size: 12px; color: #94a3b8; margin-top: 2px; }
.notice { border-radius: 10px; padding: 10px 14px; margin: 8px 0; font-size: 14px; line-height: 1.45; }
.notice-warn { background: #3a2a08; border: 1px solid #b45309; color: #fde68a; }
.notice-info { background: #0b2f3a; border: 1px solid #0f766e; color: #99f6e4; }
.notice-error { background: #3b1218; border: 1px solid #b91c1c; color: #fecaca; }
.status-table { width: 100%; border-collapse: collapse; }
.status-table th, .status-table td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #27405f; font-size: 14px; }
.status-table th { color: #5eead4; }
.badge { padding: 2px 10px; border-radius: 999px; font-size: 11px; font-weight: 700; }
.badge-ok { background: #064e3b; color: #6ee7b7; } .badge-miss { background: #4c1d1d; color: #fca5a5; }
.workflow { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin: 8px 0; }
.wf-step { background: #11213a; border: 1px solid #14b8a6; border-radius: 12px; padding: 12px 16px; min-width: 160px; }
.wf-title { font-weight: 700; color: #5eead4; } .wf-sub { font-size: 12px; color: #cbd5e1; }
.wf-arrow { font-size: 26px; color: #14b8a6; }
@media (max-width: 900px) { #shell { flex-wrap: wrap !important; } #sidebar { flex: 1 1 100% !important; position: static; } }
"""


def make_theme():
    return gr.themes.Base(primary_hue=gr.themes.colors.teal, secondary_hue=gr.themes.colors.cyan,
                          neutral_hue=gr.themes.colors.slate,
                          font=[gr.themes.Font("Segoe UI"), gr.themes.Font("system-ui"), gr.themes.Font("sans-serif")])


# ----------------------------------------------------------------------------
# Error handling: turn expected problems into friendly messages
# ----------------------------------------------------------------------------
def safe(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except gr.Error:
            raise
        except ml.ModelUnavailable as exc:
            raise gr.Error(str(exc))
        except ValueError as exc:
            raise gr.Error(str(exc))
        except Exception as exc:                       # anything unexpected: log it, show a short message
            traceback.print_exc()
            raise gr.Error(f"Unexpected error ({type(exc).__name__}): {exc}")
    return wrapper


def title(text: str, sub: str = "") -> str:
    return f'<div class="page-title">{viz.esc(text)}</div><div class="page-sub">{viz.esc(sub)}</div>'


# ----------------------------------------------------------------------------
# Handlers
# ----------------------------------------------------------------------------
def dashboard_status():
    status = viz.status_table_html(ml.get_status())
    device = viz.card_row([viz.metric_card("Compute device", ml.device_description())])
    return status, device


@safe
def run_classification(image, choice):
    img = ip.to_rgb_uint8(image)
    results, errors = classification.run(img, choice)
    if not results:
        raise gr.Error("\n\n".join(f"{name}: {msg}" for name, msg in errors))

    out = viz.card_row([viz.metric_card(r.model_name, r.predicted, f"confidence {r.confidence * 100:.2f}%")
                        for r in results])
    for name, msg in errors:
        gr.Warning(f"{name} is unavailable. See the message on the page.")
        out += viz.notice(f"<b>{viz.esc(name)}</b> unavailable:<br>" + viz.esc(msg).replace("\n", "<br>"), "warn")
    for r in results:
        for note in getattr(r, "notes", []) or []:
         out += viz.notice(
            f"<b>{viz.esc(r.model_name)}:</b> {viz.esc(note)}",
            "warn"
        )

    label = {name: prob for name, prob in results[0].top}
    fig = viz.probability_fig([(r.model_name, r.top) for r in results])
    table = pd.DataFrame([{"Model": r.model_name, "Rank": i + 1, "Class": n, "Probability (%)": round(p * 100, 2)}
                          for r in results for i, (n, p) in enumerate(r.top)])
    return out, label, fig, table


@safe
def run_detection(image, conf, iou, imgsz, edge_margin, show_labels):
    img = ip.to_rgb_uint8(image)
    res = detection.detect(img, conf, iou, int(imgsz), int(edge_margin), bool(show_labels))

    cards = [viz.metric_card(str(r["Class"]), str(r["Detected"]),
                             f"{r['Excluding edge-touching']} not touching the border")
             for _, r in res.counts.iterrows()]
    info = viz.card_row(cards) + viz.notice(f"Live inference settings: {viz.esc(res.settings)}. "
                                            "Counts are model predictions, not ground truth.", "info")

    csv_path = config.OUTPUT_DIR / f"detections_{int(time.time() * 1000)}.csv"
    res.detections.to_csv(csv_path, index=False)
    png_path = ip.save_image(res.annotated, "detection_annotated")
    return res.annotated, info, res.counts, res.detections, [png_path, str(csv_path)]


@safe
def run_segmentation(image, gt_image, threshold, contours, min_area):
    img = ip.to_rgb_uint8(image)
    gt = None
    if gt_image is not None:
        gt = gt_image if gt_image.ndim == 2 else ip.to_rgb_uint8(gt_image).mean(axis=2).astype("uint8")

    res = segmentation.segment(img, float(threshold), gt, bool(contours), int(min_area))

    info = viz.card_row([
        viz.metric_card("Cell area", f"{res.coverage_pct:.1f}%", "of the image is predicted as cell"),
        viz.metric_card("Connected regions", str(res.n_regions), "NOT a reliable RBC count"),
    ])
    info += viz.notice("<b>Limitation:</b> the U-Net performs semantic segmentation. Touching RBCs can merge "
                       "into one region, so connected regions must not be read as individual cell counts.", "warn")
    for n in res.notes:
        info += viz.notice(viz.esc(n), "warn")

    if res.metrics is None:
        metrics = pd.DataFrame({"Info": ["Upload a ground-truth mask to compute metrics for this image."]})
    else:
        rec = config.STAGE3_TEST
        metrics = pd.DataFrame([{"Metric": k, "This image": round(v, 4), "Recorded test set (26 images)": rec[k]}
                                for k, v in res.metrics.items()])

    mask_path = ip.save_image(res.mask, "unet_mask")
    overlay_path = ip.save_image(res.overlay, "unet_overlay")
    comp_path = ip.save_image(res.comparison, "unet_comparison")
    return res.original, res.mask, res.overlay, res.comparison, info, metrics, [mask_path, overlay_path, comp_path]


def asset_value(key):
    p = config.ASSET_FILES[key]
    return str(p) if p.is_file() else None


def refresh_performance_assets():
    return (viz.loss_curve_fig(), asset_value("stage2_confusion_matrix"),
            asset_value("stage2_confusion_matrix_normalized"))


# ----------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------
def page_dashboard():
    gr.HTML(f'<div class="hero"><h1>{config.APP_TITLE}</h1><p>{config.APP_TITLE}</p>'
            '<p>Classification &middot; Object Detection &middot; Semantic Segmentation</p></div>')
    gr.HTML(viz.notice(config.DISCLAIMER, "warn"))

    gr.Markdown("### Completed research stages")
    s1, s2, s3 = config.STAGE1_RESULTS, config.STAGE2_VALIDATION, config.STAGE3_TEST
    gr.HTML(viz.card_row([
        viz.metric_card("Stage 1: YOLOv8n-cls", f"{s1['YOLOv8n-cls']['Top-1 accuracy']:.2f}%", "top-1 accuracy (best of 2 models)"),
        viz.metric_card("Stage 1: MobileNetV2", f"{s1['MobileNetV2']['Test accuracy']:.2f}%", "test accuracy"),
        viz.metric_card("Stage 2: mAP50", f"{s2['mAP50']:.2f}%", "validation"),
        viz.metric_card("Stage 3: Dice", f"{config.STAGE3_TEST['Dice']:.4f}", "test set"),
    ]))
    gr.Markdown("*Recorded research results are shown as provided. Live predictions on the other pages come "
                "from the actual checkpoint files. The two are never mixed.*")

    gr.Markdown("### Workflow")
    gr.HTML(viz.workflow_html())

    gr.Markdown("### Model availability")
    status_html, device_html = dashboard_status()
    status = gr.HTML(status_html)
    device = gr.HTML(device_html)
    refresh = gr.Button("Refresh model status")
    refresh.click(dashboard_status, None, [status, device])
    gr.Markdown("Missing a model? Copy the checkpoint into the folder shown in the table. The other stages keep "
                "working without it.")


def page_classification():
    gr.HTML(title("WBC Classification", "Stage 1: YOLOv8n-cls live inference"))
    with gr.Row():
        with gr.Column():
            img = gr.Image(label="Upload WBC / blood smear image", type="numpy", image_mode="RGB", height=360)
            choice = gr.Radio(classification.MODEL_CHOICES, value=classification.MODEL_YOLO, label="Model")
            btn = gr.Button("Classify", variant="primary")
        with gr.Column():
            summary = gr.HTML()
            label = gr.Label(num_top_classes=5, label="Top-5 class probabilities (first model)")
    plot = gr.Plot(label="Probability chart")
    table = gr.Dataframe(label="Top-5 predictions", interactive=False, wrap=True)
    btn.click(run_classification, [img, choice], [summary, label, plot, table])

    gr.Markdown("### Recorded research results (not live)")
    r = config.STAGE1_RESULTS
    gr.Dataframe(value=pd.DataFrame({
        "Metric": ["Test accuracy / Top-1", "Top-5 accuracy", "Macro precision", "Macro recall", "Macro F1"],
        "MobileNetV2": [f"{r['MobileNetV2']['Test accuracy']:.2f}%", "-", f"{r['MobileNetV2']['Macro precision']:.2f}%",
                        f"{r['MobileNetV2']['Macro recall']:.2f}%", f"{r['MobileNetV2']['Macro F1']:.2f}%"],
        "YOLOv8n-cls": [f"{r['YOLOv8n-cls']['Top-1 accuracy']:.2f}%", f"{r['YOLOv8n-cls']['Top-5 accuracy']:.0f}%",
                        "not recorded", "not recorded", "not recorded"],
    }), interactive=False)
    gr.Markdown("*Top-5 accuracy is trivially high when there are only a few classes, so it is not informative here.*")


def page_detection():
    gr.HTML(title("Blood Cell Detection", "Stage 2: YOLOv8 detection of WBC, RBC and Platelets"))
    with gr.Row():
        with gr.Column():
            img = gr.Image(label="Upload microscopy image", type="numpy", image_mode="RGB", height=360)
            conf = gr.Slider(0.01, 0.95, value=0.25, step=0.01, label="Confidence threshold")
            iou = gr.Slider(0.1, 0.95, value=0.7, step=0.05, label="NMS IoU threshold (Ultralytics default 0.7)")
            imgsz = gr.Dropdown([320, 416, 512, 640, 800, 1024], value=640, label="Inference image size")
            edge = gr.Slider(0, 30, value=2, step=1, label="Edge margin (px) used to flag border-touching boxes")
            labels = gr.Checkbox(value=True, label="Show class + confidence labels")
            btn = gr.Button("Run detection", variant="primary")
        with gr.Column():
            out_img = gr.Image(label="Annotated image", height=420)
            info = gr.HTML()
    counts = gr.Dataframe(label="Class-wise counts", interactive=False)
    table = gr.Dataframe(label="Detection table (confidence and boxes)", interactive=False, wrap=True, max_height=320)
    files = gr.File(label="Download annotated image + CSV", file_count="multiple")
    btn.click(run_detection, [img, conf, iou, imgsz, edge, labels], [out_img, info, counts, table, files])
    gr.HTML(viz.notice("Recorded validation metrics and the recorded final evaluation are different records. "
                       "See Model Performance. The recorded counting report shows RBC over-counting on the "
                       "test set, so treat RBC counts with care.", "info"))


def page_segmentation():
    gr.HTML(title("RBC Segmentation", "Stage 3: custom U-Net (256 x 256 input, semantic segmentation)"))
    gr.HTML(viz.notice("<b>Research limitation:</b> semantic segmentation labels pixels as cell / background. "
                       "Touching RBCs can merge into larger regions, so the mask must not be treated as an "
                       "individual RBC count.", "warn"))
    with gr.Row():
        with gr.Column():
            img = gr.Image(label="Upload blood smear image", type="numpy", image_mode="RGB", height=320)
            gt = gr.Image(label="Ground-truth mask (optional, for metrics)", type="numpy", image_mode="L", height=200)
            thr = gr.Slider(0.05, 0.95, value=config.UNET_DEFAULT_THRESHOLD, step=0.05, label="Mask threshold")
            contours = gr.Checkbox(value=False, label="Draw region contours on the overlay")
            min_area = gr.Slider(0, 500, value=50, step=10, label="Minimum region area (px) for region count")
            btn = gr.Button("Run U-Net", variant="primary")
        with gr.Column():
            info = gr.HTML()
            metrics = gr.Dataframe(label="Metrics for this image (needs ground truth)", interactive=False)
    with gr.Row():
        o1 = gr.Image(label="Original", height=300)
        o2 = gr.Image(label="Predicted binary mask", height=300)
        o3 = gr.Image(label="Green overlay", height=300)
    comp = gr.Image(label="Side-by-side comparison")
    files = gr.File(label="Download mask, overlay and comparison", file_count="multiple")
    btn.click(run_segmentation, [img, gt, thr, contours, min_area], [o1, o2, o3, comp, info, metrics, files])

    gr.Markdown("### Recorded test-set metrics (26 test images, not live)")
    gr.HTML(viz.card_row([viz.metric_card(k, f"{v:.4f}") for k, v in config.STAGE3_TEST.items()]))


def page_performance():
    gr.HTML(title("Model Performance", "Recorded research results, with validation and test results kept separate"))
    with gr.Tabs():
        with gr.Tab("Stage 1: Classification"):
            gr.Plot(value=viz.classification_comparison_fig())
            gr.Markdown("YOLOv8n-cls reached 84.12% top-1 accuracy versus 53.00% for MobileNetV2. "
                        "Macro metrics were recorded for MobileNetV2 only.")
        with gr.Tab("Stage 2: Detection"):
            gr.HTML(viz.notice("<b>Validation</b> and <b>final evaluation</b> are separate records and are shown "
                               "separately. They must not be compared as if they were the same experiment.", "info"))
            with gr.Row():
                gr.Plot(value=viz.detection_validation_fig())
            gr.Plot(value=viz.detection_final_eval_fig())
            gr.Plot(value=viz.detection_counting_fig())
            d = config.STAGE2_TEST_COUNTING
            cdf = pd.DataFrame(d)
            cdf["Difference"] = cdf["Predicted"] - cdf["Actual"]
            cdf["Difference (%)"] = (cdf["Difference"] / cdf["Actual"] * 100).round(2)
            gr.Markdown("**Test counting report (126 test images, recorded)**")
            gr.Dataframe(value=cdf, interactive=False)
            gr.HTML(viz.notice("<b>Open issue:</b> the recorded test confusion matrix (RBC actual 1,688; predicted "
                               "3,169) does not match the counting report (RBC actual 1,699; predicted 2,251). "
                               "A single consistent evaluation run is still required before final test results are "
                               "published. Any confusion matrix image below comes from your files in assets/.", "warn"))
            cm1 = gr.Image(value=asset_value("stage2_confusion_matrix"), label="Confusion matrix", interactive=False)
            cm2 = gr.Image(value=asset_value("stage2_confusion_matrix_normalized"),
                           label="Confusion matrix (normalized)", interactive=False)
            gr.Markdown("*Optional: copy your images to assets/stage2_confusion_matrix.png and "
                        "assets/stage2_confusion_matrix_normalized.png, then press Refresh below.*")
        with gr.Tab("Stage 3: Segmentation"):
            gr.Plot(value=viz.segmentation_metrics_fig())
            loss_plot = gr.Plot(value=viz.loss_curve_fig())
            gr.Markdown("**Training setup (recorded)**")
            gr.Dataframe(value=pd.DataFrame(list(config.STAGE3_TRAINING.items()), columns=["Item", "Value"]),
                         interactive=False)
    refresh = gr.Button("Refresh optional images / training history")
    refresh.click(refresh_performance_assets, None, [loss_plot, cm1, cm2])


def page_dataset():
    gr.HTML(title("Dataset & Methodology", "Splits, preprocessing and workflow"))
    gr.Markdown("### Stage 2: detection dataset")
    gr.Dataframe(value=pd.DataFrame(config.STAGE2_DATASET), interactive=False)
    gr.Markdown("Total labelled objects: 18,128 (WBC 1,297, RBC 16,288, Platelets 543).")
    gr.Markdown("### Stage 3: segmentation dataset")
    gr.Dataframe(value=pd.DataFrame(config.STAGE3_DATASET), interactive=False)
    gr.Markdown("169 matched image-mask pairs.")
    gr.Markdown("### Stage 1: classification dataset")
    gr.HTML(viz.notice("Dataset sizes and class distribution for Stage 1 were not provided, so none are shown. "
                       "Add them here once confirmed.", "info"))
    gr.Markdown(
        "### Methodology\n"
        "| Stage | Model | Preprocessing at inference |\n|---|---|---|\n"
        "| 1 | YOLOv8n-cls | Handled internally by Ultralytics (RGB image converted to BGR for the numpy input) |\n"
        f"| 1 | MobileNetV2 | Resize to {config.MOBILENET_INPUT_SIZE}x{config.MOBILENET_INPUT_SIZE}, scale to [0,1], "
        "mean/std from `config.py` (**verify against your training code**) |\n"
        "| 2 | YOLOv8 detection | Ultralytics letterbox resize to the chosen image size, confidence and NMS-IoU thresholds |\n"
        "| 3 | U-Net | Resize to 256x256, divide by 255, no mean/std, sigmoid, threshold 0.5 (default) |\n\n"
        "**U-Net architecture:** encoder 32-64-128-256, bottleneck 512, transposed-convolution decoder with skip "
        "connections, 7,765,985 parameters. Loss: 0.5 BCEWithLogits + 0.5 Dice. Adam, lr 0.001, 30 epochs.")


def page_results():
    gr.HTML(title("Research Results", "Observations, limitations and open items"))
    gr.Markdown(
        "### Key findings\n"
        "- **Stage 1:** YOLOv8n-cls (84.12% top-1) clearly outperformed MobileNetV2 (53.00% accuracy).\n"
        "- **Stage 2:** best validation mAP50 98.58% and mAP50-95 86.74%. The separate final evaluation "
        "recorded TP 1,846, FP 561, FN 22 (micro precision 76.69%, recall 98.82%, F1 86.36%), which means high "
        "recall but many false positives.\n"
        "- **Stage 3:** U-Net test Dice 0.9611 and IoU 0.9251 on 26 test images.\n\n"
        "### Limitations\n"
        "- The U-Net is a semantic model: touching RBCs merge, so mask regions are not cell counts.\n"
        "- The 561 false positives all touch image borders according to your error analysis. This is an observation; "
        "causation is not proven. Your annotations may not label border-cut cells.\n"
        "- The Stage 3 test set is small (26 images).")
    a, v = config.STAGE2_AUDIT_VALIDATION, config.STAGE2_VALIDATION
    gr.HTML(viz.notice(
        "<b>Open items to resolve before publication:</b><br>"
        "1. Stage 2 validation numbers differ between records: "
        f"{v['Precision']}/{v['Recall']}/{v['mAP50']}/{v['mAP50-95']} (shown in this app) versus "
        f"{a['Precision']}/{a['Recall']}/{a['mAP50']}/{a['mAP50-95']} read from results.csv in the audit. "
        "Confirm which belongs to the final model.<br>"
        "2. The test confusion matrix and the counting report disagree (see Model Performance).<br>"
        "3. Re-run one consistent evaluation of best.pt on the 126 test images.", "warn"))
    gr.Markdown("### Future work\nConsistent test re-evaluation, a rule for border-touching cells, instance "
                "segmentation (for example watershed or Mask R-CNN) for counting, and an external test set.")


def page_about():
    gr.HTML(title("About Project", config.APP_TITLE))
    gr.Markdown(
        "BLOOD-AI is an academic semester project that combines three research stages in one application: "
        "WBC classification, blood cell detection and RBC semantic segmentation.\n\n"
        "**Technology:** Python, Gradio, PyTorch, Ultralytics YOLO, OpenCV, Pillow, NumPy, Pandas, Matplotlib.\n\n"
        "**Principles:** live predictions come only from your real checkpoints; recorded metrics are shown as "
        "recorded; missing models are reported, never replaced by dummies.")
    gr.HTML(viz.notice(config.DISCLAIMER, "warn"))


PAGE_BUILDERS = [page_dashboard, page_classification, page_detection, page_segmentation,
                 page_performance, page_dataset, page_results, page_about]


# ----------------------------------------------------------------------------
# Assemble the app
# ----------------------------------------------------------------------------
def build_app():
    with gr.Blocks(title=f"{config.APP_TITLE} - {config.APP_TITLE}", theme=make_theme(), css=CSS) as demo:
        with gr.Row(elem_id="shell"):
            with gr.Column(scale=0, min_width=250, elem_id="sidebar"):
                gr.HTML(f'<div class="logo">{config.APP_TITLE}</div>'
                        f'<div class="logo-sub">{config.APP_TITLE}</div>')
                nav_buttons = [gr.Button(f"{i + 1:02d}  {name}", elem_classes=["nav-btn"],
                                         variant="primary" if i == 0 else "secondary")
                               for i, name in enumerate(PAGES)]
                gr.HTML('<div class="side-note">Academic prototype.<br>Not a medical diagnostic system.</div>')
            with gr.Column(scale=1, elem_id="main"):
                pages = []
                for i, builder in enumerate(PAGE_BUILDERS):
                    with gr.Column(visible=(i == 0)) as col:
                        builder()
                    pages.append(col)

        def make_nav(index):
            def nav():
                return ([gr.update(visible=(j == index)) for j in range(len(PAGES))]
                        + [gr.update(variant="primary" if j == index else "secondary") for j in range(len(PAGES))])
            return nav

        for i, btn in enumerate(nav_buttons):
            btn.click(make_nav(i), None, pages + nav_buttons)

        demo.load(None, None, None, js="() => { document.body.classList.add('dark'); }")
    return demo


if __name__ == "__main__":
    print("Starting BLOOD-AI ...")
    for s in ml.get_status():
        print(f"  [{'OK' if s.available else 'MISSING'}] {s.label}: {s.detail}")
    app = build_app()
    app.queue().launch(inbrowser=True, allowed_paths=[str(config.OUTPUT_DIR), str(config.ASSETS_DIR)])


if __name__ == "__main__":
    for s in model_loader.get_status():
        print(f"  [{'OK' if s.available else 'MISSING'}] {s.label}: {s.detail}")

    app = build_app()

    port = int(os.environ.get("PORT", 7860))

    app.queue().launch(
        server_name="0.0.0.0",
        server_port=port,
        inbrowser=False,
        allowed_paths=[str(config.OUTPUT_DIR), str(config.ASSETS_DIR)]
    )
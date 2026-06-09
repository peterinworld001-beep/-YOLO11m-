"""
夜间监控异常入侵检测系统 — Gradio Web UI
支持图片上传、摄像头实时检测、警报记录与存档   http://localhost:7860
"""
import os
import csv
import time
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import gradio as gr
from ultralytics import YOLO

# ─── 配置 ───────────────────────────────────────────────
MODEL_PATH = "yolo11m.pt"  # 优先用预训练权重
TRAINED_PATH = "runs/train/exdark_yolo11m/weights/best.pt"
ALERTS_DIR = Path("runs/alerts")
ALERTS_LOG = Path("runs/alerts_log.csv")

# 入侵告警类别（监控场景下的敏感目标）
INTRUSION_CLASSES = {"People", "Car", "Motorbike", "Bicycle", "Bus", "Boat"}

CLASSES = [
    "Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat",
    "Chair", "Cup", "Dog", "Motorbike", "People", "Table",
]

os.makedirs(ALERTS_DIR, exist_ok=True)

# ─── 加载模型 ────────────────────────────────────────────
if Path(TRAINED_PATH).exists():
    model = YOLO(TRAINED_PATH)
    print(f"[加载] 使用训练好的模型: {TRAINED_PATH}")
else:
    model = YOLO(MODEL_PATH)
    print(f"[加载] 使用预训练模型: {MODEL_PATH}")


def log_alert(timestamp, img_name, detections):
    """记录告警到 CSV 日志"""
    file_exists = ALERTS_LOG.exists()
    with open(ALERTS_LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["时间", "图片", "检测结果"])
        writer.writerow([timestamp, img_name, detections])


def draw_alert_overlay(img):
    """在图片顶部绘制红色告警条"""
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (img.shape[1], 60), (0, 0, 200), -1)
    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)
    cv2.putText(
        img, "⚠ 入侵警报！检测到异常目标", (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2,
    )
    return img


def detect(image, conf_threshold):
    """执行检测并返回结果图、警报信息、日志文本"""
    if image is None:
        return None, "", "请上传图片或开启摄像头"

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results = model(image, conf=conf_threshold, device=0)[0]

    # 绘制检测框
    annotated = results.plot()  # BGR numpy array
    detections = results.boxes

    # 解析检测结果
    detected_names = []
    is_intrusion = False
    for box in detections:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        name = CLASSES[cls_id] if cls_id < len(CLASSES) else f"id_{cls_id}"
        detected_names.append(f"{name} ({conf:.2f})")
        if name in INTRUSION_CLASSES:
            is_intrusion = True

    det_str = ", ".join(detected_names) if detected_names else "无目标"

    # 告警处理
    alert_msg = ""
    if is_intrusion:
        annotated = draw_alert_overlay(annotated)
        alert_msg = f"⚠️ 入侵告警！检测到: {det_str}"

        # 存档告警截图
        safe_name = timestamp.replace(":", "-")
        alert_path = ALERTS_DIR / f"alert_{safe_name}.jpg"
        cv2.imwrite(str(alert_path), annotated)
        log_alert(timestamp, str(alert_path), det_str)

    # 日志文本
    log_entries = []
    log_entries.append(f"=== {timestamp} ===")
    log_entries.append(f"目标: {det_str}")
    if is_intrusion:
        log_entries.append("状态: ⚠️ 入侵告警！")
    else:
        log_entries.append("状态: ✅ 安全")
    log_entries.append("-" * 30)

    return annotated, alert_msg, "\n".join(log_entries)


# ─── Gradio 界面 ────────────────────────────────────────
def build_ui():
    with gr.Blocks(title="夜间监控异常入侵检测系统") as demo:
        gr.Markdown("# 夜间监控异常入侵检测系统")
        gr.Markdown("基于 YOLO11m + ExDark，支持 12 类目标检测，自动识别入侵行为并触发警报")

        with gr.Row():
            with gr.Column(scale=1):
                conf_slider = gr.Slider(0.1, 0.9, value=0.25, step=0.05, label="置信度阈值")
                image_input = gr.Image(type="numpy", label="上传图片或开启摄像头")
                with gr.Row():
                    detect_btn = gr.Button("检测", variant="primary", size="lg")
                    clear_btn = gr.Button("清除", size="lg")

            with gr.Column(scale=1):
                alert_box = gr.Textbox(label="警报", interactive=False)
                image_output = gr.Image(type="numpy", label="检测结果")
                log_box = gr.Textbox(label="检测日志", lines=10, max_lines=20, interactive=False)

        # 事件绑定
        detect_btn.click(
            fn=detect,
            inputs=[image_input, conf_slider],
            outputs=[image_output, alert_box, log_box],
        )
        clear_btn.click(
            fn=lambda: (None, "", ""),
            outputs=[image_output, alert_box, log_box],
        )
        # 上传图片后自动触发检测
        image_input.change(
            fn=detect,
            inputs=[image_input, conf_slider],
            outputs=[image_output, alert_box, log_box],
        )

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False, theme=gr.themes.Soft())

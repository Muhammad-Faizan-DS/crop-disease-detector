import os
import gradio as gr
from gradio.themes import Base
from cnn_classifier import CropDiseaseClassifier
from prolog_engine import CropDiseaseExpert


class CropTheme(Base):
    def __init__(self):
        super().__init__(
            primary_hue=gr.themes.Color(
                c50="#ecfdf5", c100="#d1fae5", c200="#a7f3d0",
                c300="#6ee7b7", c400="#34d399", c500="#10b981",
                c600="#059669", c700="#047857", c800="#065f46",
                c900="#064e3b", c950="#022c22",
            ),
            secondary_hue="slate",
            neutral_hue="slate",
            font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
            font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
        )
        self.set(
            body_background_fill="#0F172A",
            block_background_fill="#1E293B",
            block_border_width="1px",
            block_border_color="#334155",
            block_shadow="0 2px 8px rgba(0,0,0,0.3)",
            block_title_text_color="#F1F5F9",
            block_label_text_color="#94A3B8",
            input_background_fill="#0F172A",
            input_border_color="#334155",
            button_primary_background_fill="#059669",
            button_primary_background_fill_hover="#047857",
            button_primary_text_color="white",
            body_text_color="#E2E8F0",
            block_label_text_weight="500",
            border_color_primary="#334155",
        )

# Initialize our AI modules
expert_loaded = False
classifier_loaded = False
expert = None
classifier = None

try:
    expert = CropDiseaseExpert()
    expert_loaded = True
except Exception as e:
    print(f"[ERROR] PROLOG engine failed to load: {e}")

try:
    classifier = CropDiseaseClassifier()
    classifier_loaded = True
except Exception as e:
    print(f"[ERROR] CNN classifier failed to load: {e}")


def diagnose(image_path, crop_type, growth_stage, weather):
    """Gradio prediction function mapping inputs to the pipeline."""
    if not image_path:
        return "**Please upload a leaf image first.**"

    if not classifier_loaded:
        return "**CNN Model Error:** The model is not loaded. Ensure `crop_disease_model.h5` is in the `models/` directory."

    if not expert_loaded:
        return "**Prolog Engine Error:** SWI-Prolog is missing or `knowledge_base.pl` is not found."
    
    try:
        # Step 1: Predict Disease
        cnn_result = classifier.predict(image_path)
        disease = cnn_result["disease"]
        confidence = cnn_result["confidence"]
        is_confident = cnn_result["is_confident"]
        
        # Step 2: Expert Reasoning
        prolog_result = expert.get_diagnosis(disease, growth_stage, weather)
        
        # Step 3: Format Output neatly as Markdown
        md = f"### Diagnosis Results\n\n"
        
        disease_display = disease.replace("_", " ").title()
        md += f"# {disease_display}\n"
        
        # Confidence
        conf_pct = f"{confidence * 100:.1f}%"
        if is_confident:
            md += f"**Confidence:** {conf_pct}\n\n"
        else:
            md += f"**Confidence:** {conf_pct} (Low)\n\n"
            md += "*Possible Alternatives:*\n"
            for alt in cnn_result["alternatives"]:
                alt_name = alt["disease"].replace("_", " ").title()
                alt_conf = f"{alt['confidence'] * 100:.1f}%"
                md += f"- {alt_name} ({alt_conf})\n"
            md += "\n"
        
        if prolog_result["description"]:
            md += f"**Description:** {prolog_result['description']}\n\n"
            
        # Urgency
        urgency_level = prolog_result["urgency_level"]
        urgency_label = prolog_result["urgency_label"]
        if urgency_level >= 3:
            md += f"### Urgency: {urgency_label} — High\n\n"
        elif urgency_level >= 2:
            md += f"### Urgency: {urgency_label} — Moderate\n\n"
        else:
            md += f"### Urgency: {urgency_label} — Low\n\n"
            
        md += f"**Context:** Crop: {crop_type.title()} | Stage: {growth_stage.title()} | Weather: {weather.title()}\n\n"
        
        # Treatments
        md += "### Recommended Treatments\n"
        treatments = prolog_result["treatments"]
        if treatments:
            for i, t in enumerate(treatments, 1):
                name = t["name"].replace("_", " ").title()
                md += f"{i}. **{name}**\n"
                md += f"   - *Method:* {t['method']}\n"
                md += f"   - *Frequency:* {t['frequency']}\n"
        else:
            md += "No treatments specific to this context.\n"
            
        md += "\n"
        
        # Preventions
        md += "### Preventive Actions\n"
        preventions = prolog_result["preventions"]
        if preventions:
            for i, p in enumerate(preventions, 1):
                md += f"{i}. **{p['action']}**\n"
                md += f"   - *Reason:* {p['reason']}\n"
        else:
            md += "No specific preventive actions for current conditions.\n"
            
        return md
            
    except Exception as e:
        return f"**Error during diagnosis:**\n{str(e)}"

custom_css = """
.gradio-container { max-width: 960px !important; }
.app-header { text-align: center; margin-bottom: 12px; padding: 24px 0 8px; }
.app-header h1 { font-size: 1.75rem; font-weight: 700; color: #F1F5F9; margin: 0; letter-spacing: -0.3px; }
.app-header p { color: #94A3B8; font-size: 0.95rem; margin-top: 6px; }
.app-header .accent { color: #34D399; }
footer { display: none !important; }
"""

with gr.Blocks(
    title="Smart Crop Disease Detector",
    theme=CropTheme(),
    css=custom_css,
) as demo:
    gr.HTML("""
    <div class="app-header">
        <h1>Smart Crop Disease Detector</h1>
        <p>Upload a leaf photo, select farm conditions, and get a treatment plan — powered by <span class="accent">CNN + Prolog</span>.</p>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="filepath", label="Leaf Photo")

            crop_input = gr.Dropdown(
                choices=["tomato", "potato", "corn", "wheat"],
                value="tomato",
                label="Crop Type",
            )

            stage_input = gr.Dropdown(
                choices=["seedling", "vegetative", "flowering", "harvest"],
                value="vegetative",
                label="Growth Stage",
            )

            weather_input = gr.Dropdown(
                choices=["dry", "normal", "wet"],
                value="normal",
                label="Recent Weather",
            )

            submit_btn = gr.Button("Diagnose", variant="primary")

        with gr.Column(scale=1):
            output_md = gr.Markdown(
                label="Results",
                value="*Upload a leaf image and click Diagnose to begin.*",
            )

    submit_btn.click(
        fn=diagnose,
        inputs=[image_input, crop_input, stage_input, weather_input],
        outputs=output_md,
    )

if __name__ == "__main__":
    demo.launch()

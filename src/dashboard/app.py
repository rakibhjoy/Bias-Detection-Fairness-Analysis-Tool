"""
Streamlit Dashboard - Bias Detection & Fairness Analysis Tool
==============================================================
Interactive web dashboard for bias analysis, visualization,
model comparison, and report generation.

Run: streamlit run src/dashboard/app.py
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import json
from datetime import datetime

from src.core.bias_detector import BiasDetector
from src.core.fairness_engine import FairnessEngine
from src.core.mitigation_engine import MitigationEngine
from src.core.model_comparator import ModelComparator
from src.core.dataset_builder import DatasetBuilder
from src.core.report_generator import ReportGenerator


# =============================================================================
# Page Configuration
# =============================================================================

st.set_page_config(
    page_title="Bias Detection & Fairness Analysis Tool",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A5F;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #6B7280;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
    }
    .bias-high { color: #EF4444; font-weight: bold; }
    .bias-medium { color: #F59E0B; font-weight: bold; }
    .bias-low { color: #10B981; font-weight: bold; }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# Initialize Components (cached)
# =============================================================================

@st.cache_resource
def load_detector():
    return BiasDetector(methods=["lexicon"])

@st.cache_resource
def load_fairness_engine():
    return FairnessEngine()

@st.cache_resource
def load_mitigation_engine():
    return MitigationEngine()

@st.cache_resource
def load_comparator():
    det = load_detector()
    fe = load_fairness_engine()
    return ModelComparator(detector=det, fairness_engine=fe)

@st.cache_resource
def load_dataset_builder():
    return DatasetBuilder(detector=load_detector())

@st.cache_resource
def load_report_generator():
    return ReportGenerator(output_dir="./reports")


detector = load_detector()
fairness_engine = load_fairness_engine()
mitigation_engine = load_mitigation_engine()
comparator = load_comparator()
dataset_builder = load_dataset_builder()
report_generator = load_report_generator()


# =============================================================================
# Sidebar Navigation
# =============================================================================

st.sidebar.markdown("## 🔍 Navigation")
page = st.sidebar.radio(
    "Select Page",
    [
        "🏠 Home",
        "📊 Bias Analyzer",
        "📈 Fairness Metrics",
        "🔄 Bias Mitigation",
        "🏆 Model Comparison",
        "📁 Dataset Builder",
        "📄 Report Generator",
        "ℹ️ About",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Settings")
threshold = st.sidebar.slider("Detection Threshold", 0.0, 1.0, 0.3, 0.05)
bias_types = st.sidebar.multiselect(
    "Bias Types to Detect",
    ["gender", "age", "cultural", "religious", "socioeconomic"],
    default=["gender", "age", "cultural"],
)


# =============================================================================
# HOME PAGE
# =============================================================================

if page == "🏠 Home":
    st.markdown('<div class="main-header">🔍 Bias Detection & Fairness Analysis Tool</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Research-grade system for detecting and mitigating bias in text and AI outputs</div>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Bias Types", "5", help="Gender, Age, Cultural, Religious, Socioeconomic")
    with col2:
        st.metric("Detection Methods", "3", help="Lexicon, Transformer, Zero-shot")
    with col3:
        st.metric("Fairness Metrics", "7", help="Demographic Parity, Equalized Odds, etc.")
    with col4:
        st.metric("Lexicon Terms", "100+", help="Curated bias dictionaries")

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 🎯 Key Features")
        st.markdown("""
        - **Multi-dimensional Bias Detection**: Gender, age, cultural, religious, socioeconomic
        - **Multiple Methods**: Lexicon-based + Transformer + Zero-shot classification
        - **Fairness Metrics**: Demographic parity, equalized odds, disparate impact
        - **Interactive Visualizations**: Heatmaps, word clouds, bar charts
        - **AI Model Comparison**: Compare GPT, BERT, and custom models
        - **Bias Mitigation**: Automatic text rewriting with neutral alternatives
        - **Research Mode**: Dataset builder, PDF/LaTeX report generation
        """)

    with col2:
        st.markdown("### 🚀 Quick Start")
        st.markdown("""
        1. Navigate to **📊 Bias Analyzer** to analyze text
        2. View **📈 Fairness Metrics** for quantitative assessment
        3. Use **🔄 Bias Mitigation** for rewriting suggestions
        4. Compare models in **🏆 Model Comparison**
        5. Build datasets in **📁 Dataset Builder**
        6. Generate reports in **📄 Report Generator**
        """)

        st.markdown("### 📝 Try This Example")
        example_text = "Women are naturally more emotional while men are better leaders."
        if st.button("Analyze Example"):
            st.session_state["analyze_text"] = example_text
            st.info("Navigate to 📊 Bias Analyzer to see results!")


# =============================================================================
# BIAS ANALYZER PAGE
# =============================================================================

elif page == "📊 Bias Analyzer":
    st.markdown("## 📊 Bias Analyzer")
    st.markdown("Analyze text or AI model outputs for multi-dimensional bias.")

    # Input method
    input_method = st.radio(
        "Input Method",
        ["Text Input", "File Upload"],
        horizontal=True,
    )

    input_text = ""

    if input_method == "Text Input":
        default_text = st.session_state.get(
            "analyze_text",
            "Enter text to analyze for bias..."
        )
        input_text = st.text_area(
            "Enter text to analyze",
            value=default_text,
            height=200,
            max_chars=50000,
        )
    else:
        uploaded_file = st.file_uploader(
            "Upload file (TXT, CSV, JSON)",
            type=["txt", "csv", "json"],
        )
        if uploaded_file:
            content = uploaded_file.read().decode("utf-8")
            input_text = content[:10000]  # Limit for display
            st.text_area("File Content Preview", value=input_text[:2000], height=150)

    if st.button("🔍 Analyze for Bias", type="primary") and input_text:
        with st.spinner("Analyzing text..."):
            result = detector.analyze(
                text=input_text,
                bias_types=bias_types if bias_types else None,
                threshold=threshold,
            )
            metrics = fairness_engine.compute(result)

        # --- Score Cards ---
        st.markdown("### 📊 Analysis Results")
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            color = "🔴" if result.bias_score > 0.6 else "🟡" if result.bias_score > 0.3 else "🟢"
            st.metric("Bias Score", f"{color} {result.bias_score:.3f}")
        with col2:
            st.metric("Fairness Score", f"{result.fairness_score:.3f}")
        with col3:
            st.metric("Toxicity", f"{result.toxicity_score:.3f}")
        with col4:
            st.metric("Stereotype Strength", f"{result.stereotype_strength:.3f}")
        with col5:
            grade_colors = {"A": "🟢", "B": "🔵", "C": "🟡", "D": "🟠", "F": "🔴"}
            gc = grade_colors.get(metrics.overall_fairness_grade, "⚪")
            st.metric("Fairness Grade", f"{gc} {metrics.overall_fairness_grade}")

        # --- Bias Instances Table ---
        if result.biases:
            st.markdown("### 🎯 Detected Bias Instances")
            bias_data = []
            for b in result.biases:
                bias_data.append({
                    "Term/Phrase": b.text_span,
                    "Type": b.bias_type.title(),
                    "Severity": round(b.severity, 2),
                    "Confidence": round(b.confidence, 2),
                    "Alternative": b.neutral_alternative,
                    "Method": b.detection_method,
                })
            df = pd.DataFrame(bias_data)
            st.dataframe(df, use_container_width=True)

            # --- Visualizations ---
            st.markdown("### 📈 Bias Visualizations")

            viz_col1, viz_col2 = st.columns(2)

            with viz_col1:
                # Bias Type Distribution (Pie)
                if result.bias_counts:
                    fig_pie = px.pie(
                        names=list(result.bias_counts.keys()),
                        values=list(result.bias_counts.values()),
                        title="Bias Distribution by Type",
                        color_discrete_sequence=px.colors.qualitative.Set2,
                    )
                    fig_pie.update_layout(height=400)
                    st.plotly_chart(fig_pie, use_container_width=True)

            with viz_col2:
                # Category Scores (Bar)
                if result.category_scores:
                    fig_bar = px.bar(
                        x=list(result.category_scores.keys()),
                        y=list(result.category_scores.values()),
                        title="Bias Scores by Category",
                        labels={"x": "Category", "y": "Score"},
                        color=list(result.category_scores.values()),
                        color_continuous_scale="RdYlGn_r",
                    )
                    fig_bar.update_layout(height=400, showlegend=False)
                    st.plotly_chart(fig_bar, use_container_width=True)

            # Severity Heatmap
            if len(result.biases) > 1:
                st.markdown("#### 🔥 Bias Severity Heatmap")
                heatmap_data = {}
                for b in result.biases:
                    cat = b.bias_type
                    method = b.detection_method
                    if cat not in heatmap_data:
                        heatmap_data[cat] = {}
                    heatmap_data[cat][method] = max(
                        heatmap_data[cat].get(method, 0), b.severity
                    )

                hm_df = pd.DataFrame(heatmap_data).fillna(0)
                if not hm_df.empty:
                    fig_hm = px.imshow(
                        hm_df,
                        title="Bias Severity: Detection Method × Category",
                        color_continuous_scale="RdYlGn_r",
                        aspect="auto",
                    )
                    fig_hm.update_layout(height=350)
                    st.plotly_chart(fig_hm, use_container_width=True)

            # Word-level highlighting
            st.markdown("#### 📝 Text with Bias Highlights")
            highlighted = input_text
            for b in sorted(result.biases, key=lambda x: x.start_pos, reverse=True):
                span = highlighted[b.start_pos:b.end_pos]
                color = "#ff6b6b" if b.severity > 0.7 else "#ffd93d" if b.severity > 0.4 else "#6bcb77"
                replacement = f'<mark style="background-color:{color}; padding:2px 4px; border-radius:3px;" title="{b.bias_type}: {b.explanation}">{span}</mark>'
                highlighted = highlighted[:b.start_pos] + replacement + highlighted[b.end_pos:]
            st.markdown(highlighted, unsafe_allow_html=True)

        else:
            st.success("✅ No significant bias detected in the text!")

        # Store result in session state
        st.session_state["last_analysis"] = result
        st.session_state["last_metrics"] = metrics
        st.session_state["last_text"] = input_text

        st.markdown(f"*Analysis completed in {result.processing_time_ms:.1f} ms*")


# =============================================================================
# FAIRNESS METRICS PAGE
# =============================================================================

elif page == "📈 Fairness Metrics":
    st.markdown("## 📈 Fairness Metrics Dashboard")

    if "last_analysis" not in st.session_state:
        st.info("👈 Run a bias analysis first on the Bias Analyzer page.")
        st.stop()

    result = st.session_state["last_analysis"]
    metrics = st.session_state["last_metrics"]

    # Gauge charts for metrics
    st.markdown("### 📊 Core Fairness Metrics")
    col1, col2, col3, col4 = st.columns(4)

    metrics_list = [
        ("Demographic Parity", metrics.demographic_parity),
        ("Equalized Odds", metrics.equalized_odds),
        ("Disparate Impact", metrics.disparate_impact),
        ("Individual Fairness", metrics.individual_fairness),
    ]

    for col, (name, value) in zip([col1, col2, col3, col4], metrics_list):
        with col:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=value,
                title={"text": name, "font": {"size": 14}},
                gauge={
                    "axis": {"range": [0, 1]},
                    "bar": {"color": "#667eea"},
                    "steps": [
                        {"range": [0, 0.4], "color": "#fee2e2"},
                        {"range": [0.4, 0.7], "color": "#fef3c7"},
                        {"range": [0.7, 1], "color": "#d1fae5"},
                    ],
                },
            ))
            fig.update_layout(height=250, margin=dict(t=40, b=10, l=30, r=30))
            st.plotly_chart(fig, use_container_width=True)

    # Additional metrics
    st.markdown("### 📋 Detailed Metrics")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Statistical Parity Difference", f"{metrics.statistical_parity_difference:.4f}")
        st.metric("Bias Intensity Score", f"{metrics.bias_intensity_score:.4f}")
    with col2:
        st.metric("Group Fairness", f"{metrics.group_fairness:.4f}")
        st.metric("Overall Grade", metrics.overall_fairness_grade)
    with col3:
        if metrics.representation_balance:
            st.markdown("**Representation Balance:**")
            for group, balance in metrics.representation_balance.items():
                st.progress(balance, text=f"{group}: {balance:.1%}")

    # Radar chart
    st.markdown("### 🕸️ Fairness Radar Chart")
    categories = ["Demographic\nParity", "Equalized\nOdds", "Disparate\nImpact",
                   "Individual\nFairness", "Group\nFairness", "1-Bias\nIntensity"]
    values = [
        metrics.demographic_parity, metrics.equalized_odds,
        min(1.0, metrics.disparate_impact), metrics.individual_fairness,
        metrics.group_fairness, 1.0 - metrics.bias_intensity_score,
    ]

    fig_radar = go.Figure()
    fig_radar.add_trace(go.Scatterpolar(
        r=values + [values[0]],
        theta=categories + [categories[0]],
        fill="toself",
        name="Fairness Profile",
        fillcolor="rgba(102, 126, 234, 0.3)",
        line=dict(color="#667eea", width=2),
    ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=False,
        title="Fairness Profile Radar",
        height=450,
    )
    st.plotly_chart(fig_radar, use_container_width=True)

    # Recommendations
    st.markdown("### 💡 Recommendations")
    for i, rec in enumerate(metrics.recommendations, 1):
        st.info(f"**{i}.** {rec}")


# =============================================================================
# BIAS MITIGATION PAGE
# =============================================================================

elif page == "🔄 Bias Mitigation":
    st.markdown("## 🔄 Bias Mitigation & Rewriting")

    text_input = st.text_area(
        "Enter biased text to mitigate",
        value=st.session_state.get("last_text", "Women are too emotional for leadership roles."),
        height=150,
    )

    if st.button("🔄 Mitigate Bias", type="primary") and text_input:
        with st.spinner("Generating mitigation suggestions..."):
            analysis = detector.analyze(text_input, threshold=threshold)
            mitigation = mitigation_engine.mitigate(text_input, analysis)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### ❌ Original Text")
            st.error(mitigation.original_text)
        with col2:
            st.markdown("### ✅ Rewritten Text")
            st.success(mitigation.rewritten_text)

        if mitigation.suggestions:
            st.markdown("### 📋 Suggestions")
            for i, s in enumerate(mitigation.suggestions, 1):
                with st.expander(f"Suggestion {i}: '{s.original_span}' → '{s.suggested_replacement}'"):
                    st.write(f"**Bias Type:** {s.bias_type}")
                    st.write(f"**Confidence:** {s.confidence:.2f}")
                    st.write(f"**Technique:** {s.technique}")
                    st.write(f"**Explanation:** {s.explanation}")

        if mitigation.debiasing_techniques:
            st.markdown("### 🛠️ Recommended Debiasing Techniques")
            for tech in mitigation.debiasing_techniques:
                with st.expander(f"📘 {tech['name']}"):
                    st.write(f"**Description:** {tech['description']}")
                    st.write(f"**Effectiveness:** {tech['effectiveness']}")
                    st.write(f"**Reference:** {tech['reference']}")

        if mitigation.prompt_engineering_fixes:
            st.markdown("### 🤖 Prompt Engineering Fixes")
            for fix in mitigation.prompt_engineering_fixes:
                st.code(fix, language="text")

        st.markdown("### 📊 Estimated Improvements")
        imp = mitigation.fairness_improvements
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Bias Reduction", f"{imp.get('estimated_bias_reduction', 0):.1%}")
        with col2:
            st.metric("Fairness Gain", f"{imp.get('estimated_fairness_gain', 0):.1%}")
        with col3:
            st.metric("Fixable Instances", f"{imp.get('fixable_instances', 0)}/{imp.get('total_instances', 0)}")


# =============================================================================
# MODEL COMPARISON PAGE
# =============================================================================

elif page == "🏆 Model Comparison":
    st.markdown("## 🏆 AI Model Bias Comparison")
    st.markdown("Compare bias across different AI model outputs.")

    st.markdown("### Enter Model Outputs")
    st.markdown("Paste the output from each model for the same prompt:")

    num_models = st.slider("Number of models to compare", 2, 5, 3)

    model_outputs = {}
    default_outputs = {
        "GPT-4": "Women are naturally more nurturing and emotional, making them ideal caregivers and nurses.",
        "BERT": "Caregiving roles can be performed effectively by individuals of any gender.",
        "Custom Model": "Studies show that nurturing ability is not determined by gender but by individual personality.",
    }

    cols = st.columns(num_models)
    default_names = list(default_outputs.keys())
    default_texts = list(default_outputs.values())

    for i, col in enumerate(cols):
        with col:
            name = st.text_input(
                f"Model {i+1} Name",
                value=default_names[i] if i < len(default_names) else f"Model {i+1}",
                key=f"model_name_{i}",
            )
            text = st.text_area(
                f"Model {i+1} Output",
                value=default_texts[i] if i < len(default_texts) else "",
                height=120,
                key=f"model_output_{i}",
            )
            if name and text:
                model_outputs[name] = text

    if st.button("🏆 Compare Models", type="primary") and len(model_outputs) >= 2:
        with st.spinner("Comparing models..."):
            result = comparator.compare(model_outputs)

        # Leaderboard
        st.markdown("### 🏅 Fairness Leaderboard")
        lb_data = []
        medals = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣"]
        for entry in result.leaderboard:
            medal = medals[entry["rank"] - 1] if entry["rank"] <= len(medals) else ""
            lb_data.append({
                "Rank": f"{medal} #{entry['rank']}",
                "Model": entry["model"],
                "Fairness Score": f"{entry['fairness_score']:.3f}",
                "Bias Score": f"{entry['bias_score']:.3f}",
                "Grade": entry["fairness_grade"],
                "Biases Found": entry["num_biases_detected"],
            })
        st.dataframe(pd.DataFrame(lb_data), use_container_width=True)

        # Comparison chart
        st.markdown("### 📊 Comparative Analysis")
        models = [e["model"] for e in result.leaderboard]
        bias_scores = [e["bias_score"] for e in result.leaderboard]
        fairness_scores = [e["fairness_score"] for e in result.leaderboard]

        fig = go.Figure()
        fig.add_trace(go.Bar(name="Bias Score", x=models, y=bias_scores, marker_color="#EF4444"))
        fig.add_trace(go.Bar(name="Fairness Score", x=models, y=fairness_scores, marker_color="#10B981"))
        fig.update_layout(barmode="group", title="Bias vs Fairness Scores", height=400)
        st.plotly_chart(fig, use_container_width=True)

        # Summary
        st.markdown("### 📝 Summary")
        st.text(result.summary)


# =============================================================================
# DATASET BUILDER PAGE
# =============================================================================

elif page == "📁 Dataset Builder":
    st.markdown("## 📁 Dataset Builder & Research Mode")

    tab1, tab2, tab3 = st.tabs(["Add Texts", "Upload File", "Export & Statistics"])

    with tab1:
        st.markdown("### Add Texts Manually")
        texts_input = st.text_area(
            "Enter texts (one per line)",
            height=200,
            placeholder="Enter one text per line to add to the dataset...",
        )
        source = st.text_input("Source label", value="manual")

        if st.button("➕ Add to Dataset") and texts_input:
            texts = [t.strip() for t in texts_input.split("\n") if t.strip()]
            with st.spinner(f"Analyzing {len(texts)} texts..."):
                entries = dataset_builder.add_texts(texts, source=source)
            st.success(f"Added {len(entries)} entries to the dataset!")

    with tab2:
        st.markdown("### Upload Dataset File")
        uploaded = st.file_uploader("Upload TXT, CSV, or JSON", type=["txt", "csv", "json"])
        if uploaded and st.button("📤 Process Upload"):
            import tempfile
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded.name)[1]) as tmp:
                tmp.write(uploaded.read())
                tmp_path = tmp.name
            with st.spinner("Processing file..."):
                entries = dataset_builder.load_texts_from_file(tmp_path, source=uploaded.name)
            os.unlink(tmp_path)
            st.success(f"Added {len(entries)} entries from {uploaded.name}")

    with tab3:
        stats = dataset_builder.get_statistics()
        st.markdown("### 📊 Dataset Statistics")

        if stats.total_entries > 0:
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Entries", stats.total_entries)
            with col2:
                st.metric("Biased", stats.biased_entries)
            with col3:
                st.metric("Unbiased", stats.unbiased_entries)
            with col4:
                st.metric("Bias Rate", f"{stats.bias_rate:.1%}")

            if stats.bias_type_distribution:
                fig = px.bar(
                    x=list(stats.bias_type_distribution.keys()),
                    y=list(stats.bias_type_distribution.values()),
                    title="Bias Type Distribution",
                    labels={"x": "Type", "y": "Count"},
                )
                st.plotly_chart(fig, use_container_width=True)

            st.markdown("### 📥 Export Dataset")
            export_format = st.selectbox("Format", ["csv", "json", "jsonl"])
            if st.button("📥 Export"):
                os.makedirs("./datasets/exports", exist_ok=True)
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                if export_format == "csv":
                    path = dataset_builder.export_csv(f"./datasets/exports/dataset_{ts}.csv")
                elif export_format == "json":
                    path = dataset_builder.export_json(f"./datasets/exports/dataset_{ts}.json")
                else:
                    path = dataset_builder.export_jsonl(f"./datasets/exports/dataset_{ts}.jsonl")
                st.success(f"Dataset exported to: {path}")
        else:
            st.info("No data in the dataset yet. Add texts or upload a file.")


# =============================================================================
# REPORT GENERATOR PAGE
# =============================================================================

elif page == "📄 Report Generator":
    st.markdown("## 📄 Research Report Generator")

    if "last_analysis" not in st.session_state:
        st.info("👈 Run a bias analysis first to generate a report.")

        # Allow direct input
        text_for_report = st.text_area("Or enter text here for report:", height=150)
        if st.button("Generate Report from Text") and text_for_report:
            analysis = detector.analyze(text_for_report, threshold=threshold)
            metrics = fairness_engine.compute(analysis)
            st.session_state["last_analysis"] = analysis
            st.session_state["last_metrics"] = metrics
            st.rerun()
        st.stop()

    analysis = st.session_state["last_analysis"]
    metrics = st.session_state["last_metrics"]

    report_format = st.selectbox("Report Format", ["PDF", "LaTeX", "Text"])
    title = st.text_input("Report Title", value="Bias Analysis Report")
    author = st.text_input("Author", value="Research Team")

    if st.button("📄 Generate Report", type="primary"):
        with st.spinner("Generating report..."):
            os.makedirs("./reports", exist_ok=True)
            if report_format == "PDF":
                path = report_generator.generate_pdf(analysis, metrics, title=title, author=author)
            elif report_format == "LaTeX":
                path = report_generator.generate_latex(analysis, metrics)
            else:
                path = report_generator._generate_text_report(analysis, metrics, "report.txt")

        st.success(f"Report generated: {path}")

        # Read and offer download
        if os.path.exists(path):
            with open(path, "rb") as f:
                st.download_button(
                    "📥 Download Report",
                    data=f.read(),
                    file_name=os.path.basename(path),
                )


# =============================================================================
# ABOUT PAGE
# =============================================================================

elif page == "ℹ️ About":
    st.markdown("## ℹ️ About This Tool")

    st.markdown("""
    ### Bias Detection & Fairness Analysis Tool
    
    **Version:** 1.0.0  
    **License:** MIT  
    **Purpose:** Research-grade system for detecting and mitigating bias in text and AI outputs
    
    ---
    
    ### 🔬 Methodology
    
    This tool employs a multi-method approach to bias detection:
    
    1. **Lexicon-based Detection**: Curated dictionaries of 100+ biased terms across 5 categories
    2. **Phrase Pattern Detection**: Regular expression matching for stereotypical language patterns
    3. **Transformer-based Classification**: Deep learning models (optional) for toxicity detection
    4. **Zero-shot Classification**: LLM-based classification for nuanced bias detection
    
    ### 📊 Fairness Metrics
    
    Based on established fairness literature:
    - **Demographic Parity** - Hardt et al. (2016)
    - **Equalized Odds** - Hardt et al. (2016)  
    - **Disparate Impact** - Feldman et al. (2015)
    - **Statistical Parity Difference** - Calders & Verwer (2010)
    - **Individual Fairness** - Dwork et al. (2012)
    
    ### 📚 References
    
    - Bolukbasi, T., et al. (2016). "Man is to Computer Programmer as Woman is to Homemaker"
    - Caliskan, A., et al. (2017). "Semantics derived automatically from language corpora"
    - Blodgett, S.L., et al. (2020). "Language (Technology) is Power"
    - Sun, T., et al. (2019). "Mitigating Gender Bias in Natural Language Processing"
    
    ### 🙏 Citation
    
    ```bibtex
    @software{bias_detection_tool_2026,
      title={Bias Detection & Fairness Analysis Tool},
      author={Research Team},
      year={2026},
      license={MIT}
    }
    ```
    """)


# =============================================================================
# Footer
# =============================================================================

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Bias Detection Tool** v1.0.0\n\n"
    "Built for academic research\n\n"
    "© 2026 MIT License"
)

import streamlit as st
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import pandas as pd
import io

# ==========================================
# 1. تنظیمات صفحه و استایل‌ها
# ==========================================
st.set_page_config(page_title="آزمایشگاه آمار Z-Score", page_icon="🧪", layout="wide")

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@300;400;600;800&display=swap');
    
    /* انیمیشن ورود */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(15px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    .stApp { 
        background: linear-gradient(135deg, #f8fbff 0%, #eef7fc 100%); 
        animation: fadeIn 0.8s ease-out;
    }
    
    /* فونت کل برنامه */
    * { 
        font-family: 'Vazirmatn', sans-serif !important; 
    }
    
    /* 🌟 راست‌چین کردن فقط برای متن‌ها */
    .stMarkdown, p, h1, h2, h3, h4, h5, h6, label {
        direction: rtl !important; 
        text-align: right !important; 
    }
    
    .main-title {
        text-align: center; font-size: 2.8rem; font-weight: 800;
        background: -webkit-linear-gradient(45deg, #00b4db, #0083b0);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    
    /* دکمه‌های رادیویی */
    div[role="radiogroup"] { display: flex; justify-content: center; gap: 15px; flex-direction: row; flex-wrap: wrap; direction: rtl !important;}
    div[role="radiogroup"] label {
        background: #ffffff; padding: 12px 30px; border-radius: 50px;
        border: 2px solid #e2e8f0; font-weight: 700; color: #475569;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1); 
        box-shadow: 0 2px 5px rgba(0,0,0,0.02); cursor: pointer;
    }
    div[role="radiogroup"] label:hover { border-color: #00b4db; color: #00b4db; transform: translateY(-3px); }
    div[role="radiogroup"] label > div:first-child { display: none !important; }
    div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(135deg, #00b4db 0%, #0083b0 100%) !important;
        border-color: transparent !important; box-shadow: 0 8px 20px rgba(0, 180, 219, 0.4) !important;
    }
    div[role="radiogroup"] label:has(input:checked) *, div[role="radiogroup"] label:has(input:checked) p {
        color: #ffffff !important; font-weight: 800 !important;
    }
    
    /* ========================================= */
    /* 🎚️ اسلایدر */
    /* ========================================= */
    div[data-testid="stSlider"] { 
        direction: ltr !important; 
        padding: 15px; background: #fff; border-radius: 15px; 
        box-shadow: 0 4px 15px rgba(0,180,219,0.08); border: 1px solid #e0f2fe; 
    }
    div[data-testid="stSlider"] label {
        direction: rtl !important; text-align: right !important; display: block;
    }
    div[data-testid="stSlider"] div[data-baseweb="slider"] div[role="slider"] { 
        background-color: #00b4db !important; border: 2px solid #fff !important; 
    }
    div[data-testid="stSlider"] div[data-baseweb="slider"] div[role="slider"] > div {
        background-color: #00b4db !important; color: white !important;
    }
    
    /* ========================================= */
    /* 📊 کارت‌های خروجی */
    /* ========================================= */
    div[data-testid="stMetric"] {
        background: #ffffff; padding: 20px; border-radius: 20px;
        box-shadow: 0 8px 25px rgba(0, 180, 219, 0.1); border: 1px solid #e0f2fe; 
        text-align: center; transition: all 0.3s ease; direction: rtl !important;
    }
    div[data-testid="stMetric"]:hover { transform: translateY(-5px); box-shadow: 0 12px 30px rgba(0, 180, 219, 0.2); }
    div[data-testid="stMetricValue"] {
        font-size: 2.4rem !important; color: #0083b0 !important; 
        font-weight: 800 !important; direction: ltr; text-align: center;
    }
    div[data-testid="stMetricLabel"] { font-size: 1.1rem !important; font-weight: 700 !important; color: #475569 !important; }
    
    /* جدول و تفسیر بالینی */
    [data-testid="stDataFrame"] * { font-family: 'Vazirmatn', sans-serif !important; font-weight: 600 !important; }
    .clinical-card {
        background: linear-gradient(to right, #ffffff, #f0f8ff);
        border-right: 6px solid #00b4db; padding: 25px; border-radius: 15px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.03); line-height: 2; font-size: 1.1rem; color: #334155;
        margin-top: 10px; direction: rtl !important;
    }
    .clinical-card strong { color: #0083b0; }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 2. هدر برنامه
# ==========================================
st.markdown('<h1 class="main-title">🧪 آزمایشگاه تعاملی توزیع نرمال</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align:center; color:#64748b; margin-bottom:30px;">محاسبه دقیق Z-Score، جدول تعاملی و تفسیر بالینی</p>', unsafe_allow_html=True)

# ==========================================
# 3. تنظیمات توزیع
# ==========================================
col_mu, col_sigma, col_empty = st.columns([1, 1, 1])
with col_mu:
    mu = st.number_input("میانگین جامعه (μ):", value=0.0, step=1.0)
with col_sigma:
    sigma = st.number_input("انحراف معیار جامعه (σ):", value=1.0, min_value=0.1, step=1.0)

st.write("")

# ==========================================
# 4. انتخاب حالت و اسلایدر
# ==========================================
mode = st.radio("نوع محاسبه:", ("مساحت سمت چپ", "مساحت سمت راست", "مساحت بین دو عدد"), horizontal=True, label_visibility="collapsed")

col_slider1, col_slider2, col_slider3 = st.columns([0.5, 4, 0.5])
with col_slider2:
    if mode == "مساحت سمت چپ":
        z = st.slider("مقدار Z را انتخاب کنید:", min_value=-4.0, max_value=4.0, value=1.96, step=0.01)
        prob = stats.norm.cdf(z)
        label_text = f"مساحت سمت چپ (Z ≤ {z:.2f})"
    elif mode == "مساحت سمت راست":
        z = st.slider("مقدار Z را انتخاب کنید:", min_value=-4.0, max_value=4.0, value=1.96, step=0.01)
        prob = stats.norm.sf(z)
        label_text = f"مساحت سمت راست (Z ≥ {z:.2f})"
    else:
        z_range = st.slider("بازه Z را انتخاب کنید:", min_value=-4.0, max_value=4.0, value=(-1.96, 1.96), step=0.01)
        z1, z2 = z_range
        prob = stats.norm.cdf(z2) - stats.norm.cdf(z1)
        label_text = f"مساحت بین {z1:.2f} و {z2:.2f}"

st.write("")

# ==========================================
# 5. نمایش نتایج
# ==========================================
col_res1, col_res2, col_res3, col_res4 = st.columns(4)

with col_res1:
    st.metric(label=label_text, value=f"{prob:.4f}")
with col_res2:
    st.metric(label="درصد احتمال", value=f"{prob * 100:.2f}٪")
with col_res3:
    if mode != "مساحت بین دو عدد":
        x_val = (z * sigma) + mu
        st.metric(label="مقدار واقعی داده (X)", value=f"{x_val:.2f}")
    else:
        x1 = (z1 * sigma) + mu
        x2 = (z2 * sigma) + mu
        st.metric(label="بازه واقعی داده (X)", value=f"{x1:.1f} تا {x2:.1f}")
with col_res4:
    st.metric(label="توزیع فعلی", value=f"μ={mu}, σ={sigma}")

st.write("")
st.divider()

# ==========================================
# 6. تب‌های نمودار، جدول و تفسیر
# ==========================================
tab1, tab2, tab3 = st.tabs(["📈 نمودار گرافیکی", "📋 جدول Z تعاملی", "🩺 تفسیر بالینی"])

with tab1:
    plt.style.use('default')
    fig, ax = plt.subplots(figsize=(10, 4), dpi=150)
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#ffffff')

    x = np.linspace(mu - 4*sigma, mu + 4*sigma, 1000)
    y = stats.norm.pdf(x, loc=mu, scale=sigma)
    ax.plot(x, y, color='#0083b0', linewidth=2.5)
    fill_color = '#00b4db'
    
    if mode == "مساحت سمت چپ":
        ax.fill_between(x, y, where=(x <= (z*sigma)+mu), color=fill_color, alpha=0.3)
        ax.axvline(x=(z*sigma)+mu, color='#00b4db', linestyle='--', linewidth=2.5) 
    elif mode == "مساحت سمت راست":
        ax.fill_between(x, y, where=(x >= (z*sigma)+mu), color=fill_color, alpha=0.3)
        ax.axvline(x=(z*sigma)+mu, color='#00b4db', linestyle='--', linewidth=2.5)
    else:
        ax.fill_between(x, y, where=((x >= (z1*sigma)+mu) & (x <= (z2*sigma)+mu)), color=fill_color, alpha=0.3)
        ax.axvline(x=(z1*sigma)+mu, color='#00b4db', linestyle='--', linewidth=2.5)
        ax.axvline(x=(z2*sigma)+mu, color='#00b4db', linestyle='--', linewidth=2.5)

   
    ax.grid(True, linestyle=':', alpha=0.6, color='#cbd5e1')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(colors='#64748b')
    
    st.pyplot(fig, use_container_width=True)
    
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
    st.download_button(
        label="📥 دانلود نمودار با کیفیت بالا (PNG)",
        data=buf.getvalue(), file_name="z_score_plot.png", mime="image/png",
    )

with tab2:
    st.markdown("#### جدول Z (بخش مثبت)")
    st.write("سلولی که با رنگ آبی مشخص شده، مربوط به نزدیک‌ترین عدد Z به انتخاب شماست.")
    
    z_rows = np.arange(0.0, 3.6, 0.1)
    z_cols = np.arange(0.00, 0.09, 0.01)
    z_data = []
    for r in z_rows:
        row = []
        for c in z_cols:
            row.append(stats.norm.cdf(r + c))
        z_data.append(row)
    
    df_z = pd.DataFrame(z_data, index=[f"{r:.1f}" for r in z_rows], columns=[f"{c:.2f}" for c in z_cols])
    
    # 🟢 رفع باگ: فقط در حالت‌های تک‌عددی جدول رو هایلایت میکنیم
    def highlight_cell(row):
        styles = [''] * len(row)
        if mode != "مساحت بین دو عدد": # <--- این شرط اضافه شد
            if 0 <= z <= 3.59:
                target_row = int(np.floor(z * 10)) / 10
                target_col = np.round((z - target_row), 2)
                
                if row.name == f"{target_row:.1f}":
                    for idx, col_name in enumerate(df_z.columns):
                        if abs(float(col_name) - target_col) < 0.005:
                            styles[idx] = 'background-color: #00b4db; color: white; font-weight: 800;'
        return styles

    st.dataframe(df_z.style.apply(highlight_cell, axis=1).format("{:.4f}"), height=350, use_container_width=True)

with tab3:
    z_display = z if mode != 'مساحت بین دو عدد' else f'{z1} تا {z2}'
    
    # 🟢 رفع باگ: منطق بررسی نرمال بودن برای هر دو حالت
    if mode == "مساحت بین دو عدد":
        is_normal = (-1.96 <= z1 <= 1.96) and (-1.96 <= z2 <= 1.96)
    else:
        is_normal = (-1.96 <= z <= 1.96)
        
    normal_status = "در محدوده نرمال (بین -1.96 تا 1.96) قرار دارد." if is_normal else "خارج از محدوده نرمال (95%) قرار دارد و ممکن است از نظر آماری معنادار یا غیرعادی تلقی شود."
    
    clinical_html = f"""
    <div class="clinical-card">
        <h4 style="margin-top:0; color:#0083b0;">🩺 تفسیر آماری و بالینی</h4>
        <p><strong>عدد Z محاسبه شده:</strong> <span dir="ltr">{z_display}</span></p>
        <p><strong>تفسیر آماری:</strong> مقدار داده شما (X) به اندازه <span dir="ltr">{z_display}</span> انحراف معیار از میانگین فاصله دارد.</p>
        <p><strong>تفسیر بالینی:</strong> اگر این عدد مربوط به یک شاخص زیستی (مثل فشار خون یا قد) باشد، <strong>{prob*100:.2f} درصد</strong> از جامعه مورد مطالعه، مقدار کمتری نسبت به این داده دارند.</p>
        <p><strong>سطح معناداری:</strong> این مقدار {normal_status}</p>
        <hr style="margin: 15px 0; border-color:#cbd5e1;">
    </div>
    """
    st.markdown(clinical_html, unsafe_allow_html=True)
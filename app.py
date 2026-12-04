import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="Hệ thống Dự báo Khách hàng Rời bỏ",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Tỷ giá quy đổi hiển thị VNĐ (mô hình gốc huấn luyện trên USD)
USD_TO_VND = 25000

def format_vnd(amount):
    return f"{amount:,.0f} VNĐ"

# ==================== PREMIUM DASHBOARD CSS ====================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

div[data-testid="stDecoration"] { display: none; }
footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

.stApp {
    background-color: #f1f5f9;
}

.block-container {
    padding-top: 1.2rem;
    padding-bottom: 2.5rem;
    max-width: 1320px;
}

.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #2563eb 100%);
    border-radius: 16px;
    padding: 1.75rem 2rem;
    color: #ffffff;
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 25px -5px rgba(30, 58, 138, 0.25);
}
.hero-banner h1 {
    font-size: 1.75rem;
    font-weight: 800;
    margin: 0 0 0.4rem 0;
    letter-spacing: -0.02em;
    color: #ffffff;
}
.hero-banner p {
    font-size: 0.95rem;
    color: #cbd5e1;
    margin: 0 0 1rem 0;
}
.hero-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.hero-badge {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.22);
    backdrop-filter: blur(6px);
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    color: #f8fafc;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background-color: #e2e8f0;
    padding: 5px;
    border-radius: 12px;
    width: fit-content;
    margin-bottom: 1.25rem;
}
.stTabs [data-baseweb="tab"] {
    height: 40px;
    padding: 0 22px;
    border-radius: 9px;
    font-weight: 600;
    font-size: 0.9rem;
    color: #475569;
    background-color: transparent;
    border: none;
}
.stTabs [aria-selected="true"] {
    background-color: #ffffff !important;
    color: #1d4ed8 !important;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08);
}
.stTabs [data-baseweb="tab-highlight"] { display: none; }

.kpi-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 1.15rem 1.35rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    transition: transform 0.18s ease, box-shadow 0.18s ease;
    height: 100%;
}
.kpi-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.08);
}
.kpi-accent-blue { border-top: 4px solid #2563eb; }
.kpi-accent-red { border-top: 4px solid #dc2626; }
.kpi-accent-amber { border-top: 4px solid #d97706; }
.kpi-accent-green { border-top: 4px solid #16a34a; }
.kpi-label {
    font-size: 0.8rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748b;
    margin-bottom: 0.4rem;
}
.kpi-value {
    font-size: 1.55rem;
    font-weight: 800;
    color: #0f172a;
    line-height: 1.25;
}
.kpi-sub {
    font-size: 0.82rem;
    color: #64748b;
    margin-top: 0.3rem;
    font-weight: 500;
}

div[data-testid="stForm"] {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    padding: 1.6rem;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
}
.form-section-title {
    font-size: 0.82rem;
    font-weight: 700;
    color: #1d4ed8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    padding-bottom: 0.5rem;
    margin-bottom: 0.85rem;
    border-bottom: 2px solid #eff6ff;
}

.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: all 0.15s ease !important;
}

.policy-box {
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin-top: 1rem;
    font-size: 0.92rem;
    line-height: 1.55;
}
.policy-high {
    background: #fef2f2;
    border: 1px solid #fecaca;
    border-left: 5px solid #dc2626;
    color: #7f1d1d;
}
.policy-med {
    background: #fffbeb;
    border: 1px solid #fde68a;
    border-left: 5px solid #d97706;
    color: #78350f;
}
.policy-low {
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
    border-left: 5px solid #16a34a;
    color: #14532d;
}
.policy-title {
    font-weight: 700;
    font-size: 0.95rem;
    margin-bottom: 0.3rem;
}

.driver-card-risk {
    background-color: #ffffff;
    border: 1px solid #fee2e2;
    border-left: 4px solid #ef4444;
    border-radius: 10px;
    padding: 11px 15px;
    margin-bottom: 9px;
    font-size: 0.9rem;
    color: #334155;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
}
.driver-card-safe {
    background-color: #ffffff;
    border: 1px solid #dcfce7;
    border-left: 4px solid #22c55e;
    border-radius: 10px;
    padding: 11px 15px;
    margin-bottom: 9px;
    font-size: 0.9rem;
    color: #334155;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
}

section[data-testid="stSidebar"] {
    background-color: #ffffff;
    border-right: 1px solid #e2e8f0;
}
.sidebar-brand {
    background: linear-gradient(135deg, #1e3a8a, #2563eb);
    color: #ffffff;
    padding: 14px 16px;
    border-radius: 12px;
    margin-bottom: 1rem;
}
.sidebar-brand h3 {
    margin: 0;
    font-size: 1.05rem;
    font-weight: 700;
    color: #ffffff;
}
.sidebar-brand span {
    font-size: 0.78rem;
    color: #bfdbfe;
}
.sidebar-card {
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 12px;
    font-size: 0.86rem;
    color: #334155;
    line-height: 1.6;
}
</style>
""", unsafe_allow_html=True)

# ==================== TỪ ĐIỂN VIỆT HÓA 100% ====================
YES_NO_LABELS = {"Yes": "Có", "No": "Không"}
CONTRACT_LABELS = {
    "Month-to-month": "Theo từng tháng",
    "One year": "Hợp đồng 1 năm",
    "Two year": "Hợp đồng 2 năm"
}
INTERNET_LABELS = {
    "Fiber optic": "Cáp quang",
    "DSL": "Cáp đồng (DSL)",
    "No": "Không dùng"
}
SERVICE_LABELS = {
    "Yes": "Có",
    "No": "Không",
    "No internet service": "Không dùng Internet"
}
PAYMENT_LABELS = {
    "Electronic check": "Séc điện tử",
    "Mailed check": "Séc gửi qua bưu điện",
    "Bank transfer (automatic)": "Chuyển khoản tự động",
    "Credit card (automatic)": "Thẻ tín dụng tự động"
}
SENIOR_LABELS = {0: "Không", 1: "Có"}

# ==================== LOAD MODEL ====================
@st.cache_resource
def load_model():
    return joblib.load("churn_pipeline.pkl")

try:
    model = load_model()
except Exception as e:
    st.error(f"Không thể tải tệp 'churn_pipeline.pkl'. Chi tiết lỗi: {e}")
    st.stop()

# ==================== HELPER FUNCTIONS ====================
def render_kpi(label, value, sub="", accent="blue"):
    return f"""
<div class="kpi-card kpi-accent-{accent}">
    <div class="kpi-label">{label}</div>
    <div class="kpi-value">{value}</div>
    <div class="kpi-sub">{sub}</div>
</div>
"""

def get_retention_policy(prob, contract="Month-to-month", monthly_charges_usd=70.0, tech_support="No"):
    if prob < 0.4:
        return "Thấp", "policy-low", "Khách hàng ổn định. Duy trì chăm sóc định kỳ và ưu đãi tích điểm."
    elif prob < 0.7:
        return "Trung bình", "policy-med", "Cần theo dõi. Gửi khảo sát hài lòng và tặng mã giảm 10% kỳ cước tới."
    else:
        actions = ["Gọi điện chăm sóc khách hàng trực tiếp trong 24 giờ."]
        if contract == "Month-to-month":
            actions.append("Đề xuất chuyển sang hợp đồng 1 năm kèm ưu đãi giảm 15%.")
        if monthly_charges_usd > 70:
            actions.append("Tư vấn gói cước tối ưu hơn hoặc tặng thêm dung lượng.")
        if tech_support == "No":
            actions.append("Tặng miễn phí 3 tháng gói Hỗ trợ kỹ thuật.")
        return "Cao", "policy-high", " ".join(actions)

def get_risk_drivers(tenure, contract, monthly_charges_vnd, internet, online_sec, tech_support, payment):
    risks, protections = [], []

    if contract == "Month-to-month":
        risks.append("Hợp đồng ngắn hạn <b>theo từng tháng</b> — dễ hủy dịch vụ bất kỳ lúc nào.")
    else:
        protections.append(f"Đang dùng <b>{CONTRACT_LABELS.get(contract, contract)}</b> — mức độ cam kết cao.")

    if tenure < 12:
        risks.append(f"Thời gian sử dụng ngắn (<b>{tenure} tháng</b>) — nhóm khách mới dễ rời bỏ.")
    elif tenure >= 24:
        protections.append(f"Khách hàng gắn bó lâu năm (<b>{tenure} tháng</b>).")

    if monthly_charges_vnd > 70 * USD_TO_VND:
        risks.append(f"Cước hàng tháng cao (<b>{format_vnd(monthly_charges_vnd)}</b>) — dễ nhạy cảm về giá.")
    else:
        protections.append(f"Mức cước hàng tháng hợp lý (<b>{format_vnd(monthly_charges_vnd)}</b>).")

    if internet == "Fiber optic":
        risks.append("Đang dùng gói <b>Cáp quang</b> — nhóm có tỷ lệ rời bỏ cao nhất trong dữ liệu lịch sử.")
    if tech_support == "No":
        risks.append("Chưa đăng ký gói <b>Hỗ trợ kỹ thuật</b>.")
    elif tech_support == "Yes":
        protections.append("Đã đăng ký gói <b>Hỗ trợ kỹ thuật</b>.")
    if online_sec == "No":
        risks.append("Chưa dùng dịch vụ <b>Bảo mật trực tuyến</b>.")
    if payment == "Electronic check":
        risks.append("Thanh toán thủ công qua <b>Séc điện tử</b>.")

    return risks, protections

def create_gauge_chart(prob):
    pct = prob * 100
    bar_color = "#16a34a" if pct < 40 else ("#d97706" if pct < 70 else "#dc2626")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pct,
        number={"suffix": "%", "font": {"size": 40, "color": "#0f172a", "family": "Inter"}},
        title={"text": "Xác suất rời bỏ dịch vụ", "font": {"size": 14, "color": "#64748b", "family": "Inter"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#cbd5e1"},
            "bar": {"color": bar_color, "thickness": 0.72},
            "bgcolor": "#f8fafc",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 40], "color": "#dcfce7"},
                {"range": [40, 70], "color": "#fef3c7"},
                {"range": [70, 100], "color": "#fee2e2"}
            ],
            "threshold": {
                "line": {"color": "#0f172a", "width": 3},
                "thickness": 0.85,
                "value": 70
            }
        }
    ))
    fig.update_layout(
        height=255,
        margin=dict(l=20, r=20, t=42, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    return fig

# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown("""
<div class="sidebar-brand">
    <h3>Dự báo Rời bỏ AI</h3>
    <span>Hệ thống Cảnh báo Sớm • DT02</span>
</div>
<div class="sidebar-card">
    <b>Thông số Mô hình</b><br>
    • Thuật toán: <b>Rừng ngẫu nhiên (Random Forest)</b><br>
    • Tối ưu hóa: <b>Tìm kiếm lưới (GridSearchCV)</b><br>
    • Cân bằng lớp: <b>SMOTE (Tập huấn luyện)</b><br>
    • Quy đổi tiền tệ: <b>1 USD = 25,000 VNĐ</b>
</div>
<div class="sidebar-card">
    <b>Phân tầng Cảnh báo</b><br>
    • <span style="color:#16a34a;font-weight:700;">Thấp:</span> < 40%<br>
    • <span style="color:#d97706;font-weight:700;">Trung bình:</span> 40% – 70%<br>
    • <span style="color:#dc2626;font-weight:700;">Cao:</span> ≥ 70%
</div>
""", unsafe_allow_html=True)

# ==================== HERO BANNER ====================
st.markdown("""
<div class="hero-banner">
    <h1>Hệ thống Dự báo & Cảnh báo Khách hàng Rời bỏ Dịch vụ</h1>
    <p>Phân tích xác suất rời bỏ theo thời gian thực, giải thích nguyên nhân rủi ro và ước tính doanh thu cần bảo vệ bằng VNĐ.</p>
    <div class="hero-badges">
        <span class="hero-badge">Mô hình Random Forest + SMOTE</span>
        <span class="hero-badge">Dữ liệu Viễn thông (7,043 KH)</span>
        <span class="hero-badge">Phân tích Doanh thu Rủi ro (VNĐ)</span>
    </div>
</div>
""", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["Dự báo đơn lẻ", "Dự báo hàng loạt & Phân tích doanh thu"])

# ==================== TAB 1: DỰ BÁO ĐƠN LẺ ====================
with tab1:
    col_b1, col_b2, _ = st.columns([1.15, 1.15, 3.2])
    if col_b1.button("Nạp mẫu: Rủi ro CAO", use_container_width=True):
        st.session_state.update({"tenure": 2, "contract": "Month-to-month", "monthly_vnd": 2375000, "tech": "No"})
    if col_b2.button("Nạp mẫu: Rủi ro THẤP", use_container_width=True):
        st.session_state.update({"tenure": 60, "contract": "Two year", "monthly_vnd": 1125000, "tech": "Yes"})

    with st.form("single_predict_form"):
        c1, c2, c3 = st.columns(3, gap="large")
        with c1:
            st.markdown('<div class="form-section-title">01 • Hợp đồng & Cước phí</div>', unsafe_allow_html=True)
            tenure = st.number_input("Thời gian sử dụng (tháng)", 0, 72, st.session_state.get("tenure", 12))
            contract = st.selectbox(
                "Loại hợp đồng",
                ["Month-to-month", "One year", "Two year"],
                index=["Month-to-month", "One year", "Two year"].index(st.session_state.get("contract", "Month-to-month")),
                format_func=lambda x: CONTRACT_LABELS[x]
            )
            default_vnd = int(st.session_state.get("monthly_vnd", 1750000))
            monthly_charges_str = st.text_input(
                "Cước hàng tháng (VNĐ)",
                value=f"{default_vnd:,}",
                help="Nhập số tiền tùy ý, có thể dùng dấu phẩy (ví dụ: 1,750,000 hoặc 120,000,000)"
            )
            try:
                monthly_charges_vnd = float(monthly_charges_str.replace(",", "").replace(".", "").strip())
                if monthly_charges_vnd < 0:
                    raise ValueError
            except ValueError:
                st.error("Vui lòng nhập đúng định dạng số tiền (ví dụ: 1,750,000).")
                monthly_charges_vnd = 1750000.0

            monthly_charges_usd = monthly_charges_vnd / USD_TO_VND
            total_charges_usd = tenure * monthly_charges_usd

        with c2:
            st.markdown('<div class="form-section-title">02 • Dịch vụ sử dụng</div>', unsafe_allow_html=True)
            internet = st.selectbox(
                "Dịch vụ Internet",
                ["Fiber optic", "DSL", "No"],
                format_func=lambda x: INTERNET_LABELS[x]
            )
            online_sec = st.selectbox(
                "Bảo mật trực tuyến",
                ["No", "Yes", "No internet service"],
                format_func=lambda x: SERVICE_LABELS[x]
            )
            tech_support = st.selectbox(
                "Hỗ trợ kỹ thuật",
                ["No", "Yes", "No internet service"],
                index=["No", "Yes", "No internet service"].index(st.session_state.get("tech", "No")),
                format_func=lambda x: SERVICE_LABELS[x]
            )
            payment = st.selectbox(
                "Phương thức thanh toán",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                format_func=lambda x: PAYMENT_LABELS[x]
            )

        with c3:
            st.markdown('<div class="form-section-title">03 • Hồ sơ khách hàng</div>', unsafe_allow_html=True)
            paperless = st.selectbox("Hóa đơn điện tử", ["Yes", "No"], format_func=lambda x: YES_NO_LABELS[x])
            senior = st.selectbox("Khách hàng cao tuổi", [0, 1], format_func=lambda x: SENIOR_LABELS[x])
            partner = st.selectbox("Có người thân / vợ chồng", ["No", "Yes"], format_func=lambda x: YES_NO_LABELS[x])
            dependents = st.selectbox("Có người phụ thuộc", ["No", "Yes"], format_func=lambda x: YES_NO_LABELS[x])

        st.write("")
        submitted = st.form_submit_button("Phân tích & Dự báo ngay", type="primary", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([{
            "tenure": tenure, "Contract": contract, "MonthlyCharges": monthly_charges_usd,
            "TotalCharges": total_charges_usd, "InternetService": internet,
            "OnlineSecurity": online_sec, "TechSupport": tech_support,
            "PaymentMethod": payment, "PaperlessBilling": paperless,
            "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
            "gender": "Male", "PhoneService": "Yes", "MultipleLines": "No",
            "OnlineBackup": "No", "DeviceProtection": "No", "StreamingTV": "No", "StreamingMovies": "No"
        }])

        prob = model.predict_proba(input_df)[0][1]
        pred_label = "Có (Rời bỏ)" if prob >= 0.5 else "Không (Ở lại)"
        level, policy_cls, policy = get_retention_policy(prob, contract, monthly_charges_usd, tech_support)
        accent_color = "green" if prob < 0.4 else ("amber" if prob < 0.7 else "red")
        risks, protections = get_risk_drivers(tenure, contract, monthly_charges_vnd, internet, online_sec, tech_support, payment)

        st.write("")
        with st.container(border=True):
            col_gauge, col_info = st.columns([1.05, 1.45], gap="large")
            with col_gauge:
                st.plotly_chart(create_gauge_chart(prob), use_container_width=True)
            with col_info:
                k1, k2 = st.columns(2, gap="medium")
                k1.markdown(render_kpi("Dự báo rời bỏ", pred_label, f"Xác suất: {prob*100:.1f}%", accent_color), unsafe_allow_html=True)
                k2.markdown(render_kpi("Mức cảnh báo", level, f"Cước: {format_vnd(monthly_charges_vnd)}/tháng", accent_color), unsafe_allow_html=True)
                st.markdown(f"""
<div class="policy-box {policy_cls}">
    <div class="policy-title">Đề xuất chính sách giữ chân</div>
    {policy}
</div>
""", unsafe_allow_html=True)

        st.write("")
        rc1, rc2 = st.columns(2, gap="medium")
        with rc1:
            st.markdown("##### Yếu tố làm tăng rủi ro rời bỏ")
            if risks:
                for r in risks:
                    st.markdown(f'<div class="driver-card-risk">{r}</div>', unsafe_allow_html=True)
            else:
                st.info("Không ghi nhận yếu tố rủi ro nổi bật.")
        with rc2:
            st.markdown("##### Yếu tố giữ chân khách hàng")
            if protections:
                for p in protections:
                    st.markdown(f'<div class="driver-card-safe">{p}</div>', unsafe_allow_html=True)
            else:
                st.warning("Chưa có yếu tố gắn kết mạnh.")

# ==================== TAB 2: DỰ BÁO HÀNG LOẠT & PHÂN TÍCH DOANH THU ====================
with tab2:
    with st.container(border=True):
        st.markdown("##### Tải lên danh sách khách hàng (.csv)")
        uploaded_file = st.file_uploader(
            "Chọn tệp CSV có cấu trúc giống tập dữ liệu khách hàng viễn thông",
            type=["csv"],
            label_visibility="collapsed"
        )

    if uploaded_file is not None:
        try:
            df_raw = pd.read_csv(uploaded_file)
            df_work = df_raw.copy()

            customer_ids = df_work["customerID"] if "customerID" in df_work.columns else df_work.index
            df_features = df_work.drop(columns=[c for c in ["customerID", "Churn"] if c in df_work.columns])

            if "TotalCharges" in df_features.columns:
                df_features["TotalCharges"] = pd.to_numeric(df_features["TotalCharges"], errors="coerce").fillna(0)

            probs = model.predict_proba(df_features)[:, 1]

            policies = [
                get_retention_policy(
                    p,
                    row.get("Contract", "Month-to-month"),
                    row.get("MonthlyCharges", 70.0),
                    row.get("TechSupport", "No")
                )[2]
                for p, (_, row) in zip(probs, df_work.iterrows())
            ]

            monthly_vnd_series = pd.to_numeric(df_work.get("MonthlyCharges", 0), errors="coerce").fillna(0) * USD_TO_VND

            df_result = pd.DataFrame({
                "Ma_KH": customer_ids,
                "Loai_hop_dong": df_work.get("Contract", "").map(lambda x: CONTRACT_LABELS.get(x, x)),
                "Thang_su_dung": df_work.get("tenure", 0),
                "Cuoc_thang_VND": monthly_vnd_series.round(0),
                "Xac_suat_roi_bo": np.round(probs, 4),
                "Muc_canh_bao": pd.cut(probs, bins=[-0.01, 0.4, 0.7, 1.01], labels=["Thấp", "Trung bình", "Cao"]),
                "Goi_y_giu_chan": policies
            })

            df_high_risk = df_result[df_result["Xac_suat_roi_bo"] >= 0.70].sort_values(by="Xac_suat_roi_bo", ascending=False)

            monthly_rev_risk_vnd = df_high_risk["Cuoc_thang_VND"].sum()
            annual_rev_risk_vnd = monthly_rev_risk_vnd * 12
            high_risk_pct = (len(df_high_risk) / len(df_result) * 100)

            st.write("")
            m1, m2, m3, m4 = st.columns(4, gap="medium")
            m1.markdown(render_kpi("Tổng khách hàng", f"{len(df_result):,}", "Dữ liệu đã phân tích", "blue"), unsafe_allow_html=True)
            m2.markdown(render_kpi("Rủi ro cao (>=70%)", f"{len(df_high_risk):,}", f"Chiếm {high_risk_pct:.1f}% tổng tập", "red"), unsafe_allow_html=True)
            m3.markdown(render_kpi("Doanh thu rủi ro / tháng", format_vnd(monthly_rev_risk_vnd), "Tổng cước tháng nhóm rủi ro cao", "amber"), unsafe_allow_html=True)
            m4.markdown(render_kpi("Doanh thu rủi ro / năm", format_vnd(annual_rev_risk_vnd), "Ước tính tổn thất 12 tháng", "red"), unsafe_allow_html=True)

            st.write("")
            ch1, ch2 = st.columns(2, gap="medium")
            with ch1:
                with st.container(border=True):
                    tier_counts = df_result["Muc_canh_bao"].value_counts().reindex(["Thấp", "Trung bình", "Cao"]).reset_index()
                    tier_counts.columns = ["Mức cảnh báo", "Số lượng"]
                    fig_pie = px.pie(
                        tier_counts, names="Mức cảnh báo", values="Số lượng", hole=0.55,
                        title="Tỷ lệ khách hàng theo Mức độ rủi ro",
                        color="Mức cảnh báo",
                        color_discrete_map={"Thấp": "#16a34a", "Trung bình": "#d97706", "Cao": "#dc2626"}
                    )
                    fig_pie.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        font=dict(family="Inter", color="#334155"),
                        margin=dict(t=45, b=10, l=10, r=10)
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)

            with ch2:
                with st.container(border=True):
                    fig_hist = px.histogram(
                        df_result, x="Xac_suat_roi_bo", nbins=20,
                        title="Phân bố Xác suất rời bỏ dịch vụ",
                        labels={"Xac_suat_roi_bo": "Xác suất rời bỏ", "count": "Số lượng"},
                        color_discrete_sequence=["#2563eb"]
                    )
                    fig_hist.add_vline(x=0.70, line_dash="dash", line_color="#dc2626", annotation_text="Ngưỡng cao (70%)")
                    fig_hist.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(family="Inter", color="#334155"),
                        margin=dict(t=45, b=10, l=10, r=10)
                    )
                    st.plotly_chart(fig_hist, use_container_width=True)

            st.write("")
            with st.container(border=True):
                st.markdown("##### Danh sách Top khách hàng có xác suất rời bỏ >= 70%")
                df_display = df_high_risk.copy()
                df_display["Xac_suat_roi_bo"] = df_display["Xac_suat_roi_bo"] * 100

                st.dataframe(
                    df_display,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Ma_KH": "Mã KH",
                        "Loai_hop_dong": "Loại hợp đồng",
                        "Thang_su_dung": st.column_config.NumberColumn("Tháng SD", format="%d th"),
                        "Cuoc_thang_VND": st.column_config.NumberColumn("Cước/tháng (VNĐ)", format="%,.0f ₫"),
                        "Xac_suat_roi_bo": st.column_config.ProgressColumn(
                            "Xác suất rời bỏ",
                            min_value=0,
                            max_value=100,
                            format="%.1f%%"
                        ),
                        "Muc_canh_bao": "Cảnh báo",
                        "Goi_y_giu_chan": "Gợi ý giữ chân"
                    }
                )

                csv_data = df_high_risk.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    label="Tải xuống ket_qua_churn.csv",
                    data=csv_data,
                    file_name="ket_qua_churn.csv",
                    mime="text/csv",
                    type="primary"
                )
        except Exception as e:
            st.error(f"Lỗi khi xử lý tệp CSV. Vui lòng kiểm tra tệp có đủ các cột dữ liệu chuẩn không. Chi tiết: {e}")
